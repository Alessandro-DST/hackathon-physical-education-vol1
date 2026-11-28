"""Train the night's ACT policies on the cloud machine: two lanes in parallel, most important runs first.

    cd ~/hackathon-physical-education-vol1/cloud
    .venv/bin/python train_overnight.py              # PLAN: what would run, with dataset status
    tmux new -s overnight '.venv/bin/python train_overnight.py --go'     # start (detach: Ctrl-b d)
    .venv/bin/python train_overnight.py --status     # in the morning: progress and checkpoints per run

Two runs at a time use the GPU ~1.6x better than one (measured today); a third would run out of CPU for
decoding images (8 cores), so each run gets 4 data workers. Each lane runs its list in order, so the
runs the orchestrator needs come first and an unfinished run at 8:00 still leaves its 10k-step checkpoints.

Task-3 datasets (pick_box_all, ...) are merged from data/ when their turn comes, so recordings uploaded
before then are included (incomplete ones are left out). pick_box_all is skipped if it has no episodes
beyond today's pick_box, which already has a model (pick_box_act).

Steps: eval loss of the first 40k runs levelled off at 10-20k while train loss kept falling (memorising
noisy demos), so the rest run 30k. The time saved goes to a chunk-size sweep on stack_2_all (100 / 50 / 25)
and stack_1_all (100 / 50): compare them on the robot, not by eval loss (shorter chunks always score lower).

Every run: ACT, batch 8, lr 1e-5, image augmentation, 10% of episodes held out (eval loss every 5k steps),
checkpoint every 10k steps, seed 1000. Logs: outputs/train/logs/<run>.log; dashboard: `just dashboard`.
A run whose output folder exists is skipped, so --go again after a crash resumes with the next run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent  # cloud/


@dataclass
class Run:
    dataset: str  # in data/
    steps: int
    name: str = ""  # output: outputs/train/<name>_act (default: the dataset name)
    extra: list[str] = field(default_factory=list)  # more lerobot-train options
    merge: str = ""  # merge_and_push.py category to merge into `dataset` right before training
    skip_unless_more_than: str = ""  # skip if `dataset` has no more episodes than this one (already trained)

    @property
    def run(self) -> str:
        return f"{self.name or self.dataset}_act"


# --- edit here -------------------------------------------------------------------------------
CHUNK50 = ["--policy.chunk_size=50", "--policy.n_action_steps=50"]
CHUNK25 = ["--policy.chunk_size=25", "--policy.n_action_steps=25"]
LANES = [
    [  # lane A
        Run("stack_1_all", 40_000),  # done (chunk 100)
        Run("push_all", 30_000),
        Run("stack_2_pool", 30_000),
        Run("stack_2_all", 30_000, name="stack_2_all_chunk25", extra=CHUNK25),
        Run("pick_box_all", 30_000, merge="pick_box", skip_unless_more_than="pick_box"),
        Run("stack_1_all", 30_000, name="stack_1_all_chunk50", extra=CHUNK50),
    ],
    [  # lane B
        Run("stack_2_all", 40_000),  # done (chunk 100)
        Run("stack_1_pool", 30_000),
        Run("stack_2_all", 30_000, name="stack_2_all_chunk50", extra=CHUNK50),
        Run("pick_santa_all", 30_000, merge="pick_santa"),
        Run("pick_lighthouse_all", 30_000, merge="pick_lighthouse"),
    ],
]
COMMON = [
    "--policy.type=act", "--policy.device=cuda", "--policy.push_to_hub=false",
    "--batch_size=8", "--num_workers=4", "--seed=1000",
    "--dataset.eval_split=0.1", "--eval_steps=5000", "--save_freq=10000",
    "--dataset.image_transforms.enable=true",
]
STEPS_PER_S = 6.5  # with two runs in parallel and augmentation (estimate from today's runs)
# -----------------------------------------------------------------------------------------------

LOGS = HERE / "outputs" / "train" / "logs"
lock = threading.Lock()


def log(msg: str) -> None:
    with lock:
        print(f"{time.strftime('%H:%M')}  {msg}", flush=True)


def episodes(dataset: str) -> int | None:
    info = HERE / "data" / dataset / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else None


def team() -> str:
    env = HERE / ".env"
    m = re.search(r"^TEAM=(.*)$", env.read_text(), re.M) if env.exists() else None
    return (m.group(1).strip().strip("'\"") if m else "") or "hackathon"


def train(r: Run, lane: str) -> None:
    out = HERE / "outputs" / "train" / r.run
    if out.exists():
        log(f"[{lane}] {r.run}: {out.relative_to(HERE)} exists, skipping")
        return
    if r.merge:
        if not (HERE / "data" / r.dataset).exists():
            log(f"[{lane}] {r.run}: merging the {r.merge} recordings into data/{r.dataset}...")
            subprocess.run([str(HERE / ".venv/bin/python"), "merge_and_push.py", "--run", "--no-push",
                            "--skip-incomplete", "--only", r.merge], cwd=HERE,
                           stdout=open(LOGS / f"merge_{r.dataset}.log", "w"), stderr=subprocess.STDOUT)
        if r.skip_unless_more_than and (episodes(r.dataset) or 0) <= (episodes(r.skip_unless_more_than) or 0):
            log(f"[{lane}] {r.run}: no episodes beyond {r.skip_unless_more_than}, which already has a model: skipping")
            return
    n = episodes(r.dataset)
    if not n:
        log(f"[{lane}] {r.run}: data/{r.dataset} isn't ready, skipping")
        return
    cmd = [str(HERE / ".venv/bin/lerobot-train"), f"--dataset.repo_id=local/{r.dataset}",
           f"--dataset.root=data/{r.dataset}", f"--steps={r.steps}", f"--output_dir=outputs/train/{r.run}",
           "--trackio.enable=true", f"--trackio.project={team()}", f"--trackio.run_name={r.run}",
           *COMMON, *r.extra]
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}  # as the justfile's `train`
    env["HF_HUB_OFFLINE"] = "1"
    log(f"[{lane}] ▶ {r.run}: {n} episodes, {r.steps // 1000}k steps (~{r.steps / STEPS_PER_S / 3600:.1f} h)")
    start = time.time()
    with open(LOGS / f"{r.run}.log", "w") as f:
        code = subprocess.run(cmd, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    took = (time.time() - start) / 3600
    log(f"[{lane}] {'✓' if code == 0 else '✗'} {r.run} after {took:.1f} h"
        + ("" if code == 0 else f" (exit {code}, see {(LOGS / (r.run + '.log')).relative_to(HERE)})"))


def status() -> None:
    for lane, runs in zip("AB", LANES):
        for r in runs:
            ckpt = HERE / "outputs" / "train" / r.run / "checkpoints"
            done = sorted(p.name for p in ckpt.iterdir() if p.name != "last") if ckpt.exists() else []
            logf = LOGS / f"{r.run}.log"
            step = ""
            if logf.exists():
                m = re.findall(r"step:(\d+\.?\d*K?)", logf.read_text(errors="ignore"))
                step = f", at step {m[-1]}" if m else ""
            state = f"checkpoints {', '.join(d.lstrip('0') or '0' for d in done)}" if done else "no checkpoint yet"
            print(f"[{lane}] {r.run:28s} {r.steps // 1000}k  {state}{step}" if ckpt.exists() or logf.exists()
                  else f"[{lane}] {r.run:28s} {r.steps // 1000}k  not started")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="start training (without it: only the plan)")
    ap.add_argument("--status", action="store_true", help="show progress and checkpoints")
    args = ap.parse_args()
    if args.status:
        return status()
    LOGS.mkdir(parents=True, exist_ok=True)
    if not args.go:
        print("PLAN (nothing runs: add --go)")
        for lane, runs in zip("AB", LANES):
            t = 0.0
            for r in runs:
                n = episodes(r.dataset)
                ready = (f"{n} episodes" if n else "merged when its turn comes" if r.merge else "NOT READY")
                exists = "  [already trained: skipped]" if (HERE / "outputs/train" / r.run).exists() else ""
                t += 0 if exists else r.steps / STEPS_PER_S / 3600
                print(f"  [{lane}] {r.run:28s} {r.steps // 1000:3d}k steps  {ready:28s} done after ~{t:.1f} h{exists}")
        return
    threads = [threading.Thread(target=lambda runs=runs, lane=lane: [train(r, lane) for r in runs])
               for lane, runs in zip("AB", LANES)]
    log("starting two lanes")
    for th in threads:
        th.start()
        time.sleep(60)  # stagger the starts: dataset loading is CPU-heavy
    for th in threads:
        th.join()
    log("all lanes finished")
    status()


if __name__ == "__main__":
    main()
