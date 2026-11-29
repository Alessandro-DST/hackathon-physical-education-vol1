"""Fine-tune the stacking policies on their data plus the DAgger corrections, all three in parallel.

    cd ~/hackathon-physical-education-vol1/cloud
    .venv/bin/python merge_and_push.py --run --no-push --skip-incomplete --out data_v2   # 1. merge (keeps data/*_all)
    .venv/bin/python finetune_dagger.py            # 2. PLAN: what would run
    tmux new -s dagger '.venv/bin/python finetune_dagger.py --go'
    .venv/bin/python finetune_dagger.py --status   # eval loss and checkpoints per run

Task 3 (box / Santa / lighthouse): the same with --group task3, after merging with
    .venv/bin/python merge_and_push.py --run --no-push --skip-incomplete --out data_v2 \
        --only pick_box --only pick_santa --only pick_lighthouse --exclude pick_box_dagger_00

Each run starts from the policy used for the DAgger session (weights and normalisation), not from scratch,
and trains on data_v2/<stage>_all: the original recordings plus the corrections (stack_1_dagger_00, ...).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- edit here -------------------------------------------------------------------------------
GROUPS = {  # (output run, start from this trained run, its checkpoint, merged dataset in data_v2/)
    "stack": [
        ("stack_1_dagger_act", "stack_1_all_act", "last", "stack_1_all"),
        ("stack_2_dagger_act", "stack_2_all_act", "last", "stack_2_all"),
        ("push_dagger_act", "push_all_act", "last", "push_all"),
    ],
    "task3": [
        ("pick_box_dagger_act", "pick_box_all_act", "last", "pick_box_all"),
        ("pick_santa_dagger_act", "pick_santa_all_act", "last", "pick_santa_all"),
        ("pick_lighthouse_dagger_act", "pick_lighthouse_all_act", "020000", "pick_lighthouse_all"),
    ],
}
GROUPS["round2"] = [  # second DAgger round: data_v3 = recordings + both rounds of corrections
    ("stack_1_dagger2_act", "stack_1_dagger_act", "last", "stack_1_all"),
    ("stack_2_dagger2_act", "stack_2_dagger_act", "last", "stack_2_all"),
    ("push_dagger2_act", "push_dagger_act", "005000", "push_all"),
]
GROUPS["task3_round2"] = [  # second DAgger round on the 5k task-3 models (the ones corrected)
    ("pick_box_dagger2_act", "pick_box_dagger_act", "005000", "pick_box_all"),
    ("pick_santa_dagger2_act", "pick_santa_dagger_act", "005000", "pick_santa_all"),
    ("pick_lighthouse_dagger2_act", "pick_lighthouse_dagger_act", "005000", "pick_lighthouse_all"),
]
# per-group overrides: data folder, steps, eval/save frequency
SETTINGS = {
    "round2": {"data": "data_v3", "steps": 2_500, "eval_steps": 1_250, "save_freq": 1_250},
    "task3_round2": {"data": "data_v3", "steps": 2_000, "eval_steps": 1_000, "save_freq": 1_000},
}
RUNS = GROUPS["stack"]  # replaced by --group
STEPS = 10_000
COMMON = [
    "--policy.device=cuda", "--policy.push_to_hub=false",
    "--batch_size=8", "--num_workers=2", "--seed=1000",  # 3 runs in parallel on 8 CPU cores
    "--dataset.eval_split=0.1", "--eval_steps=2500", "--save_freq=5000",
    "--dataset.image_transforms.enable=true",
]
# -----------------------------------------------------------------------------------------------

DATA = HERE / "data_v2"
LOGS = HERE / "outputs" / "train" / "logs"


def team() -> str:
    env = HERE / ".env"
    m = re.search(r"^TEAM=(.*)$", env.read_text(), re.M) if env.exists() else None
    return (m.group(1).strip().strip("'\"") if m else "") or "hackathon"


def episodes(dataset: str) -> int | None:
    info = DATA / dataset / "meta" / "info.json"
    return json.loads(info.read_text())["total_episodes"] if info.exists() else None


def command(run: str, start: str, ckpt: str, dataset: str) -> list[str]:
    model = HERE / "outputs" / "train" / start / "checkpoints" / ckpt / "pretrained_model"
    return [str(HERE / ".venv/bin/lerobot-train"), f"--policy.path={model}",
            f"--dataset.repo_id=local/{dataset}", f"--dataset.root={DATA / dataset}", f"--steps={STEPS}",
            f"--output_dir=outputs/train/{run}", "--trackio.enable=true", f"--trackio.project={team()}",
            f"--trackio.run_name={run}", *COMMON]


def train(run: str, start: str, ckpt: str, dataset: str) -> None:
    if (HERE / "outputs" / "train" / run).exists():
        print(f"{run}: outputs/train/{run} exists, skipping", flush=True)
        return
    # lerobot-train creates the output folder only at its first checkpoint: also skip a run still training
    running = subprocess.run(["pgrep", "-f", f"lerobot-train.*--output_dir=outputs/train/{run}( |$)"],
                             capture_output=True, text=True).stdout.split()
    if running:
        print(f"{run}: already training (pid {', '.join(running)}), skipping", flush=True)
        return
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env["HF_HUB_OFFLINE"] = "1"
    print(f"{time.strftime('%H:%M')} ▶ {run}: from {start} ({ckpt}), {DATA.name}/{dataset} ({episodes(dataset)} episodes)", flush=True)
    with open(LOGS / f"{run}.log", "w") as f:
        code = subprocess.run(command(run, start, ckpt, dataset), cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{time.strftime('%H:%M')} {'✓' if code == 0 else '✗'} {run}"
          + ("" if code == 0 else f" (exit {code}, see outputs/train/logs/{run}.log)"), flush=True)


def status() -> None:
    for run, start, _, _ in RUNS:
        logf = LOGS / f"{run}.log"
        text = logf.read_text(errors="ignore") if logf.exists() else ""
        steps = re.findall(r"step:(\d+\.?\d*K?)", text)
        evals = re.findall(r"step (\d+): eval_loss=([0-9.]+)", text)
        ev = " ".join(f"{int(s) // 1000 if int(s) >= 1000 else s}k={v}" for s, v in evals)
        print(f"{run:22s} from {start:16s} at step {steps[-1] if steps else '-':6s} eval: {ev or '-'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--group", choices=list(GROUPS), default="stack", help="which runs (default: stack)")
    ap.add_argument("--only", action="append", default=[], metavar="RUN",
                    help="only these runs of the group (repeatable), e.g. --only pick_box_dagger2_act")
    args = ap.parse_args()
    global RUNS
    RUNS = GROUPS[args.group]
    if args.only:
        unknown = set(args.only) - {r[0] for r in RUNS}
        if unknown:
            raise SystemExit(f"--only {sorted(unknown)}: not in group {args.group} ({[r[0] for r in RUNS]})")
        RUNS = [r for r in RUNS if r[0] in args.only]
    global DATA, STEPS, COMMON
    cfg = SETTINGS.get(args.group, {})
    DATA = HERE / cfg.get("data", "data_v2")
    STEPS = cfg.get("steps", STEPS)
    for key in ("eval_steps", "save_freq"):
        if key in cfg:
            COMMON = [a for a in COMMON if not a.startswith(f"--{key}=")] + [f"--{key}={cfg[key]}"]
    if args.status:
        return status()
    LOGS.mkdir(parents=True, exist_ok=True)
    missing = [d for *_, d in RUNS if not episodes(d)]
    for run, start, ckpt, dataset in RUNS:
        print(f"  {run:26s} from {start}/{ckpt:6s} on {DATA.name}/{dataset} ({episodes(dataset) or 'NOT MERGED'} episodes), {STEPS} steps")
    if not args.go:
        return print("PLAN only: add --go")
    if missing:
        raise SystemExit(f"merge first: {missing} missing in {DATA.name}/")
    threads = [threading.Thread(target=train, args=r) for r in RUNS]
    for th in threads:
        th.start()
        time.sleep(30)  # stagger the dataset loading
    for th in threads:
        th.join()
    status()


if __name__ == "__main__":
    main()
