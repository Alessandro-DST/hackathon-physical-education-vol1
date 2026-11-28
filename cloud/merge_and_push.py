"""Merge the per-session datasets on the cloud machine into one dataset per category, then push them to Mosaico.

Run on the cloud machine once every laptop has finished uploading (`just sync-status` on each laptop),
inside tmux because merging and pushing take a while:

    cd ~/hackathon-physical-education-vol1/cloud
    .venv/bin/python merge_and_push.py                      # PLAN: what would be merged; nothing is written
    .venv/bin/python merge_and_push.py --run                # merge into data/<category>_all, then push
    .venv/bin/python merge_and_push.py --run --no-push      # merge only
    .venv/bin/python merge_and_push.py --only push          # one category (repeatable)
    .venv/bin/python merge_and_push.py --exclude push_stack # leave a dataset out (repeatable)

What it does, per category:
  1. Picks the source datasets in data/ by name (CATEGORIES below), leaving out this morning's
     old-protocol datasets (EXCLUDE) and the merged outputs themselves.
  2. Duplicates: NAME and NAME_b are the same recording (NAME_b is the `just upload-video` copy). It keeps
     the complete one with more episodes; on a tie the original NAME, which is lossless.
  3. Checks every source is complete: meta/ present, every data file there and readable, frame count
     matching meta/, no upload in progress, images stored in the parquet files (not video).
  4. Renames the camera `front` to `top` (RENAME_CAMERAS) in a copy of the sources that use it, so all
     sources have the same features. The originals are not modified.
  5. Merges with LeRobot's merge_datasets into data/.<name>.merging, sets one task sentence for the
     whole dataset (modify_tasks), checks episodes and frames add up, then renames it to data/<name>.
  6. Pushes it with `just push <name>` (sequences lost-in-actuation_<name>_episode_*), unless Mosaico
     already has sequences with that name, then checks Mosaico has one sequence per episode.

Pooled datasets (--pool), once the merge above is done: our merged dataset plus the partner team's
sequences for the same task, downloaded from Mosaico (POOLS below), for training only:

    .venv/bin/python merge_and_push.py --pool               # PLAN
    .venv/bin/python merge_and_push.py --pool --run         # download the partner's episodes, merge

  The partner's episodes are downloaded with `just extract` into outputs/partner_<pool> (kept as a cache,
  downloaded again when Mosaico has a different number of episodes), get the camera rename like ours,
  and are merged with ours into data/<pool>. Pools are NOT pushed: those episodes are already on Mosaico.

Stops at the first problem and says what to fix. Sources are only read.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local datasets only
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")  # one progress bar per episode file otherwise

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent  # the cloud/ folder

# --- edit here -------------------------------------------------------------------------------
CATEGORIES = {  # name pattern of the sources (in data/), merged name, task sentence of the merged dataset
    "push": (r"^push_.+$", "push_all", "push the tower forward"),
    "stack_1": (r"^stack_1(_.+)?$", "stack_1_all", "pick the first cube and stack it"),
    "stack_2": (r"^stack_2(_.+)?$", "stack_2_all", "pick the second cube and stack it"),
    # task 3, only with --only (e.g. --only pick_box): one policy per object
    "pick_box": (r"^pick_box(_.+)?$", "pick_box_all", "pick the little box and place it in the big box"),
    "pick_santa": (r"^pick_santa(_.+)?$", "pick_santa_all", "pick santa claus and place it in the box"),
    "pick_lighthouse": (r"^pick_lighthouse(_.+)?$", "pick_lighthouse_all", "pick the lighthouse and place it in the box"),
}
DEFAULT_CATEGORIES = ["push", "stack_1", "stack_2"]  # what runs without --only
EXCLUDE = {"push", "pick", "pick2"}  # this morning's old-protocol recordings
RENAME_CAMERAS = {"observation.images.front": "observation.images.top"}  # same physical camera
POOLS = {  # pooled dataset: (our merged dataset, partner's sequences on Mosaico, task sentence)
    "stack_1_pool": ("stack_1_all", "pulp_friction_cube_stack_*", "pick the first cube and stack it"),
    "stack_2_pool": ("stack_2_all", "pulp_friction_cube_top_*", "pick the second cube and stack it"),
}
# -----------------------------------------------------------------------------------------------


def log(msg: str = "") -> None:
    print(msg, flush=True)


@dataclass
class Source:
    name: str
    path: Path
    ok: bool = False
    why: str = ""
    episodes: int = 0
    frames: int = 0
    features: dict = field(default_factory=dict)

    @property
    def needs_rename(self) -> bool:
        return any(k in self.features for k in RENAME_CAMERAS)


def inspect(path: Path) -> Source:
    """Read a dataset's metadata and check it is complete and usable."""
    s = Source(path.name, path)
    info_path = path / "meta" / "info.json"
    if not info_path.exists():
        s.why = "no meta/ yet (still uploading?)"
        return s
    info = json.loads(info_path.read_text())
    s.episodes, s.frames, s.features = info["total_episodes"], info["total_frames"], info["features"]
    if s.episodes == 0:
        s.why = "empty (0 episodes)"
        return s
    if any(path.rglob(".rsync-partial")) or any(path.rglob(".*.parquet.*")):
        s.why = "upload in progress"
        return s
    if [k for k, v in s.features.items() if v.get("dtype") == "video"]:
        s.why = "stored as video: rebuild it as images with convert_to_images.py first"
        return s
    try:
        eps = pq.read_table(path / "meta" / "episodes").to_pandas()
    except Exception as e:  # noqa: BLE001
        s.why = f"meta/episodes unreadable: {str(e)[:60]}"
        return s
    if len(eps) != s.episodes:
        s.why = f"meta/episodes lists {len(eps)} episodes, info.json says {s.episodes}"
        return s
    needed = {path / "data" / f"chunk-{c:03d}" / f"file-{f:03d}.parquet"
              for c, f in zip(eps["data/chunk_index"], eps["data/file_index"])}
    rows = 0
    for f in sorted(needed):
        if not f.exists():
            s.why = f"missing {f.relative_to(path)}"
            return s
        try:
            rows += pq.ParquetFile(f).metadata.num_rows
        except Exception:  # noqa: BLE001
            s.why = f"unreadable {f.relative_to(path)} (truncated?)"
            return s
    if rows != s.frames:
        s.why = f"data files hold {rows} frames, meta says {s.frames}"
        return s
    s.ok = True
    return s


DROP_FEATURES = {"intervention"}  # added by `just dagger` recordings; not used by training, dropped before merging


def renamed_features(features: dict) -> dict:
    return {RENAME_CAMERAS.get(k, k): v for k, v in features.items() if k not in DROP_FEATURES}


def choose(sources: list[Source]) -> tuple[list[Source], list[str]]:
    """Keep one dataset per recording (NAME vs NAME_b). Returns (chosen, notes about the others)."""
    groups: dict[str, list[Source]] = {}
    for s in sources:
        groups.setdefault(re.sub(r"_b$", "", s.name), []).append(s)
    chosen, notes = [], []
    for base, group in sorted(groups.items()):
        complete = [s for s in group if s.ok]
        if not complete:
            chosen.extend(group)  # reported as incomplete by the caller
            continue
        best = max(complete, key=lambda s: (s.episodes, not s.name.endswith("_b")))
        chosen.append(best)
        for s in group:
            if s is not best:
                notes.append(f"{s.name}: same recording as {best.name}, left out" + (f" ({s.why})" if not s.ok else ""))
    return chosen, notes


def rename_cameras(src: Path, dst: Path) -> None:
    """Copy src to dst with the cameras in RENAME_CAMERAS renamed (data, info.json, stats, episode stats)."""
    sys.path.insert(0, str(HERE.parent))
    from convert_to_video import lerobot_schema  # the arrow schema LeRobot writes data files with

    shutil.copytree(src, dst)
    info = json.loads((dst / "meta/info.json").read_text())
    info["features"] = renamed_features(info["features"])
    (dst / "meta/info.json").write_text(json.dumps(info, indent=4, ensure_ascii=False))
    stats = json.loads((dst / "meta/stats.json").read_text())
    (dst / "meta/stats.json").write_text(json.dumps({RENAME_CAMERAS.get(k, k): v for k, v in stats.items()}, indent=4))
    schema = lerobot_schema(info["features"])
    for f in sorted((dst / "data").rglob("*.parquet")):
        t = pq.read_table(f)
        t = t.rename_columns([RENAME_CAMERAS.get(c, c) for c in t.column_names])
        pq.write_table(t.select(schema.names).cast(schema), f)
    for f in sorted((dst / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        names = t.column_names
        for old, new in RENAME_CAMERAS.items():
            names = [c.replace(f"stats/{old}/", f"stats/{new}/") for c in names]
        pq.write_table(t.rename_columns(names), f)


def mosaico_count(name: str) -> int:
    out = subprocess.run(["mosaico", "sequence", "ls", "-o", "csv", "--locator", f"*_{name}_episode_*"],
                         capture_output=True, text=True, cwd=HERE).stdout
    return sum(1 for line in out.splitlines() if "_episode_" in line)


def merge_sources(chosen: list[Source], out_name: str, task: str, out_dir: Path, run: bool) -> bool:
    """Check the sources have the same features (after the camera rename) and merge them into out_dir/out_name."""
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets, modify_tasks

    target = out_dir / out_name
    ref = renamed_features(chosen[0].features)
    for s in chosen[1:]:
        diff = sorted(k for k in set(ref) | set(renamed_features(s.features))
                      if ref.get(k) != renamed_features(s.features).get(k))
        if diff:
            log(f"  STOP: {s.name} has different features from {chosen[0].name}: {diff}")
            return False
    total_eps, total_frames = sum(s.episodes for s in chosen), sum(s.frames for s in chosen)
    log(f"  → {out_name}: {total_eps} episodes, {total_frames} frames, task '{task}'")
    if not run:
        return True

    work = out_dir / f".{out_name}.work"
    merging = out_dir / f".{out_name}.merging"
    for p in (work, merging):
        if p.exists():
            shutil.rmtree(p)  # leftovers of an interrupted run
    roots = []
    from lerobot.datasets.dataset_tools import remove_feature
    for s in chosen:
        root = s.path
        if s.needs_rename:
            log(f"  renaming the camera in a copy of {s.name}...")
            rename_cameras(s.path, work / s.name)
            root = work / s.name
        drop = sorted(DROP_FEATURES & set(s.features))
        if drop:
            log(f"  dropping {drop} from a copy of {s.name}...")
            out = work / f"{s.name}.dropped"
            remove_feature(LeRobotDataset(repo_id=f"local/{s.name}", root=root), drop,
                           output_dir=out, repo_id=f"local/{s.name}")
            root = out
        roots.append(root)
    start = time.perf_counter()
    log(f"  merging {len(roots)} datasets...")
    datasets = [LeRobotDataset(repo_id=f"local/{r.name}", root=r) for r in roots]
    merged = merge_datasets(datasets, output_repo_id=f"local/{out_name}", output_dir=merging)
    modify_tasks(merged, new_task=task)
    check = inspect(merging)
    if not check.ok or check.episodes != total_eps or check.frames != total_frames:
        log(f"  STOP: the merged dataset doesn't add up ({check.episodes} episodes, {check.frames} frames; "
            f"{check.why or 'expected ' + str(total_eps) + '/' + str(total_frames)}). Left in {merging}.")
        return False
    merging.rename(target)
    shutil.rmtree(work, ignore_errors=True)
    log(f"  ✓ merged in {time.perf_counter() - start:.0f} s: {target}")
    return True


def merge_category(cat: str, sources: list[Source], out_dir: Path, run: bool, push: bool,
                   skip_incomplete: bool = False) -> bool:
    pattern, out_name, task = CATEGORIES[cat]
    target = out_dir / out_name
    log(f"\n=== {cat} → {target}")
    if target.exists():
        log(f"  {target} already exists: skipping the merge (delete or rename it to merge again)")
        merged_ok = inspect(target).ok
    else:
        chosen, notes = choose(sources)
        for n in notes:
            log(f"  · {n}")
        if skip_incomplete:
            for s in [s for s in chosen if not s.ok]:
                log(f"  - {s.name}: left out ({s.why})")
            chosen = [s for s in chosen if s.ok]
        bad = [s for s in chosen if not s.ok]
        for s in chosen:
            mark = "✓" if s.ok else "✗"
            extra = "  (camera front → top)" if s.ok and s.needs_rename else ""
            log(f"  {mark} {s.name:16s} {s.episodes:3d} episodes {s.frames:6d} frames{extra}" + ("" if s.ok else f"  — {s.why}"))
        if bad:
            log(f"  STOP: {len(bad)} source(s) not ready. Wait for the uploads, or leave them out with --exclude NAME.")
            return False
        if not chosen:
            log("  nothing to merge")
            return True
        if not merge_sources(chosen, out_name, task, out_dir, run):
            return False
        if not run:
            return True
        merged_ok = True

    if not push:
        return merged_ok
    if not run:
        return True
    existing = mosaico_count(out_name)
    if existing:
        log(f"  Mosaico already has {existing} sequences named *_{out_name}_episode_*: not pushing again")
        return True
    log(f"  pushing to Mosaico with `just push {out_name}`...")
    env = dict(os.environ, PATH=f"{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}")
    if subprocess.run(["just", "push", out_name], cwd=HERE, env=env).returncode != 0:
        log("  STOP: `just push` failed (see above)")
        return False
    want, got = inspect(target).episodes, mosaico_count(out_name)
    log(f"  {'✓' if got == want else '✗'} Mosaico has {got} of {want} sequences for {out_name}")
    return got == want


def pool(name: str, out_dir: Path, run: bool) -> bool:
    ours_name, pattern, task = POOLS[name]
    log(f"\n=== {name} → {out_dir / name}")
    if (out_dir / name).exists():
        log(f"  {out_dir / name} already exists: skipping (delete or rename it to pool again)")
        return True
    if not (out_dir / ours_name).exists():
        log(f"  STOP: {ours_name} isn't merged yet: run the merge first (the same command without --pool)")
        return False
    ours = inspect(out_dir / ours_name)
    if not ours.ok:
        log(f"  STOP: {ours_name} isn't usable: {ours.why}")
        return False
    listing = subprocess.run(["mosaico", "sequence", "ls", "-o", "csv", "--locator", pattern],
                             capture_output=True, text=True, cwd=HERE).stdout
    on_mosaico = sum(1 for line in listing.splitlines() if "_episode_" in line)
    if not on_mosaico:
        log(f"  STOP: Mosaico has no sequences matching {pattern}")
        return False
    partner_dir = HERE / "outputs" / f"partner_{name}"
    partner = inspect(partner_dir)
    if partner.ok and partner.episodes != on_mosaico:
        log(f"  partner copy has {partner.episodes} episodes, Mosaico now has {on_mosaico}: downloading again")
        if run:
            shutil.rmtree(partner_dir)
        partner = Source(partner_dir.name, partner_dir)
    if not partner.ok:
        log(f"  {on_mosaico} partner sequences on Mosaico ({pattern}) to download into {partner_dir}")
        if not run:
            log(f"  → {name}: {ours.episodes} + {on_mosaico} episodes, task '{task}' (frame count known after download)")
            return True
        if partner_dir.exists():
            shutil.rmtree(partner_dir)  # an interrupted download
        log("  downloading from Mosaico (`just extract`)...")
        env = dict(os.environ, PATH=f"{Path.home() / '.local/bin'}:{os.environ.get('PATH', '')}")
        if subprocess.run(["just", "extract", partner_dir.name, "--locator", pattern], cwd=HERE, env=env,
                          stdout=subprocess.DEVNULL).returncode != 0:
            log("  STOP: `just extract` failed")
            return False
        partner = inspect(partner_dir)
        if not partner.ok:
            log(f"  STOP: the downloaded partner dataset isn't usable: {partner.why}")
            return False
    for s in (ours, partner):
        extra = "  (camera front → top)" if s.needs_rename else ""
        log(f"  ✓ {s.name:22s} {s.episodes:3d} episodes {s.frames:6d} frames{extra}")
    return merge_sources([ours, partner], name, task, out_dir, run)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="really merge (and push); without it, only show the plan")
    ap.add_argument("--no-push", action="store_true", help="merge only, don't push to Mosaico")
    ap.add_argument("--only", action="append", choices=list(CATEGORIES), help="only this category (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], metavar="NAME", help="leave this dataset out")
    ap.add_argument("--skip-incomplete", action="store_true",
                    help="leave out sources that aren't complete instead of stopping (e.g. still uploading)")
    ap.add_argument("--pool", action="store_true", help="build the pooled datasets (ours + partner team, POOLS)")
    ap.add_argument("--data", type=Path, default=HERE / "data", help="where the source datasets are")
    ap.add_argument("--out", type=Path, default=None, help="where to write the merged datasets (default: --data)")
    args = ap.parse_args()
    data, out_dir = args.data.resolve(), (args.out or args.data).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pool:
        log("PLAN for the pooled datasets (nothing is written: add --run)" if not args.run else "RUN: pooled datasets")
        ok = all([pool(name, out_dir, args.run) for name in POOLS])
        log("\nall done ✓" if ok else "\nstopped: fix the problem above and run again (finished steps are skipped)")
        sys.exit(0 if ok else 1)

    outputs = {o for _, o, _ in CATEGORIES.values()} | set(POOLS)
    names = sorted(p.name for p in data.iterdir() if p.is_dir() and not p.name.startswith("."))
    log("PLAN (nothing is written: add --run to merge and push)" if not args.run else
        "RUN" + (" (merge only)" if args.no_push else " (merge, then push to Mosaico)"))
    ok = True
    for cat in args.only or DEFAULT_CATEGORIES:
        pattern = CATEGORIES[cat][0]
        picked = [n for n in names if re.match(pattern, n) and n not in EXCLUDE | outputs | set(args.exclude)
                  and not n.endswith("_old")]  # backups left by lerobot-edit-dataset
        ok &= merge_category(cat, [inspect(data / n) for n in picked], out_dir, args.run, not args.no_push,
                             args.skip_incomplete)
    left_out = sorted(n for n in names if n in EXCLUDE or n in set(args.exclude))
    if left_out:
        log(f"\nleft out on purpose: {', '.join(left_out)}")
    log("\nall done ✓" if ok else "\nstopped: fix the problem above and run again (finished steps are skipped)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
