"""
Converts a local LeRobot v3.0 image dataset to a video dataset, with LeRobot's default video encoding.

    uv run convert_to_video.py SRC DST

The encoding is lerobot's own convert_image_to_video_dataset (what `lerobot-edit-dataset --operation.type
convert_image_to_video` runs) with its default encoder. On top of it, this keeps what that function
loses, so the result matches SRC exactly apart from the pixels (see verify_dataset_equal.py):
- episode metadata: it keeps only the index columns; the tasks, stats/* and meta/episodes/* columns
  are copied back from SRC.
- data files: it writes them through pandas, which turns fixed-size lists (action, state) into
  variable-size lists; they are cast back to the types lerobot itself writes.
- stats.json: it drops the camera stats, which training normalizes images with; SRC's is copied.
SRC is only read. DST must not exist. Convert back with convert_to_images.py.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local dirs only

import argparse
import shutil
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset, convert_image_to_video_dataset
from lerobot.datasets.feature_utils import get_hf_features_from_features


def lerobot_schema(features):
    # The arrow schema lerobot writes data files with (shapes are tuples once lerobot loads info.json)
    return get_hf_features_from_features({k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()}).arrow_schema


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if dst.exists():
        sys.exit(f"{dst} exists: refusing to overwrite it.")
    start = time.perf_counter()

    out = convert_image_to_video_dataset(LeRobotDataset(src.name, root=src), output_dir=dst, repo_id=dst.name)

    schema = lerobot_schema(out.meta.features)
    for f in sorted((dst / "data").rglob("*.parquet")):
        pq.write_table(pq.read_table(f).select(schema.names).cast(schema), f)

    new = pq.read_table(dst / "meta/episodes").to_pylist()
    videos = {e["episode_index"]: {k: v for k, v in e.items() if k.startswith("videos/")} for e in new}
    shutil.rmtree(dst / "meta/episodes")
    for f in sorted((src / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        for col in next(iter(videos.values())):
            t = t.append_column(col, [[videos[e][col] for e in t["episode_index"].to_pylist()]])
        (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, dst / f.relative_to(src))

    shutil.copyfile(src / "meta/stats.json", dst / "meta/stats.json")
    print(f"{src} -> {dst}: {len(new)} episodes in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
