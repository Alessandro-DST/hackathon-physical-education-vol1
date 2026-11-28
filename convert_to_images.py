"""
Converts a local LeRobot v3.0 video dataset back to an image dataset (PNG bytes in the data parquet).

    uv run convert_to_images.py SRC DST

Frames are decoded by lerobot's own decode_video_frames with torchcodec, at each row's timestamp, as
training reads them, and stored as PNGs the way lerobot's writer stores image features: compress level 6, path
frame-<frame_index:06d>.png. Every other file is carried over unchanged, apart from what image mode
stores differently: the camera dtype and video.* info in info.json, video_path, and the videos/*
episode columns. Data files keep their layout, one per SRC data file.
SRC is only read. DST must not exist. The inverse of convert_to_video.py.

torchcodec is required: when it cannot load FFmpeg, lerobot silently falls back to pyav, whose RGB
conversion lands about 1 dB further from the original frames.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # local dirs only

import argparse
import io
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from convert_to_video import lerobot_schema
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.utils.import_utils import get_safe_default_video_backend


def png(frame):
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    if dst.exists():
        sys.exit(f"{dst} exists: refusing to overwrite it.")
    if get_safe_default_video_backend() != "torchcodec":
        sys.exit("torchcodec cannot load FFmpeg here (see the warning above): refusing to decode with pyav.")
    start = time.perf_counter()

    info = json.loads((src / "meta/info.json").read_text())
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    if not cams:
        sys.exit(f"{src} has no video feature.")
    for k in cams:
        ft = info["features"][k]
        ft["dtype"] = "image"
        ft["info"] = {i: v for i, v in ft["info"].items() if not i.startswith("video.") and i != "has_audio"}
    template, info["video_path"] = info["video_path"], None
    schema = lerobot_schema(info["features"])

    shutil.copytree(src / "meta", dst / "meta")
    (dst / "meta/info.json").write_text(json.dumps(info, indent=4, ensure_ascii=False))
    episodes = {}
    for f in sorted((dst / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        episodes |= {e["episode_index"]: e for e in t.to_pylist()}
        pq.write_table(t.drop([c for c in t.column_names if c.startswith("videos/")]), f)

    with ThreadPoolExecutor(8) as pool:
        for f in sorted((src / "data").rglob("*.parquet")):
            t = pq.read_table(f)
            eps, ts, fis = (np.asarray(t[c]) for c in ("episode_index", "timestamp", "frame_index"))
            for cam in cams:
                pngs = [None] * t.num_rows
                for ep in dict.fromkeys(eps.tolist()):
                    e, rows = episodes[ep], np.flatnonzero(eps == ep)
                    video = src / template.format(video_key=cam, chunk_index=e[f"videos/{cam}/chunk_index"],
                                                  file_index=e[f"videos/{cam}/file_index"])
                    query = [e[f"videos/{cam}/from_timestamp"] + x for x in ts[rows].tolist()]
                    for i in range(0, len(rows), 64):  # bounded memory per call
                        frames = decode_video_frames(video, query[i:i + 64], 1e-4, "torchcodec", return_uint8=True)
                        for r, b in zip(rows[i:i + 64], pool.map(png, (x.permute(1, 2, 0).numpy() for x in frames))):
                            pngs[r] = b
                paths = [f"frame-{x:06d}.png" for x in fis.tolist()]
                t = t.append_column(cam, pa.StructArray.from_arrays(
                    [pa.array(pngs, pa.binary()), pa.array(paths, pa.string())], names=["bytes", "path"]))
            out = dst / f.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t.select(schema.names).cast(schema), out)
            print(f"  {f.relative_to(src)}: {t.num_rows} rows")

    print(f"{src} -> {dst}: {len(episodes)} episodes in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
