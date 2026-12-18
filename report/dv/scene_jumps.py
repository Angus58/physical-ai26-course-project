"""Find abrupt whole-scene appearance changes inside episodes (front camera).

The recorded lighting.rect_light is constant within every episode, yet some episodes visibly change tone
mid-episode (v1 episode 2, frames 1000-1080). Each video file is decoded once at 160x120; the mean colour
of two static background strips (left and right image borders, away from the arm) is taken per frame and
mapped to episodes through meta/episodes. Usage: python -I report/dv/scene_jumps.py <dataset_dir> <out.csv>
"""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FPS, SW, SH = 60, 160, 120
STRIPS = (np.s_[38:62, 0:22], np.s_[38:62, 138:160])  # rows ~150-250, columns ~0-90 and ~550-640 at full size
JUMP = 4.0  # grey levels between frames 10 apart


def file_signal(path):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={SW}:{SH}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out = []
    size = SW * SH * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        img = np.frombuffer(buf, np.uint8).reshape(SH, SW, 3).astype(float)
        out.append(np.concatenate([img[s].reshape(-1, 3).mean(0) for s in STRIPS]))
    proc.wait()
    return np.array(out)


def main():
    root = Path(sys.argv[1])
    eps = pq.read_table(sorted((root / "meta" / "episodes").rglob("*.parquet"))[0]).to_pylist()
    k = "videos/observation.images.front"
    signals = {}
    rows = []
    for e in eps:
        key = (e[f"{k}/chunk_index"], e[f"{k}/file_index"])
        if key not in signals:
            signals[key] = file_signal(root / f"videos/observation.images.front/chunk-{key[0]:03d}/file-{key[1]:03d}.mp4")
        s0 = int(round(e[f"{k}/from_timestamp"] * FPS))
        sig = signals[key][s0:s0 + e["length"]]
        d = np.abs(sig[10:] - sig[:-10]).max(axis=1)
        f = int(d.argmax())
        rows.append([e["episode_index"], round(float(d.max()), 2), f + 10, int((d > JUMP).sum())])
    with open(sys.argv[2], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "max_jump", "at_frame", "frames_over_threshold"])
        w.writerows(rows)
    jumps = [r for r in rows if r[1] > JUMP]
    print(f"episodes with a scene jump > {JUMP}: {len(jumps)}/{len(rows)}")
    for r in sorted(jumps, key=lambda r: -r[1])[:15]:
        print(r)


if __name__ == "__main__":
    main()
