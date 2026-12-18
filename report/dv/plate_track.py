"""Track the plate in the front camera: segment the green plate, back-project its centroid onto the table plane.

The dataset does not record the plate pose. The arm occludes part of the plate, which biases the
centroid by up to ~4 cm depending on the arm pose, so compare episodes at the same frame: the arm pose at
a given frame is nearly the same in every episode. Positions are absolute; subtract the median over
episodes at that frame to get a displacement.
Usage: python -I report/dv/plate_track.py <dataset_dir> <out.csv> [--episodes ...] [--every N]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvlib import CAM_POS, FX, H, R_CAM, W, Dataset  # noqa: E402

PLATE_Z = 0.71
BAND = (240, 380)  # image rows that contain the table top


def plate_mask(img):
    rgb = img.astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (g > r + 35) & (g > b + 35) & (g > 90)
    mask[: BAND[0]] = False
    mask[BAND[1]:] = False
    return mask


def backproject(u, v, z=PLATE_Z):
    d = R_CAM @ np.array([(u - W / 2) / FX, -(v - H / 2) / FX, -1.0])
    s = (z - CAM_POS[2]) / d[2]
    return (CAM_POS + s * d)[:2]


def locate(img):
    m = plate_mask(img)
    if m.sum() < 30:
        return None, int(m.sum())
    vs, us = np.nonzero(m)
    return backproject(us.mean(), vs.mean()), int(m.sum())


def track(ds, ep, frames):
    out = []
    for f in frames:
        p, area = locate(ds.frame(ep, f))
        out.append((f, *(p if p is not None else (np.nan, np.nan)), area))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--every", type=int, default=0, help="also track every N frames (0: last frame only)")
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "frame", "x", "y", "area_px"])
        for ep in args.episodes or ds.episodes:
            n = len(ds.episode(ep)["action"])
            frames = list(range(0, n, args.every)) if args.every else [n - 1]
            for f, x, y, area in track(ds, ep, frames):
                w.writerow([ep, f, round(x, 4), round(y, 4), area])


if __name__ == "__main__":
    main()
