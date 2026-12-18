"""Image exposure per episode (front camera, frame 120, before any contact) against the recorded light.

Usage: python -I report/dv/exposure.py <dataset_dir> <out.csv>
Columns: share of pixels with every channel >= 250, mean brightness, and the plate's green contrast
(mean G - max(R, B) over the plate mask of plate_track.py; low values mean a washed-out plate).
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvlib import Dataset, project  # noqa: E402

FRAME = 120


def main():
    ds = Dataset(sys.argv[1])
    plate_uv = project(np.array([7.00, 2.90, 0.71]))[0].astype(int)
    with open(sys.argv[2], "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "intensity", "temperature", "saturated", "brightness", "plate_contrast"])
        for ep in ds.episodes:
            img = ds.frame(ep, FRAME).astype(int)
            u, v = plate_uv
            patch = img[v - 12:v + 6, u - 30:u + 30]
            contrast = float(np.percentile(patch[..., 1] - np.maximum(patch[..., 0], patch[..., 2]), 90))
            light = ds.episode(ep)["light"]
            w.writerow([ep, round(light[0], 1), round(light[1], 1), round(float((img >= 250).all(-1).mean()), 4),
                        round(float(img.mean()), 1), round(contrast, 1)])


if __name__ == "__main__":
    main()
