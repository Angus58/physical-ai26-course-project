"""Coverage check of a merged Cutlery_Arrangement dataset against C's spec (my_specs/*.ttl).

  - start cells: 4 x 4 grid of 2.5 cm over the eval range of each utensil, >= 5 episodes per cell
  - lighting: 3 x 3 grid over intensity 2500-8000 and 3000-6500 K, >= 5 per cell
  - references: name / color form counts (>= 20 each)
  - zone A (fork start < 2 cm from the placed knife) and zone B (fork-knife start x < 4 cm)

Usage: python check_v2.py <dataset_dir> [place_offset=0.12]
"""

import glob
import sys

import numpy as np
import pandas as pd

ds = sys.argv[1]
place = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
EVAL = {"knife": ((6.90, 7.00), (3.10, 3.20)), "fork": ((7.00, 7.10), (3.00, 3.10))}
LIGHT = ((2500.0, 8000.0), (3000.0, 6500.0))

df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ds}/data/**/*.parquet", recursive=True))])
first = df[df.frame_index == 0].sort_values("episode_index")
n = len(first)
print(f"{ds}: {n} episodes, {len(df)} frames, frames/episode {df.groupby('episode_index').size().unique()}")

pos = {o: np.stack(first[f"object_position.{o}"].to_numpy())[:, :2] for o in ("knife", "fork")}
for obj, ((x0, x1), (y0, y1)) in EVAL.items():
    p = pos[obj]
    inside = (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
    i = np.clip(((p[inside, 0] - x0) / 0.025).astype(int), 0, 3)
    j = np.clip(((p[inside, 1] - y0) / 0.025).astype(int), 0, 3)
    grid = np.zeros((4, 4), int)
    np.add.at(grid, (i, j), 1)
    short = [(a, b, grid[a, b]) for a in range(4) for b in range(4) if grid[a, b] < 5]
    print(f"\n{obj}: {inside.sum()}/{n} starts inside the eval range; cells (i=x, j=y) below 5: {short or 'none'}")
    print("  counts, rows i=0..3 (x), columns j=0..3 (y):")
    for a in range(4):
        print("   ", " ".join(f"{grid[a, b]:3d}" for b in range(4)))

light = np.stack(first["lighting.rect_light"].to_numpy())
(i0, i1), (t0, t1) = LIGHT
ins = (light[:, 0] >= i0) & (light[:, 0] <= i1) & (light[:, 1] >= t0) & (light[:, 1] <= t1)
li = np.clip(((light[ins, 0] - i0) / ((i1 - i0) / 3)).astype(int), 0, 2)
lt = np.clip(((light[ins, 1] - t0) / ((t1 - t0) / 3)).astype(int), 0, 2)
lg = np.zeros((3, 3), int)
np.add.at(lg, (li, lt), 1)
print(f"\nlighting: {ins.sum()}/{n} inside the eval range; 3x3 counts (rows intensity, cols K), min {lg.min()}:")
for a in range(3):
    print("   ", " ".join(f"{lg[a, b]:3d}" for b in range(3)))

tasks = pd.read_parquet(f"{ds}/meta/tasks.parquet")
texts = tasks.index.to_series() if "task" not in tasks.columns else tasks["task"]
idx2text = dict(zip(tasks["task_index"], texts)) if "task_index" in tasks.columns else dict(enumerate(texts))
t = first["task_index"].map(idx2text).astype(str)
color = t.str.contains("object").sum()
print(f"\nreferences: name form {n - color}, color form {color}")

dx_place = (7.0 + place) - pos["fork"][:, 0]
zone_a = (np.abs(dx_place) < 0.02).sum()
zone_b = (np.abs(pos["fork"][:, 0] - pos["knife"][:, 0]) < 0.04).sum()
print(f"zone A (fork start < 2 cm from knife placed at x={7.0 + place:.2f}): {zone_a}/{n} | "
      f"zone B (fork-knife start x < 4 cm): {zone_b}/{n}")
