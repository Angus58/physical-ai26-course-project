"""Check every episode of a LeRobot dataset against the Cutlery Arrangement evaluation success rule at its last frame.

Also prints frame counts and the 3x3 lighting cell counts of the Image Augmentations spec,
which queries/cell_counts.rq does not cover. Reads only data/**/*.parquet.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# eval/cutlery_arrangement_eval.py: plate fixed at (7.00, 2.90); squares 0.12 m to either side, half size 0.05.
PLATE_XY = np.array([7.00, 2.90])
SIDE_OFFSET = 0.12
HALF_SIZE = 0.05
FORK_AREA = (7.00, 7.10, 3.00, 3.10)
KNIFE_AREA = (6.90, 7.00, 3.10, 3.20)
LIGHT = (2500.0, 8000.0, 3000.0, 6500.0, 3, 3)


def in_square(xy, target):
    return bool(np.all(np.abs(xy - PLATE_XY - target) <= HALF_SIZE))


def in_area(xy, area):
    x0, x1, y0, y1 = area
    return bool(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    cols = ["episode_index", "frame_index", "object_position.fork", "object_position.knife", "lighting.rect_light"]
    tables = [pq.read_table(p, columns=cols) for p in sorted((args.dataset / "data").rglob("*.parquet"))]
    df = {c: np.concatenate([t.column(c).to_numpy(zero_copy_only=False) for t in tables]) for c in cols}
    ep = df["episode_index"]

    rows = []
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        idx = idx[np.argsort(df["frame_index"][idx])]
        first, last = idx[0], idx[-1]
        fork0 = np.asarray(df["object_position.fork"][first])[:2]
        knife0 = np.asarray(df["object_position.knife"][first])[:2]
        fork1 = np.asarray(df["object_position.fork"][last])[:2]
        knife1 = np.asarray(df["object_position.knife"][last])[:2]
        rows.append({
            "episode": int(e),
            "frames": len(idx),
            "fork_start_in_area": in_area(fork0, FORK_AREA),
            "knife_start_in_area": in_area(knife0, KNIFE_AREA),
            "fork_start": [round(float(v), 4) for v in fork0],
            "knife_start": [round(float(v), 4) for v in knife0],
            "fork_end": [round(float(v), 4) for v in fork1],
            "knife_end": [round(float(v), 4) for v in knife1],
            "fork_ok": in_square(fork1, np.array([-SIDE_OFFSET, 0.0])),
            "knife_ok": in_square(knife1, np.array([SIDE_OFFSET, 0.0])),
            "light": [round(float(v), 1) for v in df["lighting.rect_light"][first]],
        })

    n = len(rows)
    ok = [r for r in rows if r["fork_ok"] and r["knife_ok"]]
    frames = sorted({r["frames"] for r in rows})
    print(f"episodes: {n}; frame counts: {frames}")
    print(f"start inside eval area: fork {sum(r['fork_start_in_area'] for r in rows)}/{n}, "
          f"knife {sum(r['knife_start_in_area'] for r in rows)}/{n}, "
          f"both {sum(r['fork_start_in_area'] and r['knife_start_in_area'] for r in rows)}/{n}")
    print(f"last frame meets eval success: {len(ok)}/{n} "
          f"(fork {sum(r['fork_ok'] for r in rows)}, knife {sum(r['knife_ok'] for r in rows)})")
    for r in rows:
        if not (r["fork_ok"] and r["knife_ok"]):
            print(f"  episode {r['episode']}: fork end {r['fork_end']} ok={r['fork_ok']}, "
                  f"knife end {r['knife_end']} ok={r['knife_ok']}")

    i0, i1, t0, t1, ni, nt = LIGHT
    grid = np.zeros((nt, ni), dtype=int)
    outside = 0
    for r in rows:
        inten, temp = r["light"]
        if not (i0 <= inten <= i1 and t0 <= temp <= t1):
            outside += 1
            continue
        grid[min(int((temp - t0) / (t1 - t0) * nt), nt - 1), min(int((inten - i0) / (i1 - i0) * ni), ni - 1)] += 1
    print(f"lighting cells (rows: temperature low->high, cols: intensity low->high), {outside} outside:")
    for row in grid:
        print("  " + " ".join(f"{c:3d}" for c in row))

    if args.json:
        args.json.write_text(json.dumps({"episodes": rows, "lighting_grid": grid.tolist()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
