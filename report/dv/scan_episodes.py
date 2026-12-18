"""Scan every episode for demonstration defects from the recorded state, action and object positions.

Usage: python -I report/dv/scan_episodes.py <dataset_dir> <out.csv>
The state machine picks the knife, then the fork (_PICK_ORDER in
packages/simulator/src/simulator/datagen/state_machine/cutlery_arrangement.py); each pick is one
gripper-close segment of action[7] < 0.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvlib import HALF_SIZE, Dataset, success_squares  # noqa: E402

TABLE_Z = {"fork": 0.7052, "knife": 0.7125}  # resting root height on the table (v1 median)
STACKED = 0.008  # start this much above the table: lying on the other utensil
CO_LIFT = 0.01  # the other utensil rises this much while one is carried
KNOCK = 0.02  # a resting utensil moves this far before its own pick
DETOUR = 0.05  # carried TCP leaves the straight pick-to-place line by this much
NEAR_MISS = 0.01  # final position within this distance of a success-square edge

FLAGS = ("stacked_at_spawn", "co_lift", "knocked", "detour", "near_miss", "eval_fail")


def segments(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def line_dev(path, a, b):
    ab = b - a
    t = np.clip((path - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(path - (a + t[:, None] * ab), axis=1)


def scan(e):
    act, tcp = e["action"], e["tcp"]
    n = len(act)
    closed = segments(act[:, 7] < 0)
    row = {"frames": n, "picks": len(closed)}
    order = ("knife", "fork")
    pick = dict(zip(order, closed))
    row["fork_start_dz"] = round(float(e["fork"][0, 2] - TABLE_Z["fork"]), 4)
    row["knife_start_dz"] = round(float(e["knife"][0, 2] - TABLE_Z["knife"]), 4)
    row["stacked_at_spawn"] = row["fork_start_dz"] > STACKED or row["knife_start_dz"] > STACKED
    co, knock, det = 0.0, 0.0, 0.0
    for o in order:
        other = "fork" if o == "knife" else "knife"
        if o not in pick:
            continue
        s, t = pick[o]
        row[f"{o}_pick_frame"], row[f"{o}_release_frame"] = int(s), int(t)
        row[f"{o}_lift"] = round(float(e[o][s:t, 2].max() - e[o][s, 2]), 4)
        rise = float(e[other][s:t, 2].max() - e[other][s, 2])
        row[f"{other}_rise_during_{o}"] = round(rise, 4)
        co = max(co, rise)
        moved = float(np.linalg.norm(e[o][:s, :2] - e[o][0, :2], axis=1).max())
        row[f"{o}_moved_before_pick"] = round(moved, 4)
        knock = max(knock, moved)
        dev = float(line_dev(tcp[s:t, :2], tcp[s, :2], tcp[t - 1, :2]).max())
        row[f"{o}_carry_detour"] = round(dev, 4)
        det = max(det, dev)
    row["co_lift"] = co > CO_LIFT
    row["knocked"] = knock > KNOCK
    row["detour"] = det > DETOUR
    fork_c, knife_c = success_squares()
    margins = []
    for o, c in (("fork", fork_c), ("knife", knife_c)):
        off = e[o][-1, :2] - c
        row[f"{o}_end_dx"], row[f"{o}_end_dy"] = round(float(off[0]), 4), round(float(off[1]), 4)
        margins.append(HALF_SIZE - np.abs(off).max())
    row["end_margin"] = round(float(min(margins)), 4)
    row["eval_fail"] = row["end_margin"] < 0
    row["near_miss"] = 0 <= row["end_margin"] < NEAR_MISS
    row["light_intensity"], row["light_temperature"] = round(float(e["light"][0]), 1), round(float(e["light"][1]), 1)
    return row


def main():
    ds = Dataset(sys.argv[1])
    rows = [{"episode": ep, **scan(ds.episode(ep))} for ep in ds.episodes]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    for flag in FLAGS:
        eps = [r["episode"] for r in rows if r[flag]]
        print(f"{flag:18s} {len(eps):3d}/{n}  {eps[:20]}{' ...' if len(eps) > 20 else ''}")
    clean = [r["episode"] for r in rows if not any(r[f] for f in FLAGS)]
    print(f"{'no flag':18s} {len(clean):3d}/{n}")


if __name__ == "__main__":
    main()
