"""Relate rollout success to the two start geometries that make the utensils lift each other.

Zone A: fork start x within 2 cm of the placed knife (x > 7.08; the state machine places the knife at plate x + 0.10).
Zone B: fork and knife start less than 4 cm apart in x (stacked or touching at spawn).
Usage: python -I report/dv/rollout_geometry.py <rollout.jsonl> <v1_final_frame.json> <out_dir> <figure.png>
The report figure is drawn by rollout_v1_v2.py; this script keeps the zone definitions and the v1 counts.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLACED_KNIFE_X = 7.10
ZONE_A_X = PLACED_KNIFE_X - 0.02
ZONE_B_DX = 0.04


def starts_rollout(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()][1:]
    out = []
    for e in rows:
        p = e["factors"]["object_position"]
        out.append((e["episode"], e["status"] == "succeeded", p["fork"][0], p["knife"][0]))
    return out


def starts_dataset(path):
    j = json.loads(Path(path).read_text())
    eps = j["episodes"] if isinstance(j, dict) else j
    return np.array([(e["fork_start"][0], e["knife_start"][0]) for e in eps])


def zone(fx, kx):
    if fx - kx < ZONE_B_DX:
        return "B"
    return "A" if fx > ZONE_A_X else "-"


def main():
    runs = starts_rollout(sys.argv[1])
    data = starts_dataset(sys.argv[2])
    out_dir, fig_path = Path(sys.argv[3]), Path(sys.argv[4])
    names = {"A": "fork within 2 cm of placed knife", "B": "start dx < 4 cm", "-": "other"}
    lines = []
    for z in ("A", "B", "-"):
        sel = [r for r in runs if zone(r[2], r[3]) == z]
        ok = sum(r[1] for r in sel)
        n_data = sum(zone(fx, kx) == z for fx, kx in data)
        failed = sorted(r[0] for r in sel if not r[1])
        lines.append(f"zone {z} ({names[z]}): rollout {ok}/{len(sel)} succeeded, failed {failed}; v1 episodes {n_data}/{len(data)}")
    (out_dir / "v1_rollout_geometry.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.axvspan(ZONE_A_X, 7.1, color="tab:purple", alpha=0.12, lw=0)
    ax.axhspan(0, ZONE_B_DX * 100, color="tab:orange", alpha=0.15, lw=0)
    ax.scatter(data[:, 0], (data[:, 0] - data[:, 1]) * 100, s=6, c="0.75", label="v1 demonstrations")
    for ok, marker, colour, label in ((True, "o", "tab:green", "rollout success"), (False, "x", "tab:red", "rollout failure")):
        sel = [r for r in runs if r[1] == ok]
        ax.scatter([r[2] for r in sel], [(r[2] - r[3]) * 100 for r in sel], marker=marker, c=colour, s=28, label=label)
    ax.text(ZONE_A_X + 0.002, 22.3, "A", fontsize=9, weight="bold", color="tab:purple", va="top")
    ax.text(7.032, 1.2, "B", fontsize=9, weight="bold", color="tab:orange")
    ax.set_xlim(7.0, 7.1)
    ax.set_ylim(-1, 23)
    ax.set_xlabel("fork start x (m)")
    ax.set_ylabel("fork x - knife x at start (cm)")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(fig_path, dpi=220)


if __name__ == "__main__":
    main()
