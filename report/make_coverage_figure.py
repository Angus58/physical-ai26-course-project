"""Draw the v1/v2 spec coverage grids (fork, knife, lighting) with per-cell episode counts and each policy's 50 rollout starts."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
VERSIONS = ["v1", "v2"]
MIN_EPISODES = 5
# Must match my_specs/image_augmentation.ttl.
LIGHT_I = (2500, 8000)
LIGHT_T = (3000, 6500)
PINK = "#e8a3a3"
# Gitignored eval outputs. Both logs hold the same 50 starts (seed 42).
ROLLOUTS = {"v1": HERE.parent / "outputs/eval/act_cutlery_v1_100k/rollout_local.jsonl",
            "v2": HERE.parent / "outputs/eval/act_cutlery_v2/v2_rollout_local.jsonl"}


def rollout(version):
    runs = []
    for line in ROLLOUTS[version].read_text().splitlines():
        r = json.loads(line)
        if r["type"] == "episode":
            f = r["factors"]
            runs.append({"fork": f["object_position"]["fork"][:2], "knife": f["object_position"]["knife"][:2],
                         "light": f["lighting"]["rect_light"][:2], "ok": r["status"] == "succeeded"})
    return runs


def pose_grid(version, obj):
    grid = np.zeros((4, 4), int)
    with open(HERE / "dq" / f"{version}_cell_counts.csv") as f:
        for row in csv.DictReader(f):
            if row["spec"] == "object_pose" and row["object"] == obj:
                grid[int(row["j"]), int(row["i"])] = int(row["episodes"])
    return grid


def light_grid(version):
    eps = json.loads((HERE / "dq" / f"{version}_final_frame.json").read_text())["episodes"]
    grid = np.zeros((3, 3), int)
    for e in eps:
        inten, temp = e["light"][:2]
        if LIGHT_I[0] <= inten <= LIGHT_I[1] and LIGHT_T[0] <= temp <= LIGHT_T[1]:
            i = min(int((inten - LIGHT_I[0]) / (LIGHT_I[1] - LIGHT_I[0]) * 3), 2)
            j = min(int((temp - LIGHT_T[0]) / (LIGHT_T[1] - LIGHT_T[0]) * 3), 2)
            grid[j, i] += 1
    return grid


def draw(ax, grid, extent, vmax):
    greens = plt.get_cmap("Greens")(np.linspace(0.3, 0.9, 256))
    shown = np.ma.masked_less(grid, MIN_EPISODES)
    ax.imshow(np.where(grid < MIN_EPISODES, 1, np.nan), cmap=ListedColormap([PINK]), origin="lower",
              extent=extent, aspect="auto")
    ax.imshow(shown, cmap=ListedColormap(greens), vmin=MIN_EPISODES, vmax=vmax, origin="lower",
              extent=extent, aspect="auto")
    ny, nx = grid.shape
    x0, x1, y0, y1 = extent
    for j in range(ny):
        for i in range(nx):
            n = grid[j, i]
            dark = n >= MIN_EPISODES and (n - MIN_EPISODES) / (vmax - MIN_EPISODES) > 0.55
            ax.text(x0 + i * (x1 - x0) / nx + 0.04 * (x1 - x0) / nx, y0 + (j + 1) * (y1 - y0) / ny - 0.06 * (y1 - y0) / ny,
                    str(n), ha="left", va="top", fontsize=6,
                    color="white" if dark else "black", fontweight="bold" if n < MIN_EPISODES else None, zorder=5,
                    path_effects=[patheffects.withStroke(linewidth=1.5, foreground="#00441b" if dark else "white")])
    for k in range(1, nx):
        ax.axvline(x0 + k * (x1 - x0) / nx, color="white", lw=0.6)
    for k in range(1, ny):
        ax.axhline(y0 + k * (y1 - y0) / ny, color="white", lw=0.6)
    ax.tick_params(labelsize=6.5)


grids = {v: {"fork": pose_grid(v, "fork"), "knife": pose_grid(v, "knife"), "light": light_grid(v)} for v in VERSIONS}
vmax = max(g.max() for d in grids.values() for g in d.values())
extents = {"fork": (7.00, 7.10, 3.00, 3.10), "knife": (6.90, 7.00, 3.10, 3.20),
           "light": (LIGHT_I[0], LIGHT_I[1], LIGHT_T[0], LIGHT_T[1])}

fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.7))
for r, v in enumerate(VERSIONS):
    for c, key in enumerate(("fork", "knife", "light")):
        ax = axes[r, c]
        g = grids[v][key]
        draw(ax, g, extents[key], vmax)
        runs = rollout(v)
        ok = np.array([r[key] for r in runs if r["ok"]])
        bad = np.array([r[key] for r in runs if not r["ok"]])
        ax.scatter(ok[:, 0], ok[:, 1], s=9, facecolor="white", edgecolor="k", lw=0.5, zorder=3, label="rollout success")
        if len(bad):
            ax.scatter(bad[:, 0], bad[:, 1], s=16, marker="x", c="#c00000", lw=1.1, zorder=4, label="rollout failure")
        ax.set_xlim(extents[key][:2])
        ax.set_ylim(extents[key][2:])
        met = int((g >= MIN_EPISODES).sum())
        name = {"fork": "fork pose", "knife": "knife pose", "light": "lighting"}[key]
        ax.set_title(f"{v} {name}: {met}/{g.size} cells met", fontsize=8)
        if key == "light":
            ax.set_xlabel("intensity", fontsize=7)
            ax.set_ylabel("colour temp. (K)", fontsize=7)
        else:
            ax.set_xlabel("x (m)", fontsize=7)
            ax.set_ylabel("y (m)", fontsize=7)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = HERE / "figures" / "dq" / "coverage_v1_v2.png"
fig.savefig(out, dpi=250)
for v in VERSIONS:
    print(v, {k: g.tolist() for k, g in grids[v].items()})
