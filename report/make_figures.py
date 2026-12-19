"""Draw initial-position and lighting scatter plots for the given dataset versions from report/dq/*_final_frame.json."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
VERSIONS = sys.argv[1:] or ["v0", "v1"]
STYLE = {"v0": ("tab:red", "x"), "v1": ("tab:blue", "."), "v2": ("tab:green", "+")}
EVAL = {"fork": (7.00, 7.10, 3.00, 3.10), "knife": (6.90, 7.00, 3.10, 3.20)}

data = {v: json.loads((HERE / "dq" / f"{v}_final_frame.json").read_text())["episodes"] for v in VERSIONS}
out = HERE / "figures" / "dq"

fig, ax = plt.subplots(figsize=(7.4, 3.8))
for obj, (x0, x1, y0, y1) in EVAL.items():
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=1.5, ec="k"))
    ax.text(x0 + 0.002, y1 + 0.003, f"{obj} eval area", fontsize=8)
for v, eps in data.items():
    c, m = STYLE[v]
    for obj, om in (("fork", "o"), ("knife", "^")):
        xs = [e[f"{obj}_start"][0] for e in eps]
        ys = [e[f"{obj}_start"][1] for e in eps]
        ax.scatter(xs, ys, s=10, c=c, marker=om, alpha=0.75, lw=0, label=f"{v} {obj} ({len(eps)} ep)")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_aspect("equal")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set_title("Initial cutlery positions vs. public evaluation area")
fig.tight_layout()
fig.savefig(out / f"initial_positions_{'_'.join(VERSIONS)}.png", dpi=200)

fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.add_patch(Rectangle((2500, 3000), 5500, 3500, fill=False, ls="--", lw=1.5, ec="k"))
for k in (1, 2):
    ax.axvline(2500 + k * 5500 / 3, color="0.8", lw=0.8)
    ax.axhline(3000 + k * 3500 / 3, color="0.8", lw=0.8)
for v, eps in data.items():
    c, m = STYLE[v]
    ax.scatter([e["light"][0] for e in eps], [e["light"][1] for e in eps], s=14, c=c, marker=m, label=f"{v} ({len(eps)} ep)")
ax.set_xlabel("intensity")
ax.set_ylabel("color temperature (K)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Lighting per episode vs. evaluation range (3x3 spec cells)")
fig.tight_layout()
fig.savefig(out / f"lighting_{'_'.join(VERSIONS)}.png", dpi=200)
