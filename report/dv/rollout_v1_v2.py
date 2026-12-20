"""Pair the v1 and v2 evaluations run by run on the same 50 starts: transitions, start zones, nearest demonstration.

Zones follow rollout_geometry.py and are defined by v1's placed knife (x = 7.10), so both versions use the same runs.
Usage: python -I report/dv/rollout_v1_v2.py <v1_rollout.jsonl> <v2_rollout.jsonl> <v1_final_frame.json>
       <v2_final_frame.json> <out.txt> <figure.png>
"""

import json
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rollout_geometry import ZONE_A_X, ZONE_B_DX, zone  # noqa: E402


def runs(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()][1:]
    return {r["episode"]: r for r in rows}


def demos(path):
    eps = json.loads(Path(path).read_text())["episodes"]
    return np.array([e["fork_start"][:2] + e["knife_start"][:2] for e in eps])


def start(r):
    p = r["factors"]["object_position"]
    return np.array(p["fork"][:2] + p["knife"][:2])


def mcnemar_exact(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def main():
    r1, r2 = runs(sys.argv[1]), runs(sys.argv[2])
    d1, d2 = demos(sys.argv[3]), demos(sys.argv[4])
    out, fig_path = Path(sys.argv[5]), Path(sys.argv[6])
    eps = sorted(r1)
    assert eps == sorted(r2)

    lines = []
    dpos = max(np.abs(start(r1[e]) - start(r2[e])).max() for e in eps)
    dlight = max(np.abs(np.subtract(r1[e]["factors"]["lighting"]["rect_light"], r2[e]["factors"]["lighting"]["rect_light"])).max() for e in eps)
    lines.append(f"same starts: max position diff {dpos:.2e} m, max lighting diff {dlight:.2e}")

    ok1 = {e: r1[e]["status"] == "succeeded" for e in eps}
    ok2 = {e: r2[e]["status"] == "succeeded" for e in eps}
    fixed = [e for e in eps if not ok1[e] and ok2[e]]
    broke = [e for e in eps if ok1[e] and not ok2[e]]
    both = [e for e in eps if not ok1[e] and not ok2[e]]
    lines.append(f"overall v1 {sum(ok1.values())}/50, v2 {sum(ok2.values())}/50")
    lines.append(f"v1 fail -> v2 success {len(fixed)}: {fixed}")
    lines.append(f"v1 success -> v2 fail {len(broke)}: {broke}")
    lines.append(f"both fail {len(both)}: {both}")
    lines.append(f"McNemar exact p = {mcnemar_exact(len(fixed), len(broke)):.4f}")

    lines.append("")
    for z, name in (("A", "fork within 2 cm of v1 placed knife"), ("B", "start dx < 4 cm"), ("-", "other")):
        sel = [e for e in eps if zone(start(r1[e])[0], start(r1[e])[2]) == z]
        n1 = sum(zone(f, k) == z for f, _, k, _ in d1)
        n2 = sum(zone(f, k) == z for f, _, k, _ in d2)
        lines.append(f"zone {z} ({name}): runs {sel}; v1 {sum(ok1[e] for e in sel)}/{len(sel)} -> v2 {sum(ok2[e] for e in sel)}/{len(sel)}; demos v1 {n1}, v2 {n2}")

    nn1 = {e: float(np.sqrt(((d1 - start(r1[e])) ** 2).sum(1)).min()) for e in eps}
    nn2 = {e: float(np.sqrt(((d2 - start(r2[e])) ** 2).sum(1)).min()) for e in eps}
    lines.append("")
    lines.append(f"nearest demonstration (4-D fork xy + knife xy), median v1 {100 * np.median(list(nn1.values())):.2f} cm, v2 {100 * np.median(list(nn2.values())):.2f} cm")
    for tag, sel in (("v1 failures", [e for e in eps if not ok1[e]]), ("v2 failures", [e for e in eps if not ok2[e]])):
        lines.append(f"  {tag}: " + ", ".join(f"ep {e} {100 * nn1[e]:.1f} -> {100 * nn2[e]:.1f} cm" for e in sel))
    gaps = sorted(eps, key=lambda e: start(r1[e])[0] - start(r1[e])[2])[:5]
    lines.append("closest fork-knife x at start: " + ", ".join(f"ep {e} {100 * (start(r1[e])[0] - start(r1[e])[2]):.1f} cm" for e in gaps))

    text = "\n".join(lines) + "\n"
    out.write_text(text)
    print(text, end="")

    # Drawn at the width of the report text (5.5 in), so the font sizes below are the printed sizes.
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
    for ax, title, d, ok in ((axes[0], "v1 policy (v1 data)", d1, ok1), (axes[1], "v2 policy (v2 data)", d2, ok2)):
        ax.axvspan(ZONE_A_X, 7.1, color="tab:purple", alpha=0.12, lw=0)
        ax.axhspan(0, ZONE_B_DX * 100, color="tab:orange", alpha=0.15, lw=0)
        ax.scatter(d[:, 0], (d[:, 0] - d[:, 2]) * 100, s=4, c="0.75", label="demonstrations")
        for good, marker, colour, label in ((True, "o", "tab:green", "success"), (False, "x", "tab:red", "failure")):
            sel = [e for e in eps if ok[e] == good]
            xs = [start(r1[e])[0] for e in sel]
            ys = [(start(r1[e])[0] - start(r1[e])[2]) * 100 for e in sel]
            ax.scatter(xs, ys, marker=marker, c=colour, s=18, label=label, zorder=3)
        for e in eps:
            if not ok[e]:
                s = start(r1[e])
                ax.annotate(str(e), (s[0], (s[0] - s[2]) * 100), xytext=(4, -8) if e == 0 else (4, 3), textcoords="offset points", fontsize=7, color="tab:red")
        ax.text(ZONE_A_X + 0.002, 22.3, "A", fontsize=9, weight="bold", color="tab:purple", va="top")
        ax.text(7.072, 1.0, "B", fontsize=9, weight="bold", color="tab:orange")
        ax.set_title(f"{title}: {sum(ok.values())}/50", fontsize=9)
        ax.set_xlim(7.0, 7.1)
        ax.set_ylim(-1, 23)
        ax.set_xlabel("fork start x (m)")
    axes[0].set_ylabel("fork x - knife x at start (cm)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(fig_path, dpi=300)


if __name__ == "__main__":
    main()
