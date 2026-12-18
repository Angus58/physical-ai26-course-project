"""Break the v1 rollout down by failure cause, start geometry, distance to the nearest demonstration and lighting.

Failure labels are E's first-pass labels from the v1 eval record (Discord, 2026-12-18 18:12); E re-labels later.
Usage: python -I report/dv/rollout_analysis.py <rollout.jsonl> <v1_final_frame.json> <out_dir> <figure.png>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rollout_geometry import zone  # noqa: E402

E_LABELS = {
    11: "co-lift (knife pick)", 21: "co-lift (knife pick)", 36: "co-lift (knife pick)",
    14: "co-lift (fork pick)", 20: "co-lift (fork pick)", 49: "co-lift (fork pick)",
    0: "grasp miss", 44: "grasp miss", 46: "grasp miss", 47: "grasp miss", 45: "grasp miss",
    13: "plate pushed", 34: "knife dropped",
}
CAUSES = ["co-lift (knife pick)", "co-lift (fork pick)", "grasp miss", "plate pushed", "knife dropped"]
ZONE_NAME = {"A": "A: fork near placed knife", "B": "B: start dx < 4 cm", "-": "other"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def load(rollout, frames):
    rows = [json.loads(line) for line in Path(rollout).read_text().splitlines()][1:]
    eps = json.loads(Path(frames).read_text())["episodes"]
    demo = np.array([e["fork_start"][:2] + e["knife_start"][:2] for e in eps])
    runs = []
    for r in rows:
        p = r["factors"]["object_position"]
        v = np.array(p["fork"][:2] + p["knife"][:2])
        runs.append({
            "ep": r["episode"],
            "ok": r["status"] == "succeeded",
            "fx": p["fork"][0], "kx": p["knife"][0],
            "zone": zone(p["fork"][0], p["knife"][0]),
            "nn": float(np.sqrt(((demo - v) ** 2).sum(1)).min()),
            "intensity": r["factors"]["lighting"]["rect_light"][0],
            "temperature": r["factors"]["lighting"]["rect_light"][1],
        })
    return runs


def rate(sel):
    k, n = sum(r["ok"] for r in sel), len(sel)
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * lo:.0f}-{100 * hi:.0f}%)"


def main():
    runs = load(sys.argv[1], sys.argv[2])
    out_dir, fig_path = Path(sys.argv[3]), Path(sys.argv[4])
    lines = ["failure cause x start zone (E first-pass labels)"]
    for c in CAUSES:
        eps = sorted(e for e, lab in E_LABELS.items() if lab == c)
        zs = [next(r["zone"] for r in runs if r["ep"] == e) for e in eps]
        lines.append(f"  {c:22s} {len(eps)}  episodes {eps}  zones {zs}")

    nn = np.array([r["nn"] for r in runs])
    cut = float(np.median(nn))
    lines.append(f"\nnearest v1 demonstration (4-D fork xy + knife xy), median {100 * cut:.1f} cm")
    lines.append(f"  nearer than median: {rate([r for r in runs if r['nn'] <= cut])}")
    lines.append(f"  farther than median: {rate([r for r in runs if r['nn'] > cut])}")
    ok_nn = [100 * r["nn"] for r in runs if r["ok"]]
    bad_nn = [100 * r["nn"] for r in runs if not r["ok"]]
    lines.append(f"  mean distance: succeeded {np.mean(ok_nn):.1f} cm, failed {np.mean(bad_nn):.1f} cm")

    lines.append("\nlighting (eval range split in thirds)")
    for name, key, edges in (("intensity", "intensity", (2500, 4333, 6167, 8000)),
                             ("temperature K", "temperature", (3000, 4167, 5333, 6500))):
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for r in runs if lo <= r[key] < hi or (hi == edges[-1] and r[key] == hi)]
            lines.append(f"  {name:13s} {lo:>5}-{hi:<5} {rate(sel)}")

    text = "\n".join(lines) + "\n"
    (out_dir / "v1_rollout_analysis.txt").write_text(text)
    print(text)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    colors = {"A": "tab:purple", "B": "tab:red", "-": "0.55"}
    left = np.zeros(len(CAUSES))
    for z in ("A", "B", "-"):
        cnt = np.array([sum(1 for e, lab in E_LABELS.items() if lab == c
                            and next(r["zone"] for r in runs if r["ep"] == e) == z) for c in CAUSES])
        ax.barh(CAUSES, cnt, left=left, color=colors[z], label=ZONE_NAME[z])
        left += cnt
    ax.invert_yaxis()
    ax.set_xlabel("failed runs (13)")
    ax.set_title("(a) failure cause by start zone", fontsize=9)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.tick_params(labelsize=8)

    ax = axes[1]
    rng = np.random.default_rng(0)
    for ok, col, lab in ((True, "tab:green", "succeeded"), (False, "tab:red", "failed")):
        v = [100 * r["nn"] for r in runs if r["ok"] == ok]
        ax.scatter(v, ok + rng.uniform(-0.15, 0.15, len(v)), s=14, color=col, alpha=0.8)
    ax.set_yticks([0, 1], ["failed", "succeeded"])
    ax.set_xlabel("distance to nearest v1 demo (cm)")
    ax.set_title("(b) data density does not separate outcomes", fontsize=9)
    ax.tick_params(labelsize=8)

    ax = axes[2]
    for ok, col in ((True, "tab:green"), (False, "tab:red")):
        sel = [r for r in runs if r["ok"] == ok]
        ax.scatter([r["intensity"] for r in sel], [r["temperature"] for r in sel], s=14, color=col, alpha=0.8)
    ax.set_xlabel("light intensity")
    ax.set_ylabel("temperature (K)")
    ax.set_title("(c) lighting does not separate outcomes", fontsize=9)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)


if __name__ == "__main__":
    main()
