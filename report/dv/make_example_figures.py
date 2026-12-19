"""Draw the two appendix example figures: co-lift (statistics + annotated frames) and the plate pushed in episode 43.

Usage: python -I report/dv/make_example_figures.py <datasets_dir> <out_dir>
<datasets_dir> holds Cutlery_Arrangement_v1 and Cutlery_Arrangement_v2. The front camera is 640x480 and a utensil spans
about 20 px in it, so the crops show a 240x180 px region; tighter crops only magnify blur.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvlib import Dataset, project  # noqa: E402
from plate_track import plate_mask  # noqa: E402

HERE = Path(__file__).resolve().parent
COL = {"fork": "#d62fa0", "knife": "#e07b00", "plate": "#2e9e3e"}
HALF = (120, 90)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5})


def plate_px(img):
    v, u = np.nonzero(plate_mask(img))
    return np.array([u.mean(), v.mean()])


def annotated_crop(ax, img, tags, center, title):
    """tags: (pixel xy, label, colour, label offset in px)."""
    hx, hy = HALF
    x0 = int(np.clip(center[0] - hx, 0, 640 - 2 * hx))
    y0 = int(np.clip(center[1] - hy, 0, 480 - 2 * hy))
    ax.imshow(img[y0:y0 + 2 * hy, x0:x0 + 2 * hx], extent=(x0, x0 + 2 * hx, y0 + 2 * hy, y0), interpolation="lanczos")
    for p, text, col, off in tags:
        ax.add_patch(Circle(p, 7, fill=False, ec=col, lw=2))
        ax.annotate(text, p, xytext=p + np.asarray(off), color="white", fontsize=9, weight="bold", ha="center",
                    va="center", arrowprops=dict(arrowstyle="-", color=col, lw=1.2, shrinkA=0, shrinkB=7),
                    bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none", alpha=0.92))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def utensil_px(e, f):
    return {o: project(e[o][f])[0] for o in ("fork", "knife")}


def colift_stats(root, v):
    ds = Dataset(root / f"Cutlery_Arrangement_{v}")
    scan = pd.read_csv(HERE / "out" / f"{v}_scan.csv").set_index("episode")
    rows = []
    for ep in ds.episodes:
        e = ds.episode(ep)
        s = int(scan.loc[ep, "fork_pick_frame"])
        rows.append((e["fork"][0, 0] - e["knife"][s, 0], scan.loc[ep, "knife_rise_during_fork"]))
    return np.array(rows) * 100


def fig_colift(root, out):
    ds = Dataset(root / "Cutlery_Arrangement_v1")
    ep, before, lifted = 5, 1020, 1100
    e = ds.episode(ep)
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9])
    for k, (f, title, labels) in enumerate([
            (before, f"(a) before the fork grasp (frame {before})", {"fork": "fork", "knife": "placed knife"}),
            (lifted, f"(b) lifting the fork (frame {lifted})", {"fork": "fork (grasped)", "knife": "knife lifted 5 cm"})]):
        px = utensil_px(e, f)
        tags = [(px["fork"], labels["fork"], COL["fork"], (-70, 55)), (px["knife"], labels["knife"], COL["knife"], (75, -45))]
        annotated_crop(fig.add_subplot(gs[0, k]), ds.frame(ep, f), tags, np.mean(list(px.values()), axis=0) + [0, 20], title)

    ax = fig.add_subplot(gs[1, :])
    for v, marker, alpha in (("v1", "o", 0.9), ("v2", "^", 0.6)):
        r = colift_stats(root, v)
        hit = r[:, 1] > 1
        ax.scatter(r[~hit, 0], r[~hit, 1], s=9, marker=marker, c="0.65", alpha=alpha, label=f"{v}: no co-lift")
        ax.scatter(r[hit, 0], r[hit, 1], s=16, marker=marker, c="#8e44ad", alpha=alpha, label=f"{v}: knife lifted > 1 cm")
    ax.axvspan(-2, 2, color="#8e44ad", alpha=0.12)
    ax.axvspan(-4, -2, color="#8e44ad", alpha=0.05)
    ax.axvspan(2, 4, color="#8e44ad", alpha=0.05)
    ax.axhline(1, c="k", lw=0.6, ls=":")
    ax.set_xlabel("fork initial x $-$ placed knife x (cm)")
    ax.set_ylabel("knife rise during\nfork grasp (cm)")
    ax.set_title("(c) co-lift happens only within 4 cm, most often within 2 cm (shaded)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "dv_colift.png", dpi=220)
    plt.close(fig)


def fig_plate(root, out):
    ds = Dataset(root / "Cutlery_Arrangement_v1")
    ep = 43
    e = ds.episode(ep)
    nominal = plate_px(ds.frame(0, 1444))
    # label offsets in px per panel: fork, knife, plate, plate at start
    panels = [(0, "(a) fork spawns on the knife", [(-75, -45), (75, 45)]),
              (450, "(b) both lifted in the knife grasp", [(-75, -45), (75, 45)]),
              (620, "(c) fork drops and pushes the plate", [(-20, 65), (40, -60), (60, -50), (0, 60)]),
              (1444, "(d) both placed beside the moved plate", [(30, -60), (-45, 60), (55, 55), (-10, -60)])]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    for ax, (f, title, offs) in zip(axes.flat, panels):
        img = ds.frame(ep, f)
        px = utensil_px(e, f)
        tags = [(px["fork"], "fork", COL["fork"], offs[0]), (px["knife"], "knife", COL["knife"], offs[1])]
        center = np.mean(list(px.values()), axis=0)
        if f >= 620:
            tags.append((plate_px(img), "plate", COL["plate"], offs[2]))
            tags.append((nominal, "plate at start", "0.35", offs[3]))
            center = np.mean([px["fork"], px["knife"], plate_px(img)], axis=0)
        annotated_crop(ax, img, tags, center, f"{title} (frame {f})")
    fig.tight_layout()
    fig.savefig(out / "dv_ep43.png", dpi=220)
    plt.close(fig)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_colift(root, out)
    fig_plate(root, out)


if __name__ == "__main__":
    main()
