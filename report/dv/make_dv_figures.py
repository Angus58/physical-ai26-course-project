"""Draw the data-verification figures of the report from the v1 dataset and report/dv/out/v1_scan.csv.

Usage: python -I report/dv/make_dv_figures.py <v1_dataset_dir> <out_dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvlib import HALF_SIZE, PLATE_XY, Dataset, project, success_squares  # noqa: E402

HERE = Path(__file__).resolve().parent
COL = {"fork": "#d62fa0", "knife": "#e07b00", "tcp": "#00a6d6", "plate": "#2e9e3e"}
FLAG_COL = {"stacked_at_spawn": "#1f5fbf", "co_lift": "#8e44ad", "knocked": "#e67e22",
            "detour": "#c0392b", "near_miss": "#7f8c8d", "eval_fail": "black"}
CROP = (190, 190, 470, 380)  # x0, y0, x1, y1 of the front image around the workspace
TABLE_Z = 0.705
EVAL_AREA = {"fork": (7.00, 7.10, 3.00, 3.10), "knife": (6.90, 7.00, 3.10, 3.20)}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})


def crop_front(ax, ds, ep, f, e, tags=(), trail=None, center=None, half=(66, 44)):
    """Magnified front-camera crop with circled, labelled objects. tags: (object name or xy, label)."""
    pts = {}
    for name, text in tags:
        if isinstance(name, str):
            pts[text] = (project(e[name][f])[0], COL[name])
        else:
            pts[text] = (project(np.r_[name, TABLE_Z])[0], COL["plate"])
    if center is None:
        center = np.mean([p for p, _ in pts.values()], axis=0) if pts else np.array([320, 300])
    hx, hy = half
    x0, y0 = int(np.clip(center[0] - hx, 0, 640 - 2 * hx)), int(np.clip(center[1] - hy, 0, 480 - 2 * hy))
    x1, y1 = x0 + 2 * hx, y0 + 2 * hy
    ax.imshow(ds.frame(ep, f)[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="lanczos")
    if trail is not None:
        uv = project(e["tcp"][trail[0]:trail[1] + 1])
        ax.plot(uv[:, 0], uv[:, 1], c=COL["tcp"], lw=0.9, alpha=0.8)
    mean = np.mean([p for p, _ in pts.values()], axis=0) if len(pts) > 1 else None
    for text, (p, col) in pts.items():
        d = p - mean if mean is not None else np.array([0.0, -1.0])
        d = d / max(np.linalg.norm(d), 1e-6)
        if abs(d[1]) < 0.3:
            d = np.array([d[0], -0.6])
        q = p + d * np.array([hx * 0.55, hy * 0.6])
        ax.add_patch(Circle(p, 4.5, fill=False, ec=col, lw=1.5))
        ax.annotate(text, p, xytext=q, color="white", fontsize=6.5, weight="bold", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.9, shrinkA=0, shrinkB=4.5),
                    bbox=dict(boxstyle="round,pad=0.18", fc=col, ec="none", alpha=0.9))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"ep {ep}, frame {f} ({f / 60:.1f} s)")


def topdown_frame(ax):
    for o, (a, b, c, d) in EVAL_AREA.items():
        ax.add_patch(Rectangle((a, c), b - a, d - c, fill=False, ls=":", lw=0.8, ec=COL[o]))
    for c, o in zip(success_squares(), ("fork", "knife")):
        ax.add_patch(Rectangle(c - HALF_SIZE, 2 * HALF_SIZE, 2 * HALF_SIZE, fill=False, ls="--", lw=0.8, ec=COL[o]))
    ax.add_patch(Circle(PLATE_XY, 0.012, color=COL["plate"]))
    ax.set_aspect("equal")
    ax.invert_xaxis()  # +x on the left, as in the front camera
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def timeline(ax, e, title, mark=()):
    t = np.arange(len(e["action"])) / 60
    for o in ("knife", "fork"):
        ax.plot(t, e[o][:, 2] - e[o][0, 2], c=COL[o], lw=1.2, label=f"{o} z - start z")
    closed = e["action"][:, 7] < 0
    ax.fill_between(t, -0.02, 0.0, where=closed, color="0.6", step="mid", label="gripper closed")
    for f, text in mark:
        ax.axvline(f / 60, c="k", lw=0.6, ls=":")
        ax.text(f / 60, 0.125, text, fontsize=6.5, rotation=90, va="top", ha="right")
    ax.set_ylim(-0.02, 0.13)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("height (m)")
    ax.set_title(title)


def fig_anatomy(ds, scan, out):
    ep = 0
    e = ds.episode(ep)
    keys = [(0, "start"), (360, "knife picked"), (700, "knife placed"), (1440, "fork placed")]
    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1])
    for k, (f, label) in enumerate(keys):
        ax = fig.add_subplot(gs[0, k])
        crop_front(ax, ds, ep, f, e, tags=[("knife", "knife"), ("fork", "fork")], trail=(0, f), half=(80, 54))
        ax.set_title(f"{label}\nframe {f} ({f / 60:.1f} s)")
    ax = fig.add_subplot(gs[1, :3])
    timeline(ax, e, "Phases of one demonstration (fixed durations, 1445 frames)",
             mark=[(scan.loc[ep, "knife_pick_frame"], "knife grasp"), (scan.loc[ep, "knife_release_frame"], "knife release"),
                   (scan.loc[ep, "fork_pick_frame"], "fork grasp"), (scan.loc[ep, "fork_release_frame"], "fork release")])
    ax.legend(loc="upper left", fontsize=6.5, ncol=3)
    ax = fig.add_subplot(gs[1, 3])
    topdown_frame(ax)
    for o in ("knife", "fork"):
        ax.plot(e[o][:, 0], e[o][:, 1], c=COL[o], lw=1.2)
        ax.scatter(*e[o][0, :2], c=COL[o], s=10, marker="o")
    ax.plot(e["tcp"][:, 0], e["tcp"][:, 1], c=COL["tcp"], lw=0.8, alpha=0.7)
    ax.set_title("top view")
    fig.tight_layout()
    fig.savefig(out / "dv_anatomy.png", dpi=220)
    plt.close(fig)


def fig_overview(ds, scan, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
    topdown_frame(ax)
    for ep in ds.episodes:
        e = ds.episode(ep)
        ax.plot(e["knife"][:, 0], e["knife"][:, 1], c="0.75", lw=0.3)
        ax.plot(e["fork"][:, 0], e["fork"][:, 1], c="0.85", lw=0.3)
    for flag in ("detour", "knocked", "co_lift", "stacked_at_spawn", "eval_fail"):
        for ep in scan.episode[scan[flag]]:
            e = ds.episode(ep)
            moving = "fork" if flag == "knocked" else "knife"
            ax.plot(e[moving][:, 0], e[moving][:, 1], c=FLAG_COL[flag], lw=0.9 if flag != "eval_fail" else 1.4)
    ax.set_xlim(7.48, 6.78)
    ax.set_ylim(2.68, 3.24)
    ax.set_title("utensil paths of all 186 v1 episodes (flagged in colour)")
    counts = [(f, int(scan[f].sum())) for f in FLAG_COL]
    labels = {"stacked_at_spawn": "stacked at spawn", "co_lift": "other utensil co-lifted",
              "knocked": "utensil knocked (>2 cm)", "detour": "carry detour (>5 cm)",
              "near_miss": "near miss (<1 cm margin)", "eval_fail": "plate pushed (ep 43)"}
    bx.barh([labels[f] for f, _ in counts][::-1], [c for _, c in counts][::-1], color=[FLAG_COL[f] for f, _ in counts][::-1])
    for i, (_, c) in enumerate(counts[::-1]):
        bx.text(c + 1, i, str(c), va="center")
    clean = int((~scan[list(FLAG_COL)].any(axis=1)).sum())
    bx.set_title(f"episodes per defect ({clean}/186 clean)")
    bx.set_xlim(0, 45)
    fig.tight_layout()
    fig.savefig(out / "dv_overview.png", dpi=220)
    plt.close(fig)


def fig_colift(ds, scan, out):
    rows = []
    for ep in ds.episodes:
        e = ds.episode(ep)
        s = int(scan.loc[ep, "fork_pick_frame"])
        rows.append((e["fork"][0, 0] - e["knife"][s, 0], scan.loc[ep, "knife_rise_during_fork"]))
    rows = np.array(rows)
    ep = 5
    e = ds.episode(ep)
    fig = plt.figure(figsize=(7.2, 3.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.35, 1, 1])
    ax = fig.add_subplot(gs[0])
    hit = rows[:, 1] > 0.01
    ax.scatter(rows[~hit, 0] * 100, rows[~hit, 1] * 100, s=7, c="0.6", label="no co-lift")
    ax.scatter(rows[hit, 0] * 100, rows[hit, 1] * 100, s=9, c=FLAG_COL["co_lift"], label="knife lifted with fork")
    ax.axvspan(-2, 2, color=FLAG_COL["co_lift"], alpha=0.08)
    ax.set_xlabel("fork start x - placed knife x (cm)")
    ax.set_ylabel("knife rise during fork pick (cm)")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_title("co-lift only when x-aligned")
    ax = fig.add_subplot(gs[1])
    timeline(ax, e, f"ep {ep}: knife rises with the fork",
             mark=[(1050, "fork grasp"), (1100, "knife +4.5 cm")])
    ax.set_xlim(16, 21)
    ax.legend(loc="upper left", fontsize=6)
    ax = fig.add_subplot(gs[2])
    crop_front(ax, ds, ep, 1100, e, tags=[("fork", "fork (grasped)"), ("knife", "knife lifted")], half=(50, 40))
    ax = fig.add_subplot(gs[3])
    ax.imshow(ds.frame(ep, 1100, "wrist"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("wrist camera, frame 1100")
    fig.tight_layout()
    fig.savefig(out / "dv_colift.png", dpi=220)
    plt.close(fig)


def fig_case(ds, ep, frames, tags, marks, title, out, name, xlim, ylim):
    e = ds.episode(ep)
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, len(frames), height_ratios=[1, 1.05])
    for k, (f, label) in enumerate(frames):
        ax = fig.add_subplot(gs[0, k])
        crop_front(ax, ds, ep, f, e, tags=tags[k], trail=(max(0, f - 240), f))
        ax.set_title(f"{label}\nframe {f} ({f / 60:.1f} s)")
    ax = fig.add_subplot(gs[1, :2])
    timeline(ax, e, "utensil height and gripper state", mark=marks)
    ax.legend(loc="upper right", fontsize=5.5, ncol=1)
    ax = fig.add_subplot(gs[1, 2:])
    topdown_frame(ax)
    for o in ("knife", "fork"):
        ax.plot(e[o][:, 0], e[o][:, 1], c=COL[o], lw=1.2, label=o)
        ax.scatter(*e[o][0, :2], c=COL[o], s=12, marker="o")
        ax.scatter(*e[o][-1, :2], c=COL[o], s=18, marker="x")
    ax.plot(e["tcp"][:, 0], e["tcp"][:, 1], c=COL["tcp"], lw=0.7, alpha=0.8, label="gripper")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.legend(fontsize=5.5, loc="lower left")
    ax.set_title("top view (o start, x end)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / name, dpi=220)
    plt.close(fig)


def fig_margin(scan, out):
    s = scan[~scan.eval_fail]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    for ax, o in zip(axs, ("fork", "knife")):
        ax.hist(s[f"{o}_end_dx"] * 100, bins=np.arange(-5, 5.5, 0.5), color=COL[o], alpha=0.8)
        ax.axvline(0, c="k", lw=0.8, label="square centre (0.12 m)")
        towards = 2 if o == "fork" else -2
        ax.axvline(towards, c="k", ls="--", lw=0.8, label="state-machine target (0.10 m)")
        for edge in (-5, 5):
            ax.axvline(edge, c="r", lw=1)
        ax.set_xlabel(f"{o} final x - square centre (cm); plate side is {'+' if o == 'fork' else '-'}")
        ax.set_title(f"{o}: mean {s[f'{o}_end_dx'].mean() * 100:+.1f} cm, worst margin {(HALF_SIZE - s[f'{o}_end_dx'].abs().max()) * 100:.1f} cm")
    axs[0].set_ylabel("episodes")
    axs[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "dv_margin.png", dpi=220)
    plt.close(fig)


def fig_plate_light(scan, out):
    ser = pd.read_csv(HERE / "out" / "v1_plate_series.csv")
    last = pd.read_csv(HERE / "out" / "v1_plate_last.csv").dropna()
    expo = pd.read_csv(HERE / "out" / "v1_exposure.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ctrl = ser[ser.episode != 43]
    med = ctrl.groupby("frame")[["x", "y"]].median()
    ax = axs[0]
    for c, lab in (("x", "plate dx"), ("y", "plate dy")):
        band = ctrl.groupby("frame")[c].agg(["min", "max"]).sub(med[c], axis=0) * 100
        ax.fill_between(band.index / 60, band["min"], band["max"], color="0.85")
        e = ser[ser.episode == 43].set_index("frame")[c]
        ax.plot(e.index / 60, (e - med[c]) * 100, lw=1.3, label=f"ep 43 {lab}", ls="-" if c == "x" else "--", c="k")
    ax.axvline(590 / 60, c=COL["fork"], lw=0.8, ls=":")
    ax.text(590 / 60, 2, " fork falls", fontsize=6.5, color=COL["fork"])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("plate displacement (cm)")
    ax.set_title("ep 43 plate track\n(grey: range of 10 clean episodes)")
    ax.legend(fontsize=6, loc="lower left")
    ax = axs[1]
    d = np.hypot(last.x - last.x.median(), last.y - last.y.median()) * 100
    ax.hist(d, bins=np.arange(0, 11, 0.5), color=COL["plate"])
    ax.annotate("ep 43: 10.3 cm", (d.max(), 1), xytext=(6, 30), fontsize=7, arrowprops=dict(arrowstyle="->"))
    ax.axvline(np.percentile(d, 95), c="k", ls=":", lw=0.8)
    ax.text(np.percentile(d, 95), 60, " 95th pct", fontsize=6.5)
    ax.set_xlabel("plate offset at last frame (cm)")
    ax.set_ylabel("episodes")
    ax.set_title("last-frame plate offset\n(185 episodes)")
    ax = axs[2]
    sc = ax.scatter(expo.intensity, expo.plate_contrast, c=expo.temperature, cmap="coolwarm_r", s=8)
    ax.set_xlabel("light intensity")
    ax.set_ylabel("plate colour contrast")
    ax.set_title(f"plate contrast vs light\n(r = {expo[['intensity', 'plate_contrast']].corr().iloc[0, 1]:.2f})")
    fig.colorbar(sc, ax=ax, label="colour temp. (K)", fraction=0.05)
    fig.tight_layout()
    fig.savefig(out / "dv_plate_light.png", dpi=220)
    plt.close(fig)


def main():
    ds = Dataset(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    scan = pd.read_csv(HERE / "out" / "v1_scan.csv").set_index("episode", drop=False)
    fig_anatomy(ds, scan, out)
    fig_overview(ds, scan, out)
    fig_colift(ds, scan, out)
    fig_case(ds, 43, [(0, "fork spawns on knife"), (450, "both lifted"), (620, "fork dropped at plate"), (1444, "end: both off")],
             [[("fork", "fork on knife"), ("knife", "knife")], [("fork", "fork"), ("knife", "knife")],
              [("fork", "fork dropped"), (PLATE_XY, "plate (nominal)")], [("fork", "fork"), ("knife", "knife")]],
             [(330, "knife grasp"), (590, "fork falls"), (1050, "fork grasp")],
             "Episode 43: a stacked spawn, a dropped fork and a pushed plate; still a success",
             out, "dv_ep43.png", (7.2, 6.75), (2.65, 3.25))
    fig_case(ds, 101, [(300, "before grasp"), (340, "swing to x = 7.44"), (420, "fork knocked"), (1444, "end")],
             [[("knife", "knife"), ("fork", "fork")], [("knife", "knife"), ("fork", "fork")],
              [("fork", "fork knocked"), ("knife", "knife")], [("fork", "fork"), ("knife", "knife")]],
             [(310, "knife grasp"), (1050, "fork grasp")],
             "Episode 101: after the knife grasp the arm swings 38 cm off its path and knocks the fork",
             out, "dv_ep101.png", (7.5, 6.8), (2.85, 3.25))
    fig_margin(scan, out)
    fig_plate_light(scan, out)


if __name__ == "__main__":
    main()
