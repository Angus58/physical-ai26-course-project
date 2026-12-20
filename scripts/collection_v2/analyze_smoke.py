"""Compare _PLACE_OFFSET smoke-test datasets (zone A starts: fork x 7.08-7.11).

For each saved (successful) episode, from object_position.* per frame:
  - start positions, and fork start x minus where the knife was put down (dx_place)
  - knife co-lift while the fork is picked: knife z rises > 1 cm above its resting z after placement
  - knife pushed after placement: max xy drift of the placed knife > 2 cm
  - final positions relative to the eval success-square centres (+-0.12 m from the plate, half size 0.05)

Usage: python analyze_smoke.py <dataset_dir> [<dataset_dir> ...]
"""

import glob
import sys

import numpy as np
import pandas as pd

PLATE = np.array([7.0, 2.9])
SIDE, HALF = 0.12, 0.05
LIFT, DRIFT = 0.01, 0.02


def load(ds_dir):
    files = sorted(glob.glob(f"{ds_dir}/data/**/*.parquet", recursive=True))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"])


def analyze_episode(ep):
    k = np.stack(ep["object_position.knife"].to_numpy())
    f = np.stack(ep["object_position.fork"].to_numpy())
    z0k, z0f = k[0, 2], f[0, 2]
    # knife is picked first; it is "placed" from the first frame after its own lift where it is back
    # near table height on the +x side of the plate
    lifted = np.where(k[:, 2] > z0k + 0.03)[0]
    if len(lifted) == 0:
        return None
    # placed = first frame after the lift where the knife is low (it may rest ~1 cm up, on the plate
    # rim), on the +x side, and stays still for the next 20 frames (< 2 mm)
    placed_idx = None
    for i in range(lifted[0] + 1, len(k) - 20):
        still = np.abs(k[i : i + 20] - k[i]).max() < 0.002
        if k[i, 2] < z0k + 0.015 and k[i, 0] > PLATE[0] + 0.05 and still:
            placed_idx = i
            break
    if placed_idx is None:
        return None
    # the knife must stay down for a moment: take the resting pose ~0.5 s after the first touch
    rest_idx = placed_idx
    k_rest = k[rest_idx]
    # fork pick starts after the knife is placed; fork co-lifted with the knife before that?
    fork_colift_in_knife_pick = (f[:placed_idx, 2] - z0f).max() > LIFT
    knife_after = k[rest_idx:]
    knife_colift = (knife_after[:, 2] - k_rest[2]).max() > LIFT
    knife_rise = (knife_after[:, 2] - k_rest[2]).max()
    knife_drift = np.linalg.norm(knife_after[:, :2] - k_rest[:2], axis=1).max()
    kf, ff = k[-1, :2] - PLATE, f[-1, :2] - PLATE
    k_off = kf - np.array([SIDE, 0.0])
    f_off = ff - np.array([-SIDE, 0.0])
    return {
        "ep": int(ep["episode_index"].iloc[0]),
        "knife_x0": k[0, 0], "knife_y0": k[0, 1], "fork_x0": f[0, 0], "fork_y0": f[0, 1],
        "knife_place_x": k_rest[0],
        "dx_place": k_rest[0] - f[0, 0],
        "fork_colift_knife_pick": fork_colift_in_knife_pick,
        "knife_colift": knife_colift, "knife_rise_cm": 100 * knife_rise,
        "knife_drift_cm": 100 * knife_drift,
        "knife_dx_cm": 100 * k_off[0], "knife_dy_cm": 100 * k_off[1],
        "fork_dx_cm": 100 * f_off[0], "fork_dy_cm": 100 * f_off[1],
        "in_box": bool(np.all(np.abs(k_off) <= HALF) and np.all(np.abs(f_off) <= HALF)),
        "margin_cm": 100 * min(HALF - np.abs(k_off).max(), HALF - np.abs(f_off).max()),
    }


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for ds in sys.argv[1:]:
        df = load(ds)
        rows = [r for _, ep in df.groupby("episode_index") if (r := analyze_episode(ep)) is not None]
        res = pd.DataFrame(rows)
        print(f"\n===== {ds}: {df['episode_index'].nunique()} episodes, {len(res)} analysed =====")
        res.to_csv(f"{ds.rstrip('/')}_smoke_analysis.csv", index=False)
        cols = ["ep", "fork_x0", "fork_y0", "knife_place_x", "dx_place", "knife_colift", "knife_rise_cm",
                "knife_drift_cm", "fork_colift_knife_pick", "knife_dx_cm", "fork_dx_cm", "in_box", "margin_cm"]
        if len(res) <= 40:
            print(res[cols].round(3).to_string(index=False))
        ad = res.dx_place.abs()
        for lo, hi in [(0, 0.02), (0.02, 0.04), (0.04, 1.0)]:
            m = (ad >= lo) & (ad < hi)
            print(f"  |dx_place| {100*lo:.0f}-{100*hi:.0f} cm: knife co-lift {res.knife_colift[m].sum()}/{m.sum()}")
        print(
            f"knife placed x: mean {res.knife_place_x.mean():.4f} | dx_place (placed knife - fork start) "
            f"min {100*res.dx_place.min():.1f} cm, mean {100*res.dx_place.mean():.1f} cm"
        )
        print(
            f"knife co-lift during fork pick: {res.knife_colift.sum()}/{len(res)} | knife pushed > 2 cm: "
            f"{(res.knife_drift_cm > 100*DRIFT).sum()}/{len(res)} | fork co-lift in knife pick: "
            f"{res.fork_colift_knife_pick.sum()}/{len(res)}"
        )
        print(
            f"final in eval box: {res.in_box.sum()}/{len(res)} | min margin {res.margin_cm.min():.1f} cm, "
            f"mean margin {res.margin_cm.mean():.1f} cm | knife dx mean {res.knife_dx_cm.mean():+.1f} cm"
        )


if __name__ == "__main__":
    main()
