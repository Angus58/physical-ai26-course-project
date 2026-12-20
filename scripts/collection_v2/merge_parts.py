"""Merge recorded LeRobot dataset parts into one dataset and check the result.

RECONSTRUCTED: the script that merged v2 lived only on the collection VM, which no longer exists. This
version calls the same LeRobot function (``lerobot.datasets.dataset_tools.merge_datasets``, lerobot 0.4.4)
and repeats the checks recorded in the role-B experiment log:

* the merged episode and frame counts equal the sums over the parts;
* the episodes keep the parts' order: the start positions of fork and knife match episode by episode;
* the first frame of every part decodes to the same images in the merged dataset.

It has not been run in this form.

Run it in the simulator shell from the repository root; part and output names are folders under
``datasets/<HF_USER>/``:

    python scripts/collection_v2/merge_parts.py Cutlery_Arrangement_v2 \
        Cutlery_Arrangement_v2_base_a Cutlery_Arrangement_v2_base_b ...

Merge only finished parts: a running recorder keeps its newest Parquet file open, and that file cannot be
read until the process closes it.
"""

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HF_USER = os.environ.get("HF_USER", "AIphysicalteam4")
ROOT = Path("datasets") / HF_USER


def start_positions(root: Path) -> np.ndarray:
    """Fork and knife (x, y) of every episode's first frame, in episode order: shape (episodes, 4)."""
    files = sorted(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    first = df[df.frame_index == 0].sort_values("episode_index")
    return np.concatenate(
        [np.stack(first[f"object_position.{o}"].to_numpy())[:, :2] for o in ("fork", "knife")], axis=1
    )


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, parts = sys.argv[1], sys.argv[2:]
    if (ROOT / out).exists():
        sys.exit(f"{ROOT / out} exists already; remove it or choose another name")

    datasets = [LeRobotDataset(f"{HF_USER}/{p}", root=ROOT / p) for p in parts]
    for p, ds in zip(parts, datasets):
        print(f"part {p}: {ds.num_episodes} episodes, {ds.num_frames} frames")
    merged = merge_datasets(datasets, output_repo_id=f"{HF_USER}/{out}", output_dir=ROOT / out)

    n_eps = sum(ds.num_episodes for ds in datasets)
    n_frames = sum(ds.num_frames for ds in datasets)
    print(f"merged {out}: {merged.num_episodes} episodes, {merged.num_frames} frames (expected {n_eps}, {n_frames})")
    ok = merged.num_episodes == n_eps and merged.num_frames == n_frames

    same_order = np.allclose(
        start_positions(ROOT / out), np.concatenate([start_positions(ROOT / p) for p in parts])
    )
    print(f"start positions in the parts' order: {same_order}")
    ok &= bool(same_order)

    offset = 0
    for p, ds in zip(parts, datasets):
        a, b = ds[0], merged[offset]
        diff = max(float((a[k] - b[k]).abs().max()) for k in ds.meta.video_keys)
        print(f"first frame of {p}: largest pixel difference {diff}")
        ok &= diff == 0.0
        offset += ds.num_frames

    print("MERGE_CHECK_OK" if ok else "MERGE_CHECK_FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
