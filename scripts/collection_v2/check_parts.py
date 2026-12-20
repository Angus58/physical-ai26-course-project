"""Check that every v2 part's saved episodes are consistent and readable.

Finished parts are also loaded with LeRobotDataset and their first/last frames decoded.
Running parts are only read (parquet + metadata), never modified.
"""

import json
import os
from pathlib import Path

import pandas as pd
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

R = Path(__file__).resolve().parents[2] / "datasets/AIphysicalteam4"
LOGS = Path(os.environ.get("LOGS", Path.home() / "logs"))
PARTS = ["base_a", "base_b", "t1", "t2_fork_0_3", "t2_fork_0_0", "t2_fork_3_1",
         "t2_knife_3_0", "t2_knife_2_1", "t2_knife_2_3"]
logs = {p: LOGS / f"B-v2-{p}.log" for p in ("base_a", "base_b")}


def finished(p):
    if p in logs:
        return "EXIT=" in logs[p].read_text(errors="ignore")
    t = (LOGS / "B-v2-targeted.log").read_text(errors="ignore")
    seg = t.split(f"part={p} ")
    return len(seg) > 1 and "EXIT=0" in seg[1].split("CMD preset=")[0]


for p in PARTS:
    root = R / f"Cutlery_Arrangement_v2_{p}"
    if not (root / "meta/info.json").exists():
        print(f"{p:14s} not started")
        continue
    info = json.load(open(root / "meta/info.json"))
    done = finished(p)

    def read_all(folder):
        # a running recorder keeps its newest parquet open; its footer is written only on close
        frames, open_files = [], []
        for f in sorted((root / folder).rglob("*.parquet")):
            try:
                frames.append(pd.read_parquet(f))
            except Exception:
                open_files.append(f.relative_to(root).as_posix())
        return (pd.concat(frames) if frames else pd.DataFrame()), open_files

    df, open_data = read_all("data")
    eps, open_meta = read_all("meta/episodes")
    lens = df.groupby("episode_index").size() if len(df) else pd.Series(dtype=int)
    vids = sorted((root / "videos").rglob("*.mp4"))
    msg = (f"{p:14s} {'done   ' if done else 'running'} info={info['total_episodes']:3d} "
           f"readable: data_eps={lens.size:3d} meta_eps={len(eps):3d} len={sorted(set(lens.tolist()))} "
           f"| open files: {open_data + open_meta or 'none'} | mp4={len(vids)} "
           f"empty_mp4={sum(v.stat().st_size == 0 for v in vids)} "
           f"| images/ {sum(1 for _ in (root / 'images').rglob('*.png'))} png")
    if done and (open_data or open_meta):
        msg += "  <-- PROBLEM: finished part has unreadable files"
    if done:
        ds = LeRobotDataset(f"AIphysicalteam4/Cutlery_Arrangement_v2_{p}", root=root, video_backend="pyav")
        ok = True
        for i in (0, len(ds) - 1):
            item = ds[i]
            ok &= all(bool(torch.isfinite(item[k]).all()) and float(item[k].std()) > 0 for k in ds.meta.video_keys)
        msg += f" | decode first/last ok={ok}"
    print(msg, flush=True)
