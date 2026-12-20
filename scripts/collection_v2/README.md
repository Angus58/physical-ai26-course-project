# v2 collection scripts

These scripts recorded, merged, checked and uploaded the v2 dataset of the Cutlery Arrangement task
(272 episodes, Hugging Face `AIphysicalteam4/Cutlery_Arrangement`, branch `v2` @ `dfb8f9d`).
The full reproduction guide, from collection to evaluation, is [docs/reproduce.md](../../docs/reproduce.md).

v2 was recorded at git `991a679` by three `generate.py` processes in parallel on one L40S, each in its own
tmux session, writing its own dataset folder and HDF5 file. The nine parts were then merged into one dataset.

| Process | Part (preset `CUTLERY_POSE_PRESET`) | Seed | Attempts | Saved | Merged episodes |
|---|---|---|---|---|---|
| 1 | `base_a` (`v1`) | 42 | 105 | 94 | 0–93 |
| 2 | `base_b` (`v1`) | 142 | 105 | 100 | 94–193 |
| 3 | `t1` | 43 | 30 | 23 | 194–216 |
| 3 | `t2_fork_0_3` | 44 | 10 | 8 | 217–224 |
| 3 | `t2_fork_0_0` | 45 | 10 | 10 | 225–234 |
| 3 | `t2_fork_3_1` | 46 | 10 | 10 | 235–244 |
| 3 | `t2_knife_3_0` | 47 | 10 | 10 | 245–254 |
| 3 | `t2_knife_2_1` | 48 | 10 | 7 | 255–261 |
| 3 | `t2_knife_2_3` | 49 | 10 | 10 | 262–271 |
| | **Total** | | **300** | **272** | |

All parts use `CUTLERY_PLACE_OFFSET=0.12` and `--num_envs 5`. The presets are defined in
`packages/simulator/src/simulator/tasks/cutlery_arrangement/cutlery_arrangement_env_cfg.py`.

## Files

Original scripts (copied from the collection VM; only hard-coded home-directory paths were replaced by paths
relative to the repository and `$LOGS`, default `~/logs`):

| File | Purpose |
|---|---|
| `merge_when_done.sh` | Waits until the three processes log `EXIT=` / `ALL_TARGETED_DONE`, merges the nine parts, runs the checks. |
| `upload_v2_when_merged.sh` | Uploads the merged dataset to the HF branch `v2` (removing v1's files there) and compares the remote `meta/info.json`. |
| `check_parts.py` | Reads every part while collection runs (never writes) and decodes the first and last frame of finished parts. |
| `check_v2.py` | Coverage of a dataset against the group's spec (pose cells, lighting cells, references) and the counts of start configurations A and B. |
| `analyze_smoke.py` | Frame-level analysis of saved episodes: knife co-lift, pushed knife, final position in the success squares. Used for the 0.10 vs 0.12 smoke test. |
| `copy_v2_to_main.py` | Makes the HF branch `main` an exact server-side copy of `v2` (for the dataset visualizer, which reads `main` only). |

Reconstructed scripts. The originals existed only on the collection VM, which was released before they were
saved. These versions run the commands and checks written in the role-B experiment log at the time of
collection, but **they have not been run in this form**:

| File | Purpose |
|---|---|
| `run_part.sh` | Records one part: `run_part.sh <preset> <place_offset> <part> <seed> <num_demos>`. |
| `run_targeted.sh` | Records the seven targeted parts one after another (process 3). |
| `merge_parts.py` | Merges parts with `lerobot.datasets.dataset_tools.merge_datasets` (lerobot 0.4.4) and checks episode and frame counts, episode order and decoded images. |

## Usage

In the simulator shell on the collection machine, from the repository root, at git `991a679` or later
(the presets and the offset variable are unchanged since):

```bash
mkdir -p ~/logs
# three tmux sessions, started at the same time
scripts/collection_v2/run_part.sh v1 0.12 base_a 42  105 2>&1 | tee ~/logs/B-v2-base_a.log
scripts/collection_v2/run_part.sh v1 0.12 base_b 142 105 2>&1 | tee ~/logs/B-v2-base_b.log
scripts/collection_v2/run_targeted.sh                    2>&1 | tee ~/logs/B-v2-targeted.log
# a fourth session waits, merges and checks; a fifth uploads after the merge
scripts/collection_v2/merge_when_done.sh       2>&1 | tee ~/logs/B-v2-merge.log
scripts/collection_v2/upload_v2_when_merged.sh 2>&1 | tee ~/logs/B-v2-upload.log
```

Seeds fix the start positions only together with the number of environments, so keep `--num_envs 5`.
The simulation runs on the GPU, so a rerun on another GPU or driver need not save exactly the same episodes;
to train on the dataset of the report, download the HF branch `v2` instead of recording again.
