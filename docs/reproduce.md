# Reproducing Group 4's results (Cutlery Arrangement, ACT)

This guide lists every step behind the report *Robot Learning from Evaluation Feedback: Cutlery Arrangement with
ACT*: which code and data revision each result uses, and the commands that produced it. The general course setup
(environments, Hugging Face and W&B login) is in the project description, Section 4, and in
[getting_started.md](getting_started.md). Collection and rollout run in the simulator shell (`make launch-sim`),
verification and training in the general shell (`make launch-gen`), all from the repository root.

```bash
export HF_USER=AIphysicalteam4
```

## 1. Revisions

| Item | Git commit (this fork) | Hugging Face | Commit |
|---|---|---|---|
| Dataset v0 (default configuration, 32 episodes) | `1f257d5` | `datasets/AIphysicalteam4/Cutlery_Arrangement`, branch `v0-default` | `fb39018` |
| Dataset v1 (evaluation-aligned, 186 episodes) | `9faa878` | same repository, branch `v1` | `a49f448` |
| Dataset v2 (offset 0.12, targeted, 272 episodes) | `991a679` | same repository, branch `v2` (`main` is a copy) | `dfb8f9d` |
| Policy ACT v1, 100 000 steps | — | `AIphysicalteam4/act_cutlery_v1_100k`, `main` | `0e656a6` |
| Policy ACT v1, 60 000 / 20 000 steps | — | same repository, branches `step60k` / `step20k` | `f174a84` / `f76caa6` |
| Policy ACT v2, 100 000 steps (best) | — | `AIphysicalteam4/act_cutlery_v2_100k`, `main` | `72d2e90` |
| Evaluation code (all seven runs) | `f54b589` | — | — |
| Data-quality specs | `my_specs/*.ttl` | — | — |

Always download with `--revision <branch or commit>`: the branches are the versions, and the commit fixes them.

## 2. Data collection

Collection uses the course state machine with the group's changes to
`packages/simulator/src/simulator/datagen/state_machine/cutlery_arrangement.py` (lift fix, success rule,
`CUTLERY_PLACE_OFFSET`) and to `packages/simulator/src/simulator/tasks/cutlery_arrangement/cutlery_arrangement_env_cfg.py`
(start and lighting ranges, colour references, `CUTLERY_POSE_PRESET`). Evaluation always reads `eval/`, which is unchanged.

```bash
# v0: default configuration
git checkout 1f257d5
python scripts/datagen/generate.py --task HCIS-CutleryArrangement-SingleArm-v0 \
  --num_demos 32 --num_envs 4 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id $HF_USER/Cutlery_Arrangement_v0 --seed 42

# v1: evaluation-aligned ranges and success rule, lift fix
git checkout 9faa878
python scripts/datagen/generate.py --task HCIS-CutleryArrangement-SingleArm-v0 \
  --num_demos 220 --num_envs 4 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id $HF_USER/Cutlery_Arrangement_v1 --seed 42
```

v2 was recorded in nine parts by three parallel processes and merged; the commands, seeds and part order are in
[scripts/collection_v2/README.md](../scripts/collection_v2/README.md).

The simulation runs on the GPU, so recording again on other hardware need not save the same episodes. To repeat the
training or verification, download the published versions instead:

```bash
hf download $HF_USER/Cutlery_Arrangement --repo-type dataset --revision v2 \
  --local-dir datasets/$HF_USER/Cutlery_Arrangement_v2
```

## 3. Data verification

```bash
uv run python scripts/store.py ingest --dataset datasets/$HF_USER/Cutlery_Arrangement_v2
uv run python scripts/store.py verify --store stores/Cutlery_Arrangement_v2 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
uv run python scripts/store.py compare --store stores/Cutlery_Arrangement_v2 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl \
  --rollout-log outputs/eval/<run>/rollout.jsonl
```

The outputs used in the report are in `report/dq/` (`v0_verify.txt`, `v1_verify.txt`, `v2_verify.txt`,
`v1_compare.txt`, `v2_compare.txt`, and `*_s43_compare.txt` for the new starts). The frame-level checks of the
demonstrations (co-lift, detours, knocks, near misses) are `report/dv/scan_episodes.py`; the coverage figure is
`report/make_coverage_figure.py`.

## 4. Training

Both policies use LeRobot 0.4.4 with the same settings; only the dataset differs. The full configuration is
`train_config.json` in each policy repository.

```bash
lerobot-train \
  --dataset.repo_id=$HF_USER/Cutlery_Arrangement \
  --dataset.root=datasets/$HF_USER/Cutlery_Arrangement_v2 \
  --policy.type=act --policy.device=cuda \
  --policy.chunk_size=100 --policy.n_action_steps=100 \
  --steps=100000 --save_freq=20000 --batch_size=8 --seed=1000 \
  --output_dir=outputs/train/act_cutlery_v2_100k --job_name=act_cutlery_v2_100k \
  --wandb.enable=true --policy.repo_id=$HF_USER/act_cutlery_v2_100k
```

For v1, replace `v2` by `v1` in the dataset folder and the names. Each run took about 6 h on one Quadro RTX 8000.

## 5. Evaluation

The graded runs use the unmodified `scripts/rollout.py` and `eval/cutlery_arrangement_eval.py` through the group's
wrapper, which fixes seed 42, 50 episodes and one environment, and records the code version, checkpoint hash, GPU and
driver, and a video of every episode:

```bash
hf download $HF_USER/act_cutlery_v2_100k --repo-type model --revision 72d2e90 \
  --local-dir checkpoints/act_cutlery_v2_100k
python scripts/run_eval.py act_v2_100k --task cutlery_arrangement \
  --checkpoint checkpoints/act_cutlery_v2_100k --record
# new starts: --seed 43; action-horizon experiment: --horizon 50
```

Summaries, paired comparisons and failure labels (see [failure_labels.md](failure_labels.md)):

```bash
uv run python scripts/summarize_eval.py outputs/eval/act_v1_100k outputs/eval/act_v2_100k
```

All reported rollouts ran on one RTX 3090 with driver 550.144.03, older than the 570 the course asks for. GPU
physics differs between GPUs and drivers, so results on other hardware may differ by a few episodes.

The logs and settings of all seven evaluations, and the failure labels of the two graded runs, are in
[eval_results/](../eval_results/README.md), so the success rates and paired comparisons can be recomputed without
running the simulator.

## 6. Report

The report sources are in `report/`; build with `tectonic report/main.tex` (output `report/main.pdf`, not tracked).
