# Evaluation records

The raw records behind every success rate in the report (*Robot Learning from Evaluation Feedback: Cutlery Arrangement
with ACT*). One folder per evaluation, 50 episodes each.

| Folder | Policy (Hugging Face commit) | Seed | Successes | Report |
|---|---|---|---|---|
| `act_cutlery_v1_100k` | ACT v1, 100 000 steps (`0e656a6`) | 42 | 37/50 | Tables 5, 6, 7, 8 |
| `act_cutlery_v2_100k` | ACT v2, 100 000 steps (`72d2e90`) | 42 | 48/50 | Tables 5, 6, 7, 8 |
| `act_cutlery_v1_100k_s43` | ACT v1, 100 000 steps (`0e656a6`) | 43 | 42/50 | Table 8 |
| `act_cutlery_v2_100k_s43` | ACT v2, 100 000 steps (`72d2e90`) | 43 | 49/50 | Table 8 |
| `act_cutlery_v1_100k_h50` | ACT v1, 100 000 steps (`0e656a6`), `--horizon 50` | 42 | 34/50 | Table 9 |
| `act_cutlery_v1_step60k` | ACT v1, 60 000 steps (`f174a84`) | 42 | 42/50 | Table 9 |
| `act_cutlery_v1_step20k` | ACT v1, 20 000 steps (`f76caa6`) | 42 | 8/50 | Table 9 |

The policies are in `AIphysicalteam4/act_cutlery_v1_100k` and `AIphysicalteam4/act_cutlery_v2_100k`. All runs used this
repository at commit `f54b589`, one RTX 3090 and driver 550.144.03.

## Files

- `rollout.jsonl`: the log of `scripts/rollout.py`: a header, then one line per episode with its start positions,
  lighting and outcome. Episodes are numbered from 0.
- `meta.json`: written by `scripts/run_eval.py`: the git commit, the SHA-256 of `model.safetensors`, GPU, driver, command
  and times. The GPU's serial number was replaced by a note before publishing; nothing else was changed.
- `failures.csv` (the two graded runs): the cause of every failed episode, labelled by hand from the videos. The notes
  are in Chinese; the labels are explained in [docs/failure_labels.md](../docs/failure_labels.md). The other runs were not
  labelled.
- `v1_v2_comparison.md`, `v1_v2_comparison_s43.md`, `v1_comparison.md`: success rates, confidence intervals and paired
  comparisons, made from these folders by `scripts/summarize_eval.py`.

The videos of the episodes are not in the repository. The counts of episodes that end with the knife visible on the table
(Tables 8 and 9) come from those videos, not from the files here.

## Recomputing the tables

From the repository root, in the general environment:

```bash
uv run python scripts/summarize_eval.py eval_results/act_cutlery_v1_100k eval_results/act_cutlery_v2_100k
uv run python scripts/summarize_eval.py eval_results/act_cutlery_v1_100k_s43 eval_results/act_cutlery_v2_100k_s43
uv run python scripts/summarize_eval.py eval_results/act_cutlery_v1_100k eval_results/act_cutlery_v1_100k_h50 \
  eval_results/act_cutlery_v1_step20k eval_results/act_cutlery_v1_step60k
```
