# 4.1 Data Quality Analysis

The default collection config starts both utensils outside the public evaluation area, and its lighting covers 1 of the 9 lighting cells the evaluation draws from. The corrected config (v1) covers all lighting cells and both color references. It covers 13/16 position cells per object; the 6 remaining cells are each 1–2 episodes short. All numbers below come from `scripts/store.py verify`, run on the same three spec files for every dataset version.

## Selected axes and requirements

| Axis (STAR-Gen) | Spec file | Requirement | Rationale |
|---|---|---|---|
| Object Poses (VB-POSE) | `my_specs/object_pose.ttl` | fork: x 7.00–7.10, y 3.00–3.10; knife: x 6.90–7.00, y 3.10–3.20; 4×4 grid (2.5 cm cells); ≥5 episodes per cell | The area equals the public evaluation range (`init_state.pos` ± `pose_range` in `eval/cutlery_arrangement_eval.py`). 2.5 cm is roughly the offset at which the grasp point on a thin utensil changes. Minimum dataset size is 4·4·5 = 80 episodes per object, about half of our in-area budget, so a thin cell indicates a real local gap and is not a matter of total size. |
| Image Augmentations (V-AUG) | `my_specs/image_augmentation.ttl` | `rect_light` intensity 2500–8000, color temperature 3000–6500 K; 3×3 bins; ≥5 episodes per cell | Equal to the evaluation range. A bin of ~1830 intensity × ~1170 K produces a visible change in the front-camera image. |
| Object Properties (S-PROP) | `my_specs/object_property.ttl` | for fork and knife, name and color reference each ≥20 episodes | The evaluation uses the name and color forms 50/50. ACT ignores the task text, so this axis cannot affect our policy; we check it because it costs one spec file and documents that the dataset matches the evaluation's language distribution. |

The evaluation range is a lower bound for the private test configuration. The v1 collection range is deliberately ~1 cm wider in x (and in y away from the plate). Episodes in that margin appear as `WARNING` (outside the required area) and do not count toward coverage.

## Verification results

| | v0 (default config) | v1 (corrected config) |
|---|---|---|
| HF revision | `v0-default` @ `fb39018` | `v1` @ `a49f448` |
| Episodes / frames | 32 / 46,240 | 186 / 268,770 |
| Fork start inside eval area | 0/32 | 146/186 |
| Knife start inside eval area | 0/32 | 148/186 |
| Both inside | 0/32 | 117/186 |
| Fork cells met (≥5) | 0/16 | **13/16** |
| Knife cells met (≥5) | 0/16 | **13/16** |
| Lighting cells met (≥5) | 1/9 | **9/9** (min 7, max 20) |
| Color references seen (≥20) | 2/4 (color form: 0 episodes) | **4/4** (name 97, color 89) |
| Last frame inside eval success squares | 32/32 | 185/186 |
| Spec result | NOT met on all three axes | lighting, object property met; object pose NOT met |

![Initial positions](figures/dq/initial_positions_v0_v1.png)
![Lighting](figures/dq/lighting_v0_v1.png)

Per-cell heatmaps from `verify`: `figures/dq/v1/object_pose__fork.png`, `object_pose__knife.png`, `image_augmentation__rect_light.png` (v0 in `figures/dq/v0/`).

**v1 gaps** (`queries/uncovered_cells.rq`):

| Object | Cell (i, j) | x | y | Episodes | Needed |
|---|---|---|---|---|---|
| fork | (0, 3) | 7.000–7.025 | 3.075–3.100 | 3 | +2 |
| fork | (0, 0) | 7.000–7.025 | 3.000–3.025 | 4 | +1 |
| fork | (3, 1) | 7.075–7.100 | 3.025–3.050 | 4 | +1 |
| knife | (3, 0) | 6.975–7.000 | 3.100–3.125 | 3 | +2 |
| knife | (2, 1) | 6.950–6.975 | 3.125–3.150 | 4 | +1 |
| knife | (2, 3) | 6.950–6.975 | 3.175–3.200 | 4 | +1 |

The two largest gaps share a structural cause. Fork cell (0, 3) and knife cell (3, 0) touch the point (7.00, 3.10), where the two areas meet. The reset event (`randomize_objects_apart`) resamples both objects whenever they start less than 8 cm apart. A Monte-Carlo simulation of that rule (`report/spacing_density_mc.py`) predicts 6.3 episodes in each of these corner cells for 186 v1 episodes, against 9.7 in an unaffected cell. The public evaluation uses the same rule, so it also starts there less often (4.5% of runs per corner cell vs. 6.6% on average). The other four gaps lie in cells with an expected count of 8.6–9.7 and are sampling noise.

**Episode 43.** Measured against the plate's nominal position (7.00, 2.90), both utensils end 0.2–2 cm outside their squares, and both sit about the same vector (≈ −5 cm in x, −5 to −7 cm in y) away from their square centres. The utensils are correctly arranged relative to a plate pushed by that vector. The dataset does not record the plate position, so this inference rests on the matching offsets. The demonstration therefore teaches a plate push. It is 1 of 186 episodes, and we recommend dropping it from v2.

**Episode length.** Every episode in v0 and v1 has exactly 1445 frames (24.1 s at 60 fps).

## Rollout coverage (in- vs. out-of-distribution success)

*Pending: v1 rollout log (50 rounds, seed 42) from the evaluation owner.*

`compare` places every run into the spec grid of each axis. A run is in distribution when every axis covers it. Since v1 lighting and references are fully covered, the object pose axis decides coverage. The 6 thin cells hold only 22/294 = 7.5% of the in-area dataset episodes, but they receive 17–18% of the evaluation starts per object. Simulating the evaluation reset gives 68% of runs in distribution (both objects in covered cells), so about 16 of 50 runs will fall outside. That is enough runs to compare success inside and outside.

| Rollout | Runs | In distribution | Success in | Success out |
|---|---|---|---|---|
| v1 (`act_cutlery_v1_100k`) | 50 | TBD | TBD | TBD |
| v2 | 50 | TBD | TBD | TBD |

## Is the data sufficient, and what changes for v2

Lighting and language coverage are sufficient; v2 keeps those settings unchanged. Object position coverage misses the requirement by 8 episodes in 6 cells. For v2:

1. Collect targeted episodes for the 6 cells: pin the object's `pose_ranges` to the cell (±0.5 cm) for a small batch, ~5 successes per cell (~30 episodes). Uniform re-collection would need ~100 more successful episodes to fill the corner cells with ~85% probability each, because the spacing rule thins them.
2. Drop episode 43.
3. Re-run `ingest` and `verify` on v2 with the same spec files, and re-weight the targeted cells by the `compare` result: cells where failed rollout runs started go first.
