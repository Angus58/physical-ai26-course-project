## Success rate

| Run | Seed | Successes | Success rate | 95% CI (Wilson) |
| --- | --- | --- | --- | --- |
| act_cutlery_v1_100k | 42 | 37/50 | 74% | 60% to 84% |
| act_cutlery_v1_100k_h50 | 42 | 34/50 | 68% | 54% to 79% |
| act_cutlery_v1_step20k | 42 | 8/50 | 16% | 8% to 29% |
| act_cutlery_v1_step60k | 42 | 42/50 | 84% | 71% to 92% |

## Failure types

| Failure type | act_cutlery_v1_100k | act_cutlery_v1_100k_h50 | act_cutlery_v1_step20k | act_cutlery_v1_step60k |
| --- | --- | --- | --- | --- |
| Never grasped the object | 4 | 0 | 0 | 0 |
| Other (see note) | 9 | 0 | 0 | 0 |
| Not labelled yet | 0 | 16 | 42 | 8 |
| **All failures** | 13 | 16 | 42 | 8 |

## Failure types by object

| Failure type | Object | act_cutlery_v1_100k | act_cutlery_v1_100k_h50 | act_cutlery_v1_step20k | act_cutlery_v1_step60k |
| --- | --- | --- | --- | --- | --- |
| Never grasped the object | fork | 4 | 0 | 0 | 0 |
| Other (see note) | knife | 5 | 0 | 0 | 0 |
| Other (see note) | fork | 4 | 0 | 0 | 0 |

## act_cutlery_v1_100k compared with act_cutlery_v1_100k_h50, same episodes

| Outcome | Episodes | Episode numbers |
| --- | --- | --- |
| Succeeded in both | 26 |  |
| Fixed: failed in act_cutlery_v1_100k, succeeded in act_cutlery_v1_100k_h50 | 8 | 0, 13, 20, 34, 36, 46, 47, 49 |
| Broken: succeeded in act_cutlery_v1_100k, failed in act_cutlery_v1_100k_h50 | 11 | 6, 8, 15, 17, 25, 27, 31, 35, 38, 39, 42 |
| Failed in both | 5 |  |

Exact McNemar test: p = 0.648.

## act_cutlery_v1_100k compared with act_cutlery_v1_step20k, same episodes

| Outcome | Episodes | Episode numbers |
| --- | --- | --- |
| Succeeded in both | 7 |  |
| Fixed: failed in act_cutlery_v1_100k, succeeded in act_cutlery_v1_step20k | 1 | 49 |
| Broken: succeeded in act_cutlery_v1_100k, failed in act_cutlery_v1_step20k | 30 | 1, 2, 3, 4, 8, 9, 10, 12, 15, 16, 17, 19, 22, 24, 25, 26, 27, 29, 30, 31, 33, 35, 37, 38, 39, 40, 41, 42, 43, 48 |
| Failed in both | 12 |  |

Exact McNemar test: p = 0.000.

## act_cutlery_v1_100k compared with act_cutlery_v1_step60k, same episodes

| Outcome | Episodes | Episode numbers |
| --- | --- | --- |
| Succeeded in both | 34 |  |
| Fixed: failed in act_cutlery_v1_100k, succeeded in act_cutlery_v1_step60k | 8 | 11, 21, 34, 36, 44, 45, 46, 47 |
| Broken: succeeded in act_cutlery_v1_100k, failed in act_cutlery_v1_step60k | 3 | 1, 6, 37 |
| Failed in both | 5 |  |

Exact McNemar test: p = 0.227.
