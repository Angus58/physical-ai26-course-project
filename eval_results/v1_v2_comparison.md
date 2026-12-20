## Success rate

| Run | Seed | Successes | Success rate | 95% CI (Wilson) |
| --- | --- | --- | --- | --- |
| act_cutlery_v1_100k | 42 | 37/50 | 74% | 60% to 84% |
| act_cutlery_v2_100k | 42 | 48/50 | 96% | 87% to 99% |

## Failure types

| Failure type | act_cutlery_v1_100k | act_cutlery_v2_100k |
| --- | --- | --- |
| Never grasped the object | 4 | 0 |
| Other (see note) | 9 | 2 |
| **All failures** | 13 | 2 |

## Failure types by object

| Failure type | Object | act_cutlery_v1_100k | act_cutlery_v2_100k |
| --- | --- | --- | --- |
| Never grasped the object | fork | 4 | 0 |
| Other (see note) | knife | 5 | 1 |
| Other (see note) | fork | 4 | 1 |

## act_cutlery_v1_100k compared with act_cutlery_v2_100k, same episodes

| Outcome | Episodes | Episode numbers |
| --- | --- | --- |
| Succeeded in both | 36 |  |
| Fixed: failed in act_cutlery_v1_100k, succeeded in act_cutlery_v2_100k | 12 | 0, 11, 13, 14, 20, 21, 34, 36, 44, 46, 47, 49 |
| Broken: succeeded in act_cutlery_v1_100k, failed in act_cutlery_v2_100k | 1 | 15 |
| Failed in both | 1 |  |

Exact McNemar test: p = 0.003.
