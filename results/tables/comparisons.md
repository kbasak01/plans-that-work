| id | priority | split | stratum | metric | contrast | diff [95% CI] | p_le_0 | n_tasks | n_scenes | cpu_class | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grpo_vs_sft | primary | test | overall | S_confirmed | grpo_main - sft_main | +0.073 [+0.037, +0.109] | 0.000 | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | d1_d2 | S_confirmed | grpo_main - sft_main | +0.227 [+0.150, +0.306] | 0.000 | 220 | 137 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | d0 | S_confirmed | grpo_main - sft_main | -0.026 [-0.054, +0.000] | 0.978 | 342 | 183 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | d1 | S_confirmed | grpo_main - sft_main | +0.219 [+0.107, +0.328] | <0.001 | 128 | 102 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | d2 | S_confirmed | grpo_main - sft_main | +0.239 [+0.135, +0.347] | 0.000 | 92 | 76 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | dependency:blocked_grasp | S_confirmed | grpo_main - sft_main | +0.450 [+0.250, +0.650] | 0.000 | 20 | 20 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | dependency:covered | S_confirmed | grpo_main - sft_main | +0.273 [+0.176, +0.369] | 0.000 | 128 | 92 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | dependency:nesting_order | S_confirmed | grpo_main - sft_main | +0.000 [+0.000, +0.000] | 1.000 | 1 | 1 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | dependency:none | S_confirmed | grpo_main - sft_main | -0.026 [-0.054, +0.000] | 0.978 | 342 | 183 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | dependency:occupied_region | S_confirmed | grpo_main - sft_main | +0.132 [+0.030, +0.233] | 0.009 | 129 | 97 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_by_difficulty | secondary | test | dependency:other:no_ik_place | S_confirmed | grpo_main - sft_main | +1.000 [+1.000, +1.000] | 0.000 | 2 | 2 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | overall | S_confirmed | grpo_main - sft_main | +0.011 [-0.077, +0.096] | 0.446 | 88 | 33 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | d1_d2 | S_confirmed | grpo_main - sft_main | +0.109 [-0.025, +0.229] | 0.078 | 46 | 27 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | d0 | S_confirmed | grpo_main - sft_main | -0.095 [-0.186, -0.023] | 1.000 | 42 | 25 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | d1 | S_confirmed | grpo_main - sft_main | +0.077 [-0.115, +0.240] | 0.265 | 26 | 17 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | d2 | S_confirmed | grpo_main - sft_main | +0.150 [-0.053, +0.368] | 0.116 | 20 | 17 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | dependency:blocked_grasp | S_confirmed | grpo_main - sft_main | +0.286 [+0.000, +0.571] | 0.083 | 7 | 6 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | dependency:covered | S_confirmed | grpo_main - sft_main | +0.150 [-0.053, +0.353] | 0.114 | 20 | 16 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | dependency:none | S_confirmed | grpo_main - sft_main | -0.095 [-0.186, -0.023] | 1.000 | 42 | 25 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_large | dependency:occupied_region | S_confirmed | grpo_main - sft_main | +0.091 [-0.100, +0.241] | 0.195 | 33 | 22 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | overall | S_confirmed | grpo_main - sft_main | +0.090 [+0.000, +0.181] | 0.038 | 89 | 34 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | d1_d2 | S_confirmed | grpo_main - sft_main | +0.286 [+0.107, +0.483] | <0.001 | 28 | 18 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | d0 | S_confirmed | grpo_main - sft_main | +0.000 [-0.081, +0.076] | 0.585 | 61 | 33 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | d1 | S_confirmed | grpo_main - sft_main | +0.300 [+0.100, +0.524] | 0.002 | 20 | 15 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | d2 | S_confirmed | grpo_main - sft_main | +0.250 [+0.000, +0.625] | 0.096 | 8 | 8 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | dependency:blocked_grasp | S_confirmed | grpo_main - sft_main | +0.143 [+0.000, +0.500] | 0.334 | 7 | 6 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | dependency:covered | S_confirmed | grpo_main - sft_main | +0.417 [+0.091, +0.714] | 0.006 | 12 | 11 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | dependency:none | S_confirmed | grpo_main - sft_main | +0.000 [-0.081, +0.076] | 0.585 | 61 | 33 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_heldout | secondary | heldout_human | dependency:occupied_region | S_confirmed | grpo_main - sft_main | +0.286 [+0.071, +0.533] | 0.007 | 14 | 12 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_sft_executability | secondary | test | overall | executability_failure | sft_main - grpo_main | +0.062 [+0.025, +0.100] | <0.001 | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_zs_large | context | test | overall | S_confirmed | grpo_main - zs_large | +0.011 [-0.032, +0.053] | 0.325 | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
| grpo_vs_zs_large | context | test | d1_d2 | S_confirmed | grpo_main - zs_large | +0.150 [+0.073, +0.229] | <0.001 | 220 | 137 | AMD EPYC 7352 24-Core Processor | ok |
| privileged_vs_main | secondary | test | overall | S_confirmed | sft_privileged - sft_main | +0.100 [+0.061, +0.140] | 0.000 | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
| privileged_vs_main | secondary | test | d0 | S_confirmed | sft_privileged - sft_main | +0.056 [+0.022, +0.093] | 0.001 | 342 | 183 | AMD EPYC 7352 24-Core Processor | ok |
| privileged_vs_main | secondary | test | d1 | S_confirmed | sft_privileged - sft_main | +0.203 [+0.118, +0.287] | 0.000 | 128 | 102 | AMD EPYC 7352 24-Core Processor | ok |
| privileged_vs_main | secondary | test | d2 | S_confirmed | sft_privileged - sft_main | +0.120 [+0.000, +0.237] | 0.029 | 92 | 76 | AMD EPYC 7352 24-Core Processor | ok |
| main_vs_blind | secondary | test | overall | S_confirmed | sft_main - sft_blind | +0.137 [+0.095, +0.178] | 0.000 | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
| main_vs_blind | secondary | test | d0 | S_confirmed | sft_main - sft_blind | +0.029 [-0.012, +0.072] | 0.094 | 342 | 183 | AMD EPYC 7352 24-Core Processor | ok |
| main_vs_blind | secondary | test | d1 | S_confirmed | sft_main - sft_blind | +0.328 [+0.233, +0.424] | 0.000 | 128 | 102 | AMD EPYC 7352 24-Core Processor | ok |
| main_vs_blind | secondary | test | d2 | S_confirmed | sft_main - sft_blind | +0.272 [+0.186, +0.363] | 0.000 | 92 | 76 | AMD EPYC 7352 24-Core Processor | ok |
| zs_small_d0_vs_d1_d2 | descriptive | test | d0_vs_d1_d2 | S_confirmed | zs_small: d0 - d1_d2 | +0.617 [+0.565, +0.670] | — | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
| zs_large_d0_vs_d1_d2 | descriptive | test | d0_vs_d1_d2 | S_confirmed | zs_large: d0 - d1_d2 | +0.521 [+0.447, +0.596] | — | 562 | 199 | AMD EPYC 7352 24-Core Processor | ok |
