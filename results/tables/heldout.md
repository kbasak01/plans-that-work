| split | role | status | model | n | n_success | S_confirmed [95% CI] | S_resolved [95% CI] | unresolved_rate | ckpt_step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heldout_large | zs_small | ok | Qwen/Qwen3-VL-2B-Instruct | 88 | 23 | 0.261 [0.175, 0.354] | 0.264 [0.178, 0.356] | 0.011 | — |
| heldout_large | zs_large | ok | claude-sonnet-5-5 | 88 | 55 | 0.625 [0.512, 0.738] | 0.640 [0.527, 0.750] | 0.023 | — |
| heldout_large | large_feedback | pending | — | — | — | — | — | — | — |
| heldout_large | sft_main | ok | sft_main_merged | 88 | 45 | 0.511 [0.411, 0.617] | 0.517 [0.417, 0.622] | 0.011 | — |
| heldout_large | grpo_main | ok | grpo_main_ckpt250_merged | 88 | 46 | 0.523 [0.427, 0.617] | 0.535 [0.440, 0.628] | 0.023 | 250 |
| heldout_large | sft_blind | ok | sft_blind_merged | 88 | 31 | 0.352 [0.250, 0.459] | 0.356 [0.256, 0.462] | 0.011 | — |
| heldout_large | sft_privileged | ok | sft_privileged_merged | 88 | 54 | 0.614 [0.500, 0.725] | 0.635 [0.520, 0.750] | 0.034 | — |
| heldout_human | zs_small | ok | Qwen/Qwen3-VL-2B-Instruct | 89 | 31 | 0.348 [0.239, 0.466] | 0.348 [0.239, 0.466] | 0.000 | — |
| heldout_human | zs_large | ok | claude-sonnet-5-5 | 89 | 70 | 0.787 [0.702, 0.866] | 0.787 [0.702, 0.866] | 0.000 | — |
| heldout_human | large_feedback | pending | — | — | — | — | — | — | — |
| heldout_human | sft_main | ok | sft_main_merged | 89 | 48 | 0.539 [0.449, 0.637] | 0.545 [0.459, 0.640] | 0.011 | — |
| heldout_human | grpo_main | ok | grpo_main_ckpt250_merged | 89 | 56 | 0.629 [0.519, 0.731] | 0.644 [0.537, 0.744] | 0.022 | 250 |
| heldout_human | sft_blind | ok | sft_blind_merged | 89 | 50 | 0.562 [0.458, 0.671] | 0.562 [0.458, 0.671] | 0.000 | — |
| heldout_human | sft_privileged | ok | sft_privileged_merged | 89 | 59 | 0.663 [0.565, 0.765] | 0.663 [0.565, 0.765] | 0.000 | — |
