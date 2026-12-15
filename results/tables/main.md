| role | status | model | n | n_success | S_confirmed [95% CI] | S_resolved [95% CI] | unresolved_rate | ckpt_step | cpu_class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zs_small | ok | Qwen/Qwen3-VL-2B-Instruct | 562 | 211 | 0.375 [0.332, 0.421] | 0.376 [0.333, 0.422] | 0.002 | — | AMD EPYC 7352 24-Core Processor |
| zs_large | ok | claude-sonnet-5-5 | 562 | 403 | 0.717 [0.675, 0.758] | 0.718 [0.676, 0.759] | 0.002 | — | AMD EPYC 7352 24-Core Processor |
| large_feedback | ok | — | 205 | 188 | 0.917 [0.876, 0.953] | 0.926 [0.887, 0.961] | 0.010 | — | AMD EPYC 7352 24-Core Processor |
| sft_main | ok | sft_main_merged | 562 | 368 | 0.655 [0.610, 0.698] | 0.656 [0.611, 0.699] | 0.002 | — | AMD EPYC 7352 24-Core Processor |
| grpo_main | ok | grpo_main_ckpt250_merged | 562 | 409 | 0.728 [0.685, 0.769] | 0.728 [0.685, 0.769] | 0.000 | 250 | AMD EPYC 7352 24-Core Processor |
| sft_blind | ok | sft_blind_merged | 562 | 291 | 0.518 [0.470, 0.565] | 0.519 [0.470, 0.566] | 0.002 | — | AMD EPYC 7352 24-Core Processor |
| sft_privileged | ok | sft_privileged_merged | 562 | 424 | 0.754 [0.718, 0.788] | 0.757 [0.721, 0.791] | 0.004 | — | AMD EPYC 7352 24-Core Processor |
