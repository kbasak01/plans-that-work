# Plans That Work

Plans That Work post-trains a small vision-language model, Qwen3-VL-2B-Instruct, to write object-level pick-and-place
plans for a Franka Panda arm. Training has two stages. Supervised fine-tuning (SFT) with low-rank adapters (LoRA)
comes first. Group Relative Policy Optimization (GRPO), a reinforcement-learning method, follows. Its reward comes from
a stateful MoveIt Task Constructor (MTC) verifier and a goal check. The benchmark is certified. Each feasible task has
a verified witness plan, and each impossible task has a reach or space certificate. On impossible tasks, the model
should refuse and give the reason.

![RViz replay of a verified plan](assets/demo.gif)

*RViz replay on MoveIt mock hardware of a verified 3-action plan for "Stack the blocks, largest at the bottom." The box
has to move first.*

## Results

Confirmed success (S_confirmed) is the share of the 562 feasible test tasks (199 unseen scenes) whose plan passes the
verifier and reaches the goal. Unresolved verifier outcomes count as failures. Brackets give the 95% confidence
interval (CI). The last column counts refusals of the 123 impossible test tasks.

| Model | Row | Input | S_confirmed [95% CI] | Impossible tasks refused |
| --- | --- | --- | --- | --- |
| Qwen3-VL-2B-Instruct, zero-shot | `zs_small` | main | 0.375 [0.332, 0.421] | 0 / 123 |
| Claude Sonnet 5.5, zero-shot | `zs_large` | main | 0.717 [0.675, 0.758] | 0 / 123 |
| SFT | `sft_main` | main | 0.655 [0.610, 0.698] | 54 / 123 |
| SFT+GRPO | `grpo_main` | main | 0.728 [0.685, 0.769] | 46 / 123 |
| SFT, no images | `sft_blind` | blind | 0.518 [0.470, 0.565] | 0 / 123 |
| SFT, exact poses | `sft_privileged` | privileged | 0.754 [0.718, 0.788] | 61 / 123 |

GRPO raises S_confirmed over SFT by +0.073 [+0.037, +0.109]; this is the main comparison. The gain is on the 220 tasks
with dependencies (d1-d2): +0.227 [+0.150, +0.306]. On the 342 tasks without dependencies (d0), the difference is
-0.026 [-0.054, 0.000]. SFT+GRPO refuses fewer impossible tasks than SFT (46 vs 54), and it refuses fewer feasible
tasks (3 vs 12). SFT+GRPO matches zero-shot Claude Sonnet 5.5 overall (+0.011 [-0.032, +0.053]) and scores higher on
d1-d2 tasks (+0.150 [+0.073, +0.229]). Claude Sonnet 5.5 gets the same prompt and images, the per-scene plan schema as
structured output, a 384-token output limit and thinking only between tool calls (none are used).

Intervals are 95% scene-clustered percentile bootstrap intervals (10,000 resamples). Differences are paired by task.
Intervals for comparisons other than the main one are unadjusted. They cover scene sampling, not seed variance.

On the held-out splits, neither GRPO-vs-SFT interval excludes zero:

- Held-out crowded scenes (88 feasible tasks): 0.523 vs 0.511 for SFT, a difference of +0.011 [-0.077, +0.096]. On
  the d0 tasks of this split, the difference is -0.095 [-0.186, -0.023].
- Held-out free-form instructions (89 feasible tasks): 0.629 vs 0.539, a difference of +0.090 [+0.000, +0.181]. The
  interval touches zero.

With verifier feedback and up to three revisions, Claude Sonnet 5.5 reaches 0.917 [0.876, 0.953]. This row ran on a
different set, a 250-task subset of the test split (205 feasible tasks). On that subset, its zero-shot success is
0.722.

![S_confirmed by difficulty](results/figures/s_confirmed_by_difficulty.svg)

*S_confirmed by difficulty on the test split, with 95% scene-clustered intervals. Legend keys are the rows of the
table above. `large_feedback` is the feedback loop on its 250-task subset.*

These results hold for the verifier's fixed placement policy, at the kinematic and static-placement level, for one
training seed. All metrics are in `results/metrics.json`, and all tables are in `results/tables/`. The results were
scored with verifier version `d56aa7a8af55`. The released verifier differs from it only in comments, but the version
is a hash of the verifier's configs and source files, so the released code reports a different one.

## Demo

The [web gallery](https://kbasak01.github.io/plans-that-work/) replays 34 test and held-out cases on a 3D Panda. Each
case shows the plans of SFT, SFT+GRPO and zero-shot Qwen3-VL-2B, with the verifier's verdict for each action.

To replay the RViz demo locally, install ROS 2 Jazzy and MoveIt 2 (see [Installation](#installation)):

```bash
scripts/demo/run_demo.sh                  # the verified witness plan
scripts/demo/run_demo.sh --plan model     # the SFT+GRPO plan for the same task (its second action is unresolved)
scripts/demo/run_demo.sh --speed 2 --hold -1
```

`--replan` re-verifies the plan on a one-worker pool before the replay. It also needs `.venv` and `make ros-build`.

## Method

- **Input and output.** The model gets an instruction, two rendered 512x512 views with id marks (user camera and
  top-down) and the object list. It outputs a JSON plan of move actions, each with an object and a destination, or a
  refusal with a reason.
- **Verifier.** It checks a plan one action at a time in the current scene: symbolic preconditions, finite placement
  and grasp candidates, a static grasp and collision filter, then MTC planning from home to home within a budget. Each
  action gets `PASS`, `CERTIFIED_FAIL` or `UNRESOLVED`. The goal is checked after the last action. MoveIt workers run
  in a pool behind a Unix socket.
- **Benchmark.** Scenes hold blocks, boxes, cups, plates, bowls, a tray and a laptop on a table. There are three task
  families: clear and place, stack, and nest. Reverse construction builds feasible tasks with a verified witness plan.
  Difficulty d0 has no dependency, d1 has one blocker that must move first, and d2 has interacting dependencies.
- **Splits.** Train, dev, test, held-out crowded scenes (9-10 objects) and held-out free-form instructions. The
  free-form instructions were written by a large language model and checked by a blinded parser that recovers the
  goal from the instruction; 104 of 105 pass, and one was approved by hand (`data/heldout_human_instructions.jsonl`).
- **Training.** SFT with LoRA trains on the shortest verified plans, certified refusals and repair examples. GRPO with
  LoRA then optimizes the reward in `configs/reward.yaml`. Unresolved verifier outcomes are masked out of the reward.
- **Input variants.** `main` uses two images and the object list, `blind` has no images, and `privileged` adds exact
  poses and sizes.

Coordinates are in the user's frame: x to the user's right, y away from the user, z up, meters, yaw in degrees.

## Repository layout

| Path | Contents |
| --- | --- |
| `ptw/core/` | Plan schema and parser, scene model, preconditions, goal predicates, candidates, reward |
| `ptw/verifier/` | Sequential verifier, worker pool, verdict cache, socket protocol, CLI |
| `ptw/backends/` | MoveIt client backend, and a geometric stub for tests |
| `ros_ws/` | ROS 2 package with the MoveIt / MTC worker |
| `ptw/gen/` | Scene sampling, reverse construction, certificates, labels, instructions |
| `ptw/render/` | Scene rendering (user and top-down views) |
| `ptw/repair/` | Repair examples for SFT |
| `ptw/train/` | Prompts, SFT, GRPO, LoRA merge |
| `ptw/eval/` | Model runners (vLLM, Anthropic API), scoring, feedback loop, failure taxonomy, statistics |
| `ptw/webdemo/` | Static web gallery and its data |
| `configs/` | Verifier, objects, reward, data generation, training and evaluation configs |
| `scripts/` | Dataset export and validation, SFT targets, tables, RViz demo, setup |
| `slurm/` | SLURM jobs for data generation, SFT, GRPO, evaluation and scoring |
| `container/` | Docker image for the jobs, and its Apptainer conversion |
| `results/` | Metrics, tables and figures |
| `data/` | Held-out free-form instructions |
| `assets/` | Demo GIF |

## Installation

Requirements: Ubuntu 24.04 (WSL2 works), Python 3.12. Training and vLLM inference need an NVIDIA GPU.

```bash
git clone https://github.com/kbasak01/plans-that-work.git
cd plans-that-work
make venv        # light env: core, renderer and figures, no GPU stack
make venv-ml     # or: the pinned ML stack (torch, vLLM, TRL, PEFT) in the same .venv
```

The MoveIt verifier runs in system Python with ROS 2 Jazzy, MoveIt 2 and MTC:

```bash
bash scripts/setup/install_ros_jazzy.sh   # needs sudo
make ros-build
```

Download the base model with `bash scripts/setup/download_models.sh [HF_HOME]`. Only the Claude baseline needs an API
key: export `ANTHROPIC_API_KEY` in the shell before a run, and keep it out of git.

For a cluster, `container/Dockerfile` holds the dependencies, and the jobs bind-mount the repository into the image.
`bash container/build_push.sh <registry/image:tag> [--push]` builds and checks the image.
`PTW_GROUP_DIR=<dir> bash container/pull_sif.sh <registry/image:tag>` pulls it as `$PTW_GROUP_DIR/sif/ptw.sif`.

## Usage

Model weights and the generated dataset are not distributed. The commands below rebuild them. Each module's
docstring and `--help` list all options.

The SLURM jobs read `PTW_GROUP_DIR`, a working directory with `data/`, `runs/`, `models/` and `sif/`. Add the
partition and account flags of your cluster, and adjust the GPU type in `--gres`.

```bash
export PTW_GROUP_DIR=/path/to/workdir G=/path/to/workdir   # the training configs read ${G}

# Verifier pool (keep it running)
python -m ptw.verifier.cli serve --workers 12 --socket /tmp/ptw.sock &

# Benchmark: generate (labels only), render, export, validate
python -m ptw.gen.run --split test --socket /tmp/ptw.sock --out $G/data/raw/test --no-render
python -m ptw.gen.render_split $G/data/raw/test --workers 16
python scripts/export_dataset.py --split test --src $G/data/raw/test --out $G/data
python scripts/validate_dataset.py $G/data --socket /tmp/ptw.sock
# Sharded on SLURM: sbatch --array=0-15 slurm/datagen_array.sbatch train 16,
#   then python -m ptw.gen.run merge --out $G/data/raw/train/merged $G/data/raw/train/shard_*
# heldout_human: export with --instructions data/heldout_human_instructions.jsonl

# SFT targets and repair examples
python scripts/build_short_targets.py --in $G/data/train.jsonl --out $G/data/sft/train_sft.jsonl \
    --socket /tmp/ptw.sock --report $G/data/sft/report.json
python -m ptw.repair.build run --tasks $G/data/train.jsonl --attempts $G/data/repair/attempts.jsonl \
    --socket /tmp/ptw.sock
python -m ptw.repair.build finalize --attempts $G/data/repair/attempts.jsonl --train-v1 $G/data/train.jsonl \
    --out $G/data/repair --path-root $G/data

# SFT, then merge the LoRA adapter (sft.sbatch does both)
python -m ptw.train.sft --config configs/train/sft_main.yaml --out $G/runs/sft_main
python -m ptw.train.merge --adapter $G/runs/sft_main/final --out $G/models/sft_main_merged
sbatch slurm/sft.sbatch configs/train/sft_main.yaml

# GRPO: the job serves vLLM on one GPU, trains on the other and runs the pool on its CPUs
sbatch slurm/grpo.sbatch configs/train/grpo_main.yaml
python -m ptw.train.grpo --config configs/train/grpo_main.yaml --phase 0 --socket /tmp/ptw.sock \
    --output-dir $G/runs/grpo_main                       # one phase by hand, with a vLLM server and a pool up
python -m ptw.train.merge --adapter $G/runs/grpo_main/checkpoint-250 --base $G/models/sft_main_merged \
    --out $G/models/grpo_main_merged

# Evaluation: predictions and scoring on test, heldout_large and heldout_human
sbatch slurm/eval.sbatch grpo_main_{split} $G/models/grpo_main_merged main
python -m ptw.eval.runners vllm --model $G/models/grpo_main_merged --tasks $G/data/test.jsonl \
    --row grpo_main_test --prompt-variant main
python -m ptw.eval.score --tasks $G/data/test.jsonl --predictions results/grpo_main_test/predictions.jsonl \
    --row grpo_main_test --backend moveit --socket /tmp/ptw.sock
python -m ptw.eval.runners anthropic --tasks test.local.jsonl --row zs_large_test \
    --model claude-sonnet-5-5 --mode batch                # image paths rewritten by scripts/stage_split.py
python -m ptw.eval.feedback subset --tasks $G/data/test.jsonl   # then: round --k 1..3, summarize

# Tables and figures (needs each row's rollouts.jsonl)
python scripts/eval/make_tables.py --rows configs/eval/rows.yaml --out results/metrics.json \
    --tables results/tables --figures results/figures

# Static web gallery
make webdemo-site OUT=_site && python3 -m http.server -d _site 8000
```

## License

The code is under the [MIT License](LICENSE). Third-party components keep their own licenses:

| Component | Location | License |
| --- | --- | --- |
| three.js 0.187.0 | `ptw/webdemo/static/vendor/three/` | MIT |
| urdf-loader 0.13.1 | `ptw/webdemo/static/vendor/urdf-loader/` | Apache-2.0 |
| Panda URDF and meshes (moveit_resources 3.1.0) | fetched by `scripts/webdemo/fetch_panda.sh` | Apache-2.0 |

Qwen3-VL-2B-Instruct is under its own license.

## Authors

Kumardip Basak and Anvesh Som. Course project for CMSC848K at the University of Maryland, Fall 2026.
