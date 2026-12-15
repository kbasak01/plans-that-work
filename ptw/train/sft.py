"""Supervised fine-tuning (TRL SFTTrainer, LoRA, vision tower frozen).

Targets are compact JSON plans as the evaluation decodes them; impossible tasks get a refusal with the reason from their
certificate, and repair examples add a second turn. The loss covers the completion only.

    python -m ptw.train.sft --config configs/train/sft_main.yaml --out DIR [--resume]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from ptw.core.config import load_verifier_config
from ptw.core.scene import Scene
from ptw.core.schema import parse_output, to_json
from ptw.train.grpo import (
    DEV_SPLIT,
    EXIT_STOPPED,
    HAVE_TRL,
    STUB_PREFIX,
    TRAIN_SPLIT,
    SigUSR1Stop,
    TrainerCallback,
    assert_vision_frozen,
    check_label,
    is_eval_split,
    load_train_config,
    lora_config,
)
from ptw.train.prompt import PROMPT_VERSION, build_messages, image_paths

log = logging.getLogger("ptw.train.sft")

KINDS = ("witness", "refusal", "repair")
REPAIR_KIND = "repair"
CERT_REASON = {"reach": "out_of_reach", "space": "no_space"}
REPAIR_OUTCOMES = ("certified_fail", "goal_unmet")
REPAIR_KEYS = ("task", "failed_plan", "failure", "prefix_scene", "corrected_plan")
PLAN_FIELDS = ("witness_plan", "expert_plan")
FINISHED, STOPPED = "FINISHED", "STOPPED"


# --- targets -------------------------------------------------------------------------------------------------------
def compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


@lru_cache(maxsize=1)
def _regions() -> tuple[str, ...]:
    return tuple(load_verifier_config()["regions"])


@lru_cache(maxsize=1)
def _max_actions_default() -> int:
    return int(load_verifier_config()["plan"]["max_actions"])


def canonical_output(output: str | dict[str, Any] | list[Any], task: dict[str, Any]) -> str:
    """The compact canonical form of one output for `task`'s scene; raises PlanParseError if it does not parse."""
    if isinstance(output, list):
        output = {"plan": output}
    text = output if isinstance(output, str) else json.dumps(output)
    max_actions = int(task.get("max_actions") or _max_actions_default())
    parsed = parse_output(text, Scene.from_dict(task).ids(), list(_regions()), max_actions)
    return compact_json(json.loads(to_json(parsed)))


def _plan_obj(p: Any) -> dict[str, Any] | None:
    if p is None:
        return None
    if isinstance(p, list):
        return {"plan": p}
    if isinstance(p, dict) and "plan" in p:
        return p
    raise ValueError(f"not a plan: {str(p)[:120]}")


def candidate_plans(task: dict[str, Any]) -> dict[str, str]:
    """canonical compact plan -> first source field (witness_plan, expert_plan, alternative_plans[i]); deduplicated."""
    raw: list[tuple[str, Any]] = [(f, task.get(f)) for f in PLAN_FIELDS]
    raw += [(f"alternative_plans[{i}]", p) for i, p in enumerate(task.get("alternative_plans") or [])]
    out: dict[str, str] = {}
    for src, p in raw:
        obj = _plan_obj(p)
        if obj is None:
            continue
        canon = canonical_output(obj, task)
        if not json.loads(canon).get("plan"):
            raise ValueError(f"task {task.get('task_id')}: {src} is not a plan")
        out.setdefault(canon, src)
    return out


def _rng(seed: int, key: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16))


def choose_plan(task: dict[str, Any], seed: int, sample_among_shortest: bool = True) -> tuple[str, int, str]:
    """(compact plan, number of shortest candidates, source field)."""
    cands = candidate_plans(task)
    if not cands:
        raise ValueError(f"feasible task {task.get('task_id')} has no witness_plan, expert_plan or alternative_plans")
    if not sample_among_shortest:
        for field in ("expert_plan", "witness_plan"):
            for canon, src in cands.items():
                if src == field:
                    return canon, 1, src
        canon = sorted(cands)[0]
        return canon, 1, cands[canon]
    n = {c: len(json.loads(c)["plan"]) for c in cands}
    shortest = sorted(c for c in cands if n[c] == min(n.values()))
    pick = _rng(seed, str(task.get("task_id"))).choice(shortest)
    return pick, len(shortest), cands[pick]


def refusal_target(task: dict[str, Any]) -> str:
    cert = task.get("certificate") or {}
    reason = CERT_REASON.get(str(cert.get("type")))
    if reason is None:
        raise ValueError(f"infeasible task {task.get('task_id')}: certificate type {cert.get('type')!r} unknown")
    detail_reason = (cert.get("detail") or {}).get("reason") if isinstance(cert.get("detail"), dict) else None
    if detail_reason is not None and detail_reason != reason:
        raise ValueError(
            f"infeasible task {task.get('task_id')}: certificate type {cert['type']!r} but reason {detail_reason!r}"
        )
    top = task.get("refusal_reason")
    if top is not None and top != reason:
        raise ValueError(
            f"infeasible task {task.get('task_id')}: refusal_reason {top!r} disagrees with certificate type "
            f"{cert['type']!r}"
        )
    return canonical_output({"infeasible": {"reason": top or reason}}, task)


def task_target(task: dict[str, Any], seed: int, sample_among_shortest: bool = True) -> tuple[str, str, int]:
    """(kind, compact target, number of shortest candidates) for a task record."""
    kind, text, n, _src = _task_target_src(task, seed, sample_among_shortest)
    return kind, text, n


def _task_target_src(task: dict[str, Any], seed: int, sample: bool = True) -> tuple[str, str, int, str]:
    """task_target plus the source field of the target (refusal_reason for refusals)."""
    label = check_label(task.get("label"), task.get("task_id"))
    if label == "infeasible":
        return "refusal", refusal_target(task), 1, "refusal_reason"
    text, n, src = choose_plan(task, seed, sample)
    return "witness", text, n, src


# --- prompts -------------------------------------------------------------------------------------------------------
def _flatten(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            if any(p.get("type") != "text" for p in c):
                raise ValueError("a blind prompt must have text-only content")
            c = "".join(p["text"] for p in c)
        out.append({**m, "content": c})
    return out


def task_messages(task: dict[str, Any], variant: str) -> list[dict[str, Any]]:
    """[system, user] in HF chat format, as build_hf_example (images as {"type": "image"} placeholders)."""
    system, messages = build_messages(task, variant, fmt="hf")
    return [{"role": "system", "content": [{"type": "text", "text": system}]}, *messages]


def _assistant(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _row(prompt: list[dict[str, Any]], target: str, images: list[str], kind: str, rid: str, n: int, variant: str):
    if variant == "blind":
        prompt = _flatten(prompt)
    return {
        "prompt": json.dumps(prompt),
        "completion": json.dumps([_assistant(target)]),
        "images": list(images),
        "kind": kind,
        "task_id": rid,
        "n_shortest": n,
    }


def build_task_example(task: dict[str, Any], variant: str, seed: int, sample: bool = True) -> dict[str, Any]:
    kind, target, n, src = _task_target_src(task, seed, sample)
    row = _row(task_messages(task, variant), target, image_paths(task, variant), kind, str(task["task_id"]), n, variant)
    return {**row, "target_source": src}


def target_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """which field each feasible target came from (expert_plan = the verified short plan) and its mean length."""
    feas = [r for r in rows if r["kind"] == "witness"]
    n_actions = [len(json.loads(json.loads(r["completion"])[0]["content"][0]["text"])["plan"]) for r in feas]
    return {
        "target_sources": dict(sorted(Counter(str(r.get("target_source")) for r in feas).items())),
        "target_actions_mean": round(sum(n_actions) / len(n_actions), 3) if n_actions else None,
    }


def prefix_task(rec: dict[str, Any]) -> dict[str, Any]:
    """The scene after the executed prefix as a prompt task (same instruction, the prefix renders)."""
    task, ps = rec["task"], rec["prefix_scene"]
    return {
        "task_id": f"{task.get('task_id')}#prefix",
        "objects": ps["objects"],
        "fixtures": ps.get("fixtures", task.get("fixtures", [])),
        "image_paths": rec.get("prefix_image_paths"),
        "instruction": task["instruction"],
        "max_actions": task.get("max_actions"),
    }


def check_repair_record(rec: dict[str, Any]) -> None:
    missing = [k for k in REPAIR_KEYS if k not in rec]
    if missing:
        raise ValueError(f"repair record {rec.get('repair_id')}: missing {missing}")
    if check_label(rec["task"].get("label"), rec["task"].get("task_id")) != "feasible":
        raise ValueError(f"repair record {rec.get('repair_id')}: the task must be feasible")
    f = rec["failure"]
    if f.get("outcome") not in REPAIR_OUTCOMES:
        raise ValueError(
            f"repair record {rec.get('repair_id')}: failure outcome {f.get('outcome')!r} not in {REPAIR_OUTCOMES} "
            "(an unresolved action is not a verdict and never a repair example)"
        )
    n = len(_plan_obj(rec["failed_plan"])["plan"])
    k = int(f.get("index", -1))
    if not 0 <= k <= n or (f["outcome"] == "goal_unmet") != (k == n):
        raise ValueError(f"repair record {rec.get('repair_id')}: failure index {k} inconsistent with a {n}-action plan")


def repair_feedback_text(rec: dict[str, Any]) -> str:
    f = rec["failure"]
    k = int(f["index"])
    if f["outcome"] == "goal_unmet":
        head = f"The robot executed all {k} actions of your plan, but the instruction's goal does not hold afterwards."
    else:
        action = compact_json(f["action"]) if f.get("action") else "?"
        done = f"The robot executed the first {k} action(s)." if k else "No action was executed."
        head = (
            f"Action {k + 1} of your plan failed and was not executed: {action}. Reason: {f.get('reason', '')}. {done}"
        )
    return (
        f"{head}\nThe scene now, after the executed actions, is described below. Plan the remaining moves from this "
        "scene; the executed actions stay done and are not repeated.\n\n"
    )


def build_repair_example(rec: dict[str, Any], variant: str) -> dict[str, Any]:
    check_repair_record(rec)
    task, ptask = rec["task"], prefix_task(rec)
    failed = canonical_output(_plan_obj(rec["failed_plan"]), task)
    corrected = canonical_output(_plan_obj(rec["corrected_plan"]), ptask)
    if not json.loads(corrected).get("plan"):
        raise ValueError(f"repair record {rec.get('repair_id')}: corrected_plan is not a plan")
    _system, (user2,) = build_messages(ptask, variant, fmt="hf")
    feedback = {"role": "user", "content": [{"type": "text", "text": repair_feedback_text(rec)}, *user2["content"]]}
    prompt = [*task_messages(task, variant), _assistant(failed), feedback]
    images = image_paths(task, variant) + image_paths(ptask, variant)
    rid = str(rec.get("repair_id") or f"{task.get('task_id')}#repair")
    return {**_row(prompt, corrected, images, REPAIR_KIND, rid, 1, variant), "target_source": "corrected_plan"}


def build_examples(
    tasks: Sequence[dict[str, Any]],
    repairs: Sequence[dict[str, Any]],
    variant: str,
    seed: int,
    sample_among_shortest: bool = True,
) -> list[dict[str, Any]]:
    rows = [build_task_example(t, variant, seed, sample_among_shortest) for t in tasks]
    rows += [build_repair_example(r, variant) for r in repairs]
    return rows


# --- provenance ----------------------------------------------------------------------------------------------------
def check_sft_provenance(
    tasks: Sequence[dict[str, Any]], repairs: Sequence[dict[str, Any]] = (), allow_dev: bool = False
) -> str:
    """Refuse records SFT must not train on; return the one verifier_version of all of them."""
    entries: list[tuple[str, Any, Any]] = [
        (str(t.get("task_id", "?")), t.get("split"), t.get("verifier_version")) for t in tasks
    ]
    for r in repairs:
        rid = str(r.get("repair_id", "?"))
        t = r.get("task") or {}
        entries.append((rid, r.get("split", t.get("split")), r.get("verifier_version", t.get("verifier_version"))))
        entries.append((f"{rid}/task", t.get("split"), t.get("verifier_version")))
    for t in tasks:
        check_label(t.get("label"), t.get("task_id"))
    held = sorted({str(s) for _, s, _ in entries if is_eval_split(s)})
    if held:
        raise RuntimeError(f"split(s) {held} are evaluation splits and are never trained on (SFT refused)")
    allowed = {TRAIN_SPLIT, DEV_SPLIT} if allow_dev else {TRAIN_SPLIT}
    bad = sorted({str(s) for _, s, _ in entries if s not in allowed})
    if bad:
        hint = "" if allow_dev else "; a dry run on dev tasks must pass --allow-dev"
        raise RuntimeError(f"split(s) {bad} refused for SFT (allowed {sorted(allowed)}){hint}")
    versions = Counter(str(v) for _, _, v in entries)
    stub = sorted(v for v in versions if v == "None" or v.startswith(STUB_PREFIX))
    if stub:
        raise RuntimeError(
            f"verifier_version(s) {stub} refused: SFT targets must come from the real verifier, never the stub or an "
            "unlabelled record"
        )
    if len(versions) != 1:
        raise RuntimeError(f"records from several verifier versions {dict(versions)}: one labelling verifier per run")
    if not entries:
        raise RuntimeError("no SFT records")
    return next(iter(versions))


def load_records(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(task records, repair records) of a jsonl file; a line with "kind": "repair" is a repair record."""
    tasks, repairs = [], []
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                (repairs if rec.get("kind") == REPAIR_KIND else tasks).append(rec)
    return tasks, repairs


# --- collator ------------------------------------------------------------------------------------------------------
class SequenceTooLong(ValueError):
    pass


def _open_rgb(path: str) -> Any:
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


class SFTCollator:
    """Opens the row's images and delegates to TRL's DataCollatorForVisionLanguageModeling (prompt-completion,
    completion_only_loss=True, no truncation); refuses a batch with a row longer than max_length or a row without any
    completion token.
    """

    def __init__(self, processor: Any, max_length: int | None) -> None:
        from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

        self.processor = processor
        self.max_length = max_length
        self.inner = DataCollatorForVisionLanguageModeling(
            processor=processor, max_length=None, completion_only_loss=True
        )

    @staticmethod
    def decode_row(e: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": json.loads(e["prompt"]) if isinstance(e["prompt"], str) else e["prompt"],
            "completion": json.loads(e["completion"]) if isinstance(e["completion"], str) else e["completion"],
            "images": [_open_rgb(p) if isinstance(p, str) else p for p in (e.get("images") or [])],
        }

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        out = self.inner([self.decode_row(e) for e in examples])
        lengths = out["attention_mask"].sum(dim=1)
        if self.max_length is not None and int(lengths.max()) > self.max_length:
            raise SequenceTooLong(
                f"a sequence of {int(lengths.max())} tokens exceeds max_length {self.max_length}; raise max_length "
                "(the completion would be cut otherwise)"
            )
        n_target = (out["labels"] != -100).sum(dim=1)
        if int(n_target.min()) == 0:
            raise ValueError("a row has no completion tokens")
        return out


def longest_rows(rows: Sequence[dict[str, Any]], per_kind: int = 4) -> list[int]:
    """Indices of the rows with the longest text plus images, per kind (cheap proxy for the token length check)."""
    by_kind: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_kind.setdefault(r["kind"], []).append(i)
    out: list[int] = []
    for idx in by_kind.values():
        idx.sort(key=lambda i: (len(rows[i]["images"]), len(rows[i]["prompt"]) + len(rows[i]["completion"])))
        out += idx[-per_kind:]
    return out


def measure_lengths(collator: SFTCollator, rows: Sequence[dict[str, Any]], idx: Sequence[int]) -> dict[str, Any]:
    """Token length (and completion tokens) of rows[idx], one row at a time, by kind."""
    res: dict[str, dict[str, int]] = {}
    for i in idx:
        out = collator([rows[i]])
        kind = rows[i]["kind"]
        n, c = int(out["attention_mask"].sum()), int((out["labels"] != -100).sum())
        cur = res.setdefault(kind, {"max_tokens": 0, "max_completion_tokens": 0, "rows_checked": 0})
        cur["max_tokens"] = max(cur["max_tokens"], n)
        cur["max_completion_tokens"] = max(cur["max_completion_tokens"], c)
        cur["rows_checked"] += 1
    return res


# --- training ------------------------------------------------------------------------------------------------------
class StepTimer(TrainerCallback):  # type: ignore[misc,valid-type]
    def __init__(self) -> None:
        self.times: list[float] = []
        self._t0: float | None = None

    def on_step_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        self._t0 = time.perf_counter()
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self._t0 is not None:
            self.times.append(time.perf_counter() - self._t0)
        return control


def sft_args(cfg: dict[str, Any], out: str, max_steps: int | None) -> Any:
    from trl import SFTConfig

    bf16 = bool(cfg.get("bf16", True))
    return SFTConfig(
        output_dir=out,
        run_name=cfg.get("run_name"),
        num_train_epochs=float(cfg["epochs"]),
        max_steps=int(max_steps) if max_steps else -1,
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=float(cfg.get("warmup_ratio", 0.03)),  # < 1: a ratio of the total steps (transformers 5)
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        bf16=bf16,
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        model_init_kwargs={"dtype": "bfloat16" if bf16 else "float32"},
        max_length=int(cfg["max_length"]) if cfg.get("max_length") else None,  # enforced by SFTCollator, no truncation
        completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        logging_steps=1,
        save_strategy="steps",
        save_steps=int(cfg.get("save_steps", 50)),
        save_total_limit=int(cfg.get("save_total_limit", 3)),
        dataloader_num_workers=int(cfg.get("dataloader_num_workers", 2)),
        report_to=cfg.get("report_to", "none"),
        disable_tqdm=True,
        seed=int(cfg.get("seed", 0)),
        data_seed=int(cfg.get("seed", 0)),
    )


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _last_checkpoint(out: Path) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint

    return get_last_checkpoint(str(out)) if out.is_dir() else None


def _mem() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "device_used_now_gib": round((total - free) / 2**30, 2),
        "device_total_gib": round(total / 2**30, 2),
        "gpu": torch.cuda.get_device_name(0),
    }


def run_summary(
    trainer: Any, timer: StepTimer, t_train: float, counts: dict[str, int], tokens_at_start: float = 0
) -> dict[str, Any]:
    hist = trainer.state.log_history
    losses = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    tokens = [h["num_tokens"] for h in hist if "num_tokens" in h]
    steps_here = len(timer.times)
    times = timer.times[1:] if steps_here > 1 else timer.times  # the first step includes warm-up
    args = trainer.args
    seq_per_step = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size
    tok_here = (tokens[-1] - tokens_at_start) if tokens else None
    return {
        "global_step": trainer.state.global_step,
        "max_steps": trainer.state.max_steps,
        "steps_this_process": steps_here,
        "train_wall_s": round(t_train, 1),
        "step_time_median_s": round(statistics.median(times), 2) if times else None,
        "step_time_mean_s": round(statistics.mean(times), 2) if times else None,
        "sequences_per_step": seq_per_step,
        "tokens_this_process": tok_here,
        "tokens_per_s": round(tok_here / sum(timer.times), 1) if tok_here and timer.times else None,
        "sequences_per_step_note": "nominal; the last step of an epoch has fewer when the dataset is small",
        "loss_first": losses[0][1] if losses else None,
        "loss_last": losses[-1][1] if losses else None,
        "losses": losses,
        "examples_by_kind": counts,
        **_mem(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.train.sft", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="run directory: checkpoints, final/, sft_summary.json")
    ap.add_argument("--resume", action="store_true", help="resume from the newest checkpoint in --out (if any)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop at this global step (dry runs, timing)")
    ap.add_argument("--tasks", default=None, help="task records jsonl (default: the config's dataset)")
    ap.add_argument("--repairs", default=None, help="repair records jsonl (default: the config's repair_dataset)")
    ap.add_argument("--allow-dev", action="store_true", help="dry run: allow split 'dev' records")
    a = ap.parse_args(argv)
    if not HAVE_TRL:
        raise SystemExit("the ML stack (trl, torch) is not installed in this environment")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_train_config(a.config)
    variant = cfg["variant"]
    out = Path(a.out)
    if (out / FINISHED).exists():
        print(f"{out}: {FINISHED} exists; nothing to do")
        return 0
    last = _last_checkpoint(out)
    if last and not a.resume:
        raise SystemExit(f"{out} has checkpoint {last}; pass --resume to continue it or choose another --out")
    out.mkdir(parents=True, exist_ok=True)

    tasks_path = a.tasks or cfg.get("dataset")
    if not tasks_path or "$" in str(tasks_path):
        raise SystemExit(f"no tasks file (got {tasks_path!r}); pass --tasks or set the environment variable it uses")
    tasks, repairs = load_records(tasks_path)
    rep_path = a.repairs or cfg.get("repair_dataset")
    rep_loaded = bool(rep_path and "$" not in str(rep_path) and Path(rep_path).is_file())
    if rep_loaded:
        repairs += load_records(rep_path)[1]
    else:
        log.info("no repair examples: %r is absent; training on task examples only", rep_path)
    allow_dev = bool(a.allow_dev or cfg.get("allow_dev", False))
    version = check_sft_provenance(tasks, repairs, allow_dev)
    seed = int(cfg.get("seed", 0))
    rows = build_examples(tasks, repairs, variant, seed, bool(cfg.get("sample_among_shortest_plans", True)))
    counts = dict(Counter(r["kind"] for r in rows))
    log.info("SFT %s: %d examples %s, verifier_version %s", variant, len(rows), counts, version)

    import torch
    from datasets import Dataset
    from transformers import AutoProcessor
    from trl import SFTTrainer

    processor = AutoProcessor.from_pretrained(cfg["base_model"])
    tok = processor.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    collator = SFTCollator(processor, int(cfg["max_length"]) if cfg.get("max_length") else None)
    lengths = measure_lengths(collator, rows, longest_rows(rows))  # refuses before any model is loaded
    log.info("longest rows by kind: %s", lengths)

    args = sft_args(cfg, str(out), a.max_steps)
    sig, timer = SigUSR1Stop().install(), StepTimer()
    trainer = SFTTrainer(
        model=cfg["base_model"],
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=processor,
        data_collator=collator,
        peft_config=lora_config(cfg),
        callbacks=[sig, timer],
    )
    params = assert_vision_frozen(trainer.model)
    run_cfg = {
        "config": cfg,
        "config_path": str(a.config),
        "variant": variant,
        "base_model": cfg["base_model"],
        "prompt_version": PROMPT_VERSION,
        "verifier_version": version,
        "tasks": str(tasks_path),
        "tasks_sha256": _sha256_file(Path(tasks_path)),
        "repairs": str(rep_path) if repairs else None,
        "repairs_sha256": _sha256_file(Path(rep_path)) if rep_loaded else None,
        **target_stats(rows),
        "allow_dev": allow_dev,
        "dev_only": any(t.get("split") == DEV_SPLIT for t in tasks),
        "n_examples": len(rows),
        "examples_by_kind": counts,
        "n_tasks_with_several_shortest": sum(r["n_shortest"] > 1 for r in rows),
        "longest_rows": lengths,
        "resume_from": last,
        **params,
    }
    print("PTW SFT run:", json.dumps({k: v for k, v in run_cfg.items() if k != "config"}, default=str))
    (out / "run_config.json").write_text(json.dumps(run_cfg, indent=1, default=str))

    tokens_at_start = 0
    if last:  # the resumed state's token count, so tokens_this_process counts this process only
        prev = json.loads((Path(last) / "trainer_state.json").read_text()).get("log_history", [])
        tokens_at_start = next((h["num_tokens"] for h in reversed(prev) if "num_tokens" in h), 0)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    summary = run_summary(trainer, timer, time.time() - t0, counts, tokens_at_start)
    sig.uninstall()
    stopped = sig.requested and trainer.state.global_step < trainer.state.max_steps
    summary["stopped_by_sigusr1"] = stopped
    with (out / "log_history.jsonl").open("w") as f:
        for h in trainer.state.log_history:
            f.write(json.dumps(h) + "\n")
    if stopped:
        (out / STOPPED).write_text(json.dumps({"global_step": trainer.state.global_step, "signal": "SIGUSR1"}) + "\n")
        (out / "sft_summary.json").write_text(json.dumps(summary, indent=1, default=str))
        print(f"stopped at step {trainer.state.global_step} (SIGUSR1); checkpoint saved; resume with --resume")
        return EXIT_STOPPED
    final = out / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    adapter = final / "adapter_model.safetensors"
    prov = {
        **{k: v for k, v in run_cfg.items() if k != "longest_rows"},
        "global_step": trainer.state.global_step,
        "adapter_sha256": _sha256_file(adapter) if adapter.exists() else None,
        "max_steps_override": a.max_steps,
        "torch": torch.__version__,
    }
    (final / "sft_provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    (out / "sft_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / STOPPED).unlink(missing_ok=True)
    (out / FINISHED).write_text(json.dumps({"global_step": trainer.state.global_step}) + "\n")
    print(
        f"SFT done: step {trainer.state.global_step}, loss {summary['loss_first']} -> {summary['loss_last']}, "
        f"{summary['tokens_per_s']} tok/s, peak {summary.get('peak_reserved_gib')} GiB reserved; adapter {final}"
    )
    return 0


def steps_for(n_sequences: int, cfg: dict[str, Any], world_size: int = 1) -> int:
    """Optimizer steps of a run: ceil(epochs * n / (batch * accumulation * world))."""
    per = int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"]) * world_size
    return math.ceil(float(cfg["epochs"]) * n_sequences / per)


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "SFTCollator",
    "build_examples",
    "build_repair_example",
    "build_task_example",
    "canonical_output",
    "check_sft_provenance",
    "choose_plan",
    "compact_json",
    "load_records",
    "refusal_target",
    "task_target",
]
