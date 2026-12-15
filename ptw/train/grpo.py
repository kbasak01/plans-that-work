"""GRPO on the verifier reward (TRL GRPOTrainer with a vLLM server, LoRA).

Each completion is verified on the MoveIt pool and scored with the reward config. Samples with an unresolved verdict on
a feasible task get no reward and are masked out of the group advantage. Training runs in phases of increasing
difficulty and resumes from the newest checkpoint.

    python -m ptw.train.grpo --config configs/train/grpo_main.yaml --phase K --output-dir DIR [--socket PATH]
    python -m ptw.train.grpo --config configs/train/grpo_main.yaml --output-dir DIR --plan
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import queue
import random
import signal
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from ptw.core.config import ROOT, load_reward_config, load_yaml
from ptw.core.reward import RolloutSummary, group_advantages, reward_for_rollout
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import PlanParseError, extract_json, parse_output, to_json
from ptw.verifier.protocol import BackendTimeout, FeasibilityBackend, Rollout, WorkerDied
from ptw.verifier.sequential import MemoryCache, VerdictStore, verify_text

try:  # the training stack; absent in the light dev env (requirements/dev.txt), where only the pure parts import
    import torch
    from accelerate.utils import gather_object
    from transformers import Trainer, TrainerCallback
    from trl import GRPOTrainer
    from trl.trainer.utils import RepeatSampler

    HAVE_TRL = True
except ImportError:  # pragma: no cover - exercised only without the ML stack
    torch = None  # type: ignore[assignment]
    TrainerCallback = object  # type: ignore[assignment,misc]
    Trainer = object  # type: ignore[assignment,misc]
    GRPOTrainer = object  # type: ignore[assignment,misc]
    RepeatSampler = object  # type: ignore[assignment,misc]
    HAVE_TRL = False

    def gather_object(x: Any) -> Any:  # type: ignore[misc]
        return x


log = logging.getLogger("ptw.train.grpo")

LABELS = ("feasible", "infeasible")
STUB_PREFIX = "stub-"
TASK_KEYS = ("task_id", "scene_id", "split", "objects", "fixtures", "goal", "label", "max_actions", "verifier_version")
TRAIN_SPLIT, DEV_SPLIT = "train", "dev"
EXIT_STOPPED = 75
EXIT_POOL_FAILED = 69
DEFAULT_POOL_FAIL_STEPS = 3
LOSS_NOTE = (
    "loss_type grpo: per-row masked token mean, averaged over all rows of the micro-batch; masked samples and "
    "discarded groups contribute 0, so the kept rows' gradient is scaled by the kept share of the micro-batch"
)
PARSE_FAIL_KEY = "<unparseable>"
REFUSAL_KEY = "<infeasible>"
LORA_TARGETS = {
    # LM attention + MLP projections only; the negative lookahead keeps any vision module out even if it reuses names.
    "language_model_attention_and_mlp": r"^(?!.*(visual|vision)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
}
VISION_MARKERS = ("visual", "vision_tower", "vision_model", "vision_encoder")


# --- verifier adapters ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Verdict:
    """What the reward needs from one rollout, from either a Rollout object or a pool rollout JSON."""

    parse_ok: bool
    refused: bool = False
    unresolved: bool = False
    success: bool = False
    phi0: float = 0.0
    phi_exec: float = 0.0
    error: str | None = None  # the pool could not verify this output (not a verdict): the sample is masked

    @classmethod
    def from_rollout(cls, r: Rollout) -> Verdict:
        return cls(r.parse_ok, r.refused, r.unresolved, r.success, float(r.phi0), float(r.phi_exec))

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Verdict:
        if d.get("ok") is False or "parse_ok" not in d:
            return cls(parse_ok=True, error=str(d.get("error", "verify_group slot without a rollout")))
        actions = d.get("actions") or []
        unresolved = bool(d.get("unresolved")) or any(a.get("outcome") == "unresolved" for a in actions)
        success = (
            bool(d["parse_ok"])
            and not bool(d.get("refused"))
            and bool(d.get("goal_met"))
            and all(a.get("outcome") == "pass" for a in actions)
        )
        return cls(
            bool(d["parse_ok"]),
            bool(d.get("refused")),
            unresolved,
            success,
            float(d.get("phi0", 0.0)),
            float(d.get("phi_exec", 0.0)),
        )


class GroupVerifier(Protocol):
    def version(self) -> str: ...

    def verify_group(self, task: dict[str, Any], texts: list[str]) -> list[Verdict]: ...


class SequentialVerifier:
    """verify_text per completion against any FeasibilityBackend (StubBackend for dev, or one MoveIt worker)."""

    def __init__(
        self,
        backend: FeasibilityBackend,
        catalog: Catalog,
        cfg: dict[str, Any] | None = None,
        cache: VerdictStore | None = None,
    ) -> None:
        self.backend = backend
        self.catalog = catalog
        self.cfg = catalog.vcfg if cfg is None else cfg
        self.cache = MemoryCache() if cache is None else cache
        self._lock = threading.Lock()

    def version(self) -> str:
        return self.backend.version()

    def verify_group(self, task: dict[str, Any], texts: list[str]) -> list[Verdict]:
        scene = Scene.from_dict(task)
        out = []
        with self._lock:
            for text in texts:
                r = verify_text(
                    text, scene, task["goal"], self.backend, self.catalog, self.cfg, self.cache, str(task["task_id"])
                )
                out.append(Verdict.from_rollout(r))
        return out


def cpu_delta(a: Any, b: Any) -> dict[str, float] | None:
    """Pool CPU-seconds between two `stats` replies."""
    if isinstance(a, int | float) and isinstance(b, int | float) and not isinstance(a, bool):
        return {"total": round(float(b) - float(a), 3)}
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    out = {
        k: round(float(b[k]) - float(a[k]), 3)
        for k in ("workers", "lanes", "manager", "total")
        if isinstance(a.get(k), int | float) and isinstance(b.get(k), int | float)
    }
    return out if "total" in out else None


def cuda_memory_counters() -> dict[str, dict[str, int]] | None:
    """Per GPU this process can see: the CUDA caching allocator's cumulative `num_alloc_retries` and `num_ooms` (the retry
    failed too: OutOfMemoryError), from torch.cuda.memory_stats.
    """
    if torch is None or not torch.cuda.is_available():
        return None
    out: dict[str, dict[str, int]] = {}
    for i in range(torch.cuda.device_count()):
        st = torch.cuda.memory_stats(i)
        out[str(i)] = {k: int(st.get(k, 0)) for k in ("num_alloc_retries", "num_ooms")}
    return out


class VerifyRecorder:
    """Pilot measurements, from the rollouts the pool returns and the pool's own counters:"""

    def __init__(self, budget_s: float) -> None:
        self.budget_s = float(budget_s)
        self.action_times: list[float] = []  # computed actions only
        self.reason_codes: Counter[str] = Counter()  # computed actions only
        self.all_reason_codes: Counter[str] = Counter()  # every verified action
        self.action_source: Counter[str] = Counter()  # computed | cached (hit or join) | unknown
        self.group_errors: Counter[str] = Counter()  # whole groups the pool did not answer (backend_timeout, ...)
        self.groups = 0
        self.samples = 0
        self.planned_actions = 0
        self.group_wall_s: list[float] = []
        self.reward_wall_s: list[float] = []
        self.queue_wait_s: list[float] = []  # time a group waited for a free pool connection
        self._wait_mark = 0
        self.steps: list[dict[str, Any]] = []
        self._cuda_last: dict[str, dict[str, int]] = {}  # allocator counters at the previous reward call
        self._lock = threading.Lock()

    @staticmethod
    def _planned(text: str) -> int:
        try:
            obj = extract_json(text)
        except Exception:
            return 0
        plan = obj.get("plan") if isinstance(obj, dict) else None
        return len(plan) if isinstance(plan, list) else 0

    def add_group(
        self,
        texts: Sequence[str],
        rollouts: Sequence[dict[str, Any]],
        wall_s: float,
        cached: Sequence[Sequence[bool]] | None = None,
    ) -> None:
        """One verified group."""
        with self._lock:
            self.groups += 1
            self.samples += len(texts)
            self.planned_actions += sum(self._planned(t) for t in texts)
            self.group_wall_s.append(float(wall_s))
            for i, r in enumerate(rollouts):
                actions = r.get("actions") or []
                flags = list(cached[i]) if cached is not None and i < len(cached) else None
                if flags is not None and len(flags) != len(actions):
                    flags = None
                for j, a in enumerate(actions):
                    code = str(a.get("reason_code", a.get("outcome", "?")))
                    self.all_reason_codes[code] += 1
                    source = "unknown" if flags is None else ("cached" if flags[j] else "computed")
                    self.action_source[source] += 1
                    if source != "computed":
                        continue
                    if a.get("time_s") is not None:
                        self.action_times.append(float(a["time_s"]))
                    self.reason_codes[code] += 1

    def add_group_error(self, kind: str, texts: Sequence[str], wall_s: float) -> None:
        """A group the pool did not answer (client timeout or dead connection): its samples are masked."""
        with self._lock:
            self.groups += 1
            self.samples += len(texts)
            self.planned_actions += sum(self._planned(t) for t in texts)
            self.group_wall_s.append(float(wall_s))
            self.group_errors[kind] += 1

    def add_reward_call(
        self, wall_s: float, stats0: dict[str, Any] | None = None, stats1: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """One reward call (one generation batch): its wall time, and, with the pool counters before and after it, a per-
        step record (pool checks/s, pool CPU-s, client queue wait, host load) kept in self.steps.
        """
        with self._lock:
            self.reward_wall_s.append(float(wall_s))
            waits = self.queue_wait_s[self._wait_mark :]
            self._wait_mark = len(self.queue_wait_s)
            rec: dict[str, Any] = {
                "step_index": len(self.reward_wall_s),
                "reward_wall_s": round(float(wall_s), 3),
                "groups": len(waits),
                "queue_wait_s_max": round(max(waits), 3) if waits else None,
                "queue_wait_s_mean": round(sum(waits) / len(waits), 3) if waits else None,
                "host_load_1min": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None,
                "host_cpus": os.cpu_count(),
            }
            if stats0 is not None and stats1 is not None:
                for k in ("computed", "cache_hits", "singleflight_joins"):
                    a, b = stats0.get(k), stats1.get(k)
                    if isinstance(a, int | float) and isinstance(b, int | float):
                        rec[f"pool_{k}"] = round(b - a, 3)
                cpu = cpu_delta(stats0.get("cpu_s"), stats1.get("cpu_s"))
                if cpu is not None:
                    rec["pool_cpu_s"] = cpu["total"]
                    for k in ("workers", "lanes", "manager"):
                        if k in cpu:
                            rec[f"pool_cpu_s_{k}"] = cpu[k]
                if rec.get("pool_computed") is not None and wall_s > 0:
                    rec["pool_checks_per_s"] = round(rec["pool_computed"] / wall_s, 2)
                if rec.get("pool_cpu_s") is not None and wall_s > 0:
                    rec["pool_cpu_cores_used"] = round(rec["pool_cpu_s"] / wall_s, 2)
            rec["cuda_mem"] = cuda = cuda_memory_counters()
            for gpu, c in sorted((cuda or {}).items()):
                prev = self._cuda_last.get(gpu, {})
                new = {k: v - prev.get(k, 0) for k, v in c.items() if v > prev.get(k, 0)}
                if new:
                    rec.setdefault("cuda_mem_new", {})[gpu] = new
                    log.warning(
                        "pilot step %d: CUDA allocator on GPU %s since the last step: %s (cumulative %s); the "
                        "micro-batch is at the memory limit",
                        rec["step_index"], gpu, new, c,
                    )  # fmt: skip
            self._cuda_last = dict(cuda or {})
            self.steps.append(rec)
            return rec

    def add_queue_wait(self, wait_s: float) -> None:
        with self._lock:
            self.queue_wait_s.append(float(wait_s))

    def summary(self, stats0: dict[str, Any] | None = None, stats1: dict[str, Any] | None = None) -> dict[str, Any]:
        def q(xs: list[float], f: float) -> float | None:
            if not xs:
                return None
            ys = sorted(xs)
            return round(ys[min(len(ys) - 1, int(math.ceil(f * len(ys))) - 1)], 3)

        n_act = len(self.action_times)  # computed actions
        n_comp = self.action_source["computed"]
        delta: dict[str, Any] = {}
        if stats0 is not None and stats1 is not None:
            for k in (
                "computed",
                "cache_hits",
                "cache_misses",
                "singleflight_joins",
                "timeouts",
                "crashes",
                "requests",
            ):
                if isinstance(stats1.get(k), int | float) and isinstance(stats0.get(k), int | float):
                    delta[k] = stats1[k] - stats0[k]
            cpu = cpu_delta(stats0.get("cpu_s"), stats1.get("cpu_s"))
            if cpu is not None:
                delta["cpu_s"] = cpu
        reward_wall = sum(self.reward_wall_s)
        computed = delta.get("computed")
        full = sum(t >= 0.95 * self.budget_s for t in self.action_times)
        n_verified = sum(self.action_source.values())
        return {
            "1_action_time_s": {
                "median": q(self.action_times, 0.5),
                "p95": q(self.action_times, 0.95),
                "n": n_act,
                "over": "computed actions only (cache hits and single-flight joins excluded)",
            },
            "1_action_source": dict(self.action_source),
            "2_checks_per_s": round(computed / reward_wall, 2) if computed and reward_wall else None,
            "3_full_budget_share": round(full / n_act, 4) if n_act else None,
            "3_budget_exhausted_share": round(self.reason_codes["budget_exhausted"] / n_comp, 4) if n_comp else None,
            "3_denominator": "computed actions",
            "4_checks_per_group": round(computed / self.groups, 2) if computed is not None and self.groups else None,
            "4_verified_actions_per_group": round(n_verified / self.groups, 2) if self.groups else None,
            "4_planned_actions_per_group": round(self.planned_actions / self.groups, 2) if self.groups else None,
            "groups": self.groups,
            "samples": self.samples,
            "reward_wall_s_total": round(reward_wall, 1),
            "reward_wall_s_median_per_step": q(self.reward_wall_s, 0.5),
            "group_wall_s_median": q(self.group_wall_s, 0.5),
            "group_wall_s_p99": q(self.group_wall_s, 0.99),  # compared with pool_timeout_s in write_pilot_measurements
            "queue_wait_s": {"median": q(self.queue_wait_s, 0.5), "p95": q(self.queue_wait_s, 0.95)},
            "per_step_pool_checks_per_s_median": q(
                [r["pool_checks_per_s"] for r in self.steps if r.get("pool_checks_per_s") is not None], 0.5
            ),
            "per_step_pool_cpu_cores_used_median": q(
                [r["pool_cpu_cores_used"] for r in self.steps if r.get("pool_cpu_cores_used") is not None], 0.5
            ),
            "budget_s": self.budget_s,
            "pool_stats_delta": delta,
            "reason_codes": dict(self.reason_codes.most_common()),  # computed actions
            "reason_codes_all_actions": dict(self.all_reason_codes.most_common()),
            "group_errors": dict(self.group_errors),
            "cuda_alloc_event_steps": [r["step_index"] for r in self.steps if r.get("cuda_mem_new")],
        }


class PoolVerifier:
    """One `verify_group` pool op per task group."""

    def __init__(
        self, clients: Sequence[Any], budget: dict[str, Any] | None = None, recorder: VerifyRecorder | None = None
    ) -> None:
        if not clients:
            raise ValueError("PoolVerifier needs at least one client")
        self._free: queue.Queue[Any] = queue.Queue()
        for c in clients:
            self._free.put(c)
        self._first = clients[0]
        self.budget = budget
        self.recorder = recorder

    def stats(self) -> dict[str, Any] | None:
        """The pool's counters (`stats` op), or None if the client has no stats() or the pool does not answer."""
        fn = getattr(self._first, "stats", None)
        if not callable(fn):
            return None
        try:
            return dict(fn())
        except (BackendTimeout, WorkerDied) as e:
            log.warning("pool stats unavailable: %s", e)
            return None

    def version(self) -> str:
        return str(self._first.version())

    def verify_group(self, task: dict[str, Any], texts: list[str]) -> list[Verdict]:
        payload = {k: task[k] for k in ("task_id", "objects", "fixtures", "goal") if k in task}
        if "scene_id" in task:
            payload["scene_id"] = task["scene_id"]
        tw = time.perf_counter()
        client = self._free.get()
        t0 = time.perf_counter()
        if self.recorder is not None:
            self.recorder.add_queue_wait(t0 - tw)
        flags_fn = getattr(client, "verify_group_flags", None)
        cached: list[list[bool]] | None = None
        try:
            if callable(flags_fn):
                rollouts, cached = flags_fn(payload, list(texts), self.budget)
            else:
                rollouts = client.verify_group(payload, list(texts), self.budget)
        except (BackendTimeout, WorkerDied) as e:
            kind = "backend_timeout" if isinstance(e, BackendTimeout) else "backend_crash"
            log.warning("task %s: pool gave no rollouts (%s: %s); %d samples masked", task.get("task_id"), kind, e,
                        len(texts))  # fmt: skip
            if self.recorder is not None:
                self.recorder.add_group_error(kind, texts, time.perf_counter() - t0)
            return [Verdict(parse_ok=True, unresolved=True, error=f"{kind}: {e}") for _ in texts]
        finally:
            self._free.put(client)
        if len(rollouts) != len(texts):
            raise RuntimeError(f"verify_group returned {len(rollouts)} rollouts for {len(texts)} outputs")
        if self.recorder is not None:
            self.recorder.add_group(texts, rollouts, time.perf_counter() - t0, cached)
        return [Verdict.from_json(d) for d in rollouts]


# --- reward --------------------------------------------------------------------------------------------------------
@dataclass
class SampleOutcome:
    task_id: str
    label: str
    difficulty: str
    reward: float | None
    parse_ok: bool
    refused: bool
    success: bool  # feasible task: the plan executed and the goal holds (never true for a masked sample)
    solved: bool  # success on a feasible task, refusal on an infeasible one
    masked: bool  # reward None: unresolved on a feasible task, or the pool could not verify the output
    unresolved: bool
    error: str | None
    plan_key: str  # canonical plan JSON, REFUSAL_KEY or PARSE_FAIL_KEY (distinct-sequence counting)
    verifier_version: str
    truncated: bool = False  # hit max_completion_length without EOS (set by PTWGRPOTrainer from the completion ids)


def completion_text(c: Any) -> str:
    """Text of one TRL completion: a string, or a conversational [{"role": "assistant", "content": ...}]."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):
        content = c[-1].get("content", "")
        if isinstance(content, list):
            return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        return str(content)
    raise TypeError(f"unsupported completion format: {type(c).__name__}")


def plan_key(text: str, task: dict[str, Any], catalog: Catalog) -> str:
    max_actions = int(task.get("max_actions") or catalog.vcfg["plan"]["max_actions"])
    try:
        parsed = parse_output(text, Scene.from_dict(task).ids(), catalog.region_names(), max_actions)
    except PlanParseError:
        return PARSE_FAIL_KEY
    return REFUSAL_KEY if parsed.refused else to_json(parsed)


def check_label(label: Any, task_id: Any = "?") -> str:
    """Training tasks must be certified: 'feasible' or 'infeasible'. 'unresolved' (or missing) is an error."""
    if label not in LABELS:
        raise ValueError(
            f"task {task_id}: label {label!r} cannot be trained on (only {LABELS}); unresolved tasks must not be in a "
            "GRPO training set"
        )
    return str(label)


def check_stub_split(version: str, splits: Sequence[Any]) -> None:
    if version.startswith(STUB_PREFIX):
        bad = sorted({str(s) for s in splits if s != DEV_SPLIT})
        if bad:
            raise RuntimeError(f"stub backend ({version}) refused for split(s) {bad}: the stub is development-only")


def is_eval_split(split: Any) -> bool:
    """test and every heldout_* split: never trained on."""
    return split == "test" or str(split).startswith("heldout")


def check_task_provenance(
    tasks: Sequence[dict[str, Any]],
    reward_version: str,
    allow_dev: bool = False,
    splits: Sequence[Any] | None = None,
) -> None:
    """Refuse training tasks GRPO must not see."""
    splits = [t.get("split") for t in tasks] if splits is None else list(splits)
    if len(splits) != len(tasks):
        raise ValueError(f"{len(splits)} splits for {len(tasks)} tasks")
    held = sorted({str(s) for s in splits if is_eval_split(s)})
    if held:
        raise RuntimeError(f"split(s) {held} are evaluation splits and are never trained on (GRPO refused)")
    if reward_version.startswith(STUB_PREFIX):
        check_stub_split(reward_version, splits)
        return
    allowed = {TRAIN_SPLIT, DEV_SPLIT} if allow_dev else {TRAIN_SPLIT}
    bad_split = sorted({str(s) for s in splits if s not in allowed})
    if bad_split:
        hint = "" if allow_dev else "; a dev/pilot run must set `allow_dev: true` in the config or pass --allow-dev"
        raise RuntimeError(
            f"split(s) {bad_split} refused for GRPO with {reward_version} (allowed {sorted(allowed)}){hint}"
        )
    bad: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        v = t.get("verifier_version")
        if v is None or str(v).startswith(STUB_PREFIX) or str(v) != reward_version:
            bad[str(v)].append(str(t.get("task_id", "?")))
    if bad:
        detail = "; ".join(f"{v}: {len(ids)} task(s), e.g. {ids[:3]}" for v, ids in sorted(bad.items()))
        raise RuntimeError(
            f"task verifier_version must equal the reward verifier's {reward_version!r} (no stub-labelled tasks, no "
            f"tasks labelled by another verifier version); refused: {detail}"
        )


class VerifierReward:
    """Async TRL reward function (trl.trainer.utils.is_async_callable sees the async __call__; get_callable_name reads the
    instance's __name__ = "verifier").
    """

    def __init__(
        self,
        verifier: GroupVerifier,
        catalog: Catalog,
        reward_cfg: dict[str, Any] | None = None,
        max_concurrency: int = 8,
        allow_dev: bool = False,
    ) -> None:
        self.__name__ = "verifier"
        self.allow_dev = bool(allow_dev)
        self.verifier = verifier
        self.catalog = catalog
        self.reward_cfg = load_reward_config() if reward_cfg is None else reward_cfg
        self.max_concurrency = int(max_concurrency)
        self.verifier_version = verifier.version()
        self.last_outcomes: list[SampleOutcome] = []
        self.steps_log: str | os.PathLike[str] | None = None  # pilot: per-step pool record (pilot_steps.jsonl)

    @property
    def is_stub(self) -> bool:
        return self.verifier_version.startswith(STUB_PREFIX)

    def _score_group(self, task: dict[str, Any], difficulty: str, texts: list[str]) -> list[SampleOutcome]:
        label = check_label(task.get("label"), task.get("task_id"))
        feasible = label == "feasible"
        verdicts = self.verifier.verify_group(task, texts)
        out = []
        for text, v in zip(texts, verdicts, strict=True):
            if v.error is not None:
                reward = None
            else:
                summary = RolloutSummary(
                    task_feasible=feasible,
                    parse_ok=v.parse_ok,
                    refused=v.refused,
                    success=v.success,
                    phi0=v.phi0,
                    phi_exec=v.phi_exec,
                    unresolved=v.unresolved,
                )
                reward = reward_for_rollout(summary, self.reward_cfg)
            masked = reward is None
            success = feasible and v.success and not masked
            out.append(
                SampleOutcome(
                    task_id=str(task["task_id"]),
                    label=label,
                    difficulty=difficulty,
                    reward=reward,
                    parse_ok=v.parse_ok,
                    refused=v.parse_ok and v.refused,
                    success=success,
                    solved=success or (not feasible and v.parse_ok and v.refused),
                    masked=masked,
                    unresolved=v.unresolved,
                    error=v.error,
                    plan_key=plan_key(text, task, self.catalog),
                    verifier_version=self.verifier_version,
                )
            )
        return out

    async def __call__(
        self,
        prompts: list[Any],
        completions: list[Any],
        task_json: list[str],
        label: list[str] | None = None,
        difficulty: list[str] | None = None,
        task_id: list[str] | None = None,
        split: list[str] | None = None,
        **_: Any,
    ) -> list[float | None]:
        n = len(completions)
        tasks = [json.loads(t) for t in task_json]
        for i, t in enumerate(tasks):
            if label is not None and label[i] != t.get("label"):
                raise ValueError(f"task {t.get('task_id')}: label column {label[i]!r} != task_json label")
            check_label(t.get("label"), t.get("task_id"))
        check_task_provenance(tasks, self.verifier_version, self.allow_dev, splits=split)
        ids = task_id if task_id is not None else [str(t["task_id"]) for t in tasks]
        diffs = difficulty if difficulty is not None else ["unknown"] * n
        texts = [completion_text(c) for c in completions]
        runs: list[tuple[int, int]] = []
        start = 0
        for i in range(1, n + 1):
            if i == n or ids[i] != ids[start]:
                runs.append((start, i))
                start = i
        sem = asyncio.Semaphore(max(1, self.max_concurrency))

        async def one(a: int, b: int) -> list[SampleOutcome]:
            async with sem:
                return await asyncio.to_thread(self._score_group, tasks[a], str(diffs[a]), texts[a:b])

        recorder = getattr(self.verifier, "recorder", None)
        stats_fn = getattr(self.verifier, "stats", None) if recorder is not None else None
        s0 = stats_fn() if callable(stats_fn) else None
        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(a, b) for a, b in runs))
        if recorder is not None:
            wall = time.perf_counter() - t0
            rec = recorder.add_reward_call(wall, s0, stats_fn() if callable(stats_fn) else None)
            if self.steps_log is not None:
                with open(self.steps_log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        outcomes = [o for group in results for o in group]
        self.last_outcomes = outcomes
        return [o.reward for o in outcomes]

    def score(self, completions: list[Any], **columns: Any) -> list[float | None]:
        """Synchronous wrapper (tests, offline scoring)."""
        return asyncio.run(self(prompts=[None] * len(completions), completions=completions, **columns))


# --- advantages and loss mask --------------------------------------------------------------------------------------
SIGNAL, ZERO_VAR, FEW_RESOLVED = "signal", "zero_variance", "few_resolved"


@dataclass(frozen=True)
class GroupFixup:
    advantages: list[float]  # one per sample (gathered order)
    keep: list[bool]  # sample enters the loss: resolved and in a kept group
    status: list[str]  # one per group: SIGNAL | ZERO_VAR | FEW_RESOLVED


def group_fixup(rewards: Sequence[float | None], num_generations: int, scale: bool = True) -> GroupFixup:
    """Per consecutive group of num_generations: ptw.core.reward.group_advantages; a discarded group (None) gets all-zero
    advantages and no sample of it enters the loss; a masked sample never enters the loss.
    """
    if len(rewards) % num_generations:
        raise ValueError(f"{len(rewards)} rewards is not a multiple of num_generations={num_generations}")
    adv: list[float] = []
    keep: list[bool] = []
    status: list[str] = []
    for g in range(0, len(rewards), num_generations):
        group = list(rewards[g : g + num_generations])
        a = group_advantages(group, scale=scale)
        if a is None:
            n_resolved = sum(r is not None for r in group)
            status.append(FEW_RESOLVED if n_resolved < 2 else ZERO_VAR)
            adv += [0.0] * num_generations
            keep += [False] * num_generations
        else:
            status.append(SIGNAL)
            adv += a
            keep += [r is not None for r in group]
    return GroupFixup(adv, keep, status)


def _nan_to_none(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


# --- diagnostics ---------------------------------------------------------------------------------------------------
def _share(num: float, den: float) -> float | None:
    return num / den if den else None


def step_diagnostics(outcomes: Sequence[SampleOutcome], num_generations: int, fix: GroupFixup) -> dict[str, Any]:
    """Per-step health numbers."""
    n = len(outcomes)
    groups = [outcomes[g : g + num_generations] for g in range(0, n, num_generations)]
    n_groups = len(groups)
    all_success = all_fail = 0
    distinct = []
    by_diff: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for grp, st in zip(groups, fix.status, strict=True):
        resolved = [o for o in grp if not o.masked]
        if resolved and all(o.solved for o in resolved):
            all_success += 1
        if resolved and not any(o.solved for o in resolved):
            all_fail += 1
        distinct.append(len({o.plan_key for o in grp}))
        d = by_diff[grp[0].difficulty]
        d["groups"] += 1
        d["signal_groups"] += st == SIGNAL
    for o in outcomes:
        d = by_diff[o.difficulty]
        d["samples"] += 1
        if not o.masked:
            d["resolved"] += 1
            d["solved"] += o.solved
            d["reward_sum"] += float(o.reward)  # type: ignore[arg-type]
    feasible = [o for o in outcomes if o.label == "feasible"]
    infeasible = [o for o in outcomes if o.label == "infeasible"]
    resolved_all = [o for o in outcomes if not o.masked]
    n_masked = n - len(resolved_all)
    truncated = [o for o in outcomes if o.truncated]
    versions = sorted({o.verifier_version for o in outcomes})
    return {
        "n_samples": n,
        "n_groups": n_groups,
        "signal_share": _share(fix.status.count(SIGNAL), n_groups),
        "all_success_share": _share(all_success, n_groups),
        "all_fail_share": _share(all_fail, n_groups),
        "discarded_share": _share(n_groups - fix.status.count(SIGNAL), n_groups),
        "discarded_zero_variance": fix.status.count(ZERO_VAR),
        "discarded_few_resolved": fix.status.count(FEW_RESOLVED),
        "distinct_plans_per_group": _share(sum(distinct), n_groups),
        "masked_share": _share(n_masked, n),
        "truncated_share": _share(len(truncated), n),
        "truncated_parsed": sum(o.parse_ok for o in truncated),  # cut after a complete JSON (trailing text): scored
        "verify_errors": sum(o.error is not None for o in outcomes),
        "verify_error_groups": sum(any(o.error is not None for o in grp) for grp in groups),
        "loss_share": _share(sum(fix.keep), n),
        "reward_mean": _share(sum(float(o.reward) for o in resolved_all), len(resolved_all)),  # type: ignore[arg-type]
        "parse_rate": _share(sum(o.parse_ok for o in outcomes), n),
        "refusal_rate_feasible": _share(sum(o.refused for o in feasible), len(feasible)),
        "correct_refusal_rate_infeasible": _share(sum(o.refused for o in infeasible), len(infeasible)),
        "by_difficulty": {
            k: {
                "groups": int(v["groups"]),
                "samples": int(v["samples"]),
                "signal_groups": int(v["signal_groups"]),  # summed over a phase by phase_signal_stats
                "signal_share": _share(v["signal_groups"], v["groups"]),
                "success_rate": _share(v["solved"], v["resolved"]),
                "reward_mean": _share(v["reward_sum"], v["resolved"]),
            }
            for k, v in sorted(by_diff.items())
        },
        "verifier_version": versions[0] if len(versions) == 1 else versions,
    }


def flat_metrics(diag: dict[str, Any]) -> dict[str, float]:
    """Numeric diagnostics as flat TRL metric names (ptw/...)."""
    out: dict[str, float] = {}
    for k, v in diag.items():
        if isinstance(v, bool) or k == "verifier_version":
            continue
        if isinstance(v, int | float):
            out[f"ptw/{k}"] = float(v)
    for d, row in diag.get("by_difficulty", {}).items():
        for k in ("success_rate", "reward_mean", "signal_share"):
            if row.get(k) is not None:
                out[f"ptw/{d}/{k}"] = float(row[k])
    return out


# --- model checks --------------------------------------------------------------------------------------------------
def assert_vision_frozen(model: Any) -> dict[str, int]:
    """No parameter of a vision tower may be trainable; at least one parameter must be."""
    n_vision = n_trainable = 0
    bad: list[str] = []
    for name, p in model.named_parameters():
        vision = any(m in name for m in VISION_MARKERS)
        n_vision += p.numel() if vision else 0
        if p.requires_grad:
            n_trainable += p.numel()
            if vision:
                bad.append(name)
    if bad:
        raise AssertionError(f"{len(bad)} vision-tower parameters are trainable, e.g. {bad[:3]}")
    if n_trainable == 0:
        raise AssertionError("no trainable parameters")
    return {"vision_params": n_vision, "trainable_params": n_trainable}


# --- trainer -------------------------------------------------------------------------------------------------------
def truncated_flags(completion_ids: Sequence[Sequence[int]], eos_and_pad: Sequence[int]) -> list[bool]:
    """TRL 1.19's truncation rule (grpo_trainer.py l.2447, l.2656): the last completion id is not an EOS or pad id."""
    stop = {int(x) for x in eos_and_pad if x is not None}
    return [bool(len(ids)) and int(ids[-1]) not in stop for ids in completion_ids]


def check_loss_settings(args: Any, allow_mask_truncated: bool = False) -> None:
    """mask_truncated_completions must be False unless explicitly allowed; log loss_type."""
    mtc = bool(getattr(args, "mask_truncated_completions", False))
    loss_type = getattr(args, "loss_type", None)
    log.info(
        "GRPO loss: loss_type=%s, mask_truncated_completions=%s, scale_rewards=%s. %s",
        loss_type,
        mtc,
        getattr(args, "scale_rewards", None),
        LOSS_NOTE,
    )
    if mtc and not allow_mask_truncated:
        raise ValueError(
            "mask_truncated_completions=True is refused: a truncated completion would leave the loss while its "
            "reward stays in the group mean and std; set it false (truncated = unparseable, -0.2, trained on) or pass "
            "allow_mask_truncated=True"
        )
    if loss_type != "grpo":
        log.warning("loss_type %r is not 'grpo'", loss_type)


class EpochRepeatSampler(RepeatSampler):  # type: ignore[misc,valid-type]
    """TRL's RepeatSampler with a per-epoch permutation."""

    def __init__(
        self,
        data_source: Any,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__(data_source, mini_repeat_count, batch_size, repeat_count, shuffle, seed)
        if self.shuffle and self.seed is None:
            # TRL leaves an unseeded torch.Generator(): torch's fixed default seed, the same in every process. Taking
            # it as the base keeps epoch 0 identical to TRL's and every process on one permutation.
            self.seed = int(self.generator.initial_seed())
        self.epoch = 0

    @classmethod
    def from_repeat_sampler(cls, base: Any) -> EpochRepeatSampler:
        """The same sampler as TRL's `base` (its data source and all repeat arguments), made epoch-aware."""
        if not isinstance(base, RepeatSampler):
            raise TypeError(f"expected TRL's RepeatSampler, got {type(base).__name__}")
        return cls(
            base.data_source, base.mini_repeat_count, base.batch_size, base.repeat_count, base.shuffle, base.seed
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Any:
        if self.shuffle:
            self.generator.manual_seed(int(self.seed) + self.epoch)
        yield from super().__iter__()
        self.epoch += 1


class PTWGRPOTrainer(GRPOTrainer):  # type: ignore[misc,valid-type]
    """GRPOTrainer with masked-sample and discarded-group handling (TRL 1.19.0)."""

    def __init__(
        self,
        *args: Any,
        diagnostics_path: str | os.PathLike[str] | None = None,
        masked_share_alert: float = 0.05,
        allow_mask_truncated: bool = False,
        circuit_breaker: PoolCircuitBreaker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        check_loss_settings(self.args, allow_mask_truncated)
        self.ptw_breaker = circuit_breaker
        if circuit_breaker is not None:
            self.add_callback(circuit_breaker)
        if self.scale_rewards != "group":
            raise ValueError(f"scale_rewards must be 'group', got {self.scale_rewards!r}")
        rewards = [f for f in self.reward_funcs if isinstance(f, VerifierReward)]
        if len(self.reward_funcs) != 1 or len(rewards) != 1:
            raise ValueError("PTWGRPOTrainer expects exactly one reward function, a VerifierReward")
        self.ptw_reward: VerifierReward = rewards[0]
        self.ptw_param_counts = assert_vision_frozen(self.model)
        self.masked_share_alert = float(masked_share_alert)
        out_dir = Path(self.args.output_dir)
        self.diagnostics_path = Path(diagnostics_path) if diagnostics_path else out_dir / "diagnostics.jsonl"
        self._ptw_rewards: list[float | None] | None = None
        self._ptw_outcomes: list[SampleOutcome] | None = None
        self._ptw_last_time = time.time()
        self._ptw_n_records = 0

    def _get_train_sampler(self, dataset: Any = None) -> Any:
        """TRL's train sampler (grpo_trainer.py l.1390-1426: mini_repeat_count = num_generations, batch_size =
        generation_batch_size // num_generations, repeat_count = num_iterations * steps_per_generation, shuffle_dataset,
        args.seed) as an EpochRepeatSampler, so a resumed run continues the interrupted epoch's prompt order and every
        later epoch gets its own permutation.
        """
        sampler = EpochRepeatSampler.from_repeat_sampler(GRPOTrainer._get_train_sampler(self, dataset))
        self._ptw_train_sampler = sampler
        return sampler

    def _run_epoch(self, *args: Any, **kwargs: Any) -> Any:
        """Set the train sampler's epoch from the Trainer's own epoch counter (derived from state on resume) before every
        pass.
        """
        epoch = kwargs.get("epoch", args[1] if len(args) > 1 else None)
        sampler = getattr(self, "_ptw_train_sampler", None)
        if sampler is not None and epoch is not None:
            sampler.set_epoch(int(epoch))
        return Trainer._run_epoch(self, *args, **kwargs)

    def _calculate_rewards(self, inputs: Any, prompts: Any, completions: Any, completion_ids_list: Any) -> Any:
        rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._ptw_rewards = [_nan_to_none(x) for x in rewards_per_func[:, 0].detach().float().cpu().tolist()]
        local = list(self.ptw_reward.last_outcomes)
        if completion_ids_list is not None:
            flags = truncated_flags(completion_ids_list, [*self.eos_token_ids, self._tokenizer.pad_token_id])
            if len(flags) != len(local):
                raise RuntimeError(f"{len(flags)} completions for {len(local)} verifier outcomes")
            local = [replace(o, truncated=t) for o, t in zip(local, flags, strict=True)]
        self._ptw_outcomes = list(gather_object(local))
        return rewards_per_func

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        self._ptw_rewards = self._ptw_outcomes = None
        output = super()._generate_and_score_completions(inputs)
        mode = "train" if self.model.training else "eval"
        num_generations = self.num_generations if mode == "train" else self.num_generations_eval
        if self._ptw_rewards is None or self._ptw_outcomes is None:
            raise RuntimeError("rewards were not captured from _calculate_rewards")
        return self.ptw_fixup(output, self._ptw_rewards, self._ptw_outcomes, num_generations, len(inputs), mode)

    def ptw_fixup(
        self,
        output: dict[str, Any],
        rewards: list[float | None],
        outcomes: list[SampleOutcome],
        num_generations: int,
        n_local: int,
        mode: str,
    ) -> dict[str, Any]:
        if len(outcomes) != len(rewards):
            raise RuntimeError(f"{len(outcomes)} outcomes for {len(rewards)} rewards")
        for o, r in zip(outcomes, rewards, strict=True):
            if (o.reward is None) != (r is None) or (r is not None and abs(float(o.reward) - r) > 1e-5):  # type: ignore[arg-type]
                raise RuntimeError(f"reward mismatch between TRL ({r}) and the verifier outcome ({o.reward})")
        fix = group_fixup(rewards, num_generations, scale=True)
        lo = self.accelerator.process_index * n_local
        completion_mask = output["completion_mask"]
        device = completion_mask.device
        adv_dtype = output["advantages"].dtype
        output["advantages"] = torch.tensor(fix.advantages[lo : lo + n_local], dtype=adv_dtype, device=device)
        keep = torch.tensor(fix.keep[lo : lo + n_local], dtype=completion_mask.dtype, device=device)
        base = output.get("tool_mask")
        base = torch.ones_like(completion_mask) if base is None else base
        output["tool_mask"] = base * keep.unsqueeze(1)
        loss_mask = completion_mask * output["tool_mask"]
        output["num_items_in_batch"] = self.accelerator.gather(loss_mask.sum()).sum()

        diag = step_diagnostics(outcomes, num_generations, fix)
        breaker = getattr(self, "ptw_breaker", None)
        if breaker is not None and mode == "train":
            breaker.record(outcomes, num_generations)
        for k, v in flat_metrics(diag).items():
            self._metrics[mode][k].append(v)
        if diag["masked_share"] is not None and diag["masked_share"] > self.masked_share_alert:
            log.warning(
                "masked share %.3f > %.3f: raise the verifier budget",
                diag["masked_share"],
                self.masked_share_alert,
            )
        if self.accelerator.is_main_process:
            now = time.time()
            rec = {
                "step": int(self.state.global_step) + (1 if mode == "train" else 0),
                "mode": mode,
                "time": round(now, 3),
                "since_last_s": round(now - self._ptw_last_time, 2),
                "first_in_process": getattr(self, "_ptw_n_records", 0) == 0,  # includes model load and warm-up
                **diag,
            }
            self._ptw_last_time = now
            self._ptw_n_records = getattr(self, "_ptw_n_records", 0) + 1
            if torch.cuda.is_available():
                rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            with self.diagnostics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return output


# --- SIGUSR1 -------------------------------------------------------------------------------------------------------
class SigUSR1Stop(TrainerCallback):  # type: ignore[misc,valid-type]
    """SIGUSR1 sets a flag; at the next optimizer-step end the trainer saves a checkpoint and stops."""

    def __init__(self) -> None:
        self.requested = False
        self.stopped_at: int | None = None
        self._previous: Any = None

    def install(self) -> SigUSR1Stop:
        self._previous = signal.signal(signal.SIGUSR1, self._handler)
        return self

    def uninstall(self) -> None:
        if self._previous is not None:
            signal.signal(signal.SIGUSR1, self._previous)
            self._previous = None

    def _handler(self, signum: int, frame: Any) -> None:
        self.requested = True

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self.requested:
            control.should_save = True
            control.should_training_stop = True
            self.stopped_at = int(state.global_step)
        return control


class PoolCircuitBreaker(TrainerCallback):  # type: ignore[misc,valid-type]
    """Stop a run whose verifier pool keeps failing."""

    def __init__(self, limit: int = DEFAULT_POOL_FAIL_STEPS) -> None:
        if int(limit) < 1:
            raise ValueError(f"pool_fail_steps must be >= 1, got {limit!r}")
        self.limit = int(limit)
        self.streak = 0
        self.tripped_at: int | None = None
        self.streak_errors: Counter[str] = Counter()  # error kinds (samples) over the current streak
        self.history: list[dict[str, Any]] = []  # per step: global_step, error_groups
        self._seen = False
        self._error_groups = 0
        self._kinds: Counter[str] = Counter()

    def record(self, outcomes: Sequence[SampleOutcome], num_generations: int) -> int:
        """One generation batch; returns its number of groups with a verify error or timeout."""
        n = 0
        for g in range(0, len(outcomes), num_generations):
            errs = [o.error for o in outcomes[g : g + num_generations] if o.error is not None]
            if errs:
                n += 1
                self._kinds.update(str(e).split(":", 1)[0] for e in errs)
        self._seen = True
        self._error_groups += n
        return n

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self._seen:
            self.history.append({"global_step": int(state.global_step), "error_groups": self._error_groups})
            if self._error_groups:
                self.streak += 1
                self.streak_errors.update(self._kinds)
            else:
                self.streak = 0
                self.streak_errors.clear()
        self._seen, self._error_groups = False, 0
        self._kinds.clear()
        if self.streak >= self.limit and self.tripped_at is None:
            self.tripped_at = int(state.global_step)
            log.error(
                "verifier pool failing: %d consecutive steps with verify errors or timeouts (%s); saving a checkpoint "
                "and stopping (exit %d)",
                self.streak,
                dict(self.streak_errors),
                EXIT_POOL_FAILED,
            )
            control.should_save = True
            control.should_training_stop = True
        return control

    def marker(self) -> dict[str, Any]:
        return {
            "global_step": self.tripped_at,
            "consecutive_steps": self.streak,
            "pool_fail_steps": self.limit,
            "errors": dict(self.streak_errors),
            "last_steps": self.history[-self.limit :],
        }


def pool_fail_steps(cfg: dict[str, Any]) -> int:
    """verifier.pool_fail_steps (default 3): consecutive steps with pool errors before the circuit breaker trips."""
    raw = (cfg.get("verifier") or {}).get("pool_fail_steps", DEFAULT_POOL_FAIL_STEPS)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise SystemExit(f"verifier.pool_fail_steps must be an integer >= 1, got {raw!r}")
    return raw


# --- dataset -------------------------------------------------------------------------------------------------------
def task_difficulty(task: dict[str, Any]) -> tuple[str, str]:
    """(difficulty, source): 'infeasible' for infeasible tasks, else the measured label, else the planted construction
    intent, else 'unknown'.
    """
    if task.get("label") == "infeasible":
        return "infeasible", "label"
    if task.get("difficulty"):
        return str(task["difficulty"]), "measured"
    planted = (task.get("planted") or {}).get("intended_difficulty")
    if planted:
        return str(planted), "planted"
    return "unknown", "none"


def _flatten_text_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Text-only content blocks -> one string, so text-only chat templates (e.g."""
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            if any(p.get("type") != "text" for p in c):
                raise ValueError("a blind prompt must have text-only content")
            c = "".join(p["text"] for p in c)
        out.append({**m, "content": c})
    return out


def build_rows(tasks: Sequence[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    from ptw.train.prompt import build_hf_example

    rows = []
    for t in tasks:
        check_label(t.get("label"), t.get("task_id"))
        row = build_hf_example(t, variant)
        if variant == "blind":
            row["prompt"] = _flatten_text_content(row["prompt"])
        diff, src = task_difficulty(t)
        row.update(
            task_json=json.dumps({k: t[k] for k in TASK_KEYS if k in t}, sort_keys=True),
            label=t["label"],
            difficulty=diff,
            difficulty_source=src,
            task_id=str(t["task_id"]),
            split=str(t.get("split", "")),
        )
        rows.append(row)
    return rows


def load_tasks(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


DEFAULT_WEIGHT_FLOOR = 0.1


def phase_signal_stats(diag_path: str | os.PathLike[str], lo: int, hi: int) -> dict[str, Any]:
    """Per-difficulty groups and signal groups summed over the train steps lo < step <= hi of diagnostics.jsonl (the logged
    step is global_step + 1, so phase k-1 = global steps [spp*(k-1), spp*k) = logged steps spp*(k-1)+1 .. spp*k).
    """
    last: dict[int, dict[str, Any]] = {}
    if Path(diag_path).exists():
        with open(diag_path) as f:
            for line in f:
                rec = json.loads(line) if line.strip() else {}
                if rec.get("mode") == "train" and lo < int(rec.get("step", -1)) <= hi:
                    last[int(rec["step"])] = rec
    levels: dict[str, dict[str, Any]] = defaultdict(lambda: {"groups": 0, "signal_groups": 0})
    for rec in last.values():
        for lvl, v in (rec.get("by_difficulty") or {}).items():
            n = int(v.get("groups") or 0)
            sig = v.get("signal_groups")
            sig = round((v.get("signal_share") or 0.0) * n) if sig is None else int(sig)  # rows before signal_groups
            levels[lvl]["groups"] += n
            levels[lvl]["signal_groups"] += sig
    for v in levels.values():
        v["signal_share"] = _share(v["signal_groups"], v["groups"])
    return {"steps": [lo + 1, hi], "n_steps_logged": len(last), "levels": dict(sorted(levels.items()))}


def signal_weights(
    init: dict[str, float], levels: dict[str, dict[str, Any]], floor: float
) -> tuple[dict[str, float], list[str]]:
    """Weights over init's levels proportional to each level's signal share; a level without groups in `levels` keeps its
    init weight (the observed levels split the rest by signal share; by their init proportions if none had signal).
    """
    total0 = sum(init.values()) or 1.0
    init = {k: v / total0 for k, v in init.items()}
    fallback = [k for k in init if not (levels.get(k) or {}).get("groups")]
    seen = [k for k in init if k not in fallback]
    w = {k: init[k] for k in fallback}
    rest = 1.0 - sum(w.values())
    share = {k: float(levels[k]["signal_share"]) for k in seen}
    base = share if sum(share.values()) > 0 else {k: init[k] for k in seen}
    for k in seen:
        w[k] = rest * base[k] / (sum(base.values()) or 1.0)
    w = {k: max(w[k], floor) for k in init}
    s = sum(w.values()) or 1.0
    return {k: w[k] / s for k in init}, fallback


def _largest_remainder(fracs: dict[str, float], n: int) -> dict[str, int]:
    raw = {k: f * n for k, f in fracs.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (out[k] - raw[k], k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def sample_phase_rows(
    rows: Sequence[dict[str, Any]], weights: dict[str, float], n: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """n rows: every difficulty not in `weights` (infeasible, and any feasible level outside the weighted ones, e.g.
    'unknown') keeps its natural share of the dataset; the weighted levels split the remaining share by `weights`
    (levels without rows are dropped and the rest renormalised).
    """
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[str(r["difficulty"])].append(i)
    w = {k: v for k, v in weights.items() if buckets.get(k)}
    natural = {k: len(v) / len(rows) for k, v in buckets.items() if k not in weights}
    rest = 1.0 - sum(natural.values())
    if w and rest > 0:
        fracs = {**natural, **{k: rest * v / sum(w.values()) for k, v in w.items()}}
    else:  # no weighted level has rows: the natural levels fill the phase
        fracs = {k: v / sum(natural.values()) for k, v in natural.items()}
    counts = _largest_remainder(fracs, n)
    rng = random.Random(seed)
    picked: list[int] = []
    for k in sorted(counts):
        reps, extra = divmod(counts[k], len(buckets[k]))
        picked += buckets[k] * reps + rng.sample(buckets[k], extra)
    rng.shuffle(picked)
    return [rows[i] for i in picked], dict(sorted(counts.items()))


def phase_seed(cfg: dict[str, Any], tag: str) -> int:
    """Deterministic per-phase sampling seed from cfg seed and the phase tag ('phase<k>' or 'pilot')."""
    h = hashlib.sha256(f"ptw-phase-sampling:{int(cfg.get('seed', 0))}:{tag}".encode()).hexdigest()
    return int(h[:8], 16)


def weights_path(output_dir: str | os.PathLike[str], phase: int | None) -> Path:
    return Path(output_dir) / ("pilot_weights.json" if phase is None else f"phase_{phase}_weights.json")


def phase_dataset(
    cfg: dict[str, Any], rows: Sequence[dict[str, Any]], output_dir: str | os.PathLike[str], phase: int | None, n: int
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The training rows of phase `phase` (None: the pilot) and the record for weights_path(), or (rows, None) when the
    config has no phases.difficulty_weights_init (the natural dataset).
    """
    ph = cfg.get("phases") or {}
    init = ph.get("difficulty_weights_init")
    if not init:
        return list(rows), None
    floor = float(ph.get("difficulty_weight_floor", DEFAULT_WEIGHT_FLOOR))
    tag = "pilot" if phase is None else f"phase{phase}"
    seed = phase_seed(cfg, tag)
    present = {str(r["difficulty"]) for r in rows}
    dropped = sorted(k for k in init if k not in present)
    live = {k: float(v) for k, v in init.items() if k in present}
    if dropped:
        log.warning("%s: no tasks at difficulty %s; dropped from the sampling weights", tag, dropped)
    path = weights_path(output_dir, phase)
    if path.exists():
        rec = json.loads(path.read_text())
        out, counts = sample_phase_rows(rows, rec["weights"], n, int(rec["seed"]))
        if (
            counts != rec["counts"]
            or len(out) != rec["n_rows"]
            or rec.get("rows_sha", _rows_sha(out)) != _rows_sha(out)
        ):
            raise SystemExit(f"{path}: rebuilt rows (counts {counts}) differ from the recorded ones (counts "
                             f"{rec['counts']}; tasks changed under a running phase); remove the file to start {tag} "
                             "afresh")  # fmt: skip
        log.info("%s: reusing difficulty weights %s from %s (resume)", tag, rec["weights"], path)
        return out, {**rec, "reused": True}
    rec: dict[str, Any] = {"phase": "pilot" if phase is None else phase, "cfg_seed": int(cfg.get("seed", 0))}
    spp = int(ph["steps_per_phase"])
    if phase is None or phase == 0 or not ph.get("reweight_by_signal_share"):
        total = sum(live.values()) or 1.0
        weights, source, stats, fallback = {k: v / total for k, v in live.items()}, "init", None, list(live)
    else:
        stats = phase_signal_stats(Path(output_dir) / "diagnostics.jsonl", spp * (phase - 1), spp * phase)
        weights, fallback = signal_weights(live, stats["levels"], floor)
        source = "signal_share" if len(fallback) < len(live) else "init"
        if fallback:
            log.warning("%s: no phase-%d diagnostics (logged steps %d..%d, %d logged) for %s: init weights there",
                        tag, phase - 1, *stats["steps"], stats["n_steps_logged"], fallback)  # fmt: skip
    out, counts = sample_phase_rows(rows, weights, n, seed)
    sizes = Counter(str(r["difficulty"]) for r in rows)
    repeat = {k: round(c / sizes[k], 3) for k, c in counts.items() if sizes[k]}  # draws per task in this phase
    rec.update(source=source, signal=stats, fallback_to_init=fallback, dropped_levels=dropped, floor=floor,
               init_weights=init, weights=weights, n_rows=len(out), counts=counts, repeat_per_task=repeat, seed=seed,
               rows_sha=_rows_sha(out))  # fmt: skip
    log.info("%s: difficulty weights %s (%s), counts %s", tag, weights, source, counts)
    return out, rec


def _rows_sha(rows: Sequence[dict[str, Any]]) -> str:
    """sha256 of the drawn task ids in order: a resume must rebuild exactly the recorded rows."""
    return hashlib.sha256("\n".join(str(r.get("task_id", "")) for r in rows).encode()).hexdigest()[:16]


def write_json_atomic(path: str | os.PathLike[str], obj: Any) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


# --- config and CLI ------------------------------------------------------------------------------------------------
def _expand(x: Any) -> Any:
    if isinstance(x, str):
        return os.path.expandvars(x)
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


def load_train_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    return _expand(load_yaml(path))


def phase_target(cfg: dict[str, Any], phase: int, max_steps: int | None = None) -> int:
    """Global step at which phase `phase` ends: steps_per_phase * (phase + 1), capped at phases.total_steps, or the --max-
    steps override.
    """
    if max_steps is not None:
        return int(max_steps)
    target = int(cfg["phases"]["steps_per_phase"]) * (int(phase) + 1)
    total = cfg["phases"].get("total_steps")
    return min(target, int(total)) if total else target


PILOT_DONE, PHASE_DONE_FMT = "pilot.done", "phase_{}.done"
FINISHED, STOPPED, POOL_FAILED = "FINISHED", "STOPPED", "POOL_FAILED"


def is_dev_run(backend: str, allow_dev: bool) -> bool:
    """A dev run: the stub backend, or dev tasks allowed (pilot-on-dev / smoke)."""
    return backend == "stub" or bool(allow_dev)


def check_grpo_config(cfg: dict[str, Any], backend: str, allow_dev: bool, pilot: bool = False) -> None:
    """Refuse configs a run must not start with."""
    workers = (cfg.get("verifier") or {}).get("workers")
    if not is_dev_run(backend, allow_dev) and workers is None:
        raise SystemExit("verifier.workers is null: set the pool size in the config")
    if workers is not None and int(workers) < 1:
        raise SystemExit(f"verifier.workers must be >= 1, got {workers!r}")
    if not is_dev_run(backend, allow_dev) and cfg.get("base_model"):
        from ptw.train.provenance import DevModelError, check_not_dev_model

        try:
            check_not_dev_model(cfg["base_model"], "base_model")
        except DevModelError as e:
            raise SystemExit(str(e)) from e
    raw_timeout = (cfg.get("verifier") or {}).get("pool_timeout_s", "auto")
    if raw_timeout != "auto" and (not isinstance(raw_timeout, int | float) or raw_timeout <= 0):
        raise SystemExit(f"verifier.pool_timeout_s must be 'auto' or seconds > 0 (bounded), got {raw_timeout!r}")
    pool_fail_steps(cfg)
    if pilot:
        pb = cfg.get("pilot")
        if not isinstance(pb, dict) or int(pb.get("steps", 0)) < 1:
            raise SystemExit("--pilot needs a `pilot` block with steps >= 1 in the config")
    ph = cfg.get("phases") or {}
    spp, total = int(ph.get("steps_per_phase", 0)), ph.get("total_steps")
    if spp < 1:
        raise SystemExit("phases.steps_per_phase must be >= 1")
    if total is not None and int(total) % spp:
        raise SystemExit(f"phases.total_steps {total} is not a whole number of phases of {spp}")
    init = ph.get("difficulty_weights_init") or {}
    if init and (any(float(v) < 0 for v in init.values()) or sum(float(v) for v in init.values()) <= 0):
        raise SystemExit(f"phases.difficulty_weights_init must be >= 0 with a positive sum, got {init!r}")
    if not 0 <= float(ph.get("difficulty_weight_floor", DEFAULT_WEIGHT_FLOOR)) < 1:
        raise SystemExit("phases.difficulty_weight_floor must be in [0, 1)")


def last_checkpoint_step(output_dir: str | os.PathLike[str]) -> int:
    """Highest N of a complete checkpoint-N (trainer_state.json present) in output_dir; 0 if none."""
    best = 0
    d = Path(output_dir)
    if d.is_dir():
        for c in d.glob("checkpoint-*"):
            tail = c.name.split("-")[-1]
            if tail.isdigit() and (c / "trainer_state.json").exists():
                best = max(best, int(tail))
    return best


def median_step_s(output_dir: str | os.PathLike[str], last: int = 20) -> float | None:
    """Median `since_last_s` of the last `last` diagnostics records (the first record of each process is skipped: it
    includes model load and the first generation).
    """
    p = Path(output_dir) / "diagnostics.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    ts = [
        float(r["since_last_s"])
        for r in recs
        if r.get("mode", "train") == "train" and "since_last_s" in r and not r.get("first_in_process", False)
    ][-last:]
    return round(statistics.median(ts), 2) if ts else None


def run_status(cfg: dict[str, Any], output_dir: str, pilot: bool = False) -> dict[str, Any]:
    """Where a run stands (for `--plan` and the job script): done step, next phase and its target, projected time."""
    done = last_checkpoint_step(output_dir)
    out = Path(output_dir)
    spp = int(cfg["phases"]["steps_per_phase"])
    if pilot:
        total = int(cfg["pilot"]["steps"])
        finished = (out / PILOT_DONE).exists() or done >= total
        nxt, target = (None, total) if finished else ("pilot", total)
    else:
        total = int(cfg["phases"].get("total_steps") or 0) or None
        finished = (out / FINISHED).exists() or (total is not None and done >= total)
        nxt = None if finished else done // spp
        target = phase_target(cfg, nxt) if nxt is not None else done
    step_s = median_step_s(output_dir)
    remaining = max(0, target - done) if nxt is not None else 0
    return {
        "run_dir": str(out),
        "done_step": done,
        "next_phase": nxt,
        "target_step": target,
        "total_steps": total,
        "finished": finished,
        "stopped_marker": (out / STOPPED).exists(),
        "pool_failed": (out / POOL_FAILED).exists(),
        "median_step_s": step_s,
        "projected_s": round(remaining * step_s) if step_s is not None and nxt is not None else None,
        "workers": (cfg.get("verifier") or {}).get("workers"),
        "base_model": cfg.get("base_model"),
    }


def status_shell(st: dict[str, Any]) -> str:
    """run_status as shell assignments (`eval "$(python -m ptw.train.grpo ... --plan)"`); None -> none."""
    import shlex

    keys = {
        "RUN_DIR": "run_dir",
        "DONE_STEP": "done_step",
        "NEXT_PHASE": "next_phase",
        "TARGET_STEP": "target_step",
        "TOTAL_STEPS": "total_steps",
        "FINISHED": "finished",
        "POOL_FAILED": "pool_failed",
        "STEP_S": "median_step_s",
        "PROJECTED_S": "projected_s",
        "WORKERS": "workers",
        "MODEL": "base_model",
    }
    out = []
    for var, k in keys.items():
        v = st[k]
        v = "none" if v is None else (int(v) if isinstance(v, bool) else v)
        out.append(f"{var}={shlex.quote(str(v))}")
    return "\n".join(out)


POOL_TIMEOUT_MARGIN_S = 60.0


def pool_timeout_s(cfg: dict[str, Any], catalog: Catalog) -> float:
    """Client-side bound on one verify_group call."""
    vcfg = cfg.get("verifier") or {}
    raw = vcfg.get("pool_timeout_s", "auto")
    if raw is None:
        raise SystemExit("verifier.pool_timeout_s must be a number of seconds or 'auto', not null (unbounded)")
    if raw != "auto":
        t = float(raw)
        if not t > 0:
            raise SystemExit(f"verifier.pool_timeout_s must be > 0, got {raw!r}")
        return t
    budget_s = float(catalog.vcfg["budget"]["mtc_max_seconds"])
    max_actions = int(catalog.vcfg["plan"]["max_actions"])
    clients = int(vcfg.get("clients", 4))
    g = int((cfg.get("grpo") or {}).get("num_generations", 8))
    workers = max(1, int(vcfg.get("workers") or 1))
    waves = math.ceil(clients * g / workers)
    return budget_s * max_actions * waves + float(vcfg.get("pool_timeout_margin_s", POOL_TIMEOUT_MARGIN_S))


def make_verifier(
    backend: str,
    socket_path: str | None,
    cfg: dict[str, Any],
    catalog: Catalog,
    recorder: VerifyRecorder | None = None,
) -> GroupVerifier:
    if backend == "stub":
        from ptw.backends.stub import StubBackend

        return SequentialVerifier(StubBackend(catalog), catalog)
    if backend == "moveit":
        from ptw.backends.moveit_client import MoveItBackend

        vcfg = cfg.get("verifier", {})
        path = socket_path or vcfg.get("socket", "/tmp/ptw.sock")
        n = int(vcfg.get("clients", 4))
        timeout = pool_timeout_s(cfg, catalog)
        log.info("verifier pool client timeout per group: %.0f s", timeout)
        return PoolVerifier([MoveItBackend(path, pool_timeout_s=timeout) for _ in range(n)], recorder=recorder)
    raise ValueError(f"unknown backend {backend!r}")


def grpo_args(cfg: dict[str, Any], output_dir: str, max_steps: int) -> Any:
    from trl import GRPOConfig

    g = cfg["grpo"]
    ck = cfg.get("checkpoint", {})
    vl = cfg.get("vllm") or {}
    use_vllm = bool(vl.get("enabled", True)) if vl else False
    kw: dict[str, Any] = dict(
        output_dir=output_dir,
        run_name=cfg.get("run_name"),
        max_steps=max_steps,
        num_generations=int(g["num_generations"]),
        per_device_train_batch_size=int(g["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(g["gradient_accumulation_steps"]),
        max_completion_length=int(g["max_completion_length"]),
        temperature=float(g["temperature"]),
        beta=float(g["beta"]),
        learning_rate=float(g["learning_rate"]),
        lr_scheduler_type=g["lr_scheduler_type"],
        warmup_steps=int(g.get("warmup_steps", 0)),
        loss_type=g["loss_type"],
        scale_rewards=g["scale_rewards"],
        mask_truncated_completions=bool(g.get("mask_truncated_completions", False)),
        num_iterations=int(g.get("num_iterations", 1)),
        bf16=bool(g.get("bf16", True)),
        gradient_checkpointing=bool(g.get("gradient_checkpointing", True)),
        model_init_kwargs={"dtype": "bfloat16" if g.get("bf16", True) else "float32"},
        chat_template_kwargs=g.get("chat_template_kwargs"),
        logging_steps=1,
        save_strategy="steps",
        save_steps=int(ck.get("every_steps", 25)),
        save_total_limit=int(ck.get("keep", 3)),
        report_to=g.get("report_to", "none"),
        log_completions=bool(g.get("log_completions", False)),
        disable_tqdm=True,
        seed=int(cfg.get("seed", 0)),
        use_vllm=use_vllm,
    )
    if use_vllm:
        kw.update(
            vllm_mode=vl.get("mode", "server"),
            vllm_server_port=int(vl.get("port", 8000)),
            vllm_gpu_memory_utilization=float(vl.get("gpu_memory_utilization", 0.85)),
        )
    return GRPOConfig(**kw)


def lora_config(cfg: dict[str, Any]) -> Any:
    from peft import LoraConfig

    lc = cfg["lora"]
    if lc.get("bias", "none") != "none":
        raise ValueError("LoRA bias must be 'none' (vLLM weight sync merges LoRA deltas without bias)")
    target = LORA_TARGETS.get(lc["target"], lc["target"])
    return LoraConfig(
        r=int(lc["r"]),
        lora_alpha=int(lc["alpha"]),
        lora_dropout=float(lc["dropout"]),
        bias="none",
        target_modules=target,
        task_type="CAUSAL_LM",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ptw.train.grpo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--phase", type=int, default=None, help="phase k: train to steps_per_phase * (k + 1)")
    which.add_argument("--pilot", action="store_true", help="short pilot run from the config's pilot block")
    ap.add_argument(
        "--plan",
        action="store_true",
        help="print the run's status as shell assignments (next phase, projected time, workers, model) and exit",
    )
    ap.add_argument(
        "--backend", choices=("stub", "moveit"), default=None, help="default: the config's verifier.backend"
    )
    ap.add_argument("--socket", default=None, help="verifier pool socket (moveit backend)")
    ap.add_argument("--tasks", default=None, help="tasks.jsonl (default: the config's dataset; $PTW_TASKS expands)")
    ap.add_argument("--output-dir", "--out", dest="output_dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="override the phase's target global step")
    ap.add_argument(
        "--allow-dev",
        action="store_true",
        help="pilot / dev run: allow split 'dev' tasks with a real backend (default: the config's allow_dev)",
    )
    return ap


def resolve_output_dir(cfg: dict[str, Any], output_dir: str | None, pilot: bool) -> str:
    """--output-dir, else the pilot block's output_dir (pilot), else the config's output_dir, else runs/<run_name> (pilot:
    <that>_pilot, so a pilot never shares checkpoints with the main run).
    """
    if output_dir:
        return output_dir
    if pilot and (cfg.get("pilot") or {}).get("output_dir"):
        return str(cfg["pilot"]["output_dir"])
    base = cfg.get("output_dir") or str(ROOT / "runs" / cfg["run_name"])
    return f"{base}_pilot" if pilot else base


def _gpu_peaks_from_csv(path: str | None) -> dict[str, int] | None:
    """Peak memory.used (MiB) per GPU index from an nvidia-smi CSV log ("[stage,]index, memory.used" per line)."""
    if not path or not Path(path).exists():
        return None
    peaks: dict[str, int] = {}
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[-1].isdigit() or not parts[-2].isdigit():
            continue
        idx, used = parts[-2], int(parts[-1])
        peaks[idx] = max(peaks.get(idx, 0), used)
    return peaks or None


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    cfg = load_train_config(a.config)
    pilot = bool(a.pilot)
    output_dir = resolve_output_dir(cfg, a.output_dir, pilot)
    if a.plan:
        print(status_shell(run_status(cfg, output_dir, pilot)))
        return 0
    if a.phase is None and not pilot:
        raise SystemExit("pass --phase K or --pilot (or --plan)")
    backend = a.backend or cfg.get("verifier", {}).get("backend", "moveit")
    allow_dev = bool(a.allow_dev or ((cfg.get("pilot") or {}) if pilot else cfg).get("allow_dev", False))
    check_grpo_config(cfg, backend, allow_dev, pilot)  # before anything heavy is imported or loaded
    if not HAVE_TRL:
        raise SystemExit("the ML stack (trl, torch) is not installed in this environment")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from ptw.gen.scenes import default_catalog

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    done = last_checkpoint_step(output_dir)
    last = str(Path(output_dir) / f"checkpoint-{done}") if done else None
    if pilot:
        target = int(a.max_steps or cfg["pilot"]["steps"])
        tag = "pilot"
    else:
        target = phase_target(cfg, a.phase, a.max_steps)
        tag = f"phase {a.phase}"
    old_fail = Path(output_dir) / POOL_FAILED
    if old_fail.exists():
        raise SystemExit(
            f"{old_fail} exists ({old_fail.read_text().strip()}): the verifier pool failed in an earlier process. "
            f"Check the pool log, fix the pool, then remove the marker to resume from the checkpoint"
        )
    if done >= target:
        print(f"{tag}: checkpoint at step {done} >= target {target}; nothing to do")
        return 0
    spp = int(cfg["phases"]["steps_per_phase"])
    if not pilot and done < spp * a.phase:
        log.warning(
            "resuming at step %d, before phase %d's start (%d): earlier phases are not complete",
            done,
            a.phase,
            spp * a.phase,
        )
    (Path(output_dir) / STOPPED).unlink(missing_ok=True)

    tasks_path = a.tasks or ((cfg.get("pilot") or {}).get("dataset") if pilot else None) or cfg.get("dataset")
    if not tasks_path or "$" in str(tasks_path):
        raise SystemExit(f"no tasks file (got {tasks_path!r}); pass --tasks or set the environment variable it uses")
    catalog = default_catalog()
    recorder = VerifyRecorder(float(catalog.vcfg["budget"]["mtc_max_seconds"])) if pilot else None
    verifier = make_verifier(backend, a.socket, cfg, catalog, recorder)
    reward = VerifierReward(
        verifier, catalog, max_concurrency=int(cfg.get("verifier", {}).get("concurrency", 8)), allow_dev=allow_dev
    )
    if pilot:
        reward.steps_log = Path(output_dir) / "pilot_steps.jsonl"
    tasks = load_tasks(tasks_path)
    check_task_provenance(tasks, reward.verifier_version, allow_dev)  # before any model is loaded
    variant = cfg["variant"]
    from datasets import Dataset

    rows = build_rows(tasks, variant)
    args = grpo_args(cfg, output_dir, target)
    g = cfg["grpo"]
    prompts_per_step = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size
    prompts_per_step //= args.num_generations
    if g.get("prompts_per_step") and int(g["prompts_per_step"]) != prompts_per_step:
        raise SystemExit(f"prompts_per_step {g['prompts_per_step']} != batch x accumulation / G = {prompts_per_step}")
    if args.steps_per_generation != args.gradient_accumulation_steps or args.num_iterations != 1:
        log.warning("generation is not once per optimizer step: diagnostics are per generation batch")
    # one phase = one epoch of TRL's sampler over exactly steps x prompts_per_step rows, so every sampled row is used
    # once per phase and a resume (epoch = global_step // spp) re-permutes the same rows and skips the trained steps
    phase_steps = int(cfg["pilot"]["steps"]) if pilot else spp
    train_rows, sampling = phase_dataset(
        cfg, rows, output_dir, None if pilot else a.phase, phase_steps * prompts_per_step
    )
    dataset = Dataset.from_list(train_rows)

    sig = SigUSR1Stop().install()
    breaker = PoolCircuitBreaker(pool_fail_steps(cfg))
    trainer = PTWGRPOTrainer(
        model=cfg["base_model"],
        reward_funcs=[reward],
        args=args,
        train_dataset=dataset,
        peft_config=lora_config(cfg),
        callbacks=[sig],
        masked_share_alert=float(cfg.get("verifier", {}).get("masked_share_alert", 0.05)),
        circuit_breaker=breaker,
    )
    summary = {
        "phase": "pilot" if pilot else a.phase,
        "target_step": target,
        "resume_from": last,
        "backend": backend,
        "verifier_version": reward.verifier_version,
        "dev_only": reward.is_stub or allow_dev,
        "allow_dev": allow_dev,
        "workers": cfg.get("verifier", {}).get("workers"),
        "pool_timeout_s": pool_timeout_s(cfg, catalog) if backend == "moveit" else None,
        "pool_fail_steps": breaker.limit,
        "splits": {
            s: sum(str(t.get("split")) == s for t in tasks) for s in sorted({str(t.get("split")) for t in tasks})
        },
        "variant": variant,
        "base_model": cfg["base_model"],
        "tasks": str(tasks_path),
        "n_tasks": len(tasks),
        "labels": {k: sum(t["label"] == k for t in tasks) for k in LABELS},
        "difficulty_source": {
            s: sum(r["difficulty_source"] == s for r in rows) for s in {r["difficulty_source"] for r in rows}
        },
        "difficulty_sampling": sampling,
        "num_generations": args.num_generations,
        "prompts_per_step": prompts_per_step,
        "max_completion_length": args.max_completion_length,
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": getattr(args.lr_scheduler_type, "value", str(args.lr_scheduler_type)),
        "loss_type": args.loss_type,
        "loss_note": LOSS_NOTE,
        "scale_rewards": args.scale_rewards,
        "temperature": args.temperature,
        "mask_truncated_completions": args.mask_truncated_completions,
        "use_vllm": args.use_vllm,
        "lora": cfg["lora"],
        **trainer.ptw_param_counts,
        "reward_cfg": reward.reward_cfg,
    }
    print("PTW GRPO run:", json.dumps(summary, default=str))
    run_tag = "pilot" if pilot else f"phase{a.phase}"
    if trainer.accelerator.is_main_process:
        with open(Path(output_dir) / f"run_config_{run_tag}.json", "w") as f:
            json.dump(summary, f, indent=1, default=str)
        if sampling is not None and not sampling.get("reused"):
            write_json_atomic(weights_path(output_dir, None if pilot else a.phase), sampling)
    stats0 = verifier.stats() if pilot and isinstance(verifier, PoolVerifier) else None

    def pilot_record(partial: bool, reason: str) -> dict[str, Any]:
        return write_pilot_measurements(
            Path(output_dir), cfg, recorder, verifier, stats0, summary, int(trainer.state.global_step), target,
            partial=partial, reason=reason,
        )  # fmt: skip

    t0 = time.time()
    try:
        trainer.train(resume_from_checkpoint=last)
    except BaseException as e:
        if pilot and trainer.accelerator.is_main_process:
            try:
                pilot_record(True, f"exception: {type(e).__name__}: {e}")
            except Exception:  # noqa: BLE001 - never hide the original error
                log.exception("could not write the partial pilot measurements")
        raise
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    gs = int(trainer.state.global_step)
    print(f"{tag}: global step {gs}, wall {wall:.1f} s, peak GPU {peak:.2f} GiB")
    sig.uninstall()
    out = Path(output_dir)
    pool_failed = breaker.tripped_at is not None  # also at the target step: the next phase would hit the same pool
    if not trainer.accelerator.is_main_process:
        if pool_failed:
            return EXIT_POOL_FAILED
        return EXIT_STOPPED if sig.requested and gs < target else 0
    if pool_failed:  # before the SIGUSR1 case: a failing pool must not look like a clean stop
        if pilot:
            pilot_record(True, "pool_failed")
        (out / POOL_FAILED).write_text(json.dumps({**breaker.marker(), "target_step": target, "phase": run_tag}) + "\n")
        print(f"verifier pool failed on {breaker.streak} consecutive steps; checkpoint at step {gs}; "
              f"exit {EXIT_POOL_FAILED}")  # fmt: skip
        return EXIT_POOL_FAILED
    if sig.requested and gs < target:
        if pilot:
            pilot_record(True, "sigusr1")
        (out / STOPPED).write_text(json.dumps({"global_step": gs, "target_step": target, "phase": run_tag}) + "\n")
        print(f"stopped at step {gs} (SIGUSR1) before target {target}; checkpoint saved; exit {EXIT_STOPPED}")
        return EXIT_STOPPED
    done_rec = {"global_step": gs, "target_step": target, "wall_s": round(wall, 1), "median_step_s": median_step_s(out)}
    if pilot:
        meas = pilot_record(False, "done")
        print("PTW GRPO pilot measurements:", json.dumps(meas, default=str))
        (out / PILOT_DONE).write_text(json.dumps(done_rec) + "\n")
        return 0
    (out / PHASE_DONE_FMT.format(a.phase)).write_text(json.dumps(done_rec) + "\n")
    total = cfg["phases"].get("total_steps")
    if total and gs >= int(total):
        (out / FINISHED).write_text(json.dumps(done_rec) + "\n")
        print(f"run finished at step {gs} (total_steps {total})")
    return 0


PILOT_MEASUREMENTS = "pilot_measurements.json"
RUN_TARGET_HOURS = 20


def write_pilot_measurements(
    out: Path,
    cfg: dict[str, Any],
    recorder: VerifyRecorder | None,
    verifier: Any,
    stats0: dict[str, Any] | None,
    run_summary: dict[str, Any],
    global_step: int,
    target_step: int,
    partial: bool,
    reason: str,
) -> dict[str, Any]:
    """Write <out>/pilot_measurements.json: the recorder's timing and throughput measurements, GPU memory (torch peaks of this process and
    the job's nvidia-smi log), the budget rule from the measured step time, and whether the pilot reached its target
    (partial false) or stopped early (partial true: SIGUSR1 or an exception, with whatever steps exist).
    """
    stats1 = verifier.stats() if isinstance(verifier, PoolVerifier) else None
    meas: dict[str, Any] = {
        "partial": bool(partial),
        "reason": reason,
        "global_step": int(global_step),
        "target_step": int(target_step),
        "steps_recorded": len(recorder.steps) if recorder is not None else 0,
    }
    meas.update(recorder.summary(stats0, stats1) if recorder is not None else {})
    cuda = torch is not None and torch.cuda.is_available()
    meas["5_peak_gpu"] = {
        "trainer_torch_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "trainer_torch_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
        "nvidia_smi_peak_mib_by_gpu": _gpu_peaks_from_csv(os.environ.get("PTW_GPU_MEM_CSV")),
        "trainer_cuda_alloc_counters_by_gpu": cuda_memory_counters(),
        "micro_batch": (cfg.get("grpo") or {}).get("per_device_train_batch_size"),
        "gradient_accumulation_steps": (cfg.get("grpo") or {}).get("gradient_accumulation_steps"),
    }
    timeout = run_summary.get("pool_timeout_s")
    p99 = meas.get("group_wall_s_p99")
    meas["group_wall_vs_timeout"] = {
        "group_wall_s_p99": p99,
        "pool_timeout_s": timeout,
        "p99_over_timeout": round(p99 / timeout, 3) if p99 is not None and timeout else None,
    }
    meas["budget_rule"] = budget_projection(cfg, median_step_s(out))
    meas["warnings"] = pilot_warnings(meas)
    for w in meas["warnings"]:
        log.warning("pilot: %s", w)
    meas.update(
        dev_only=run_summary.get("dev_only"),
        workers=run_summary.get("workers"),
        verifier_version=run_summary.get("verifier_version"),
    )
    path = out / PILOT_MEASUREMENTS
    if path.exists():
        try:
            old_step = json.loads(path.read_text()).get("global_step", "old")
        except ValueError:
            old_step = "old"
        path.replace(out / f"pilot_measurements.{old_step}.json")
    path.write_text(json.dumps(meas, indent=1, default=str))
    return meas


def pilot_warnings(meas: dict[str, Any]) -> list[str]:
    """Warnings for pilot_measurements.json: allocator retries or OOMs on any GPU of the trainer, groups the pool did not
    answer, and a group wall-time p99 within 20% of pool_timeout_s.
    """
    out = []
    counters = (meas.get("5_peak_gpu") or {}).get("trainer_cuda_alloc_counters_by_gpu") or {}
    for gpu, c in sorted(counters.items()):
        if c.get("num_alloc_retries", 0) > 0 or c.get("num_ooms", 0) > 0:
            out.append(
                f"GPU {gpu}: {c.get('num_alloc_retries', 0)} CUDA allocator retries, {c.get('num_ooms', 0)} OOMs: "
                f"the micro-batch is at the memory limit (steps {meas.get('cuda_alloc_event_steps')}); consider a "
                f"smaller per_device_train_batch_size"
            )
    errs = meas.get("group_errors") or {}
    if errs:
        out.append(f"groups without rollouts from the pool: {errs} (masked; see group_wall_vs_timeout)")
    gw = meas.get("group_wall_vs_timeout") or {}
    ratio = gw.get("p99_over_timeout")
    if ratio is not None and ratio >= PILOT_P99_TIMEOUT_WARN:
        out.append(
            f"group wall p99 {gw.get('group_wall_s_p99')} s is {ratio:.0%} of pool_timeout_s {gw.get('pool_timeout_s')}"
            f" s: the bound is near the real tail, not a hang bound with room"
        )
    return out


PILOT_P99_TIMEOUT_WARN = 0.8


def budget_projection(
    cfg: dict[str, Any],
    step_s: float | None,
    job_hours: float = 23.5,
    stop_margin_min: float | None = None,
    load_min: float = 10.0,
) -> dict[str, Any]:
    """The budget rule from a measured step time: hours for the whole run, whole phases per one-day job (wall time minus
    the SIGUSR1 margin and a load allowance), jobs needed, and whether the run exceeds a 20-hour budget."""
    if not step_s:
        return {"median_step_s": None}
    spp = int(cfg["phases"]["steps_per_phase"])
    total = int(cfg["phases"].get("total_steps") or spp)
    margin = (
        stop_margin_min
        if stop_margin_min is not None
        else float(cfg.get("checkpoint", {}).get("stop_before_walltime_minutes", 25))
    )
    usable_s = job_hours * 3600 - (margin + load_min) * 60
    phase_s = spp * step_s
    per_job = int(usable_s // phase_s)
    run_hours = round(total * step_s / 3600, 2)
    g = cfg.get("grpo") or {}
    return {
        "median_step_s": step_s,
        "step_target_s": 120,
        "step_within_target": step_s <= 120,
        "phase_hours": round(phase_s / 3600, 2),
        "run_hours": run_hours,
        "run_target_hours": RUN_TARGET_HOURS,
        "over_budget": run_hours > RUN_TARGET_HOURS,
        "batch_shape": f"{g.get('per_device_train_batch_size')} x {g.get('gradient_accumulation_steps')}",
        "job_hours": job_hours,
        "phases_per_job": per_job,
        "jobs_needed": math.ceil((total // spp) / per_job) if per_job else None,
        "fits": per_job >= 1,
        "cut_needed": per_job < 1,
    }


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "EXIT_POOL_FAILED",
    "EXIT_STOPPED",
    "EpochRepeatSampler",
    "GroupFixup",
    "PTWGRPOTrainer",
    "PoolCircuitBreaker",
    "PoolVerifier",
    "SampleOutcome",
    "SequentialVerifier",
    "SigUSR1Stop",
    "Verdict",
    "VerifyRecorder",
    "VerifierReward",
    "assert_vision_frozen",
    "build_rows",
    "budget_projection",
    "check_grpo_config",
    "check_loss_settings",
    "check_task_provenance",
    "group_fixup",
    "run_status",
    "step_diagnostics",
]
