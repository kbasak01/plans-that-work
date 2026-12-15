"""Model runners that write results/<row>/predictions.jsonl.

    python -m ptw.eval.runners vllm --model DIR --tasks FILE --row NAME --prompt-variant main
    python -m ptw.eval.runners anthropic --tasks FILE --row NAME --model claude-sonnet-5-5 --mode batch

The vLLM runner decodes with the per-scene plan schema as structured output. The Anthropic runner caches raw responses
under results/<row>/raw/ and checks a spending budget from the environment before each launch.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic

from ptw.core.config import ROOT, load_verifier_config
from ptw.core.scene import Scene
from ptw.core.schema import PlanParseError, parse_output, to_json
from ptw.eval.api_schema import anthropic_plan_schema, unwrap

RESULTS_DIR = ROOT / "results"
LEDGER_NAME = "api_spend.jsonl"
MAX_TOKENS = 384
THINKING: dict[str, str] = {"type": "between_tools"}
SCHEMA_MODE = "output_config.format json_schema"
DEFAULT_PRICE_IN_PER_MTOK = 2.0
DEFAULT_PRICE_OUT_PER_MTOK = 10.0
DEFAULT_BUDGET_USD = 50.0
DEFAULT_TOKENS_IN = 2000  # conservative per-call estimate when nothing is logged for the model yet
DEFAULT_TOKENS_OUT = 120
MIN_MEASURED_CALLS = 10  # below this many logged calls the defaults are a floor
REVISION_TOKENS_FACTOR = 2.0  # input tokens of a feedback-loop revision vs a zero-shot call (two turns, four images)
BATCH_PRICE_FACTOR = 0.5
MAX_BATCH_REQUESTS = 100_000  # API limit per batch
MAX_BATCH_BYTES = 200_000_000  # API limit 256 MB per batch; headroom for JSON overhead
DEFAULT_POLL_S = 60.0
MAX_RETRIES = 6
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 60.0
RETRY_STATUS = frozenset({429, 529})
FAILED_RESULTS = frozenset({"errored", "expired", "canceled", "missing"})
CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ROW_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

BuildMessages = Callable[[dict[str, Any]], tuple[str | None, list[dict[str, Any]]]]
Log = Callable[[str], None]


class BudgetExceeded(RuntimeError):
    """The projected or next call would exceed the API budget."""


class RunnerError(RuntimeError):
    pass


# --- money --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Prices:
    in_per_mtok: float
    out_per_mtok: float

    def usd(self, tokens_in: float, tokens_out: float, batch: bool = False) -> float:
        cost = (tokens_in * self.in_per_mtok + tokens_out * self.out_per_mtok) / 1e6
        return cost * (BATCH_PRICE_FACTOR if batch else 1.0)


@dataclass(frozen=True)
class Projection:
    row: str
    model: str
    mode: str
    n_calls: int
    n_cached: int
    n_pending: int
    tokens_in_per_call: float
    tokens_out_per_call: float
    tokens_source: str
    prices: Prices
    projected_usd: float
    spent_usd: float
    budget_usd: float

    @property
    def remaining_usd(self) -> float:
        return self.budget_usd - self.spent_usd

    @property
    def ok(self) -> bool:
        return self.projected_usd <= self.remaining_usd

    def text(self) -> str:
        batch = f" x {BATCH_PRICE_FACTOR} (batch)" if self.mode == "batch" else ""
        return (
            f"[budget] row={self.row} model={self.model} mode={self.mode}: {self.n_calls} uncached calls "
            f"({self.n_cached} cached, {self.n_pending} in submitted batches) x ({self.tokens_in_per_call:.1f} in + "
            f"{self.tokens_out_per_call:.1f} out tokens/call, {self.tokens_source}) x "
            f"(${self.prices.in_per_mtok:.2f} in / ${self.prices.out_per_mtok:.2f} out per MTok){batch} "
            f"= ${self.projected_usd:.4f} projected; spent ${self.spent_usd:.4f} of ${self.budget_usd:.2f}, "
            f"remaining ${self.remaining_usd:.4f} -> {'OK' if self.ok else 'REFUSED (over budget)'}"
        )


def read_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def spent_usd(rows: Iterable[dict[str, Any]]) -> float:
    return sum(float(r.get("usd") or 0.0) for r in rows)


def tokens_per_call(rows: Iterable[dict[str, Any]], model: str, revision: int = 0) -> tuple[float, float, str]:
    """Per-call token estimate for `model` that must not underestimate."""
    if revision > 0:
        return _revision_tokens_per_call(list(rows), model)
    calls, max_in, max_out = 0, 0.0, 0.0
    for r in rows:
        if int(r.get("revision") or 0) > 0:
            continue
        n = int(r.get("calls") or 0)
        if r.get("model") == model and r.get("tokens_in") is not None and n > 0:
            calls += n
            max_in = max(max_in, int(r["tokens_in"]) / n)
            max_out = max(max_out, int(r.get("tokens_out") or 0) / n)
    if calls == 0:
        return float(DEFAULT_TOKENS_IN), float(DEFAULT_TOKENS_OUT), "default estimate (nothing logged for model)"
    if calls < MIN_MEASURED_CALLS:
        tin, tout = max(max_in, DEFAULT_TOKENS_IN), max(max_out, DEFAULT_TOKENS_OUT)
        return (
            tin,
            tout,
            (
                f"max of {calls} logged calls ({max_in:.0f} in / {max_out:.0f} out) floored at defaults "
                f"{DEFAULT_TOKENS_IN} / {DEFAULT_TOKENS_OUT} (fewer than {MIN_MEASURED_CALLS} real calls)"
            ),
        )
    return max_in, max_out, f"measured max per call over {calls} logged calls"


def _revision_tokens_per_call(rows: list[dict[str, Any]], model: str) -> tuple[float, float, str]:
    """Revision estimate: the measured max per revision call once MIN_MEASURED_CALLS revision calls are logged (lines with
    "revision" > 0); before that, max(REVISION_TOKENS_FACTOR x the zero-shot input estimate, the measured revision max)
    in and max(zero-shot out estimate, measured revision max) out.
    """
    rev = [r for r in rows if int(r.get("revision") or 0) > 0]
    calls, max_in, max_out = 0, 0.0, 0.0
    for r in rev:
        n = int(r.get("calls") or 0)
        if r.get("model") == model and r.get("tokens_in") is not None and n > 0:
            calls += n
            max_in = max(max_in, int(r["tokens_in"]) / n)
            max_out = max(max_out, int(r.get("tokens_out") or 0) / n)
    if calls >= MIN_MEASURED_CALLS:
        return max_in, max_out, f"measured max per revision call over {calls} logged revision calls"
    tin, tout, src = tokens_per_call([r for r in rows if not int(r.get("revision") or 0) > 0], model)
    return (
        max(tin * REVISION_TOKENS_FACTOR, max_in),
        max(tout, max_out),
        f"revision: {REVISION_TOKENS_FACTOR:g} x input of the zero-shot estimate ({src}); {calls} revision calls logged",
    )


def append_ledger(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# --- ids, files, SDK objects --------------------------------------------------------------------------------------
def _safe(raw: str, pattern: str, max_len: int | None) -> str:
    out = re.sub(pattern, "_", raw)
    if out != raw or (max_len is not None and len(out) > max_len):
        digest = hashlib.sha1(raw.encode()).hexdigest()[:10]  # keeps sanitized ids distinct
        keep = (max_len or len(out) + 11) - 11
        out = f"{out[:keep]}_{digest}"
    return out


def custom_id_for(task_id: str, revision: int = 0) -> str:
    """Batch custom_id: task_id or task_id_rev<k>, sanitized to ^[A-Za-z0-9_-]{1,64}$ (deterministic)."""
    return _safe(task_id if revision == 0 else f"{task_id}_rev{revision}", r"[^A-Za-z0-9_-]", 64)


def cache_name(task_id: str, revision: int = 0) -> str:
    base = _safe(task_id, r"[^A-Za-z0-9_.-]", None)
    return f"{base}.json" if revision == 0 else f"{base}_rev{revision}.json"


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict(mode="json")
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    raise TypeError(f"cannot convert {type(obj).__name__} to a dict")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _redact_images(params: dict[str, Any]) -> dict[str, Any]:
    """Request params as stored next to the response: base64 image data replaced by its sha256 and length."""
    out = copy.deepcopy(params)
    for m in out.get("messages", []):
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            src = b.get("source") if isinstance(b, dict) else None
            if isinstance(src, dict) and isinstance(src.get("data"), str):
                data = src.pop("data")
                src["sha256"] = hashlib.sha256(data.encode()).hexdigest()
                src["b64_chars"] = len(data)
    return out


def _usage(resp: dict[str, Any]) -> tuple[int, int]:
    u = resp.get("usage") or {}
    tin = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return tin, int(u.get("output_tokens") or 0)


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _retryable(e: Exception) -> bool:
    if isinstance(e, anthropic.RateLimitError | anthropic.OverloadedError):
        return True
    if isinstance(e, anthropic.APIStatusError):
        body = e.body if isinstance(e.body, dict) else {}
        err = body.get("error") if isinstance(body.get("error"), dict) else {}
        return e.status_code in RETRY_STATUS or err.get("type") == "overloaded_error"
    return False


# --- the runner ---------------------------------------------------------------------------------------------------
class AnthropicRunner:
    """Anthropic API baseline runner."""

    def __init__(
        self,
        row: str,
        model: str,
        build_messages: BuildMessages,
        *,
        mode: str = "sync",
        client: Any | None = None,
        results_dir: Path | str = RESULTS_DIR,
        prices: Prices = Prices(DEFAULT_PRICE_IN_PER_MTOK, DEFAULT_PRICE_OUT_PER_MTOK),
        budget_usd: float = DEFAULT_BUDGET_USD,
        retry_failed: bool = False,
        poll_s: float = DEFAULT_POLL_S,
        max_retries: int = MAX_RETRIES,
        max_batch_bytes: int = MAX_BATCH_BYTES,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Log | None = None,
    ) -> None:
        if not model:
            raise ValueError("model is required (no default model)")
        if not ROW_RE.match(row):
            raise ValueError(f"row name must match {ROW_RE.pattern}: {row!r}")
        if mode not in ("sync", "batch"):
            raise ValueError(f"mode must be sync or batch, not {mode!r}")
        self.row, self.model, self.mode = row, model, mode
        self.build_messages = build_messages
        self._client = client
        self.results_dir = Path(results_dir)
        self.prices, self.budget_usd = prices, float(budget_usd)
        self.retry_failed = retry_failed
        self.poll_s, self.max_retries, self.max_batch_bytes = poll_s, max_retries, max_batch_bytes
        self.sleep, self.clock = sleep, clock
        self.log: Log = log or (lambda s: print(s, flush=True))
        vcfg = load_verifier_config()
        self.regions = list(vcfg["regions"])
        self.max_actions = int(vcfg["plan"]["max_actions"])
        self.n_calls = self.n_cached = 0
        self.usd = 0.0
        self.batch_ids: list[str] = []

    # paths
    @property
    def row_dir(self) -> Path:
        return self.results_dir / self.row

    @property
    def raw_dir(self) -> Path:
        return self.row_dir / "raw"

    @property
    def ledger_path(self) -> Path:
        return self.results_dir / LEDGER_NAME

    def cache_path(self, task_id: str, revision: int = 0) -> Path:
        return self.raw_dir / cache_name(task_id, revision)

    @property
    def client(self) -> Any:
        if self._client is None:
            # max_retries=0: retries are ours (bounded, logged, same model). Credentials come from the environment.
            self._client = anthropic.Anthropic(max_retries=0)
        return self._client

    # scene vocabulary and request
    def vocab(self, task: dict[str, Any]) -> tuple[list[str], list[str], int]:
        ids = Scene.from_dict(task).ids()
        return ids, self.regions, int(task.get("max_actions") or self.max_actions)

    def request_params(
        self,
        task: dict[str, Any],
        messages_override: tuple[str | None, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        system, messages = messages_override if messages_override is not None else self.build_messages(task)
        ids, regions, max_actions = self.vocab(task)
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "messages": messages,
            "thinking": dict(THINKING),
            "output_config": {
                "format": {"type": "json_schema", "schema": anthropic_plan_schema(ids, regions, max_actions)}
            },
        }
        if system is not None:
            params["system"] = system
        return params

    # cache
    def request_sha(
        self, task: dict[str, Any], messages_override: tuple[str | None, list[dict[str, Any]]] | None = None
    ) -> str:
        """sha256 of the exact request this run would send for `task` (prompt, images, schema, parameters)."""
        return _canonical_sha(self.request_params(task, messages_override))

    def _load_cached(self, task_id: str, revision: int, request_sha256: str | None = None) -> dict[str, Any] | None:
        """The cached record, or None."""
        path = self.cache_path(task_id, revision)
        if not path.exists():
            return None
        rec = _read_json(path)
        if rec.get("model_requested") != self.model:
            raise RunnerError(
                f"{path} was produced with model {rec.get('model_requested')!r}, this run asks for {self.model!r}; "
                "one row is one model: use another --row"
            )
        if request_sha256 is not None and rec.get("request_sha256") != request_sha256:
            raise RunnerError(
                f"{path} answers a different request than this run would send (prompt, prompt variant, images, schema "
                "or parameters changed); one row is one prompt: use another --row, or delete the stale cache entry"
            )
        if self.retry_failed and rec.get("result_type") in FAILED_RESULTS:
            return None
        return rec

    def _record(
        self,
        task_id: str,
        revision: int,
        params_redacted: dict[str, Any],
        request_sha256: str,
        result_type: str,
        response: dict[str, Any] | None,
        **extra: Any,
    ) -> dict[str, Any]:
        return {
            "row": self.row,
            "task_id": task_id,
            "revision": revision,
            "model_requested": self.model,
            "request": params_redacted,
            "request_sha256": request_sha256,
            "ts": _now(),
            "result_type": result_type,
            "response": response,
            **extra,
        }

    # predictions
    def prediction(self, rec: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
        base = {"task_id": task["task_id"], "revisions": int(rec.get("revision", 0))}
        rtype = rec.get("result_type")
        if rtype != "succeeded":
            err = rec.get("error")
            detail = json.dumps(err, sort_keys=True) if err else "no result"
            return base | {
                "raw_text": "",
                "plan": None,
                "parse_error": f"api_{rtype}:{detail}",
                "tokens_in": 0,
                "tokens_out": 0,
                "latency_s": None,
                "stop_reason": None,
                "model": self.model,
            }
        resp = rec["response"]
        text = "".join(b.get("text", "") for b in resp.get("content") or [] if b.get("type") == "text")
        stop = resp.get("stop_reason")
        tin, tout = _usage(resp)
        plan, err = None, None
        if stop == "refusal":
            cat = (resp.get("stop_details") or {}).get("category")
            err = f"refusal:{cat}" if cat else "refusal"
        elif stop == "max_tokens":
            err = f"max_tokens:{MAX_TOKENS}"
        else:
            ids, regions, max_actions = self.vocab(task)
            try:
                plan = json.loads(to_json(parse_output(unwrap(text), ids, regions, max_actions)))
            except PlanParseError as e:
                err = f"{e.kind}:{e.detail}"
        return base | {
            "raw_text": text,
            "plan": plan,
            "parse_error": err,
            "tokens_in": tin,
            "tokens_out": tout,
            "latency_s": rec.get("latency_s"),
            "stop_reason": stop,
            "model": resp.get("model") or self.model,
        }

    # budget
    def _pending_keys(self) -> set[tuple[str, int]]:
        keys: set[tuple[str, int]] = set()
        for pend in self._pending_batches():
            keys |= {(e["task_id"], int(e["revision"])) for e in _read_json(pend)["entries"].values()}
        return keys

    def projection(self, tasks: Sequence[dict[str, Any]], revision: int = 0) -> Projection:
        """Cost of the calls this run would make."""
        pending = self._pending_keys()
        n_calls = n_cached = n_pending = 0
        for t in tasks:
            # revision 0 is the zero-shot request; later revisions are built by the feedback loop (messages_override),
            # so only their model is checked here and run_one checks the exact request
            sha = self.request_sha(t) if revision == 0 else None
            if self._load_cached(t["task_id"], revision, sha) is not None:
                n_cached += 1
            elif (t["task_id"], revision) in pending:
                n_pending += 1
            else:
                n_calls += 1
        rows = read_ledger(self.ledger_path)
        tin, tout, source = tokens_per_call(rows, self.model, revision)
        per_call = self.prices.usd(tin, tout, batch=self.mode == "batch")
        return Projection(
            row=self.row,
            model=self.model,
            mode=self.mode,
            n_calls=n_calls,
            n_cached=n_cached,
            n_pending=n_pending,
            tokens_in_per_call=tin,
            tokens_out_per_call=tout,
            tokens_source=source,
            prices=self.prices,
            projected_usd=n_calls * per_call,
            spent_usd=spent_usd(rows),
            budget_usd=self.budget_usd,
        )

    def check_budget(self, tasks: Sequence[dict[str, Any]], revision: int = 0) -> Projection:
        proj = self.projection(tasks, revision)
        self.log(proj.text())
        if not proj.ok:
            raise BudgetExceeded(
                f"projected ${proj.projected_usd:.4f} exceeds the remaining ${proj.remaining_usd:.4f} "
                f"(budget ${proj.budget_usd:.2f} minus ${proj.spent_usd:.4f} in {self.ledger_path}); nothing sent"
            )
        return proj

    def _check_next_call(self, revision: int = 0) -> None:
        rows = read_ledger(self.ledger_path)
        tin, tout, _ = tokens_per_call(rows, self.model, revision)
        est, spent = self.prices.usd(tin, tout), spent_usd(rows)
        if spent + est > self.budget_usd:
            raise BudgetExceeded(
                f"next call (~${est:.4f}) would exceed the budget: spent ${spent:.4f} of ${self.budget_usd:.2f}"
            )

    def _log_spend(self, model: str, calls: int, tin: int, tout: int, batch: bool, revision: int = 0) -> float:
        usd = self.prices.usd(tin, tout, batch=batch)
        entry = {"ts": _now(), "purpose": self.row, "model": model, "calls": calls}
        entry |= {"tokens_in": tin, "tokens_out": tout, "usd": round(usd, 6)}
        if revision > 0:
            entry["revision"] = revision
        append_ledger(self.ledger_path, entry)
        self.usd += usd
        return usd

    # sync
    def _create(self, params: dict[str, Any]) -> tuple[dict[str, Any], float]:
        attempt = 0
        while True:
            t0 = self.clock()
            try:
                msg = self.client.messages.create(**params)
                return _as_dict(msg), self.clock() - t0
            except anthropic.APIStatusError as e:
                if not _retryable(e) or attempt >= self.max_retries:
                    raise
                delay = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt)
                ra = e.response.headers.get("retry-after") if e.response is not None else None
                try:
                    delay = min(BACKOFF_CAP_S, max(delay, float(ra))) if ra else delay
                except ValueError:
                    pass
                attempt += 1
                self.log(f"[retry] HTTP {e.status_code}; attempt {attempt}/{self.max_retries} in {delay:.1f} s")
                self.sleep(delay)

    def run_one(
        self,
        task: dict[str, Any],
        revision: int = 0,
        messages_override: tuple[str | None, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """One sync request (or its cached result) -> prediction dict, always a normal (non-batch) request."""
        params = self.request_params(task, messages_override)
        rec = self._load_cached(task["task_id"], revision, _canonical_sha(params))
        if rec is not None:
            self.n_cached += 1
            return self.prediction(rec, task)
        self._check_next_call(revision)
        resp, latency = self._create(params)
        self.n_calls += 1
        rec = self._record(
            task["task_id"],
            revision,
            _redact_images(params),
            _canonical_sha(params),
            "succeeded",
            resp,
            mode="sync",
            latency_s=round(latency, 3),
        )
        _write_json(self.cache_path(task["task_id"], revision), rec)
        tin, tout = _usage(resp)
        self._log_spend(resp.get("model") or self.model, 1, tin, tout, batch=False, revision=revision)
        pred = self.prediction(rec, task)
        if pred["parse_error"]:
            self.log(f"[format] {task['task_id']} rev{revision}: {pred['parse_error'][:200]}")
        return pred

    # batch
    def _pending_batches(self) -> list[Path]:
        d = self.raw_dir / "_batches"
        if not d.exists():
            return []
        return sorted(p for p in d.glob("*.json") if not _read_json(p).get("collected"))

    def _submit(self, todo: Sequence[tuple[dict[str, Any], int]]) -> list[Path]:
        entries: dict[str, dict[str, Any]] = {}
        requests: list[tuple[dict[str, Any], int]] = []
        for task, rev in todo:
            cid = custom_id_for(task["task_id"], rev)
            if cid in entries:
                raise RunnerError(f"custom_id collision: {cid!r} (task {task['task_id']!r}, revision {rev})")
            params = self.request_params(task)
            entries[cid] = {
                "task_id": task["task_id"],
                "revision": rev,
                "request": _redact_images(params),
                "request_sha256": _canonical_sha(params),
            }
            req = {"custom_id": cid, "params": params}
            requests.append((req, len(json.dumps(req))))
        chunks: list[list[dict[str, Any]]] = []
        size = 0
        for req, n in requests:
            if not chunks or len(chunks[-1]) >= MAX_BATCH_REQUESTS or size + n > self.max_batch_bytes:
                chunks.append([])
                size = 0
            chunks[-1].append(req)
            size += n
        paths = []
        for chunk in chunks:
            batch = _as_dict(self.client.messages.batches.create(requests=chunk))
            bid = batch["id"]
            self.n_calls += len(chunk)
            self.batch_ids.append(bid)
            pend = {
                "batch_id": bid,
                "row": self.row,
                "model_requested": self.model,
                "submitted": _now(),
                "collected": False,
                "entries": {r["custom_id"]: entries[r["custom_id"]] for r in chunk},
            }
            path = self.raw_dir / "_batches" / f"{_safe(bid, r'[^A-Za-z0-9_.-]', None)}.json"
            _write_json(path, pend)  # before polling: a crash from here on resumes this batch
            self.log(f"[batch] submitted {bid} with {len(chunk)} requests")
            paths.append(path)
        return paths

    def _collect(self, pend_path: Path) -> None:
        pend = _read_json(pend_path)
        bid = pend["batch_id"]
        t0 = self.clock()
        while True:
            b = _as_dict(self.client.messages.batches.retrieve(bid))
            if b.get("processing_status") == "ended":
                break
            self.log(f"[batch] {bid} {b.get('processing_status')} {b.get('request_counts')}; next poll {self.poll_s} s")
            self.sleep(self.poll_s)
        elapsed = round(self.clock() - t0, 1)
        seen: set[str] = set()
        n_ok = tin = tout = 0
        models: set[str] = set()
        for item in self.client.messages.batches.results(bid):
            d = _as_dict(item)
            cid = d["custom_id"]
            entry = pend["entries"].get(cid)
            if entry is None:
                self.log(f"[batch] {bid}: result for unknown custom_id {cid!r} ignored")
                continue
            seen.add(cid)
            res = d["result"]
            rtype = res.get("type")
            response = res.get("message") if rtype == "succeeded" else None
            rec = self._record(
                entry["task_id"],
                int(entry["revision"]),
                entry["request"],
                entry["request_sha256"],
                rtype,
                response,
                mode="batch",
                batch_id=bid,
                custom_id=cid,
                latency_s=None,
                batch_elapsed_s=elapsed,
                error=res.get("error"),
            )
            _write_json(self.cache_path(entry["task_id"], int(entry["revision"])), rec)
            if response is not None:
                a, b_ = _usage(response)
                n_ok, tin, tout = n_ok + 1, tin + a, tout + b_
                models.add(response.get("model") or self.model)
            else:
                self.log(f"[batch] {bid}: {cid} {rtype} -> Format failure ({res.get('error')})")
        for cid in sorted(set(pend["entries"]) - seen):
            entry = pend["entries"][cid]
            rec = self._record(
                entry["task_id"],
                int(entry["revision"]),
                entry["request"],
                entry["request_sha256"],
                "missing",
                None,
                mode="batch",
                batch_id=bid,
                custom_id=cid,
                latency_s=None,
                error={"message": "custom_id absent from the batch results"},
            )
            _write_json(self.cache_path(entry["task_id"], int(entry["revision"])), rec)
            self.log(f"[batch] {bid}: {cid} missing from results -> Format failure")
        if n_ok:
            model = models.pop() if len(models) == 1 else ",".join(sorted(models))
            self._log_spend(model, n_ok, tin, tout, batch=True)
        pend["collected"], pend["collected_ts"] = True, _now()
        pend["n_succeeded"], pend["n_failed"] = n_ok, len(pend["entries"]) - n_ok
        _write_json(pend_path, pend)
        self.log(f"[batch] {bid} collected: {n_ok} succeeded, {len(pend['entries']) - n_ok} failed, {elapsed} s")

    # whole row
    def run(self, tasks: Sequence[dict[str, Any]], revision: int = 0) -> list[dict[str, Any]]:
        """Run every task (zero-shot, one revision index), write predictions.jsonl and provenance."""
        ids = [t["task_id"] for t in tasks]
        if len(set(ids)) != len(ids):
            raise RunnerError("duplicate task_id in the task list")
        if self.mode == "batch":
            for pend in self._pending_batches():  # already submitted: collect before counting new cost
                self.log(f"[batch] resuming {pend.name}")
                self._collect(pend)
        self.check_budget(tasks, revision)
        if self.mode == "sync":
            preds = [self.run_one(t, revision) for t in tasks]
        else:
            todo = [
                (t, revision) for t in tasks if self._load_cached(t["task_id"], revision, self.request_sha(t)) is None
            ]
            self.n_cached += len(tasks) - len(todo)
            if todo:
                for pend in self._submit(todo):
                    self._collect(pend)
            preds = []
            for t in tasks:
                rec = self._load_cached(t["task_id"], revision, self.request_sha(t))
                if rec is None:  # retry_failed and the resubmission failed again: read it as it is
                    rec = _read_json(self.cache_path(t["task_id"], revision))
                preds.append(self.prediction(rec, t))
        self.write_predictions(preds)
        self.write_provenance(tasks, revision)
        return preds

    def write_predictions(self, preds: Sequence[dict[str, Any]]) -> Path:
        path = self.row_dir / "predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        os.replace(tmp, path)
        return path

    def write_provenance(self, tasks: Sequence[dict[str, Any]], revision: int = 0) -> Path:
        """Merge a `provenance` block into results/<row>/metrics.json (other keys belong to the scorer)."""
        models, dates = set(), set()
        for t in tasks:
            path = self.cache_path(t["task_id"], revision)
            if not path.exists():
                continue
            rec = _read_json(path)
            if rec.get("response"):
                models.add(rec["response"].get("model"))
            dates.add(str(rec.get("ts", ""))[:10])
        rows = read_ledger(self.ledger_path)
        prov = {
            "runner": "AnthropicRunner",
            "provider": "anthropic",
            "sdk": f"anthropic=={anthropic.__version__}",
            "model_requested": self.model,
            "model": sorted(models)[0] if len(models) == 1 else sorted(m for m in models if m),
            "request_dates": sorted(d for d in dates if d),
            "thinking": dict(THINKING),
            "max_tokens": MAX_TOKENS,
            "schema_mode": SCHEMA_MODE,
            "fallbacks": None,
            "mode": self.mode,
            "revision": revision,
            "n_tasks": len(tasks),
            "n_calls": self.n_calls,
            "n_cached": self.n_cached,
            "usd": round(self.usd, 6),
            "usd_row_total": round(spent_usd(r for r in rows if r.get("purpose") == self.row), 6),
            "prices_per_mtok": {"in": self.prices.in_per_mtok, "out": self.prices.out_per_mtok},
            "batch_ids": list(self.batch_ids),
            "written": _now(),
        }
        path = self.row_dir / "metrics.json"
        metrics = _read_json(path) if path.exists() else {}
        metrics["provenance"] = prov
        _write_json(path, metrics)
        return path


FP_SAMPLES = 16  # byte samples per safetensors file, evenly spaced over its tensor data
FP_SAMPLE_BYTES = 1 << 16
FP_MAX_HEADER = 100 * 2**20


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _safetensors_fingerprint(path: Path) -> dict[str, Any]:
    """Header (8-byte little-endian length + header JSON), file size and FP_SAMPLES evenly spaced FP_SAMPLE_BYTES samples
    of the tensor data.
    """
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise RunnerError(f"{path}: not a safetensors file (shorter than 8 bytes)")
        n = int.from_bytes(head, "little")
        if n > FP_MAX_HEADER or 8 + n > size:
            raise RunnerError(f"{path}: implausible safetensors header length {n}")
        header = f.read(n)
        start = 8 + n
        span = max(0, size - start - FP_SAMPLE_BYTES)
        h = hashlib.sha256()
        offsets = sorted({start + (span * k) // max(1, FP_SAMPLES - 1) for k in range(FP_SAMPLES)})
        for off in offsets:
            f.seek(off)
            h.update(f.read(FP_SAMPLE_BYTES))
    return {"header_sha256": _sha_bytes(head + header), "size": size, "samples_sha256": h.hexdigest()}


def _hf_snapshot(model: str) -> Path | None:
    """Local snapshot directory of a hub id from the HF cache, offline (no network); None if it is not cached."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model, local_files_only=True))
    except Exception:  # not cached locally, or not a repo id
        return None


def model_fingerprint(model: str) -> dict[str, Any]:
    """What identifies the weights behind `model` without reading them all."""
    local = Path(model)
    if local.is_dir():
        d, source, revision = local.resolve(), "local_dir", None
    else:
        snap = _hf_snapshot(model)
        if snap is None:
            return {"source": "hub_unresolved", "revision": None, "sha256": None, "path": None, "files": []}
        d, source, revision = snap, "hf_cache", snap.name
    cfg = d / "config.json"
    if not cfg.is_file():
        raise RunnerError(f"{d}: no config.json, so the model cannot be fingerprinted for the cache key")
    entries: dict[str, Any] = {"config.json": _sha_bytes(cfg.read_bytes())}
    index = d / "model.safetensors.index.json"
    if index.is_file():
        entries[index.name] = _sha_bytes(index.read_bytes())
    for w in sorted(d.glob("*.safetensors")):
        entries[w.name] = _safetensors_fingerprint(w)
    for w in sorted(d.glob("*.bin")):
        entries[w.name] = {"size": w.stat().st_size}
    return {
        "source": source,
        "revision": revision,
        "sha256": _canonical_sha(entries),
        "path": str(d),
        "files": sorted(entries),
    }


class VLLMRunner:
    """Local vLLM runner: offline `vllm.LLM.chat` with the per-scene plan_schema as structured output."""

    RUNNER = "VLLMRunner"
    BACKEND = "xgrammar"
    SCHEMA_MODE = "vllm structured_outputs json=plan_schema (backend xgrammar, {ws})"
    WHITESPACE_MODES = {"compact": "compact JSON: disable_any_whitespace", "any": "any whitespace"}
    VARIANTS = ("blind", "main", "privileged")
    DEFAULT_BATCH_SIZE = 32
    DEFAULT_GPU_MEM_UTIL = 0.7
    DEFAULT_MAX_MODEL_LEN = 4096

    def __init__(
        self,
        row: str,
        model: str,
        build_messages: Callable[..., tuple[str | None, list[dict[str, Any]]]],
        *,
        variant: str = "main",
        llm: Any | None = None,
        results_dir: Path | str = RESULTS_DIR,
        temperature: float = 0.0,
        max_tokens: int = MAX_TOKENS,
        seed: int = 0,
        batch_size: int = DEFAULT_BATCH_SIZE,
        gpu_memory_utilization: float = DEFAULT_GPU_MEM_UTIL,
        max_model_len: int = DEFAULT_MAX_MODEL_LEN,
        prompt_version: str | None = None,
        compact_json: bool = True,
        clock: Callable[[], float] = time.monotonic,
        log: Log | None = None,
        allow_dev: bool = False,
    ) -> None:
        if not model:
            raise ValueError("model is required (no default model)")
        if not ROW_RE.match(row):
            raise ValueError(f"row name must match {ROW_RE.pattern}: {row!r}")
        self.allow_dev = bool(allow_dev)
        if not self.allow_dev:
            from ptw.train.provenance import check_not_dev_model

            check_not_dev_model(model, "model")
        if variant not in self.VARIANTS:
            raise ValueError(f"prompt variant must be one of {self.VARIANTS}, not {variant!r}")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.row, self.model, self.variant = row, model, variant
        self.build_messages = build_messages
        self._llm = llm
        self.results_dir = Path(results_dir)
        self.temperature, self.max_tokens, self.seed = float(temperature), int(max_tokens), int(seed)
        self.batch_size = int(batch_size)
        self.gpu_memory_utilization, self.max_model_len = float(gpu_memory_utilization), int(max_model_len)
        if prompt_version is None:
            from ptw.train.prompt import PROMPT_VERSION as prompt_version
        self.prompt_version = str(prompt_version)
        self.compact_json = bool(compact_json)
        self.json_whitespace = "compact" if self.compact_json else "any"
        self.schema_mode = self.SCHEMA_MODE.format(ws=self.WHITESPACE_MODES[self.json_whitespace])
        self._fingerprint: dict[str, Any] | None = None
        self.clock = clock
        self.log: Log = log or (lambda s: print(s, flush=True))
        vcfg = load_verifier_config()
        self.regions = list(vcfg["regions"])
        self.max_actions = int(vcfg["plan"]["max_actions"])
        self.n_generated = self.n_cached = self.n_chat_calls = 0
        self.gpu_name: str | None = None
        self.llm_built_s: float | None = None

    # paths
    @property
    def row_dir(self) -> Path:
        return self.results_dir / self.row

    @property
    def raw_dir(self) -> Path:
        return self.row_dir / "raw"

    def cache_path(self, task_id: str, revision: int = 0) -> Path:
        return self.raw_dir / cache_name(task_id, revision)

    # engine
    def llm_kwargs(self) -> dict[str, Any]:
        """Arguments of vllm.LLM(...) when the engine is built here (not when `llm` was injected)."""
        n_images = 0 if self.variant == "blind" else 2
        return {
            "model": self.model,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "limit_mm_per_prompt": {"image": n_images, "video": 0},
            "seed": self.seed,
            "structured_outputs_config": {"backend": self.BACKEND, "disable_any_whitespace": self.compact_json},
        }

    @property
    def llm(self) -> Any:
        if self._llm is None:
            import vllm  # heavy: imported only when something has to be generated

            t0 = self.clock()
            self._llm = vllm.LLM(**self.llm_kwargs())
            self.llm_built_s = round(self.clock() - t0, 1)
            if self.model_fingerprint["source"] == "hub_unresolved":
                self._fingerprint = None  # the engine may have just downloaded the weights: resolve again
            try:
                import torch

                self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            except Exception:  # provenance only
                self.gpu_name = None
        return self._llm

    # model identity
    @property
    def model_fingerprint(self) -> dict[str, Any]:
        if self._fingerprint is None:
            self._fingerprint = model_fingerprint(self.model)
        return self._fingerprint

    def fingerprint_key(self) -> dict[str, Any]:
        """The part of the fingerprint that enters the request hash (not the machine-specific path)."""
        fp = self.model_fingerprint
        return {k: fp[k] for k in ("source", "revision", "sha256")}

    # scene vocabulary and request
    def vocab(self, task: dict[str, Any]) -> tuple[list[str], list[str], int]:
        ids = Scene.from_dict(task).ids()
        return ids, self.regions, int(task.get("max_actions") or self.max_actions)

    def schema(self, task: dict[str, Any]) -> dict[str, Any]:
        from ptw.core.schema import plan_schema

        return plan_schema(*self.vocab(task))

    def conversation(
        self,
        task: dict[str, Any],
        messages_override: tuple[str | None, list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Chat messages for LLM.chat: the system message first, then the builder's user turn(s)."""
        if messages_override is not None:
            system, messages = messages_override
        else:
            system, messages = self.build_messages(task, variant=self.variant, fmt="openai")
        head = [{"role": "system", "content": system}] if system is not None else []
        return head + list(messages)

    def sampling_spec(self, task: dict[str, Any]) -> dict[str, Any]:
        """Plain-dict form of the request's SamplingParams (what is hashed and stored)."""
        return {
            "n": 1,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "structured_outputs": {"json": self.schema(task)},
        }

    def request(
        self,
        task: dict[str, Any],
        messages_override: tuple[str | None, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_fingerprint": self.fingerprint_key(),
            "prompt_version": self.prompt_version,
            "variant": self.variant,
            "messages": self.conversation(task, messages_override),
            "sampling": self.sampling_spec(task),
            "structured_outputs_backend": self.BACKEND,
            "json_whitespace": self.json_whitespace,
        }

    @staticmethod
    def redact(request: dict[str, Any]) -> dict[str, Any]:
        """The request as stored and hashed: each image_url data URI replaced by its sha256 and length."""
        out = copy.deepcopy(request)
        for m in out.get("messages", []):
            content = m.get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                iu = b.get("image_url") if isinstance(b, dict) else None
                if isinstance(iu, dict) and isinstance(iu.get("url"), str) and iu["url"].startswith("data:"):
                    url = iu.pop("url")
                    iu["sha256"] = hashlib.sha256(url.encode()).hexdigest()
                    iu["url_chars"] = len(url)
        return out

    def request_sha(
        self, task: dict[str, Any], messages_override: tuple[str | None, list[dict[str, Any]]] | None = None
    ) -> str:
        return _canonical_sha(self.redact(self.request(task, messages_override)))

    @staticmethod
    def sampling_params(spec: dict[str, Any]) -> Any:
        from vllm.sampling_params import SamplingParams, StructuredOutputsParams

        kw = {k: v for k, v in spec.items() if k != "structured_outputs"}
        return SamplingParams(**kw, structured_outputs=StructuredOutputsParams(**spec["structured_outputs"]))

    # cache
    def _load_cached(self, task_id: str, revision: int, request_sha256: str | None = None) -> dict[str, Any] | None:
        """The cached record, or None."""
        path = self.cache_path(task_id, revision)
        if not path.exists():
            return None
        rec = _read_json(path)
        if rec.get("model_requested") != self.model:
            raise RunnerError(
                f"{path} was produced with model {rec.get('model_requested')!r}, this run asks for {self.model!r}; "
                "one row is one model: use another --row"
            )
        if request_sha256 is not None and rec.get("request_sha256") != request_sha256:
            raise RunnerError(
                f"{path} answers a different request than this run would send (prompt, prompt variant, images, schema "
                "sampling parameters, JSON whitespace or the model's weights/config changed); one row is one prompt and "
                "one checkpoint: use another --row, or delete the stale cache entry"
            )
        return rec

    # generation
    def _generate(self, todo: Sequence[tuple[dict[str, Any], int, dict[str, Any]]]) -> None:
        """Generate `todo` = [(task, revision, request)] in batches; write one cache record per request."""
        try:
            vllm_version = importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            vllm_version = None
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start : start + self.batch_size]
            convs = [req["messages"] for _, _, req in chunk]
            sps = [self.sampling_params(req["sampling"]) for _, _, req in chunk]
            llm = self.llm
            fp_key = self.fingerprint_key()  # after the engine build (a hub id may only now be in the HF cache)
            for _, _, req in chunk:
                req["model_fingerprint"] = fp_key
            t0 = self.clock()
            outs = list(llm.chat(convs, sampling_params=sps, use_tqdm=False))
            wall = self.clock() - t0
            self.n_chat_calls += 1
            if len(outs) != len(chunk):
                raise RunnerError(f"LLM.chat returned {len(outs)} outputs for {len(chunk)} conversations")
            self.n_generated += len(chunk)
            for (task, rev, req), out in zip(chunk, outs, strict=True):
                comp = out.outputs[0]
                red = self.redact(req)
                rec = {
                    "row": self.row,
                    "task_id": task["task_id"],
                    "revision": rev,
                    "model_requested": self.model,
                    "model_fingerprint": self.model_fingerprint,
                    "request": red,
                    "request_sha256": _canonical_sha(red),
                    "ts": _now(),
                    "result_type": "succeeded",
                    "response": {
                        "text": comp.text,
                        "finish_reason": comp.finish_reason,
                        "stop_reason": comp.stop_reason,
                        "tokens_in": len(out.prompt_token_ids or []),
                        "tokens_out": len(comp.token_ids or []),
                        "model": self.model,
                    },
                    "latency_s": round(wall / len(chunk), 4),
                    "latency_mode": "batch_share",
                    "batch_wall_s": round(wall, 3),
                    "batch_size": len(chunk),
                    "vllm_version": vllm_version,
                    "gpu": self.gpu_name,
                }
                _write_json(self.cache_path(task["task_id"], rev), rec)
            self.log(f"[vllm] generated {len(chunk)} in {wall:.1f} s ({start + len(chunk)}/{len(todo)} uncached)")

    # predictions
    def prediction(self, rec: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
        """Same keys as AnthropicRunner.prediction. stop_reason is vLLM's finish_reason (stop | length | abort)."""
        resp = rec["response"]
        text = resp.get("text") or ""
        finish = resp.get("finish_reason")
        plan, err = None, None
        if finish == "length":
            err = f"max_tokens:{self.max_tokens}"
        elif finish != "stop":
            err = f"vllm_{finish}"
        else:
            ids, regions, max_actions = self.vocab(task)
            try:
                plan = json.loads(to_json(parse_output(text, ids, regions, max_actions)))
            except PlanParseError as e:
                err = f"{e.kind}:{e.detail}"
        return {
            "task_id": task["task_id"],
            "revisions": int(rec.get("revision", 0)),
            "raw_text": text,
            "plan": plan,
            "parse_error": err,
            "tokens_in": int(resp.get("tokens_in") or 0),
            "tokens_out": int(resp.get("tokens_out") or 0),
            "latency_s": rec.get("latency_s"),
            "stop_reason": finish,
            "model": resp.get("model") or self.model,
        }

    def _predict(self, items: Sequence[tuple[dict[str, Any], int, dict[str, Any] | None]]) -> list[dict[str, Any]]:
        """items = [(task, revision, messages_override or None)] -> predictions, generating only uncached ones."""
        requests, todo = [], []
        for task, rev, override in items:
            req = self.request(task, override)
            sha = _canonical_sha(self.redact(req))
            requests.append(sha)
            if self._load_cached(task["task_id"], rev, sha) is None:
                todo.append((task, rev, req))
        self.n_cached += len(items) - len(todo)
        if todo:
            self._generate(todo)
            # the fingerprint may have resolved during the engine build: hash the requests as they were written
            requests = [_canonical_sha(self.redact(self.request(t, o))) for t, _, o in items]
        preds = []
        for (task, rev, _), sha in zip(items, requests, strict=True):
            rec = self._load_cached(task["task_id"], rev, sha)
            if rec is None:
                raise RunnerError(f"no cache record for {task['task_id']} rev{rev} after generation")
            pred = self.prediction(rec, task)
            if pred["parse_error"]:
                self.log(f"[format] {task['task_id']} rev{rev}: {pred['parse_error'][:200]}")
            preds.append(pred)
        return preds

    def run_one(
        self,
        task: dict[str, Any],
        revision: int = 0,
        messages_override: tuple[str | None, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """One request (or its cached result) -> prediction dict. feedback loop calls this per revision."""
        return self._predict([(task, revision, messages_override)])[0]

    def run(self, tasks: Sequence[dict[str, Any]], revision: int = 0) -> list[dict[str, Any]]:
        """Run every task (zero-shot, one revision index), write predictions.jsonl and provenance."""
        ids = [t["task_id"] for t in tasks]
        if len(set(ids)) != len(ids):
            raise RunnerError("duplicate task_id in the task list")
        preds = self._predict([(t, revision, None) for t in tasks])
        self.write_predictions(preds)
        self.write_provenance(tasks, revision)
        return preds

    def write_predictions(self, preds: Sequence[dict[str, Any]]) -> Path:
        path = self.row_dir / "predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        os.replace(tmp, path)
        return path

    def _model_path(self) -> str | None:
        """Local directory of the weights: the model argument if it is a directory, else the HF cache snapshot."""
        return self.model_fingerprint.get("path")

    def write_provenance(self, tasks: Sequence[dict[str, Any]], revision: int = 0) -> Path:
        """Merge a `provenance` block into results/<row>/metrics.json (other keys belong to the scorer)."""
        dates, gpus, versions = set(), set(), set()
        for t in tasks:
            path = self.cache_path(t["task_id"], revision)
            if not path.exists():
                continue
            rec = _read_json(path)
            dates.add(str(rec.get("ts", ""))[:10])
            gpus.add(rec.get("gpu"))
            versions.add(rec.get("vllm_version"))
        spec = {k: v for k, v in self.sampling_spec(tasks[0]).items() if k != "structured_outputs"} if tasks else {}

        def one(values: set[Any]) -> Any:
            vals = sorted(v for v in values if v)
            return vals[0] if len(vals) == 1 else vals

        prov = {
            "runner": self.RUNNER,
            "provider": "vllm",
            "vllm": one(versions),
            "model_requested": self.model,
            "model": self.model,
            "model_path": self._model_path(),
            "model_fingerprint": self.model_fingerprint,
            "allow_dev": self.allow_dev,
            "prompt_variant": self.variant,
            "prompt_version": self.prompt_version,
            "schema_mode": self.schema_mode,
            "json_whitespace": self.json_whitespace,
            "structured_outputs_backend": self.BACKEND,
            "sampling": spec,
            "max_tokens": self.max_tokens,
            "latency_mode": "batch_share",
            "batch_size": self.batch_size,
            "engine": {k: v for k, v in self.llm_kwargs().items() if k != "model"},
            "gpu": one(gpus),
            "request_dates": sorted(d for d in dates if d),
            "revision": revision,
            "n_tasks": len(tasks),
            "n_generated": self.n_generated,
            "n_cached": self.n_cached,
            "written": _now(),
        }
        path = self.row_dir / "metrics.json"
        metrics = _read_json(path) if path.exists() else {}
        metrics["provenance"] = prov
        _write_json(path, metrics)
        return path


# --- CLI ----------------------------------------------------------------------------------------------------------
def load_tasks(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tasks.append(json.loads(line))
    return tasks[:limit] if limit is not None else tasks


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ptw.eval.runners", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="runner", required=True)
    a = sub.add_parser("anthropic", help="Anthropic API baseline")
    a.add_argument("--tasks", required=True, type=Path, help="task records (jsonl) with image_paths")
    a.add_argument("--row", required=True, help="results/<row>/ and the ledger's purpose")
    a.add_argument("--model", required=True, help="model id; there is no default")
    a.add_argument("--mode", required=True, choices=["sync", "batch"])
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--revision", type=int, default=0)
    a.add_argument("--dry-run", action="store_true", help="print the cost projection and exit; nothing is sent")
    a.add_argument(
        "--budget-usd", type=float, default=None, help=f"default {DEFAULT_BUDGET_USD} (or PTW_API_BUDGET_USD)"
    )
    a.add_argument("--price-in-per-mtok", type=float, default=None, help=f"default {DEFAULT_PRICE_IN_PER_MTOK}")
    a.add_argument("--price-out-per-mtok", type=float, default=None, help=f"default {DEFAULT_PRICE_OUT_PER_MTOK}")
    a.add_argument("--retry-failed", action="store_true", help="resend tasks cached as errored/expired/canceled")
    a.add_argument("--poll-s", type=float, default=DEFAULT_POLL_S)
    a.add_argument("--prompt-variant", default="main", help="passed to ptw.train.prompt.build_messages if it takes one")
    a.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    v = sub.add_parser("vllm", help="local vLLM runner, per-scene plan_schema as structured output")
    v.add_argument("--tasks", required=True, type=Path, help="task records (jsonl) with image_paths")
    v.add_argument("--row", required=True, help="results/<row>/")
    v.add_argument("--model", required=True, help="HF model id or local checkpoint directory; there is no default")
    v.add_argument("--prompt-variant", required=True, choices=list(VLLMRunner.VARIANTS))
    v.add_argument("--limit", type=int, default=None)
    v.add_argument("--gpu-mem-util", type=float, default=VLLMRunner.DEFAULT_GPU_MEM_UTIL)
    v.add_argument("--max-model-len", type=int, default=VLLMRunner.DEFAULT_MAX_MODEL_LEN)
    v.add_argument("--batch-size", type=int, default=VLLMRunner.DEFAULT_BATCH_SIZE, help="conversations per chat call")
    v.add_argument("--seed", type=int, default=0)
    ws = v.add_mutually_exclusive_group()
    ws.add_argument(
        "--any-whitespace",
        action="store_true",
        help="let the grammar allow any JSON whitespace (default: compact JSON, disable_any_whitespace)",
    )
    ws.add_argument("--compact-json", action="store_true", help="no-op: compact JSON is the default")
    v.add_argument(
        "--allow-dev",
        action="store_true",
        help="accept a dry-run model (its sft/merge provenance says allow_dev or dev_only); mechanics checks only",
    )
    v.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return ap


def _main_vllm(
    args: argparse.Namespace,
    build_messages: Callable[..., tuple[str | None, list[dict[str, Any]]]] | None,
    llm: Any | None,
) -> int:
    if build_messages is None:
        from ptw.train.prompt import build_messages
    tasks = load_tasks(args.tasks, args.limit)
    runner = VLLMRunner(
        args.row,
        args.model,
        build_messages,
        variant=args.prompt_variant,
        llm=llm,
        results_dir=args.results_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        compact_json=not args.any_whitespace,
        allow_dev=args.allow_dev,
    )
    preds = runner.run(tasks)
    n_fmt = sum(1 for p in preds if p["parse_error"])
    print(
        f"[done] {len(preds)} predictions -> {runner.row_dir / 'predictions.jsonl'}; {runner.n_generated} generated "
        f"in {runner.n_chat_calls} chat calls, {runner.n_cached} cached; {n_fmt} format failures"
    )
    return 0


def _flag_env_default(flag: float | None, env: str, default: float) -> float:
    """Explicit flag > variable already exported in this process > default."""
    if flag is not None:
        return float(flag)
    v = os.environ.get(env)
    return float(v) if v not in (None, "") else default


def resolve_money(args: argparse.Namespace) -> tuple[Prices, float]:
    prices = Prices(
        _flag_env_default(args.price_in_per_mtok, "PTW_API_PRICE_IN_PER_MTOK", DEFAULT_PRICE_IN_PER_MTOK),
        _flag_env_default(args.price_out_per_mtok, "PTW_API_PRICE_OUT_PER_MTOK", DEFAULT_PRICE_OUT_PER_MTOK),
    )
    return prices, _flag_env_default(args.budget_usd, "PTW_API_BUDGET_USD", DEFAULT_BUDGET_USD)


def _import_prompt_builder(variant: str) -> BuildMessages | None:
    try:
        from ptw.train.prompt import build_messages as bm
    except ImportError:
        return None
    if "variant" in inspect.signature(bm).parameters:
        return lambda task: bm(task, variant=variant)
    return bm


def main(
    argv: Sequence[str] | None = None,
    *,
    build_messages: BuildMessages | None = None,
    client: Any | None = None,
    sleep: Callable[[float], None] | None = None,
    llm: Any | None = None,
) -> int:
    """CLI entry."""
    args = build_parser().parse_args(argv)
    if args.runner == "vllm":
        return _main_vllm(args, build_messages, llm)
    if build_messages is None:
        build_messages = _import_prompt_builder(args.prompt_variant)
        if build_messages is None:
            print(
                "error: ptw.train.prompt.build_messages is missing. Nothing was sent.",
                file=sys.stderr,
            )
            return 4
    prices, budget = resolve_money(args)
    tasks = load_tasks(args.tasks, args.limit)
    runner = AnthropicRunner(
        args.row,
        args.model,
        build_messages,
        mode=args.mode,
        client=client,
        results_dir=args.results_dir,
        prices=prices,
        budget_usd=budget,
        retry_failed=args.retry_failed,
        poll_s=args.poll_s,
        sleep=sleep or time.sleep,
    )
    if args.dry_run:
        print(runner.projection(tasks, args.revision).text())
        print("dry run: nothing sent, nothing written")
        return 0
    try:
        preds = runner.run(tasks, revision=args.revision)
    except BudgetExceeded as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    n_fmt = sum(1 for p in preds if p["parse_error"])
    print(
        f"[done] {len(preds)} predictions -> {runner.row_dir / 'predictions.jsonl'}; {runner.n_calls} API calls, "
        f"{runner.n_cached} cached, ${runner.usd:.4f}; {n_fmt} format failures"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
