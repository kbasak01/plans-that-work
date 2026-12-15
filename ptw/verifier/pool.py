"""Verifier pool: N MoveIt workers, each paired with a lane process, behind one Unix socket.

Runs in the ML environment and imports nothing from ROS. Jobs share a queue and a verdict cache; a free slot prefers
jobs on a scene it has loaded recently. A crashed lane or worker is restarted and its job re-queued.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import select
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ptw.backends.moveit_client import MoveItBackend
from ptw.core.config import load_objects_config, load_verifier_config
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import Move, parse_output
from ptw.verifier.cache import VerdictCache
from ptw.verifier.lane import budget_cfg
from ptw.verifier.protocol import (
    UNCACHED_CODES,
    ActionResult,
    BackendTimeout,
    Outcome,
    ProtocolError,
    Rollout,
    WorkerDied,
)
from ptw.verifier.rosenv import (
    REPO,
    SAFE_DOMAINS,
    WORKER_PKG,
    clean_ros_env,
    lane_env,
    ros_worker_command,
    spawn_worker,
    stop_process,
    wait_ready,
)
from ptw.verifier.sequential import action_dict, budget_tuple, cache_key, verify_text

__all__ = [
    "Pool",
    "PoolConfig",
    "clean_ros_env",
    "ros_worker_command",
    "spawn_worker",
    "stop_process",
    "wait_ready",
]


_CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _proc_cpu_s(pid: int) -> float:
    """utime + stime of a live process from /proc (0 if gone)."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / _CLK
    except (OSError, IndexError, ValueError):
        return 0.0


# --- configuration and jobs ------------------------------------------------------------------------------------------


@dataclass
class PoolConfig:
    workers: int = 4
    socket_path: str | None = None  # client socket; None = in-process API only
    cache_path: str | None = None  # VerdictCache JSONL; None = in memory only
    ik_cache_dir: str | None = None  # the workers' persisted IK memo (cache/ik/<verifier_version>.json)
    domain_base: int = 40
    config_dir: str = str(REPO / "configs")
    work_dir: str | None = None  # worker sockets and logs; default: a fresh temp dir
    worker_cmd: list[str] | None = None  # template with {socket} {slot} {domain}; None = the ROS worker
    worker_pkg: str = str(WORKER_PKG)  # the ROS worker's package dir (A/B runs of another worker source tree)
    worker_env: dict[str, str] = field(default_factory=dict)
    plan_timeout_margin_s: float = 20.0
    op_timeout_s: float = 120.0  # worker socket timeout for load_scene / static_check / ping
    lane_timeout_s: float = 1800.0  # a lane that answers nothing for this long is treated as crashed
    max_requeues: int = 2
    startup_timeout_s: float = 180.0
    affinity: int = 16  # recent scene signatures remembered per slot


@dataclass(eq=False)
class _Job:
    key: str
    sig: str
    scene: dict[str, Any]
    action: dict[str, Any]
    budget: tuple[int, float]
    index: int
    requeues: int = 0
    done: threading.Event = field(default_factory=threading.Event)
    result: ActionResult | None = None
    error: Exception | None = None


class _LaneDied(Exception):
    pass


class _Slot:
    def __init__(self, index: int, work: Path) -> None:
        self.index = index
        self.sock = work / f"w{index}.sock"
        self.worker_log = work / f"w{index}.log"
        self.lane_log = work / f"lane{index}.log"
        self.worker: subprocess.Popen | None = None
        self.lane: subprocess.Popen | None = None
        self.recent: deque[str] = deque()
        self.direct: MoveItBackend | None = None  # forwarded load_scene/static_check/plan
        self.thread: threading.Thread | None = None
        self.dead = False
        self.busy_since: float | None = None
        self.forwarding = 0  # forwarded ops (load_scene / static_check / plan) in flight on this slot's worker
        self.cpu_done = {"workers": 0.0, "lanes": 0.0}
        self._rid = 0
        self.restart_lock = threading.Lock()
        self.gen = 0

    def remember(self, sig: str, n: int) -> None:
        if sig in self.recent:
            self.recent.remove(sig)
        self.recent.append(sig)
        while len(self.recent) > n:
            self.recent.popleft()

    def next_id(self) -> int:
        self._rid += 1
        return self._rid

    @property
    def worker_pid(self) -> int | None:
        return None if self.worker is None else self.worker.pid


class _VersionOnly:
    """What verify_plan/verify_refusal need from a backend when the actions go through the pool: version()."""

    def __init__(self, v: str) -> None:
        self._v = v

    def version(self) -> str:
        return self._v


def _stage_of(detail: Any) -> str:
    d = str(detail or "")
    if d.startswith("mtc: no solution at "):
        return d[len("mtc: no solution at ") :].split(";")[0].strip()
    return d.split(";")[0].split(":")[0].strip() or "unknown"


# --- the pool ------------------------------------------------------------------------------------------------------


class Pool:
    """Worker + lane per slot, a shared queue with signature affinity, singleflight and the verdict cache."""

    def __init__(self, config: PoolConfig) -> None:
        if config.workers < 1:
            raise ValueError("workers must be >= 1")
        self.cfg = config
        self.catalog = Catalog(load_objects_config(), load_verifier_config())
        self.cache = VerdictCache(config.cache_path)
        self.version = ""
        self._own_work = config.work_dir is None
        self.work = Path(config.work_dir or tempfile.mkdtemp(prefix="ptw_pool_"))
        self.slots = [_Slot(i, self.work) for i in range(config.workers)]
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queue: list[_Job] = []
        self._inflight: dict[str, _Job] = {}
        self._wsig: OrderedDict[str, int] = OrderedDict()  # worker signature -> slot (forwarded ops)
        self._closing = False
        self._started = False
        self._server: socketserver.UnixStreamServer | None = None
        self._t_start = time.monotonic()
        self._cpu0 = os.times()
        self._stats: Counter[str] = Counter()
        self.plan_results: Counter[str] = Counter()
        self.plan_fail_at: Counter[str] = Counter()

    # --- lifecycle -------------------------------------------------------------------------------------------------
    @property
    def socket_path(self) -> str:
        if self.cfg.socket_path is None:
            raise RuntimeError("this pool serves no socket (PoolConfig.socket_path is None)")
        return self.cfg.socket_path

    def start(self) -> Pool:
        """Start every slot and the client socket."""
        if self._started:
            return self
        self.work.mkdir(parents=True, exist_ok=True)
        try:
            with cf.ThreadPoolExecutor(max_workers=len(self.slots)) as ex:
                versions = list(ex.map(self._start_slot, self.slots))
            if len(set(versions)) != 1:
                by = {s.index: v for s, v in zip(self.slots, versions, strict=True)}
                raise RuntimeError(f"workers disagree on verifier_version: {by}")
            self.version = versions[0]
        except BaseException:
            self._kill_all()
            raise
        for s in self.slots:
            s.thread = threading.Thread(target=self._run_slot, args=(s,), name=f"ptw-slot-{s.index}", daemon=True)
            s.thread.start()
        if self.cfg.socket_path is not None:
            sp = Path(self.cfg.socket_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            if sp.exists():
                sp.unlink()
            self._server = _Server(str(sp), _Handler)
            self._server.pool = self  # type: ignore[attr-defined]
            threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
        self._started = True
        self._t_start = time.monotonic()
        return self

    def close(self) -> None:
        with self._cv:
            self._closing = True
            pending, self._queue = self._queue, []
            self._cv.notify_all()
        for j in pending:
            self._finish(j, error=RuntimeError("pool closed"))
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            try:
                Path(self.socket_path).unlink()
            except OSError:
                pass
            self._server = None
        self._kill_all()
        for s in self.slots:
            if s.thread is not None:
                s.thread.join(5)

    def __enter__(self) -> Pool:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _kill_all(self) -> None:
        for s in self.slots:  # lanes first: EOF on stdin ends them
            self._stop_lane(s)
        workers = [s for s in self.slots if s.worker is not None]
        for s in workers:  # SIGTERM all, then wait: the real worker flushes its IK memo on SIGTERM
            if s.worker.poll() is None:  # type: ignore[union-attr]
                s.cpu_done["workers"] += _proc_cpu_s(s.worker.pid)  # type: ignore[union-attr]
                s.worker.terminate()  # type: ignore[union-attr]
        for s in workers:
            stop_process(s.worker, grace_s=20.0)
            s.worker = None
            if s.direct is not None:
                s.direct.close()

    def _worker_argv_env(self, slot: _Slot) -> tuple[list[str], dict[str, str]]:
        domain = (self.cfg.domain_base + slot.index) % SAFE_DOMAINS
        if self.cfg.worker_cmd is None:
            argv = ros_worker_command(slot.sock, self.cfg.config_dir, self.cfg.ik_cache_dir, self.cfg.worker_pkg)
            env = clean_ros_env(domain)
        else:
            subs = {"socket": str(slot.sock), "slot": str(slot.index), "domain": str(domain)}
            argv = [a.format(**subs) for a in self.cfg.worker_cmd]
            env = dict(os.environ)
        env.update(self.cfg.worker_env)
        return argv, env

    def _start_slot(self, slot: _Slot) -> str:
        argv, env = self._worker_argv_env(slot)
        if slot.sock.exists():
            slot.sock.unlink()
        slot.worker = spawn_worker(argv, env, slot.worker_log)
        version = wait_ready(slot.worker, slot.sock, self.cfg.startup_timeout_s, slot.worker_log)
        if self.version and version != self.version:
            raise RuntimeError(f"slot {slot.index}: restarted worker reports verifier_version {version!r}, pool has "
                               f"{self.version!r}")  # fmt: skip
        lane_log = open(slot.lane_log, "ab")  # noqa: SIM115 - closed in _stop_lane
        slot.lane = subprocess.Popen(
            [sys.executable, "-m", "ptw.verifier.lane", "--socket", str(slot.sock),
             "--plan-timeout-margin", str(self.cfg.plan_timeout_margin_s), "--op-timeout", str(self.cfg.op_timeout_s)],
            env=lane_env(),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lane_log, cwd=REPO,
        )  # fmt: skip
        slot.lane._ptw_log = lane_log  # type: ignore[attr-defined]
        pong = self._lane_call(slot, {"op": "ping"}, self.cfg.startup_timeout_s)
        if not pong.get("ok") or pong.get("verifier_version") != version:
            raise RuntimeError(f"slot {slot.index}: lane ping failed: {pong}")
        slot.direct = MoveItBackend(str(slot.sock), timeout_s=self.cfg.op_timeout_s,
                                    plan_timeout_margin_s=self.cfg.plan_timeout_margin_s)  # fmt: skip
        slot.recent.clear()
        return version

    def _stop_lane(self, slot: _Slot) -> None:
        lane = slot.lane
        if lane is None:
            return
        if lane.poll() is None:
            slot.cpu_done["lanes"] += _proc_cpu_s(lane.pid)
        try:
            if lane.stdin is not None:
                lane.stdin.close()
        except OSError:
            pass
        try:
            lane.wait(2)
        except subprocess.TimeoutExpired:
            lane.kill()
            lane.wait()
        if lane.stdout is not None:
            lane.stdout.close()
        log = getattr(lane, "_ptw_log", None)
        if log is not None:
            log.close()
        slot.lane = None

    def _restart(self, slot: _Slot, why: str, gen: int | None = None) -> None:
        """Restart the slot's worker and lane, unless `gen` is given and the slot was restarted since (then no-op)."""
        with slot.restart_lock:
            if gen is not None and slot.gen != gen:
                return
            try:
                self._restart_locked(slot, why)
            finally:
                slot.gen += 1

    def _restart_locked(self, slot: _Slot, why: str) -> None:
        with self._lock:
            self._stats["restarts"] += 1
        print(f"ptw.verifier.pool: restarting slot {slot.index}: {why}", file=sys.stderr, flush=True)
        self._stop_lane(slot)
        if slot.worker is not None:
            if slot.worker.poll() is None:
                slot.cpu_done["workers"] += _proc_cpu_s(slot.worker.pid)
            stop_process(slot.worker, grace_s=5.0)
            slot.worker = None
        if slot.direct is not None:
            slot.direct.close()
        last: Exception | None = None
        for _ in range(3):
            if self._closing:
                return
            try:
                self._start_slot(slot)
                return
            except Exception as e:  # noqa: BLE001
                last = e
                self._stop_lane(slot)
                stop_process(slot.worker, grace_s=5.0)
                slot.worker = None
        raise RuntimeError(f"slot {slot.index} could not be restarted: {last}")

    # --- lanes -----------------------------------------------------------------------------------------------------
    def _lane_call(self, slot: _Slot, req: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        lane = slot.lane
        if lane is None or lane.stdin is None or lane.stdout is None:
            raise _LaneDied("no lane")
        req = {**req, "id": slot.next_id()}
        try:
            lane.stdin.write((json.dumps(req, separators=(",", ":")) + "\n").encode())
            lane.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise _LaneDied(f"lane write: {e}") from e
        deadline = time.monotonic() + timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise _LaneDied(f"lane gave no reply in {timeout_s:.0f} s")
            ready, _, _ = select.select([lane.stdout], [], [], left)
            if not ready:
                continue
            raw = lane.stdout.readline()
            if not raw:
                raise _LaneDied(f"lane EOF (rc {lane.poll()})")
            try:
                resp = json.loads(raw)
            except ValueError as e:
                raise _LaneDied(f"lane wrote garbage: {raw[:200]!r}") from e
            if resp.get("id") == req["id"]:
                return resp

    def _take(self, slot: _Slot) -> _Job | None:
        with self._cv:
            while not self._queue and not self._closing:
                self._cv.wait()
            if self._closing:
                return None
            pick = 0
            for i, j in enumerate(self._queue):
                if j.sig in slot.recent:  # warm planning scene on this slot's worker
                    pick = i
                    break
            job = self._queue.pop(pick)
            return job

    def _run_slot(self, slot: _Slot) -> None:
        while True:
            job = self._take(slot)
            if job is None:
                return
            slot.busy_since = time.monotonic()
            try:
                self._execute(slot, job)
            except Exception as e:  # noqa: BLE001 - the slot could not be restarted
                print(f"ptw.verifier.pool: slot {slot.index} is dead: {e}", file=sys.stderr, flush=True)
                slot.dead = True
                self._crashed(job, requeue=True)
                self._fail_if_no_slots()
                return
            finally:
                slot.busy_since = None

    def _fail_if_no_slots(self) -> None:
        if any(not s.dead for s in self.slots):
            return
        with self._cv:
            pending, self._queue = self._queue, []
        for j in pending:
            self._crashed(j, requeue=False)

    def _execute(self, slot: _Slot, job: _Job) -> None:
        gen = slot.gen
        if slot.lane is None or slot.lane.poll() is not None or slot.worker is None or slot.worker.poll() is not None:
            self._restart(slot, "process found dead before a job", gen)
            gen = slot.gen
        req = {"op": "verify_action", "scene": job.scene, "action": job.action, "index": job.index,
               "budget": list(job.budget)}  # fmt: skip
        try:
            reply = self._lane_call(slot, req, self.cfg.lane_timeout_s)
        except _LaneDied as e:
            if self._closing:
                self._finish(job, error=RuntimeError("pool closed"))
                return
            self._restart(slot, str(e), gen)
            self._crashed(job, requeue=True)
            return
        if reply.get("ok"):
            res = ActionResult.from_dict(reply["result"])
            with self._lock:
                self._stats["computed"] += 1
                for p in reply.get("plans", []):
                    self.plan_results[str(p.get("result"))] += 1
                    if p.get("result") == "fail":
                        self.plan_fail_at[_stage_of(p.get("detail"))] += 1
                slot.remember(job.sig, self.cfg.affinity)
            if reply.get("timed_out"):
                with self._lock:
                    self._stats["timeouts"] += 1
                self._finish(job, res)
                self._restart(slot, "worker socket timeout", gen)
            else:
                self._finish(job, res)
            return
        kind, err = reply.get("kind"), str(reply.get("error"))
        if kind == "worker_died":
            if self._closing:
                self._finish(job, error=RuntimeError("pool closed"))
                return
            self._restart(slot, f"worker died: {err}", gen)
            self._crashed(job, requeue=True)
        elif kind == "protocol":
            with self._lock:
                self._stats["protocol_errors"] += 1
            self._finish(job, error=ProtocolError(err))
        else:
            with self._lock:
                self._stats["internal_errors"] += 1
            self._finish(job, error=RuntimeError(f"lane internal error: {err}"))

    def _crashed(self, job: _Job, requeue: bool) -> None:
        if job.done.is_set():  # already finished (e.g. a timed-out job whose slot restart then failed)
            return
        if self._closing:
            self._finish(job, error=RuntimeError("pool closed"))
            return
        if requeue and job.requeues < self.cfg.max_requeues and any(not s.dead for s in self.slots):
            job.requeues += 1
            with self._cv:
                self._stats["requeued"] += 1
                self._queue.insert(0, job)
                self._cv.notify_all()
            return
        with self._lock:
            self._stats["crashes"] += 1
        res = ActionResult(
            job.index,
            job.action,
            Outcome.UNRESOLVED,
            f"move {job.action.get('object')}: verifier backend crashed {job.requeues + 1} times on this action",
            reason_code="backend_crash",
        )
        self._finish(job, res)

    def _finish(self, job: _Job, res: ActionResult | None = None, error: Exception | None = None) -> None:
        with self._lock:
            if job.done.is_set():  # a job is finished exactly once
                return
            if res is not None and error is None and res.reason_code not in UNCACHED_CODES:
                res = self.cache.put(job.key, res, verifier_version=self.version, budget=job.budget)
            if self._inflight.get(job.key) is job:
                del self._inflight[job.key]
        job.result, job.error = res, error
        job.done.set()

    # --- requests --------------------------------------------------------------------------------------------------
    def _budget(self, budget: Any) -> tuple[int, float]:
        pairs, secs = budget_tuple(self.catalog.vcfg)
        if budget is None:
            return pairs, secs
        if not isinstance(budget, dict) or set(budget) - {"mtc_max_pairs", "mtc_max_seconds"}:
            raise ValueError("budget must be an object with mtc_max_pairs and/or mtc_max_seconds")
        if "mtc_max_pairs" in budget:
            p = budget["mtc_max_pairs"]
            if isinstance(p, bool) or not isinstance(p, int) or p < 1:
                raise ValueError("budget.mtc_max_pairs must be a positive integer")
            pairs = p
        if "mtc_max_seconds" in budget:
            s = budget["mtc_max_seconds"]
            if isinstance(s, bool) or not isinstance(s, (int, float)) or not s > 0:
                raise ValueError("budget.mtc_max_seconds must be a positive number")
            secs = float(s)
        return pairs, secs

    def _move(self, scene: Scene, action: Move | dict[str, Any]) -> Move:
        if isinstance(action, Move):
            return action
        text = json.dumps({"plan": [action]})
        parsed = parse_output(text, scene.ids(), self.catalog.region_names(), 1)
        return parsed.moves[0]

    def _verify(self, scene: Scene, move: Move, index: int, budget: tuple[int, float]) -> tuple[ActionResult, str]:
        """(verdict, source): source is "cache" (a hit), "joined" (an identical request already in flight computed it) or
        "computed" (this request's job ran on a lane).
        """
        if not self._started or self._closing:
            raise RuntimeError("pool is not running")
        t0 = time.perf_counter()
        sig = scene.signature()
        act = action_dict(move)
        key = cache_key(sig, act, self.version, budget)
        with self._cv:
            self._stats["requests"] += 1
            hit = self.cache.get(key)
            if hit is not None:
                hit.index = index
                hit.time_s = time.perf_counter() - t0
                return hit, "cache"
            job = self._inflight.get(key)
            source = "computed"
            if job is not None:
                self._stats["singleflight_joins"] += 1
                source = "joined"
            elif all(s.dead for s in self.slots):
                raise WorkerDied("no live workers in the pool")
            else:
                job = _Job(key, sig, scene.to_dict(), act, budget, index)
                self._inflight[key] = job
                self._queue.append(job)
                self._cv.notify()
        job.done.wait()
        if job.error is not None:
            raise job.error
        assert job.result is not None
        return replace(job.result, index=index), source

    def verify_action(
        self,
        scene: Scene | dict[str, Any],
        action: Move | dict[str, Any],
        index: int = 0,
        budget: dict[str, Any] | None = None,
    ) -> tuple[ActionResult, bool]:
        """Verdict on one action and `cached`: True when no lane ran for this request (a cache hit, or an identical request
        already in flight computed it).
        """
        sc = scene if isinstance(scene, Scene) else Scene.from_dict(scene)
        res, source = self._verify(sc, self._move(sc, action), int(index), self._budget(budget))
        return res, source != "computed"

    def verify_plan(
        self,
        scene: Scene | dict[str, Any],
        goal: Any,
        output: str | dict[str, Any],
        task_id: str = "",
        budget: dict[str, Any] | None = None,
    ) -> Rollout:
        """Rollout of one model output (raw text, or plan JSON); goal, Φ and s_exec come from sequential."""
        return self.verify_plan_flags(scene, goal, output, task_id, budget)[0]

    def verify_plan_flags(
        self,
        scene: Scene | dict[str, Any],
        goal: Any,
        output: str | dict[str, Any],
        task_id: str = "",
        budget: dict[str, Any] | None = None,
    ) -> tuple[Rollout, list[bool]]:
        """verify_plan plus one `cached` flag per verified action (True: no lane ran for it in this request)."""
        sc = scene if isinstance(scene, Scene) else Scene.from_dict(scene)
        b = self._budget(budget)
        text = output if isinstance(output, str) else json.dumps(output)
        flags: list[bool] = []

        def fn(s: Scene, catalog: Catalog, move: Move, backend: Any, cfg: Any, cache: Any, index: int) -> ActionResult:
            res, source = self._verify(s, move, index, b)
            flags.append(source != "computed")
            return res

        cfg = budget_cfg(self.catalog.vcfg, b)
        r = verify_text(text, sc, goal, _VersionOnly(self.version), self.catalog, cfg, None, task_id,  # type: ignore[arg-type]
                        verify_action_fn=fn)  # fmt: skip
        return r, flags

    def verify_group(
        self, task: dict[str, Any], outputs: Sequence[str | dict[str, Any]], budget: dict[str, Any] | None = None
    ) -> list[Rollout | dict[str, Any]]:
        """A GRPO group: the outputs run concurrently and share common prefixes through the cache/singleflight."""
        return [
            r if r is not None else {"ok": False, "error": e}
            for r, _, e in self.verify_group_flags(task, outputs, budget)
        ]

    def verify_group_flags(
        self, task: dict[str, Any], outputs: Sequence[str | dict[str, Any]], budget: dict[str, Any] | None = None
    ) -> list[tuple[Rollout | None, list[bool], str | None]]:
        """(rollout, per-action cached flags, None) per output, or (None, [], error) for an output that failed."""
        scene = Scene.from_dict(task["scene"] if "scene" in task else task)
        goal, tid = task["goal"], str(task.get("task_id", ""))
        self._budget(budget)  # a bad budget is a bad request for the whole group
        if not outputs:
            return []

        def one(o: str | dict[str, Any]) -> tuple[Rollout | None, list[bool], str | None]:
            try:
                r, flags = self.verify_plan_flags(scene, goal, o, tid, budget)
                return r, flags, None
            except ProtocolError as e:
                return None, [], f"protocol_error: {e}"
            except (WorkerDied, BackendTimeout) as e:
                return None, [], f"worker_unavailable: {e}"

        with cf.ThreadPoolExecutor(max_workers=min(len(outputs), 32)) as ex:
            return list(ex.map(one, outputs))

    def _route(self, sig: str) -> _Slot:
        live = [s for s in self.slots if not s.dead] or self.slots
        return live[int(hashlib.sha256(sig.encode()).hexdigest()[:8], 16) % len(live)]

    def _forget_slot_scenes(self, slot: _Slot) -> None:
        with self._lock:
            for k in [k for k, v in self._wsig.items() if v == slot.index]:
                del self._wsig[k]

    def _route_load(self, sig: str) -> _Slot:
        """Slot for a forwarded load_scene (caller holds self._lock): the least busy live slot."""
        live = [s for s in self.slots if not s.dead] or self.slots
        held = self._wsig.get(sig)
        home = self._route(sig)
        return min(live, key=lambda s: (s.forwarding, s.index != held, s is not home, s.index))

    def forward(self, req: dict[str, Any]) -> dict[str, Any]:
        """load_scene / static_check / plan, forwarded verbatim to a worker: load_scene to the least busy one
        (_route_load), static_check / plan to the worker that loaded the signature.
        """
        op = req.get("op")
        if op == "load_scene":
            if not isinstance(req.get("scene"), dict):
                raise ValueError("load_scene needs 'scene'")
            sig0 = Scene.from_dict(req["scene"]).signature()
            with self._lock:
                slot = self._route_load(sig0)
                slot.forwarding += 1
                gen = slot.gen
        else:
            sig = req.get("signature")
            if not isinstance(sig, str):
                raise ValueError(f"{op} needs 'signature'")
            with self._lock:
                idx = self._wsig.get(sig)
                slot = self.slots[idx] if idx is not None else self._route(sig)
                slot.forwarding += 1
                gen = slot.gen
        try:
            if slot.direct is None:
                raise WorkerDied(f"slot {slot.index} has no worker")
            timeout: float | None = self.cfg.op_timeout_s
            if op == "plan":
                timeout = float(req.get("budget_s", 10.0)) + self.cfg.plan_timeout_margin_s
            try:
                resp = slot.direct._call(req, timeout)
            except (BackendTimeout, WorkerDied) as e:
                self._forget_slot_scenes(slot)
                with self._lock:
                    self._stats["forward_restarts"] += 1
                self._restart(slot, f"forwarded {op} failed: {e}", gen)
                raise
        finally:
            with self._lock:
                slot.forwarding -= 1
        if op != "load_scene" and not resp.get("ok", True) and "unknown_signature" in str(resp.get("error", "")):
            raise WorkerDied(f"{op}: scene no longer loaded ({resp.get('error')})")
        if op == "load_scene" and resp.get("ok") and isinstance(resp.get("signature"), str):
            with self._lock:
                self._wsig[resp["signature"]] = slot.index
                self._wsig.move_to_end(resp["signature"])
                while len(self._wsig) > 4096:
                    self._wsig.popitem(last=False)
        return resp

    def stats(self) -> dict[str, Any]:
        with self._lock:
            st: dict[str, Any] = {
                k: int(self._stats[k])
                for k in (
                    "requests",
                    "computed",
                    "requeued",
                    "restarts",
                    "forward_restarts",
                    "timeouts",
                    "crashes",
                    "protocol_errors",
                    "internal_errors",
                    "singleflight_joins",
                )  # fmt: skip
            }
            st.update(
                workers=len(self.slots),
                live_workers=sum(1 for s in self.slots if not s.dead),
                verifier_version=self.version,
                cache_hits=self.cache.hits,
                cache_misses=self.cache.misses,
                cache_size=len(self.cache),
                queued=len(self._queue),
                inflight=len(self._inflight),
                forwarding=[sl.forwarding for sl in self.slots],
                plan_results=dict(self.plan_results),
                plan_fail_at=dict(self.plan_fail_at),
                uptime_s=round(time.monotonic() - self._t_start, 3),
                worker_pids=[s.worker_pid for s in self.slots],
            )
        cpu = {"workers": 0.0, "lanes": 0.0}
        for s in self.slots:
            cpu["workers"] += s.cpu_done["workers"] + (_proc_cpu_s(s.worker.pid) if s.worker is not None else 0.0)
            cpu["lanes"] += s.cpu_done["lanes"] + (_proc_cpu_s(s.lane.pid) if s.lane is not None else 0.0)
        t = os.times()
        cpu["manager"] = (t.user - self._cpu0.user) + (t.system - self._cpu0.system)
        cpu["total"] = cpu["workers"] + cpu["lanes"] + cpu["manager"]
        st["cpu_s"] = {k: round(v, 3) for k, v in cpu.items()}
        return st

    # --- socket ops ------------------------------------------------------------------------------------------------
    def handle(self, req: Any) -> dict[str, Any]:
        """One client request -> one reply."""
        try:
            if not isinstance(req, dict):
                raise ValueError("expected a JSON object")
            op = req.get("op")
            if op == "ping":
                return {"ok": True, "verifier_version": self.version, "pool": True, "workers": len(self.slots)}
            if op == "stats":
                return {"ok": True, "stats": self.stats()}
            if op in ("load_scene", "static_check", "plan"):
                return self.forward(req)
            if op == "verify_action":
                scene = Scene.from_dict(req["scene"])
                res, cached = self.verify_action(scene, req["action"], int(req.get("index", 0)), req.get("budget"))
                return {"ok": True, "result": res.to_dict(), "cached": cached}
            if op == "verify_plan":
                r, flags = self.verify_plan_flags(req["scene"], req["goal"], req["output"],
                                                  str(req.get("task_id", "")), req.get("budget"))  # fmt: skip
                return {"ok": True, "rollout": r.to_dict(), "cached": flags}
            if op == "verify_group":
                rs = self.verify_group_flags(req["task"], list(req["outputs"]), req.get("budget"))
                rollouts = [r.to_dict() if r is not None else {"ok": False, "error": e} for r, _, e in rs]
                return {"ok": True, "rollouts": rollouts, "cached": [f for _, f, _ in rs]}
            return {"ok": False, "error": f"unknown_op: {op!r}"}
        except ProtocolError as e:
            return {"ok": False, "error": f"protocol_error: {e}"}
        except (WorkerDied, BackendTimeout) as e:
            return {"ok": False, "error": f"worker_unavailable: {e}"}
        except (KeyError, TypeError, ValueError) as e:  # PlanParseError is a ValueError
            return {"ok": False, "error": f"bad_request: {type(e).__name__}: {e}"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"internal: {type(e).__name__}: {e}"}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        pool: Pool = self.server.pool  # type: ignore[attr-defined]
        for raw in self.rfile:
            if not raw.strip():
                continue
            try:
                req = json.loads(raw)
            except ValueError as e:
                resp: dict[str, Any] = {"ok": False, "error": f"bad_json: {e}"}
            else:
                resp = pool.handle(req)
            try:
                self.wfile.write((json.dumps(resp, separators=(",", ":")) + "\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256  # listen() backlog: many clients connecting at once must not get EAGAIN


def serve_forever(config: PoolConfig) -> int:
    """`cli serve`: start the pool, serve until SIGTERM/SIGINT, then flush and stop the workers."""
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    with Pool(config) as pool:
        print(f"ptw.verifier.pool: serving {pool.socket_path} workers={len(pool.slots)} "
              f"verifier_version={pool.version} cache={config.cache_path} entries={len(pool.cache)}",
              file=sys.stderr, flush=True)  # fmt: skip
        while not stop.wait(30):
            st = pool.stats()
            print(f"ptw.verifier.pool: stats {json.dumps({k: st[k] for k in ('requests', 'computed', 'cache_hits', 'restarts', 'timeouts', 'protocol_errors')})}",
                  file=sys.stderr, flush=True)  # fmt: skip
    return 0
