"""Persistent verdict cache: append-only JSONL, first verdict wins, safe to share between processes.

Timeouts and crashes are not verdicts and are never stored.
"""

from __future__ import annotations

import copy
import fcntl
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ptw.verifier.protocol import UNCACHED_CODES, ActionResult

__all__ = ["VerdictCache", "merge"]


class VerdictCache:
    """Same get/put interface as sequential.MemoryCache (hits, misses, __len__), backed by an append-only JSONL file."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = None if path is None else Path(path)
        self._d: dict[str, dict[str, Any]] = {}  # key -> full record (first wins)
        self._order: list[str] = []
        self._offset = 0  # bytes of the file consumed (always at a line boundary)
        self.hits = 0
        self.misses = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                with open(self.path, "rb") as f:
                    fcntl.flock(f, fcntl.LOCK_SH)
                    try:
                        self._read_tail(f.fileno())
                    finally:
                        fcntl.flock(f, fcntl.LOCK_UN)

    # --- MemoryCache interface ---------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._d)

    def __contains__(self, key: object) -> bool:
        return key in self._d

    def get(self, key: str) -> ActionResult | None:
        rec = self._d.get(key)
        if rec is None and self._file_grew():
            self.sync()
            rec = self._d.get(key)
        if rec is None:
            self.misses += 1
            return None
        self.hits += 1
        return ActionResult.from_dict(copy.deepcopy(rec["result"]))

    def put(
        self,
        key: str,
        result: ActionResult,
        verifier_version: str = "",
        budget: tuple[int, float] | None = None,
    ) -> ActionResult:
        """Store `result` unless `key` already has a verdict (here or in the file); return the stored verdict."""
        if result.reason_code in UNCACHED_CODES:
            return result
        rec = {
            "key": key,
            "result": result.to_dict(),
            "verifier_version": verifier_version,
            "budget": None if budget is None else [int(budget[0]), float(budget[1])],
            "t": round(time.time(), 3),
        }
        return ActionResult.from_dict(copy.deepcopy(self._put_record(rec)[0]["result"]))

    # --- file ------------------------------------------------------------------------------------------------------
    def records(self) -> Iterator[dict[str, Any]]:
        """Stored records in file order (first occurrence of each key)."""
        for k in self._order:
            yield self._d[k]

    def sync(self) -> None:
        """Read lines other processes appended since the last look."""
        if self.path is None or not self.path.exists():
            return
        with open(self.path, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                self._read_tail(f.fileno())
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _file_grew(self) -> bool:
        if self.path is None:
            return False
        try:
            return self.path.stat().st_size > self._offset
        except FileNotFoundError:
            return False

    def _add(self, rec: dict[str, Any]) -> None:
        k = rec.get("key")
        if isinstance(k, str) and isinstance(rec.get("result"), dict) and k not in self._d:
            self._d[k] = rec
            self._order.append(k)

    def _read_tail(self, fd: int) -> None:
        """Consume complete lines from self._offset; a trailing fragment without a newline is left for later."""
        size = os.fstat(fd).st_size
        if size <= self._offset:
            return
        data = os.pread(fd, size - self._offset, self._offset)
        end = data.rfind(b"\n")
        if end < 0:
            return
        for line in data[: end + 1].splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue  # a torn line from a killed writer (terminated by the next writer)
            if isinstance(rec, dict):
                self._add(rec)
        self._offset += end + 1

    def _put_record(self, rec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """(stored record, whether `rec` was the one appended)."""
        key = rec["key"]
        if key in self._d:
            return self._d[key], False
        if self.path is None:
            self._add(rec)
            return self._d[key], True
        added = False
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                self._read_tail(fd)
                if key not in self._d:
                    size = os.fstat(fd).st_size
                    prefix = b""
                    if size > self._offset:  # torn fragment at the end: terminate it so our line stands alone
                        prefix = b"\n"
                    line = prefix + (json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n").encode()
                    os.write(fd, line)
                    self._offset = size + len(line)
                    self._add(rec)
                    added = True
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return self._d[key], added


def merge(src: str | Path, dst: str | Path) -> int:
    """Append to `dst` every record of `src` whose key `dst` does not have yet (first verdict stays final)."""
    s = VerdictCache(src)
    d = VerdictCache(dst)
    return sum(d._put_record(copy.deepcopy(rec))[1] for rec in s.records())
