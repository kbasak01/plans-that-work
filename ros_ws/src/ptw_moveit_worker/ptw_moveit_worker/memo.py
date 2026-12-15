"""Memoised IK table, stored as ``<cache_dir>/<verifier_version>.json``."""

from __future__ import annotations

import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

FORMAT = 1


class IKMemo:
    def __init__(self, verifier_version: str, cache_dir: str | Path | None = None):
        self.verifier_version = verifier_version
        self.path = Path(cache_dir) / f"{verifier_version}.json" if cache_dir else None
        self._table: dict[str, Any] = {}
        self._dirty = False
        self.hits = 0
        self.misses = 0
        if self.path is not None:
            self._table.update(self._read())

    def __len__(self) -> int:
        return len(self._table)

    @property
    def dirty(self) -> bool:
        return self._dirty

    def get(self, key: str) -> Any | None:
        v = self._table.get(key)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, key: str, value: Any) -> None:
        if key in self._table:  # first writer wins, also in memory
            return
        self._table[key] = value
        self._dirty = True

    def _read(self) -> dict[str, Any]:
        assert self.path is not None
        try:
            data = json.loads(self.path.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            print(f"ptw_moveit_worker: ignoring unreadable IK memo {self.path}: {e}", file=sys.stderr)
            return {}
        if not isinstance(data, dict) or data.get("verifier_version") != self.verifier_version:
            print(f"ptw_moveit_worker: ignoring IK memo {self.path}: version mismatch", file=sys.stderr)
            return {}
        if data.get("format") != FORMAT or not isinstance(data.get("entries"), dict):
            return {}
        return data["entries"]

    def flush(self) -> None:
        """First writer wins: entries already in the file are kept and adopted in memory; only keys the file lacks are
        added.
        """
        if self.path is None or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            on_disk = self._read()
            new = {k: v for k, v in self._table.items() if k not in on_disk}
            merged = {**on_disk, **new}
            self._table = merged
            if new:
                fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
                with os.fdopen(fd, "w") as f:
                    json.dump(
                        {"format": FORMAT, "verifier_version": self.verifier_version, "entries": merged},
                        f,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                os.replace(tmp, self.path)
        self._dirty = False
