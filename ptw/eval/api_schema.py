"""Anthropic structured-output schema derived from ptw.core.schema.plan_schema."""

from __future__ import annotations

import copy
import json
from typing import Any

from ptw.core.schema import MAX_ACTIONS, PlanParseError, plan_schema

UNSUPPORTED_ARRAY_KEYS = ("maxItems", "uniqueItems", "minContains", "maxContains")


def _rewrite(node: Any) -> Any:
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in UNSUPPORTED_ARRAY_KEYS:
                continue
            out["anyOf" if k == "oneOf" else k] = _rewrite(v)
        return out
    if isinstance(node, list):
        return [_rewrite(v) for v in node]
    return node


def anthropic_plan_schema(ids: list[str], regions: list[str], max_actions: int = MAX_ACTIONS) -> dict[str, Any]:
    """JSON Schema for `output_config={"format": {"type": "json_schema", "schema": ...}}`."""
    inner = _rewrite(copy.deepcopy(plan_schema(ids, regions, max_actions)))
    return {"type": "object", "properties": {"output": inner}, "required": ["output"], "additionalProperties": False}


def unwrap(text: str) -> str:
    """Return the inner plan/refusal JSON text for parse_output."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise PlanParseError("invalid_json", str(e)) from e
    if not isinstance(obj, dict) or "output" not in obj:
        raise PlanParseError("schema", "missing top-level 'output' wrapper")
    return json.dumps(obj["output"])
