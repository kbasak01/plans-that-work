"""Action grammar: per-scene JSON Schema for constrained decoding, and the plan parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import jsonschema

RELATIONS = ("left_of", "right_of", "in_front_of", "behind")
REFUSAL_REASONS = ("out_of_reach", "no_space")
MAX_ACTIONS = 12


@dataclass(frozen=True)
class Destination:
    type: str  # region | relative | on | in
    region: str | None = None
    relation: str | None = None
    anchor: str | None = None
    target: str | None = None


@dataclass(frozen=True)
class Move:
    object: str
    destination: Destination


@dataclass
class ParsedOutput:
    moves: list[Move] = field(default_factory=list)
    refusal: str | None = None

    @property
    def refused(self) -> bool:
        return self.refusal is not None


class PlanParseError(ValueError):
    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind  # no_json | invalid_json | schema
        self.detail = detail


def _closed(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def plan_schema(ids: list[str], regions: list[str], max_actions: int = MAX_ACTIONS) -> dict[str, Any]:
    """JSON Schema for one model output."""
    ids = sorted(ids)
    dest = {
        "oneOf": [
            _closed({"type": {"const": "region"}, "region": {"enum": list(regions)}}, ["type", "region"]),
            _closed(
                {"type": {"const": "relative"}, "relation": {"enum": list(RELATIONS)}, "anchor": {"enum": ids}},
                ["type", "relation", "anchor"],
            ),
            _closed({"type": {"const": "on"}, "target": {"enum": ids}}, ["type", "target"]),
            _closed({"type": {"const": "in"}, "target": {"enum": ids}}, ["type", "target"]),
        ]
    }
    move = _closed(
        {"action": {"const": "move"}, "object": {"enum": ids}, "destination": dest}, ["action", "object", "destination"]
    )
    plan = _closed({"plan": {"type": "array", "items": move, "minItems": 1, "maxItems": max_actions}}, ["plan"])
    refusal = _closed({"infeasible": _closed({"reason": {"enum": list(REFUSAL_REASONS)}}, ["reason"])}, ["infeasible"])
    return {"oneOf": [plan, refusal]}


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    m = _FENCE.search(text)
    body = m.group(1) if m else text
    start = body.find("{")
    if start < 0:
        raise PlanParseError("no_json", "no '{' in output")
    try:
        obj, _ = json.JSONDecoder().raw_decode(body[start:])
    except json.JSONDecodeError as e:
        raise PlanParseError("invalid_json", str(e)) from e
    return obj


_ID_FIELDS = ("anchor", "target")  # destination fields that name a scene id, checked after "object"


def first_unknown_id(obj: Any, ids: list[str]) -> str | None:
    """First id-valued field (object, then anchor/target, in plan order) not in `ids`; None if all known."""
    if not isinstance(obj, dict) or not isinstance(obj.get("plan"), list):
        return None
    known = frozenset(ids)
    for action in obj["plan"]:
        if not isinstance(action, dict):
            continue
        values = [action.get("object")]
        dest = action.get("destination")
        if isinstance(dest, dict):
            values.extend(dest.get(k) for k in _ID_FIELDS)
        for v in values:
            if isinstance(v, str) and v not in known:
                return v
    return None


def parse_output(text: str, ids: list[str], regions: list[str], max_actions: int = MAX_ACTIONS) -> ParsedOutput:
    """Parse and validate one model output."""
    obj = extract_json(text)
    bad = first_unknown_id(obj, ids)
    if bad is not None:
        raise PlanParseError("schema", f"unknown_id:{bad}")
    try:
        jsonschema.validate(obj, plan_schema(ids, regions, max_actions))
    except jsonschema.ValidationError as e:
        raise PlanParseError("schema", e.message[:300]) from e
    if "infeasible" in obj:
        return ParsedOutput(refusal=obj["infeasible"]["reason"])
    moves = []
    for a in obj["plan"]:
        d = a["destination"]
        moves.append(
            Move(
                a["object"],
                Destination(d["type"], d.get("region"), d.get("relation"), d.get("anchor"), d.get("target")),
            )
        )
    return ParsedOutput(moves=moves)


def to_json(out: ParsedOutput) -> str:
    """Canonical serialization (used for SFT targets)."""
    if out.refused:
        return json.dumps({"infeasible": {"reason": out.refusal}})
    plan = []
    for m in out.moves:
        d = {k: v for k, v in vars(m.destination).items() if v is not None}
        plan.append({"action": "move", "object": m.object, "destination": d})
    return json.dumps({"plan": plan})
