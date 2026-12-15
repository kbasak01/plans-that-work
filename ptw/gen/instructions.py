"""Instruction grammar: goal predicates to one English instruction, from fixed templates and a closed synonym list."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ptw.core.scene import Item, Scene

GRAMMAR_VERSION = "v1"

PREDICATES = ("on", "in", "nested", "at", "left_of", "right_of", "in_front_of", "behind")
REGIONS = ("left", "center", "right", "user_edge")  # names in configs/verifier.yaml `regions`
SIZE_WORDS = ("small", "medium", "large")
SIZE_RANK = {"small": 0, "medium": 1, "large": 2}
PLURALS = {
    "block": "blocks",
    "cup": "cups",
    "bowl": "bowls",
    "plate": "plates",
    "box": "boxes",
    "tray": "trays",
    "laptop": "laptops",
}

# Closed synonym lists. Every list is ordered; the rng picks an index. Single-entry lists are deliberate: the
# relational phrases are kept literal (e.g. "closer to you than" is not a synonym of in_front_of because it drops the
# lateral-alignment part of the predicate).
# Verb agreement (the only context rule): with the verb "move", a preposition slot uses the "<key>_move" list when one
# exists ("move X onto Y", not "move X on Y"), and a region phrase's leading preposition becomes "to"
# ("move X to the left side of the table" vs "put X on the left side of the table").
SYNONYMS: dict[str, list[str]] = {
    "verb": ["put", "place", "move"],
    "on": ["on", "on top of", "onto"],
    "on_move": ["onto", "on top of"],
    "in": ["in", "into", "inside"],
    "in_move": ["into", "inside"],
    "nested": ["inside", "into"],
    "nested_move": ["into", "inside"],
    "left_of": ["to the left of"],
    "right_of": ["to the right of"],
    "in_front_of": ["in front of"],
    "behind": ["behind"],
    "region_left": ["on the left side of the table", "in the left part of the table", "in the left area of the table"],
    "region_center": ["in the middle of the table", "in the center of the table", "in the center area of the table"],
    "region_right": [
        "on the right side of the table",
        "in the right part of the table",
        "in the right area of the table",
    ],
    "region_user_edge": [
        "at the edge nearest you",
        "at the front edge of the table",
        "at the table edge closest to you",
    ],
}

# Templates. Placeholders: {verb} (from SYNONYMS["verb"]), {a} {b} (descriptors), {on} {in} {nested}
# {left_of} {right_of} {in_front_of} {behind} (from SYNONYMS), {region} (from SYNONYMS["region_<name>"]),
# {objects} (descriptor list "the A, the B, and the C"), {plural} (PLURALS), {target} (tray descriptor),
# {steps} / {bottom} / {rest} (chain pieces, see _tower/_nest), {clauses} (conjunction).
TEMPLATES: dict[str, list[str]] = {
    "tower_all": [
        "Stack the blocks, largest at the bottom.",
        "Stack all the blocks with the largest at the bottom.",
        "Build a tower of all the blocks, largest at the bottom.",
    ],
    # steps: "{upper} on {lower}" joined by ", then "; rest: "then {x}" joined by ", "
    "tower_explicit": ["Stack {steps}.", "Build a tower: {bottom} at the bottom, {rest}."],
    "nest_all": [
        "Put the bowls inside each other.",
        "Place the bowls inside each other.",
        "Nest the bowls inside each other.",
    ],
    # steps: "{inner} <nested> {outer}" ("in" for "Nest") joined by ", then ", outermost pair first
    "nest_explicit": ["{verb} {steps}.", "Nest {steps}."],
    "group_in_all": ["{verb} all the {plural} {in} {target}."],
    "group_in_list": ["{verb} {objects} {in} {target}."],
    "group_at_all": ["{verb} all the {plural} {region}."],
    "group_at_list": ["{verb} {objects} {region}."],
    "single:on": ["{verb} {a} {on} {b}."],
    "single:in": ["{verb} {a} {in} {b}."],
    "single:nested": ["{verb} {a} {nested} {b}."],
    "single:at": ["{verb} {a} {region}."],
    "single:left_of": ["{verb} {a} {left_of} {b}."],
    "single:right_of": ["{verb} {a} {right_of} {b}."],
    "single:in_front_of": ["{verb} {a} {in_front_of} {b}."],
    "single:behind": ["{verb} {a} {behind} {b}."],
    # clauses: single templates without the final period, joined "c1 and c2" / "c1, c2, and c3"
    "conjunction": ["{clauses}."],
}


@dataclass(frozen=True)
class Rendered:
    text: str
    template: str
    named: list[str] = field(default_factory=list)  # goal object ids mentioned by descriptor
    collective: list[str] = field(default_factory=list)  # goal object ids covered by an exact "the blocks" phrase


# --- descriptors ---------------------------------------------------------------------------------------------------
def _matches(it: Item, category: str, color: str | None, size: str | None) -> bool:
    return it.category == category and (color is None or it.color == color) and (size is None or it.size == size)


def _phrase(category: str, color: str | None, size: str | None) -> str:
    return "the " + " ".join(w for w in (size, color, category) if w)


def describe(scene: Scene, obj_id: str) -> str:
    """Shortest distinguishing noun phrase for `obj_id` in `scene`; falls back to the id."""
    it = scene[obj_id]
    color = it.color or None
    size = it.size if it.size in SIZE_RANK else None
    forms: list[tuple[str | None, str | None]] = [(None, None)]
    if color:
        forms.append((color, None))
    if size:
        forms.append((None, size))
    if color and size:
        forms.append((color, size))
    for c, s in forms:
        if sum(_matches(o, it.category, c, s) for o in scene.items()) == 1:
            return _phrase(it.category, c, s)
    return it.id


def resolve(scene: Scene, phrase: str) -> list[str]:
    """Ids (sorted) that a descriptor phrase refers to: an id, or "[the] [size] [color] category"."""
    p = phrase.strip()
    if p in scene:
        return [p]
    words = p.lower().split()
    if words and words[0] == "the":
        words = words[1:]
    if not words or len(words) > 3:
        return []
    category, mods = words[-1], words[:-1]
    sizes = [w for w in mods if w in SIZE_RANK]
    colors = [w for w in mods if w not in SIZE_RANK]
    if len(sizes) > 1 or len(colors) > 1:
        return []
    size = sizes[0] if sizes else None
    color = colors[0] if colors else None
    return [it.id for it in scene.items() if _matches(it, category, color, size)]


# --- helpers -------------------------------------------------------------------------------------------------------
class _Ctx:
    def __init__(self, scene: Scene, seed: int) -> None:
        self.scene = scene
        self.rng = random.Random(seed)
        self.named: list[str] = []

    def pick(self, key: str) -> str:
        return self.rng.choice(SYNONYMS[key])

    def prep(self, key: str, verb: str) -> str:
        """A preposition slot, agreeing with the verb (see SYNONYMS)."""
        return self.pick(f"{key}_move" if verb == "move" and f"{key}_move" in SYNONYMS else key)

    def region(self, name: str, verb: str) -> str:
        phrase = self.pick(f"region_{name}")
        return "to " + phrase.split(" ", 1)[1] if verb == "move" else phrase

    def variant(self, template: str) -> str:
        return self.rng.choice(TEMPLATES[template])

    def d(self, obj_id: str) -> str:
        if obj_id not in self.named:
            self.named.append(obj_id)
        return describe(self.scene, obj_id)


def _goal_list(goal: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> list[dict[str, Any]]:
    preds = goal["predicates"] if isinstance(goal, Mapping) else goal
    return [{"pred": p["pred"], "args": list(p["args"])} for p in preds]


def _validate(goal: list[dict[str, Any]], scene: Scene) -> None:
    if not goal:
        raise ValueError("empty goal")
    for p in goal:
        name, args = p["pred"], p["args"]
        if name not in PREDICATES:
            raise ValueError(f"unknown predicate {name!r}")
        if len(args) != 2:
            raise ValueError(f"{name} takes 2 arguments, got {args}")
        if args[0] not in scene:
            raise ValueError(f"unknown id {args[0]!r}")
        if name == "at":
            if args[1] not in REGIONS:
                raise ValueError(f"unknown region {args[1]!r}")
        elif args[1] not in scene:
            raise ValueError(f"unknown id {args[1]!r}")


def _join(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def _chain(goal: list[dict[str, Any]], pred: str) -> list[str] | None:
    """If the goal is exactly a chain of `pred` (args = [upper/inner, lower/outer]), return it bottom/outer first."""
    if any(p["pred"] != pred for p in goal):
        return None
    below: dict[str, str] = {}
    above: dict[str, str] = {}
    for p in goal:
        u, lo = p["args"]
        if u == lo or u in below or lo in above:
            return None
        below[u] = lo
        above[lo] = u
    bottoms = [lo for lo in above if lo not in below]
    if len(bottoms) != 1:
        return None
    order = [bottoms[0]]
    while order[-1] in above:
        order.append(above[order[-1]])
    return order if len(order) == len(goal) + 1 else None


def _all_of_category(scene: Scene, ids: list[str]) -> str | None:
    """The category if `ids` are exactly every item of that category in the scene."""
    cats = {scene[i].category for i in ids}
    if len(cats) != 1:
        return None
    (cat,) = cats
    every = sorted(it.id for it in scene.items() if it.category == cat)
    return cat if sorted(ids) == every else None


def _clause(p: dict[str, Any], ctx: _Ctx) -> str:
    """One predicate as a clause without capital or period (the single template minus its '.')."""
    name, (a, b) = p["pred"], p["args"]
    tmpl = TEMPLATES[f"single:{name}"][0][:-1]
    verb = ctx.pick("verb")
    slots = {"verb": verb, "a": ctx.d(a)}
    if name == "at":
        slots["region"] = ctx.region(b, verb)
    else:
        slots[name] = ctx.prep(name, verb)
        slots["b"] = ctx.d(b)
    return tmpl.format(**slots)


# --- patterns ------------------------------------------------------------------------------------------------------
def _tower(goal: list[dict[str, Any]], ctx: _Ctx) -> Rendered | None:
    order = _chain(goal, "on")
    if order is None or any(ctx.scene[i].category != "block" for i in order):
        return None
    blocks = [it.id for it in ctx.scene.items() if it.category == "block"]
    ranks = [SIZE_RANK.get(ctx.scene[i].size, -1) for i in order]
    if sorted(order) == blocks and all(x > y for x, y in zip(ranks, ranks[1:], strict=False)) and min(ranks) >= 0:
        return Rendered(ctx.variant("tower_all"), "tower_all", collective=list(order))
    if len(order) < 3:
        return None
    t = ctx.variant("tower_explicit")
    names = [ctx.d(i) for i in order]
    steps = ", then ".join(f"{names[k + 1]} on {names[k]}" for k in range(len(names) - 1))
    rest = ", ".join(f"then {n}" for n in names[1:])
    text = t.format(steps=steps, bottom=names[0], rest=rest)
    return Rendered(_cap(text), "tower_explicit", named=list(ctx.named))


def _nest(goal: list[dict[str, Any]], ctx: _Ctx) -> Rendered | None:
    order = _chain(goal, "nested")  # outermost first
    if order is None or any(ctx.scene[i].category != "bowl" for i in order):
        return None
    bowls = [it.id for it in ctx.scene.items() if it.category == "bowl"]
    ranks = [SIZE_RANK.get(ctx.scene[i].size, -1) for i in order]
    if sorted(order) == bowls and all(x > y for x, y in zip(ranks, ranks[1:], strict=False)) and min(ranks) >= 0:
        return Rendered(ctx.variant("nest_all"), "nest_all", collective=list(order))
    if len(order) < 3:
        return None
    t = ctx.variant("nest_explicit")
    verb = ctx.pick("verb")
    names = [ctx.d(i) for i in order]
    word = "in" if t.startswith("Nest") else ctx.prep("nested", verb)
    steps = ", then ".join(f"{names[k + 1]} {word} {names[k]}" for k in range(len(names) - 1))
    return Rendered(_cap(t.format(verb=verb, steps=steps)), "nest_explicit", named=list(ctx.named))


def _group(goal: list[dict[str, Any]], ctx: _Ctx) -> Rendered | None:
    if len(goal) < 2:
        return None
    kinds = {p["pred"] for p in goal}
    targets = {p["args"][1] for p in goal}
    objs = [p["args"][0] for p in goal]
    if len(kinds) != 1 or len(targets) != 1 or len(set(objs)) != len(objs):
        return None
    (kind,), (target,) = kinds, targets
    if kind not in ("in", "at") or target in objs:
        return None
    cat = _all_of_category(ctx.scene, objs)
    template = f"group_{kind}_{'all' if cat is not None else 'list'}"
    t = ctx.variant(template)
    verb = ctx.pick("verb")
    slots: dict[str, str] = {"verb": verb}
    if cat is not None:
        slots["plural"] = PLURALS[cat]
    else:
        slots["objects"] = _join([ctx.d(o) for o in objs])
    if kind == "in":
        slots["in"] = ctx.prep("in", verb)
        slots["target"] = ctx.d(target)
    else:
        slots["region"] = ctx.region(target, verb)
    collective = sorted(objs) if cat is not None else []
    return Rendered(_cap(t.format(**slots)), template, named=list(ctx.named), collective=collective)


def _conjunction(goal: list[dict[str, Any]], ctx: _Ctx) -> Rendered:
    clauses = [_clause(p, ctx) for p in goal]
    template = f"single:{goal[0]['pred']}" if len(goal) == 1 else "conjunction"
    text = _cap(_join(clauses)) + "."
    return Rendered(text, template, named=list(ctx.named))


# --- API -----------------------------------------------------------------------------------------------------------
def render(goal: Sequence[Mapping[str, Any]] | Mapping[str, Any], scene: Scene, seed: int) -> Rendered:
    """Render a goal (list of {"pred", "args"} or {"predicates": [...]}) with its template and mentioned ids."""
    preds = _goal_list(goal)
    _validate(preds, scene)
    named_goal_objs = [p["args"][0] for p in preds] + [p["args"][1] for p in preds if p["pred"] != "at"]
    for pattern in (_tower, _nest, _group):
        r = pattern(preds, _Ctx(scene, seed))
        if r is not None:
            break
    else:
        r = _conjunction(preds, _Ctx(scene, seed))
    if set(r.named) | set(r.collective) != set(named_goal_objs):
        raise RuntimeError(f"grammar bug: mentioned {r.named + r.collective}, goal has {named_goal_objs}")
    return r


def render_instruction(goal: Sequence[Mapping[str, Any]] | Mapping[str, Any], scene: Scene, seed: int) -> str:
    """The instruction text for `goal` in `scene`; deterministic in (goal, scene, seed, GRAMMAR_VERSION)."""
    return render(goal, scene, seed).text
