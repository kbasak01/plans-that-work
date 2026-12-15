"""Prompt builder shared by SFT, GRPO and evaluation.

Input variants: main (two images and the object list), blind (no images) and privileged (exact poses and sizes).

    system, messages = build_messages(task, variant="main", fmt="anthropic")
"""

from __future__ import annotations

import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from ptw.core.config import ROOT, load_objects_config, load_verifier_config
from ptw.core.roles import MOVABLE, ON_RECEIVERS, TRAY_ITEMS
from ptw.core.scene import FIXTURE_CATEGORIES, TABLE, Catalog, Item, Pose

PROMPT_VERSION = "p1"
VARIANTS = ("blind", "main", "privileged")
FORMATS = ("anthropic", "openai", "hf")
VIEWS = ("user", "top")  # image order in every format
TASK_FIELDS = ("objects", "fixtures", "image_paths", "instruction", "max_actions")
ITEM_FIELDS = ("id", "category", "color", "size", "pose", "support")
SIZE_WORDS = frozenset({"small", "medium", "large"})

# Verbal region descriptions for every variant. Keys must match the verifier config's region names (checked).
REGION_TEXT = {
    "left": "the user's left part of the table, one of three side-by-side areas across the middle of the table",
    "center": "the middle part of the table, between left and right",
    "right": "the user's right part of the table, one of three side-by-side areas across the middle of the table",
    "user_edge": "a thin strip along the table edge nearest the user, spanning almost the whole width",
}

EXAMPLE_PLAN = (
    '{"plan": ['
    '{"action": "move", "object": "box_1", "destination": {"type": "region", "region": "right"}}, '
    '{"action": "move", "object": "cup_2", "destination": {"type": "relative", "relation": "right_of", '
    '"anchor": "plate_1"}}, '
    '{"action": "move", "object": "block_3", "destination": {"type": "on", "target": "block_5"}}'
    "]}"
)


@lru_cache(maxsize=1)
def _vcfg() -> dict[str, Any]:
    return load_verifier_config()


@lru_cache(maxsize=1)
def _catalog() -> Catalog:
    return Catalog(load_objects_config(), _vcfg())


def _check(variant: str, fmt: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; expected one of {VARIANTS}")
    if fmt not in FORMATS:
        raise ValueError(f"unknown prompt format {fmt!r}; expected one of {FORMATS}")


def _view(task: dict[str, Any]) -> dict[str, Any]:
    """The whitelisted part of a task record."""
    view = {k: task.get(k) for k in TASK_FIELDS}
    for key in ("objects", "fixtures"):
        items = [{k: it[k] for k in ITEM_FIELDS if k in it} for it in (view[key] or [])]
        view[key] = sorted(items, key=lambda it: str(it["id"]))
    if not isinstance(view["instruction"], str) or not view["instruction"].strip():
        raise ValueError("task has no instruction")
    return view


def _item(raw: dict[str, Any]) -> Item:
    p = raw["pose"]
    return Item(
        id=raw["id"],
        category=raw["category"],
        pose=Pose(float(p["x"]), float(p["y"]), float(p.get("z", 0.0)), float(p.get("yaw", 0.0))),
        size=raw.get("size") or "default",
        color=raw.get("color"),
        support=raw.get("support") or TABLE,
    )


def _m(v: float) -> str:
    return f"{v + 0.0:.3f}"  # + 0.0 turns -0.0 into 0.0


def _deg(v: float) -> str:
    return f"{round(v) + 0:d}"


# --- system prompt ------------------------------------------------------------------------------------------------
def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]


def _region_lines(privileged: bool) -> list[str]:
    regions = _vcfg()["regions"]
    unknown = [r for r in regions if r not in REGION_TEXT]
    if unknown:
        raise ValueError(f"no verbal description for regions {unknown}; extend REGION_TEXT")
    lines = []
    for name, (x0, x1, y0, y1) in regions.items():
        line = f"- {name}: {REGION_TEXT[name]}."
        if privileged:
            line += f" Rectangle x {_m(x0)} to {_m(x1)}, y {_m(y0)} to {_m(y1)}."
        lines.append(line)
    return lines


def _system(variant: str, max_actions: int) -> str:
    vcfg = _vcfg()
    privileged = variant == "privileged"
    region_names = list(vcfg["regions"])
    movable = sorted(MOVABLE)
    fixtures = sorted(FIXTURE_CATEGORIES)
    on_rules = "; ".join(f"{_and(sorted(items))} on a {recv}" for recv, items in sorted(ON_RECEIVERS.items()))
    frame = (
        "Frame: the user stands at one edge of the table and the robot is fixed at the opposite (far) edge, facing "
        'the user. "Left" and "right" always mean the user\'s left and right. x points to the user\'s right, y points '
        "away from the user (toward the robot), z points up. Lengths are in meters, yaw angles in degrees."
    )
    lines = [
        "You plan pick-and-place moves for a Franka Panda robot arm that rearranges objects on a table.",
        "",
        frame,
    ]
    if privileged:
        t, b = vcfg["table"], vcfg["robot"]["base"]
        lines.append(
            f"Table: x {_m(t['x_min'])} to {_m(t['x_max'])}, y {_m(t['y_min'])} (user edge) to {_m(t['y_max'])} "
            f"(robot edge). Robot base at x {_m(b['x'])}, y {_m(b['y'])}."
        )
    else:
        lines.append("The robot base is at the middle of the far edge.")
    lines += [
        "",
        "Named regions of the table:",
        *_region_lines(privileged),
        "",
        f"Movable objects: {', '.join(movable)}. Fixtures, which never move: {', '.join(fixtures)}.",
        "",
        "Each action moves one object to one destination. Destination types:",
        f'- {{"type": "region", "region": <{" | ".join(region_names)}>}}: put the object directly on the table, '
        "inside that region.",
        '- {"type": "relative", "relation": <left_of | right_of | in_front_of | behind>, "anchor": <id>}: put the '
        "object directly on the table next to the anchor, on that side of it. left_of / right_of: to the user's left "
        "/ right of the anchor, about level with it in depth. in_front_of: closer to the user than the anchor; "
        "behind: farther from the user (toward the robot); both about level with it from left to right. The anchor "
        "must rest directly on the table.",
        f'- {{"type": "on", "target": <id>}}: put the object on top of the target. Allowed: {on_rules}. Bowls are '
        "curved and never hold anything on them.",
        '- {"type": "in", "target": <id>}: put the object inside the target, resting on its floor: '
        f"{_and(sorted(TRAY_ITEMS))} into the tray if it fits, or a bowl into a strictly larger bowl (nesting).",
        "",
        "Rules:",
        "- An object can be moved only when nothing rests on it or inside it: first move whatever is on top of it or "
        "inside it.",
        "- The robot executes the actions in order, starting from the scene as given; every action changes the scene "
        "for the next one. Within a region or next to an anchor the robot chooses the exact spot itself.",
        "- Neighbouring objects can block every grasp of an object or take the space a placement needs: move them "
        "out of the way first. Parts of the table are out of the arm's reach.",
        f"- At most {max_actions} actions.",
        "- The plan succeeds only if every action can be executed and the instruction's goal holds after the last "
        "action.",
        "",
        "Output a JSON object with one key, plan, holding the list of actions. Example (the ids are illustrative):",
        EXAMPLE_PLAN,
        "",
        "If no plan can achieve the goal, refuse with exactly one of these instead of a plan:",
        '- {"infeasible": {"reason": "out_of_reach"}}: an object or a destination that the goal needs is beyond the '
        "arm's reach, whatever else is moved.",
        '- {"infeasible": {"reason": "no_space"}}: the destination cannot hold the required objects even after every '
        "movable object is cleared out of it.",
        "Do not refuse when the goal is only blocked or covered: plan the moves that clear the way.",
        "",
        "Reply with JSON only.",
    ]
    return "\n".join(lines)


# --- user text ----------------------------------------------------------------------------------------------------
def _dims(it: Item) -> str:
    cat = _catalog()
    spec, shape = cat.spec(it), cat.shape(it)
    if shape == "box":
        sx, sy, sz = spec["size"]
        return f"box {_m(sx)} x {_m(sy)} x {_m(sz)} (its own x, y, z before yaw)"
    if shape == "cylinder":
        return f"cylinder radius {_m(spec['radius'])}, height {_m(spec['height'])}"
    if shape == "tray":
        ox, oy, oz = spec["outer"]
        ix, iy = spec["inner"]
        return (
            f"tray outer {_m(ox)} x {_m(oy)} x {_m(oz)}, inner floor {_m(ix)} x {_m(iy)} at height "
            f"{_m(spec['floor_height'])} (its own x, y, z before yaw)"
        )
    raise ValueError(f"unknown shape {shape!r}")


def _support_text(it: Item, categories: dict[str, str]) -> str:
    if it.support == TABLE:
        return "on the table"
    prep = "in" if categories.get(it.support) in ("tray", "bowl") else "on"
    return f"{prep} {it.support}"


def _item_line(raw: dict[str, Any], privileged: bool, categories: dict[str, str]) -> str:
    it = _item(raw)
    words = [it.size] if privileged and it.size in SIZE_WORDS else []
    if it.color:
        words.append(it.color)
    words.append(it.category)
    line = f"- {it.id}: {' '.join(words)}"
    if privileged:
        p = it.pose
        line += (
            f"; {_support_text(it, categories)}; position x {_m(p.x)}, y {_m(p.y)}, z {_m(p.z)}, yaw {_deg(p.yaw)}; "
            f"{_dims(it)}"
        )
    return line


def _user_text(view: dict[str, Any], variant: str) -> str:
    privileged = variant == "privileged"
    categories = {str(it["id"]): str(it["category"]) for it in view["objects"] + view["fixtures"]}
    lines: list[str] = []
    if variant != "blind":
        lines += [
            "Image 1 is the user's view of the table, seen from the user's side. Image 2 is the top-down view: the "
            "user's side is at the bottom and the robot at the top, so image left is the user's left. Its overlay "
            "shows the region boundaries with their names, the robot base, a 10 cm scale bar and a USER arrow on the "
            "user's side. Every object is marked with its id in both images.",
            "",
        ]
    if privileged:
        lines += [
            "Positions are in meters: x, y of the object's center; z is the height of its bottom above the table; yaw "
            "turns it about the vertical axis. Sizes are in meters.",
            "",
        ]
    lines.append("Objects:")
    lines += [_item_line(o, privileged, categories) for o in view["objects"]]
    if view["fixtures"]:
        lines += ["", "Fixtures:"]
        lines += [_item_line(f, privileged, categories) for f in view["fixtures"]]
    lines += ["", f"Instruction: {view['instruction']}"]
    return "\n".join(lines)


# --- images -------------------------------------------------------------------------------------------------------
def _image_path(view: dict[str, Any], v: str) -> Path:
    paths = view["image_paths"]
    if not isinstance(paths, dict) or not paths.get(v):
        raise ValueError(f"task has no image_paths[{v!r}]; the blind variant is the only one without images")
    p = Path(paths[v])
    if not p.is_absolute() and not p.exists() and (ROOT / p).exists():
        p = ROOT / p  # records may store repo-relative paths
    return p


def _image_bytes(view: dict[str, Any]) -> list[bytes]:
    return [_image_path(view, v).read_bytes() for v in VIEWS]


def _image_block(data: bytes, fmt: str) -> dict[str, Any]:
    if fmt == "hf":
        return {"type": "image"}
    b64 = base64.b64encode(data).decode("ascii")
    if fmt == "anthropic":
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


# --- public API ---------------------------------------------------------------------------------------------------
def _max_actions(view: dict[str, Any]) -> int:
    return int(view.get("max_actions") or _vcfg()["plan"]["max_actions"])


def prompt_texts(task: dict[str, Any], variant: str = "main") -> tuple[str, str]:
    """(system text, user text) of the prompt: the format-independent content."""
    _check(variant, "anthropic")
    view = _view(task)
    return _system(variant, _max_actions(view)), _user_text(view, variant)


def build_messages(task: dict[str, Any], variant: str = "main", fmt: str = "anthropic") -> tuple[str, list[dict]]:
    """(system, [user message]) for one task."""
    _check(variant, fmt)
    view = _view(task)
    system, text = _system(variant, _max_actions(view)), _user_text(view, variant)
    content: list[dict[str, Any]] = []
    if variant != "blind":
        if fmt == "hf":
            for v in VIEWS:  # placeholders: the files are not read, but the paths must be given
                _image_path(view, v)
                content.append(_image_block(b"", fmt))
        else:
            content += [_image_block(data, fmt) for data in _image_bytes(view)]
    content.append({"type": "text", "text": text})
    return system, [{"role": "user", "content": content}]


def image_paths(task: dict[str, Any], variant: str = "main") -> list[str]:
    """The prompt's image files in prompt order (user view, then top view), resolved like load_images; [] for blind."""
    _check(variant, "hf")
    if variant == "blind":
        return []
    view = _view(task)
    return [str(_image_path(view, v)) for v in VIEWS]


def load_images(task: dict[str, Any], variant: str = "main") -> list[Any]:
    """The prompt's images as RGB PIL images, user view then top view; [] for blind."""
    _check(variant, "hf")
    if variant == "blind":
        return []
    from PIL import Image

    view = _view(task)
    out = []
    for v in VIEWS:
        with Image.open(_image_path(view, v)) as im:
            out.append(im.convert("RGB"))
    return out


def build_hf_example(task: dict[str, Any], variant: str = "main") -> dict[str, Any]:
    """A TRL GRPO dataset row: {"prompt": [system, user] in HF chat format, "images": [PIL user, PIL top]}."""
    system, messages = build_messages(task, variant, fmt="hf")
    row: dict[str, Any] = {"prompt": [{"role": "system", "content": [{"type": "text", "text": system}]}, *messages]}
    if variant != "blind":
        row["images"] = load_images(task, variant)
    return row


def prompt_sha(task: dict[str, Any], variant: str = "main") -> str:
    """sha256 of the prompt version, variant, canonical text content and the sha256 of each image file's bytes."""
    system, text = prompt_texts(task, variant)
    images = [] if variant == "blind" else [hashlib.sha256(b).hexdigest() for b in _image_bytes(_view(task))]
    payload = {"prompt_version": PROMPT_VERSION, "variant": variant, "system": system, "user": text, "images": images}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
