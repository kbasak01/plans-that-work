"""Symbolic preconditions of one move in the current scene."""

from __future__ import annotations

from .roles import can_receive
from .scene import TABLE, Catalog, Scene
from .schema import Move


def check_preconditions(scene: Scene, catalog: Catalog, move: Move) -> tuple[bool, str]:
    """Return (ok, reason)."""
    oid, d = move.object, move.destination
    if oid not in scene:
        return False, f"unknown_object:{oid}"
    obj = scene[oid]
    if not catalog.movable(obj):
        return False, f"not_movable:{oid}"
    kids = scene.children(oid)
    if kids:
        return False, f"covered:{oid} holds {','.join(kids)}"

    if d.type == "region":
        if d.region not in catalog.vcfg["regions"]:
            return False, f"unknown_region:{d.region}"
        return True, "ok"

    if d.type == "relative":
        if d.anchor not in scene:
            return False, f"unknown_object:{d.anchor}"
        if d.anchor == oid:
            return False, "self_destination"
        # Reading: a fixture (tray, laptop) rests directly on the table, so it is a valid anchor. Rejecting it would
        # be a certified fail the roles table does not support; geometry decides whether any cell survives.
        if scene[d.anchor].support != TABLE:
            return False, f"anchor_not_on_table:{d.anchor}"
        return True, "ok"

    if d.type in ("on", "in"):
        if d.target not in scene:
            return False, f"unknown_object:{d.target}"
        if d.target == oid:
            return False, "self_destination"
        tgt = scene[d.target]
        # Roles only. A receiver that already holds something is not rejected here: whether a placement still
        # fits is geometric (step 2 collision filter), so a symbolic reject would over-claim a certified fail.
        if not can_receive(d.type, tgt.category, tgt.size, obj.category, obj.size):
            return False, f"role_forbidden:{obj.category} {d.type} {tgt.category}"
        return True, "ok"

    return False, f"unknown_destination_type:{d.type}"
