"""Object roles: what can be moved, supported or used as a container."""

from __future__ import annotations

BOWL_ORDER = {"small": 0, "medium": 1, "large": 2}

# receiver category -> item categories it can hold with an `on` destination
ON_RECEIVERS: dict[str, set[str]] = {
    "block": {"block"},
    "plate": {"block", "cup", "bowl"},
}
# categories allowed on the tray floor with an `in` destination ("that fit" is checked geometrically)
TRAY_ITEMS = {"block", "cup", "bowl", "plate"}
MOVABLE = {"block", "cup", "bowl", "plate", "box"}


def can_receive(dest_type: str, receiver_cat: str, receiver_size: str, item_cat: str, item_size: str) -> bool:
    """Whether `receiver` may receive `item` with destination type `on` or `in` (roles only, no geometry)."""
    if dest_type == "on":
        return item_cat in ON_RECEIVERS.get(receiver_cat, set())
    if dest_type == "in":
        if receiver_cat == "tray":
            return item_cat in TRAY_ITEMS
        if receiver_cat == "bowl" and item_cat == "bowl":
            return BOWL_ORDER.get(item_size, 99) < BOWL_ORDER.get(receiver_size, -1)
        return False
    raise ValueError(f"not a receiving destination type: {dest_type}")
