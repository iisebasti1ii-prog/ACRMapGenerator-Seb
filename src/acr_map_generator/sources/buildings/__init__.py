"""National building footprint sources (e.g. IGN BD TOPO BDTOPO_V3:batiment for France)."""

from __future__ import annotations

from .france_ign import (
    classify_roof_material,
    classify_usage,
    classify_wall_material,
    fetch_buildings,
    in_france,
)

__all__ = [
    "classify_roof_material",
    "classify_usage",
    "classify_wall_material",
    "fetch_buildings",
    "in_france",
]
