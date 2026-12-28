"""Non-destructive manual terrain edits stored in the stage file ([terrain_edits]):
- `surface_patches`: polygons overriding off-road annex asphalt (`extra_road`) and `land_cover` classes
  (e.g. forcing misclassified roadside asphalt back to green grass/meadow, or adding a tarmac/gravel yard).
- `terrain_patches`: polygons reshaping the DTM (`SculptedGround`) via flatten, raise/lower, or Gaussian smooth
  with a smoothstep feather band, fixing local LiDAR HD artefacts without altering cached source tiles.
"""

from __future__ import annotations

import tomllib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SURFACE_PATCH_KINDS: tuple[str, ...] = ("grass", "forest", "crop", "yard", "tarmac", "gravel")
TERRAIN_PATCH_MODES: tuple[str, ...] = ("flatten", "raise", "smooth")
MAX_PATCHES = 200


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_polygon(v: list[tuple[float, float]], label: str) -> list[tuple[float, float]]:
    if not 3 <= len(v) <= 200:
        raise ValueError(f"{label}: polygon must have 3 to 200 points")
    for lon, lat in v:
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise ValueError(f"{label}: ({lon}, {lat}) is not a valid lon, lat")
    return [(round(float(lon), 7), round(float(lat), 7)) for lon, lat in v]


class SurfacePatch(_Strict):
    """A polygon forcing an annex zone to a target surface / land-cover class."""

    surface: Literal["grass", "forest", "crop", "yard", "tarmac", "gravel"] = "grass"
    polygon: list[tuple[float, float]]

    @field_validator("polygon")
    @classmethod
    def _valid_poly(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return _check_polygon(v, "surface_patch")


class TerrainPatch(_Strict):
    """A polygon sculpting the ground height (flatten, raise/lower, or smooth) with a smoothstep blend."""

    mode: Literal["flatten", "raise", "smooth"] = "flatten"
    polygon: list[tuple[float, float]]
    delta_m: float = Field(default=0.0, ge=-10.0, le=10.0)
    blend_m: float = Field(default=4.0, ge=0.5, le=30.0)
    strength: float = Field(default=3.0, ge=0.5, le=15.0)

    @field_validator("polygon")
    @classmethod
    def _valid_poly(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return _check_polygon(v, "terrain_patch")


class TerrainEditsConfig(_Strict):
    """Manual surface correction zones and terrain sculpting patches ([terrain_edits])."""

    surface_patches: list[SurfacePatch] = Field(default_factory=list, max_length=MAX_PATCHES)
    terrain_patches: list[TerrainPatch] = Field(default_factory=list, max_length=MAX_PATCHES)

    @property
    def empty(self) -> bool:
        return not self.surface_patches and not self.terrain_patches


def read_terrain_edits(text: str) -> dict:
    """The stage file's [terrain_edits] table with defaults."""
    raw = tomllib.loads(text).get("terrain_edits") or {}
    return TerrainEditsConfig(**raw).model_dump()


def _poly_toml(pts: list) -> str:
    return "[" + ", ".join(f"[{p[0]:.7f}, {p[1]:.7f}]" for p in pts) + "]"


def _surface_patch_line(p: dict) -> str:
    return f'  {{ surface = "{p["surface"]}", polygon = {_poly_toml(p["polygon"])} }},\n'


def _terrain_patch_line(p: dict) -> str:
    parts = [f'mode = "{p["mode"]}"', f"polygon = {_poly_toml(p['polygon'])}"]
    if p.get("delta_m", 0.0) != 0.0:
        parts.append(f"delta_m = {round(float(p['delta_m']), 2):.2f}")
    if p.get("blend_m", 4.0) != 4.0:
        parts.append(f"blend_m = {round(float(p['blend_m']), 2):.2f}")
    if p.get("mode") == "smooth" or p.get("strength", 3.0) != 3.0:
        parts.append(f"strength = {round(float(p['strength']), 2):.2f}")
    return "  { " + ", ".join(parts) + " },\n"


def set_terrain_edits(text: str, change: dict) -> str:
    """Stage-file text with [terrain_edits] updated (empty -> block removed)."""
    from ..process.route_import import replace_blocks
    from .stage import StageError

    unknown = set(change) - set(TerrainEditsConfig.model_fields)
    if unknown:
        raise StageError(f"[terrain_edits]: unknown keys {sorted(unknown)}")
    cur = read_terrain_edits(text) | change
    try:
        cfg = TerrainEditsConfig(**cur)
    except ValueError as e:
        raise StageError(f"[terrain_edits]: {e}") from None
    if cfg.empty:
        return replace_blocks(text, {"terrain_edits": ""})
    d = cfg.model_dump()
    lines = ["[terrain_edits]  # manual annex surface zones and terrain sculpting patches\n"]
    if d["surface_patches"]:
        lines.append("surface_patches = [\n" + "".join(_surface_patch_line(p) for p in d["surface_patches"]) + "]\n")
    if d["terrain_patches"]:
        lines.append("terrain_patches = [\n" + "".join(_terrain_patch_line(p) for p in d["terrain_patches"]) + "]\n")
    lines.append("\n")
    return replace_blocks(text, {"terrain_edits": "".join(lines)})
