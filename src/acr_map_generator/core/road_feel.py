"""Road surface micro-relief configuration ([road_feel] in <stage>.toml).

Controls the physical micro-geometry of the tarmac/road collision ribbon (export/road_surface_feel.py) so the car's
suspension and force feedback feel real B-road undulations, crown, wheel ruts, micro-grain, bridge joints, and
braking bumps instead of a mathematically flat planar deck.
"""

from __future__ import annotations

import tomllib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ROAD_FEEL_PRESETS: tuple[str, ...] = ("off", "smooth", "normandy", "worn")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoadFeelConfig(_Strict):
    """Physical road-surface micro-relief & FFB settings ([road_feel])."""

    preset: Literal["off", "smooth", "normandy", "worn"] = "normandy"
    intensity: float = Field(default=1.0, ge=0.0, le=2.0)
    lidar_undulations: bool = True
    crown_and_ruts: bool = True
    micro_grain: bool = True
    localized_defects: bool = True

    @property
    def active(self) -> bool:
        return self.preset != "off" and self.intensity > 0.0 and any(
            (self.lidar_undulations, self.crown_and_ruts, self.micro_grain, self.localized_defects)
        )


def read_road_feel(text: str) -> dict:
    """The stage file's [road_feel] table with defaults."""
    raw = tomllib.loads(text).get("road_feel") or {}
    return RoadFeelConfig(**raw).model_dump()


def set_road_feel(text: str, change: dict) -> str:
    """Stage-file text with [road_feel] keys updated (all defaults -> block removed)."""
    from ..process.route_import import replace_blocks
    from .stage import StageError

    unknown = set(change) - set(RoadFeelConfig.model_fields)
    if unknown:
        raise StageError(f"[road_feel]: unknown keys {sorted(unknown)}")
    cur = read_road_feel(text) | change
    try:
        model = RoadFeelConfig(**cur)
    except Exception as e:
        raise StageError(f"[road_feel]: {e}") from None
    default = RoadFeelConfig().model_dump()
    vals = model.model_dump()
    if vals == default:
        return replace_blocks(text, {"road_feel": ""})
    lines = ["[road_feel]  # physical road micro-relief & FFB (LiDAR undulations, crown/ruts, grain, joints/bumps)\n"]
    if vals["preset"] != default["preset"]:
        lines.append(f'preset = "{vals["preset"]}"\n')
    if abs(vals["intensity"] - default["intensity"]) > 1e-6:
        lines.append(f"intensity = {round(float(vals['intensity']), 2):.2f}\n")
    for key in ("lidar_undulations", "crown_and_ruts", "micro_grain", "localized_defects"):
        if vals[key] != default[key]:
            lines.append(f"{key} = {'true' if vals[key] else 'false'}\n")
    return replace_blocks(text, {"road_feel": "".join(lines)})
