"""Painted lines on the road: where they go along a tarmac road ([road_lines], core.stage.RoadLinesConfig).

Plausible, not surveyed (no open data maps road markings), in the manner of a French/European secondary road:

- **edge lines**: a white line along each edge, edge_inset_m in from it, on the TarmacSmooth stretches;
  broken where a side road leaves (export/roadside.py side_road_mouths).
- **centre line** where the road is centre_min_width_m wide or wider (evened out over WIDTH_SMOOTH m, so it does not
  come and go with every bump of a measured edge): dashed (dash_m painted, gap_m not), solid through bends tighter than
  solid_radius_m and SOLID_EXTEND m before and after them (centre "auto"); or dashed, solid or none all along.

When `[road_lines].runs` is set (generated once from the rules, then edited/split/added on the map in 2 · Terrain),
those explicit stretches drive the painted lines instead of the automatic rules, supporting all 4 French line styles:
  - `solid` (2): continuous line
  - `dashed` (1): T1 centre dashed (`dash_m` / `gap_m`)
  - `t2` (3): T2 French edge dashed (`3.0 m` painted / `3.5 m` gap)
  - `t3` (4): T3 French dissuasion dashed (`3.0 m` painted / `1.33 m` gap)

The lines are drawn into the terrain mesh (export/terrain_mesh.py RoadLines): ribbon columns along both sides of each
line, the road triangles between them the road_line material, IR code RoadLine (core/surfaces.py), which drives as
tarmac and which the builder draws in a paint texture ([textured] ground_look_RoadLine in its visuals.toml).
"""

from __future__ import annotations

import numpy as np
from pyproj import Transformer
from scipy.ndimage import maximum_filter1d, median_filter

from ..core.curve import arc_length, left_normals
from .roadside import _half_widths, curvature, side_road_mouths
from .terrain_mesh import RoadLines


def _project_s(xy: tuple[float, float], cl: np.ndarray, s: np.ndarray) -> float:
    """Arc-length distance along polyline `cl[:, :2]` closest to point `xy`."""
    p = np.asarray(xy, dtype=np.float64)
    a, b = cl[:-1, :2], cl[1:, :2]
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    t = np.clip(((p - a) * ab).sum(axis=1) / ab2, 0.0, 1.0)
    proj = a + ab * t[:, None]
    d2 = ((proj - p) ** 2).sum(axis=1)
    k = int(np.argmin(d2))
    return float(s[k] + t[k] * (s[k + 1] - s[k]))

PAINTED = ("TarmacSmooth",)  # the road surfaces that get lines
WIDTH_SMOOTH = 20.0  # m along the road over which the width is evened out for the centre line
SOLID_EXTEND = 30.0  # m of solid centre line before and after a tight bend (no overtaking into it)
STYLE = {"none": 0, "dashed": 1, "solid": 2, "t2": 3, "t3": 4}
CODE_TO_STYLE = {v: k for k, v in STYLE.items()}


def _auto_arrays(cl: np.ndarray, hw, surface, cfg, side_roads=()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(cl)
    surf = np.broadcast_to(np.asarray(surface, dtype=object), (n,))
    tarmac = np.isin(surf, PAINTED)
    if n < 2 or not tarmac.any():
        z = np.zeros(n, dtype=np.int8)
        return z, z.copy(), z.copy()
    s = arc_length(cl)
    step = float(s[-1] / max(n - 1, 1)) or 1.0
    hws = _half_widths(hw)
    mouths = side_road_mouths(cl, hw, side_roads)
    left = np.where(tarmac & cfg.edges & ~mouths["left"], STYLE["solid"], 0).astype(np.int8)
    right = np.where(tarmac & cfg.edges & ~mouths["right"], STYLE["solid"], 0).astype(np.int8)

    win = max(3, int(round(WIDTH_SMOOTH / step)) | 1)
    wide = median_filter(hws["left"] + hws["right"], size=win, mode="nearest") >= cfg.centre_min_width_m
    if cfg.centre != "auto":
        style = np.full(n, STYLE[cfg.centre], dtype=np.int8)
    else:
        style = np.full(n, STYLE["dashed"], dtype=np.int8)
        if cfg.solid_radius_m > 0:
            tight = np.abs(curvature(cl[:, :2], s, step=step)) >= 1.0 / cfg.solid_radius_m
            reach = 2 * int(round(SOLID_EXTEND / step)) + 1
            style[maximum_filter1d(tight.astype(np.int8), reach, mode="nearest") > 0] = STYLE["solid"]
    centre = np.where(tarmac & wide, style, 0).astype(np.int8)
    return left, right, centre


def _runs_to_arrays(cl: np.ndarray, runs, crs: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(cl)
    s = arc_length(cl)
    left = np.zeros(n, dtype=np.int8)
    right = np.zeros(n, dtype=np.int8)
    centre = np.zeros(n, dtype=np.int8)
    if not runs or n < 2:
        return left, right, centre
    to_proj = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    targets = {"left": left, "right": right, "centre": centre}
    for r in runs:
        track = r.track if hasattr(r, "track") else r["track"]
        style = r.style if hasattr(r, "style") else r.get("style", "solid")
        st_ll = r.start if hasattr(r, "start") else r["start"]
        en_ll = r.end if hasattr(r, "end") else r["end"]
        arr = targets.get(track)
        code = STYLE.get(style, 0)
        if arr is None or code == 0:
            continue
        a = _project_s(to_proj(*st_ll), cl, s)
        b = _project_s(to_proj(*en_ll), cl, s)
        lo, hi = (a, b) if a <= b else (b, a)
        if hi - lo < 0.2:
            continue
        arr[(s >= lo - 1e-6) & (s <= hi + 1e-6)] = code
    return left, right, centre


def plan_lines(cl: np.ndarray, hw, surface, cfg, side_roads=(), crs: str | None = None) -> RoadLines | None:
    """The painted lines per centreline vertex (cl: E, N, ...; hw: (left, right) half widths per vertex, or one array;
    surface: the road surface name per vertex, or one), or None when there are none ([road_lines] off, or no
    painted stretch)."""
    n = len(cl)
    if not cfg.enabled or n < 2:
        return None
    if cfg.runs is not None and crs:
        left, right, centre = _runs_to_arrays(cl, cfg.runs, crs)
    else:
        left, right, centre = _auto_arrays(cl, hw, surface, cfg, side_roads)
    if not (left.any() or right.any() or centre.any()):
        return None
    return RoadLines(left, right, centre, cfg.width_m, cfg.edge_inset_m, cfg.dash_m, cfg.gap_m)


def summary(lines: RoadLines | None, cl: np.ndarray) -> str:
    """How much of each line is painted (m), for the build's log."""
    if lines is None:
        return "none"
    seg = np.r_[np.hypot(*np.diff(cl[:, :2], axis=0).T), 0.0]
    m = lambda k: int(round(float(seg[k].sum())))  # noqa: E731
    return (
        f"edges {m(lines.left > 0)} m left, {m(lines.right > 0)} m right; "
        f"centre {m(lines.centre == 1)} m dashed, {m(lines.centre == 2)} m solid"
        + (f", {m(lines.centre == 3)} m T2" if (lines.centre == 3).any() else "")
        + (f", {m(lines.centre == 4)} m T3" if (lines.centre == 4).any() else "")
    )


def _extract_runs(arr: np.ndarray, track: str, s: np.ndarray, cl: np.ndarray, to_ll) -> list[dict]:
    """Turn a per-vertex style code array (0..4) into contiguous editable runs `{track, style, start, end}`."""
    out: list[dict] = []
    n = len(arr)
    i = 0
    while i < n:
        code = int(arr[i])
        if code == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and int(arr[j + 1]) == code:
            j += 1
        if s[j] - s[i] >= 1.5:
            lon0, lat0 = to_ll(float(cl[i, 0]), float(cl[i, 1]))
            lon1, lat1 = to_ll(float(cl[j, 0]), float(cl[j, 1]))
            out.append({
                "track": track,
                "style": CODE_TO_STYLE.get(code, "solid"),
                "start": [round(float(lon0), 7), round(float(lat0), 7)],
                "end": [round(float(lon1), 7), round(float(lat1), 7)],
            })
        i = j + 1
    return out


def generate_line_runs(stage) -> list[dict]:
    """Generate editable `[road_lines].runs` from the automatic rules on the stage's built centreline."""
    from ..core import manifest
    from ..core.files import read_feature
    from ..process.centreline import stage_edges
    from ..process.junctions import side_road_lines

    cl_path = manifest.layer_path(stage.area, "centreline")
    if cl_path is None:
        return []
    feat = read_feature(cl_path)
    cl = np.array(feat["geometry"]["coordinates"], dtype=float)
    s = arc_length(cl)
    hl, hr = stage_edges(stage, feat)
    surface = stage.surface_at(s, cl[:, :2], s)
    cfg = stage.config.road_lines
    left, right, centre = _auto_arrays(cl, (hl, hr), surface, cfg, side_road_lines(stage))
    to_ll = Transformer.from_crs(stage.area.crs, "EPSG:4326", always_xy=True).transform
    runs = []
    runs.extend(_extract_runs(left, "left", s, cl, to_ll))
    runs.extend(_extract_runs(centre, "centre", s, cl, to_ll))
    runs.extend(_extract_runs(right, "right", s, cl, to_ll))
    return runs


def road_lines_view(stage) -> dict:
    """View payload for 2D map display & editing of painted road lines in 2 · Terrain."""
    from ..core import manifest
    from ..core.files import read_feature
    from ..process.centreline import stage_edges

    cl_path = manifest.layer_path(stage.area, "centreline")
    cfg = stage.config.road_lines
    if cl_path is None:
        return {"built": False, "enabled": cfg.enabled, "auto": cfg.runs is None, "runs": []}
    feat = read_feature(cl_path)
    cl = np.array(feat["geometry"]["coordinates"], dtype=float)
    s = arc_length(cl)
    hl, hr = stage_edges(stage, feat)
    left_n = left_normals(cl[:, :2])
    to_proj = Transformer.from_crs("EPSG:4326", stage.area.crs, always_xy=True).transform
    to_ll = Transformer.from_crs(stage.area.crs, "EPSG:4326", always_xy=True).transform

    raw_runs = (
        [r.model_dump() for r in cfg.runs]
        if cfg.runs is not None
        else generate_line_runs(stage)
    )
    inset = float(cfg.edge_inset_m)
    out_runs = []
    for r in raw_runs:
        track = r["track"]
        style = r.get("style", "solid")
        a = _project_s(to_proj(*r["start"]), cl, s)
        b = _project_s(to_proj(*r["end"]), cl, s)
        lo, hi = (a, b) if a <= b else (b, a)
        # Sample every ~4 m along the run for crisp 2D rendering, offset to left edge / centre / right edge
        n_pts = max(2, int(np.ceil((hi - lo) / 4.0)) + 1)
        ss = np.linspace(lo, hi, n_pts)
        ex = np.interp(ss, s, cl[:, 0])
        ny = np.interp(ss, s, cl[:, 1])
        nx = np.interp(ss, s, left_n[:, 0])
        nny = np.interp(ss, s, left_n[:, 1])
        nl = np.hypot(nx, nny)
        nx, nny = np.where(nl > 1e-9, nx / np.maximum(nl, 1e-9), 0.0), np.where(nl > 1e-9, nny / np.maximum(nl, 1e-9), 0.0)
        hli = np.interp(ss, s, hl)
        hri = np.interp(ss, s, hr)
        if track == "left":
            lat = np.maximum(hli - inset, 0.2)
        elif track == "right":
            lat = -np.maximum(hri - inset, 0.2)
        else:
            lat = (hli - hri) * 0.5
        px = ex + nx * lat
        py = ny + nny * lat
        lons, lats = to_ll(px, py)
        line = [[round(float(la), 7), round(float(lo_), 7)] for lo_, la in zip(lons, lats)]
        out_runs.append({
            "track": track,
            "style": style,
            "start": [round(float(r["start"][0]), 7), round(float(r["start"][1]), 7)],
            "end": [round(float(r["end"][0]), 7), round(float(r["end"][1]), 7)],
            "from_m": round(lo, 1),
            "to_m": round(hi, 1),
            "line": line,
        })
    return {
        "built": True,
        "enabled": bool(cfg.enabled),
        "auto": cfg.runs is None,
        "runs": out_runs,
    }
