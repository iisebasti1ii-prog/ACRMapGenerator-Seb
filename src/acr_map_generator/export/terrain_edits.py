"""Runtime application of manual [terrain_edits] at Stage IR export time:
1. `wrap_extra_road` + `apply_land_cover_patches`: apply `surface_patches` polygons to erase or add annex road
   surfaces (`extra_road`) and override `land_cover` ground classes (grass/meadow, forest, crop, yard, tarmac, gravel).
2. `SculptedGround`: non-destructive wrapper around a DTM `Ground` applying `terrain_patches` (flatten, raise/lower,
   Gaussian smooth with smoothstep feathering) before terrain meshing, roadside, scenery, and rally objects.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pyproj import Transformer
from scipy import ndimage as ndi

from ..core.terrain_edits import SurfacePatch, TerrainPatch

# SurfacePatch.surface -> (extra_road override: str | None | "keep", land_cover class name or "")
SURFACE_PATCH_EFFECT: dict[str, tuple[str | None, str]] = {
    "grass": (None, "meadow"),
    "forest": (None, "forest"),
    "crop": (None, "crop"),
    "yard": (None, "yard"),
    "tarmac": ("TarmacSmooth", ""),
    "gravel": ("GravelHard", ""),
}
SCULPT_RES = 0.5  # m per pixel for local precomputed sculpt delta grids


def _project_ring(poly: list[tuple[float, float]], to_proj: Transformer) -> np.ndarray:
    arr = np.asarray(poly, dtype=np.float64)
    e, n = to_proj.transform(arr[:, 0], arr[:, 1])
    return np.column_stack([e, n])


def _in_polygon(x: np.ndarray, y: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon test for 1D arrays x, y and (m, 2) polygon ring."""
    px, py = ring[:, 0], ring[:, 1]
    qx, qy = np.roll(px, -1), np.roll(py, -1)
    inside = np.zeros(len(x), dtype=bool)
    for i in range(len(ring)):
        y0, y1 = py[i], qy[i]
        x0, x1 = px[i], qx[i]
        cond = (y0 > y) != (y1 > y)
        if not np.any(cond):
            continue
        xi = x0 + (y[cond] - y0) * (x1 - x0) / (y1 - y0)
        inside[cond] ^= x[cond] < xi
    return inside


def wrap_extra_road(
    base_extra: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    patches: list[SurfacePatch],
    crs: str,
    to_proj_xy: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
    """Wrap terrain_mesh's `extra_road(stage_x, stage_y)` so `surface_patches` erase or add annex road surfaces."""
    if not patches:
        return base_extra
    tx = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    compiled = []
    for p in patches:
        ring = _project_ring(p.polygon, tx)
        extra_val, _ = SURFACE_PATCH_EFFECT[p.surface]
        bbox = (float(ring[:, 0].min()), float(ring[:, 1].min()), float(ring[:, 0].max()), float(ring[:, 1].max()))
        compiled.append((ring, bbox, extra_val))

    def wrapped(sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
        shape = np.shape(sx)
        out = (
            np.array(base_extra(sx, sy), dtype=object, copy=True)
            if base_extra is not None
            else np.full(shape, None, dtype=object)
        )
        e, n = to_proj_xy(np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64))
        ef, nf = e.ravel(), n.ravel()
        outf = out.ravel()
        for ring, (x0, y0, x1, y1), val in compiled:
            cand = np.flatnonzero((ef >= x0) & (ef <= x1) & (nf >= y0) & (nf <= y1))
            if not len(cand):
                continue
            hit = _in_polygon(ef[cand], nf[cand], ring)
            if hit.any():
                outf[cand[hit]] = val
        return outf.reshape(shape)

    return wrapped


def apply_land_cover_patches(
    grid: np.ndarray,
    classes: list[str],
    min_x: float,
    min_z: float,
    cell: float,
    ox: float,
    oy: float,
    patches: list[SurfacePatch],
    crs: str,
) -> np.ndarray:
    """Override `land_cover` grid cells inside manual `surface_patches` polygons."""
    if not patches:
        return grid
    tx = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    h, w = grid.shape
    class_idx = {name: i for i, name in enumerate(classes)}
    out = grid.copy()
    for p in patches:
        _, lc_name = SURFACE_PATCH_EFFECT[p.surface]
        idx = class_idx.get(lc_name, 0) if lc_name else 0
        ring = _project_ring(p.polygon, tx)
        # Convert CRS (E, N) -> IR (x = E - ox, z = oy - N) -> grid (col, row)
        rx = ring[:, 0] - ox
        rz = oy - ring[:, 1]
        c0 = max(0, int(np.floor((rx.min() - min_x) / cell)))
        c1 = min(w, int(np.ceil((rx.max() - min_x) / cell)) + 1)
        r0 = max(0, int(np.floor((rz.min() - min_z) / cell)))
        r1 = min(h, int(np.ceil((rz.max() - min_z) / cell)) + 1)
        if c0 >= c1 or r0 >= r1:
            continue
        cols = np.arange(c0, c1, dtype=np.float64)
        rows = np.arange(r0, r1, dtype=np.float64)
        gx, gz = np.meshgrid(min_x + (cols + 0.5) * cell, min_z + (rows + 0.5) * cell)
        ring_ir = np.column_stack([rx, rz])
        mask = _in_polygon(gx.ravel(), gz.ravel(), ring_ir).reshape(gx.shape)
        if mask.any():
            out[r0:r1, c0:c1][mask] = idx
    return out


def wrap_class_lookup(
    base_classes: Callable[[np.ndarray], np.ndarray] | None,
    patches: list[SurfacePatch],
    crs: str,
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Wrap `land_cover.class_lookup` `(points (n, 2) CRS) -> class names` with manual `surface_patches` overrides."""
    if base_classes is None or not patches:
        return base_classes
    tx = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    compiled = []
    for p in patches:
        ring = _project_ring(p.polygon, tx)
        _, lc_name = SURFACE_PATCH_EFFECT[p.surface]
        bbox = (float(ring[:, 0].min()), float(ring[:, 1].min()), float(ring[:, 0].max()), float(ring[:, 1].max()))
        compiled.append((ring, bbox, lc_name))

    def wrapped(points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 2)
        out = np.asarray(base_classes(p), dtype=object).copy()
        if not len(p):
            return out
        ef, nf = p[:, 0], p[:, 1]
        for ring, (x0, y0, x1, y1), lc_name in compiled:
            cand = np.flatnonzero((ef >= x0) & (ef <= x1) & (nf >= y0) & (nf <= y1))
            if not len(cand):
                continue
            hit = _in_polygon(ef[cand], nf[cand], ring)
            if hit.any():
                out[cand[hit]] = lc_name
        return out

    return wrapped


def _nan_gaussian(z: np.ndarray, sigma: float) -> np.ndarray:
    """NaN-safe Gaussian smoothing via normalized convolution."""
    valid = np.isfinite(z).astype(np.float64)
    z0 = np.where(np.isfinite(z), z, 0.0)
    num = ndi.gaussian_filter(z0, sigma=sigma, mode="nearest")
    den = ndi.gaussian_filter(valid, sigma=sigma, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), z)


@dataclass
class _CompiledSculpt:
    e0: float
    n0: float
    res: float
    dz: np.ndarray  # (rows, cols): row 0 = n0, col 0 = e0

    def sample(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        h, w = self.dz.shape
        fc = (e - self.e0) / self.res
        fr = (n - self.n0) / self.res
        ok = (fc >= 0.0) & (fc <= w - 1.0) & (fr >= 0.0) & (fr <= h - 1.0)
        out = np.zeros_like(e, dtype=np.float64)
        if not np.any(ok):
            return out
        c = fc[ok]
        r = fr[ok]
        c0 = np.floor(c).astype(np.int64).clip(0, w - 2)
        r0 = np.floor(r).astype(np.int64).clip(0, h - 2)
        dc = c - c0
        dr = r - r0
        v00 = self.dz[r0, c0]
        v10 = self.dz[r0, c0 + 1]
        v01 = self.dz[r0 + 1, c0]
        v11 = self.dz[r0 + 1, c0 + 1]
        out[ok] = (
            v00 * (1.0 - dc) * (1.0 - dr)
            + v10 * dc * (1.0 - dr)
            + v01 * (1.0 - dc) * dr
            + v11 * dc * dr
        )
        return out


class SculptedGround:
    """Non-destructive Ground wrapper applying manual [terrain_edits] terrain_patches and/or 3D SculptMap (Δz tiles)."""

    def __init__(self, base, patches: list[TerrainPatch], crs: str, sculpt_map=None):
        self.base = base
        self.sculpt_map = sculpt_map if (sculpt_map is not None and not sculpt_map.empty) else None
        self._compiled: list[_CompiledSculpt] = []
        if not patches:
            return
        tx = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        for p in patches:
            ring = _project_ring(p.polygon, tx)
            pad = float(p.blend_m) + (3.0 * float(p.strength) if p.mode == "smooth" else 2.0)
            res = SCULPT_RES
            e0 = float(np.floor((ring[:, 0].min() - pad) / res) * res)
            e1 = float(np.ceil((ring[:, 0].max() + pad) / res) * res)
            n0 = float(np.floor((ring[:, 1].min() - pad) / res) * res)
            n1 = float(np.ceil((ring[:, 1].max() + pad) / res) * res)
            cols = np.arange(e0, e1 + res * 0.5, res)
            rows = np.arange(n0, n1 + res * 0.5, res)
            if len(cols) < 2 or len(rows) < 2:
                continue
            ge, gn = np.meshgrid(cols, rows)
            z_cur = self.sample(ge, gn)  # sequentially composes on top of earlier patches!
            if not np.isfinite(z_cur).any():
                continue
            inside = _in_polygon(ge.ravel(), gn.ravel(), ring).reshape(ge.shape)
            if not inside.any():
                continue
            d_out = ndi.distance_transform_edt(~inside) * res
            t = np.clip(d_out / max(float(p.blend_m), 0.25), 0.0, 1.0)
            w = 1.0 - t * t * (3.0 - 2.0 * t)
            if p.mode == "raise":
                dz = w * float(p.delta_m)
            elif p.mode == "flatten":
                # Boundary ring just outside the polygon gives natural surrounding elevation
                border = ndi.binary_dilation(inside, iterations=2) & ~inside
                ref_vals = z_cur[border & np.isfinite(z_cur)]
                if not len(ref_vals):
                    ref_vals = z_cur[inside & np.isfinite(z_cur)]
                target = float(np.median(ref_vals)) + float(p.delta_m)
                dz = np.where(np.isfinite(z_cur), w * (target - z_cur), 0.0)
            else:  # "smooth"
                z_sm = _nan_gaussian(z_cur, sigma=max(float(p.strength) / res, 0.5))
                dz = np.where(np.isfinite(z_cur) & np.isfinite(z_sm), w * (z_sm - z_cur), 0.0)
            self._compiled.append(_CompiledSculpt(e0=e0, n0=n0, res=res, dz=dz.astype(np.float64)))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.base.bounds

    @property
    def res(self) -> float:
        return self.base.res

    def sample(self, x, y) -> np.ndarray:
        z = np.array(self.base.sample(x, y), dtype=np.float64, copy=True)
        if not self._compiled and self.sculpt_map is None:
            return z
        shape = z.shape
        xf = np.broadcast_to(np.asarray(x, dtype=np.float64), shape).ravel()
        yf = np.broadcast_to(np.asarray(y, dtype=np.float64), shape).ravel()
        zf = z.ravel()
        for patch in self._compiled:
            zf += patch.sample(xf, yf)
        if self.sculpt_map is not None:
            zf += self.sculpt_map.sample(xf, yf)
        return zf.reshape(shape)
