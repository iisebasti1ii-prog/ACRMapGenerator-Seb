"""Non-destructive 3D terrain sculpting Δz map shared by the in-app 3D brush and Blender round-trip.

Storage: `<stage_dir>/<stage>.sculpt.npz` — sparse 64 m × 64 m tiles at 0.5 m resolution (128 × 128 float32 per
touched tile) in the stage's projected CRS. Untouched areas take zero bytes and sample as 0.0 m.

At Stage IR export time, `SculptedGround` adds `SculptMap.sample(e, n)` to the DTM before meshing, roadside, scenery,
and rally placement so every object automatically follows the sculpted ground. Interactive 3D brush application and
Blender `.glb` export/import live in `builds/sculpt_tools.py`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..core.stage import _beside

TILE_M = 64.0
RES = 0.5
TILE_N = int(round(TILE_M / RES))  # 128 cells per side


def sculpt_path(stage_id: str) -> Path:
    """Path to the stage's non-destructive 3D sculpt Δz archive (`<stage>.sculpt.npz`)."""
    return _beside(stage_id, ".sculpt.npz")


def blender_base_path(stage_id: str) -> Path:
    """Reference base mesh snapshot saved beside `<stage>.toml` on Blender export for exact Δz diffing."""
    return _beside(stage_id, ".blender_base.npz")


def blender_glb_path(stage_id: str) -> Path:
    """Default path for the Blender-ready sculpted terrain `.glb`."""
    return _beside(stage_id, "_sculpt_blender.glb")


def sculpt_fingerprint(stage_id: str) -> str:
    """Short SHA-256 fingerprint of `<stage>.sculpt.npz`, or '' when no 3D sculpt exists."""
    p = sculpt_path(stage_id)
    if not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


class SculptMap:
    """Sparse 64 m × 64 m tile grid of elevation deltas Δz (metres) at 0.5 m resolution in stage CRS."""

    def __init__(self, tiles: dict[tuple[int, int], np.ndarray] | None = None):
        self.tiles: dict[tuple[int, int], np.ndarray] = tiles or {}

    @property
    def empty(self) -> bool:
        return not self.tiles

    @classmethod
    def load(cls, path: Path) -> SculptMap:
        if not path.is_file():
            return cls()
        with np.load(path) as data:
            tiles: dict[tuple[int, int], np.ndarray] = {}
            for k in data.files:
                if not k.startswith("t_"):
                    continue
                _, ix_s, iy_s = k.split("_")
                arr = np.asarray(data[k], dtype=np.float32)
                if arr.shape == (TILE_N, TILE_N) and np.abs(arr).max() > 1e-4:
                    tiles[(int(ix_s), int(iy_s))] = arr
        return cls(tiles)

    def save(self, path: Path) -> None:
        kept = {k: v for k, v in self.tiles.items() if np.abs(v).max() > 1e-4}
        self.tiles = kept
        if not kept:
            if path.is_file():
                path.unlink()
            return
        payload = {f"t_{ix}_{iy}": arr.astype(np.float32) for (ix, iy), arr in kept.items()}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **payload)
        tmp.replace(path)

    def summary(self) -> dict:
        if not self.tiles:
            return {"exists": False, "tiles": 0, "area_m2": 0.0, "max_abs_dz": 0.0}
        touched_cells = sum(int((np.abs(v) > 0.005).sum()) for v in self.tiles.values())
        max_dz = max(float(np.abs(v).max()) for v in self.tiles.values())
        return {
            "exists": True,
            "tiles": len(self.tiles),
            "area_m2": round(touched_cells * RES * RES, 1),
            "max_abs_dz": round(max_dz, 3),
        }

    def sample(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of Δz at projected coordinates (e, n); returns 0.0 outside touched tiles."""
        ef = np.asarray(e, dtype=np.float64)
        nf = np.asarray(n, dtype=np.float64)
        shape = np.broadcast_shapes(ef.shape, nf.shape)
        if not self.tiles:
            return np.zeros(shape, dtype=np.float64)
        ex = np.broadcast_to(ef, shape).ravel()
        ny = np.broadcast_to(nf, shape).ravel()
        fx = ex / RES - 0.5
        fy = ny / RES - 0.5
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        wx = fx - x0
        wy = fy - y0

        def fetch(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
            ix = np.floor_divide(gx, TILE_N)
            iy = np.floor_divide(gy, TILE_N)
            lx = gx - ix * TILE_N
            ly = gy - iy * TILE_N
            vals = np.zeros(len(gx), dtype=np.float64)
            for (tx, ty), tile in self.tiles.items():
                m = (ix == tx) & (iy == ty)
                if m.any():
                    vals[m] = tile[ly[m], lx[m]]
            return vals

        v00 = fetch(x0, y0)
        v10 = fetch(x0 + 1, y0)
        v01 = fetch(x0, y0 + 1)
        v11 = fetch(x0 + 1, y0 + 1)
        out = (
            v00 * (1.0 - wx) * (1.0 - wy)
            + v10 * wx * (1.0 - wy)
            + v01 * (1.0 - wx) * wy
            + v11 * wx * wy
        )
        return out.reshape(shape)

    def rasterize_triangles(self, tris_en_dz: np.ndarray, mode: str = "add") -> int:
        """Rasterize modified triangles `(M, 3, 3)` where each vertex is `(E, N, dz)` onto 0.5 m tiles.
        Uses a batch accumulator so shared edges between adjacent triangles never double-count Δz.
        Returns number of touched 0.5 m cells."""
        if len(tris_en_dz) == 0:
            return 0
        batch_sum: dict[tuple[int, int], np.ndarray] = {}
        batch_cnt: dict[tuple[int, int], np.ndarray] = {}

        for tri in tris_en_dz:
            (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = tri
            if max(abs(z0), abs(z1), abs(z2)) < 1e-4:
                continue
            e_min, e_max = min(x0, x1, x2), max(x0, x1, x2)
            n_min, n_max = min(y0, y1, y2), max(y0, y1, y2)
            gx0 = int(np.floor(e_min / RES))
            gx1 = int(np.floor(e_max / RES))
            gy0 = int(np.floor(n_min / RES))
            gy1 = int(np.floor(n_max / RES))
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 250_000:
                continue
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-9:
                continue
            gxs = np.arange(gx0, gx1 + 1, dtype=np.int64)
            gys = np.arange(gy0, gy1 + 1, dtype=np.int64)
            ggx, ggy = np.meshgrid(gxs, gys)
            px = (ggx + 0.5) * RES
            py = (ggy + 0.5) * RES
            w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
            w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
            w2 = 1.0 - w0 - w1
            eps = -1e-4
            hit = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            if not hit.any():
                continue
            dz = w0[hit] * z0 + w1[hit] * z1 + w2[hit] * z2
            hx = ggx[hit]
            hy = ggy[hit]
            ix = np.floor_divide(hx, TILE_N)
            iy = np.floor_divide(hy, TILE_N)
            lx = hx - ix * TILE_N
            ly = hy - iy * TILE_N
            for tx, ty in set(zip(ix.tolist(), iy.tolist())):
                m = (ix == tx) & (iy == ty)
                key = (tx, ty)
                if key not in batch_sum:
                    batch_sum[key] = np.zeros((TILE_N, TILE_N), dtype=np.float64)
                    batch_cnt[key] = np.zeros((TILE_N, TILE_N), dtype=np.uint32)
                np.add.at(batch_sum[key], (ly[m], lx[m]), dz[m])
                np.add.at(batch_cnt[key], (ly[m], lx[m]), 1)

        total_cells = 0
        for key, s_arr in batch_sum.items():
            c_arr = batch_cnt[key]
            m = c_arr > 0
            if not m.any():
                continue
            total_cells += int(m.sum())
            avg = (s_arr[m] / c_arr[m]).astype(np.float32)
            tile = self.tiles.setdefault(key, np.zeros((TILE_N, TILE_N), dtype=np.float32))
            if mode == "replace":
                tile[m] = avg
            else:
                tile[m] += avg
        return total_cells


def sculpt_summary(stage_id: str) -> dict:
    """Summary of the stage's current 3D sculpt map, plus Blender export availability."""
    p = sculpt_path(stage_id)
    sm = SculptMap.load(p)
    bpath = blender_glb_path(stage_id)
    return sm.summary() | {"blender_glb": str(bpath) if bpath.is_file() else None}


def clear_sculpt(stage_id: str) -> dict:
    """Delete the stage's 3D sculpt map (`<stage>.sculpt.npz`) and reset to original LiDAR DTM."""
    p = sculpt_path(stage_id)
    if p.is_file():
        p.unlink()
    return sculpt_summary(stage_id)
