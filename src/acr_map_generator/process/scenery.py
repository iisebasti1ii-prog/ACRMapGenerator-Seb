"""Trees and buildings beside the road, found in a classified LiDAR point cloud ([scenery], off unless enabled).

Only where the data is good enough (data_support): a point cloud provider whose points carry the vegetation classes
(ASPRS 3/4/5) for trees and the building class (6) for buildings, dense enough (MIN_DENSITY points/m²). A provider that
does not state its classes is checked on the points themselves at build (check_points); what was found is kept in the
index ("check") and shown by the app. Without enough data nothing is placed and the build says why.

Within [scenery] max_distance_m of the road's edge (plus MARGIN), on RES-m tiles of TILE m along the route:
- the ground (class 2, and 8: LAS 1.2's model key points, ground points the ICGC keeps apart) gives the terrain, the
  highest return the surface; their difference is the height above the ground (canopy height model). Points whose
  kind is not stated (12: LAS 1.2's overlap, a second flight line's points; 64 and up: a provider's own) are part of
  the surface but are counted neither as ground nor as off it;
- **trees**: cells at least TREE_MIN_H m high with vegetation points (classes 4/5) and few building ones; one tree per
  local maximum of the smoothed height (PEAK_WINDOW), its crown the cells that drain to it (watershed); its height,
  crown radius (capped by its height: CROWN_CAP) and kind: the land cover's (olive grove, pine forest, orchard, town)
  where a landcover provider covers the stage, else by its shape (tall and narrow: conifer);
- **buildings**: cells at least BLD_MIN_H m high where building points (class 6) make up most of the points above the
  ground, or that are flat-topped (the surface's roughness under BLD_FLAT m) with few vegetation points; joined into
  footprints of at least BLD_MIN_AREA m², each split into oriented rectangles (export/scenery.py).

Output in <stage>/build/scenery/: trees.json, buildings.json (working CRS) and index.json (data check, statistics).
Where they are placed, and the clearance from the road, is export/scenery.py's (the Stage IR).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..core import manifest, registry
from ..core.curve import arc_length, resample
from ..core.laz import GROUND_CLASSES
from ..core.stage import Stage, pointcloud_cache
from .pointcloud import MARGIN, PAD

MIN_DENSITY = 4.0  # points/m²: thinner point clouds see too few returns in a crown to tell trees apart
BDTOPO_SCHEMA = 3  # bump to invalidate pre-BD-TOPO scenery caches so BD TOPO footprints are fetched & sampled
# (the default: a provider may state its own, SourceInfo.min_density, as Estonia's 3.0 does; see min_density)


def min_density(info) -> float:
    """The fewest points per m² the step finds trees and buildings in, for a point cloud provider: its own
    (SourceInfo.min_density), else MIN_DENSITY."""
    return getattr(info, "min_density", 0.0) or MIN_DENSITY


TREE_CLASSES = (4, 5)  # medium and high vegetation
BUILDING_CLASS = 6
UNSTATED_CLASSES = (12,)  # LAS 1.2's overlap: points of a second flight line, whatever they hit (the ICGC's)
OWN_CLASSES = 64  # and up: a provider's own classes (LAS 1.4 user definable; the ICGC's 75-77), not told what they are
MIN_VEG_SHARE = 0.005  # of all points: fewer vegetation points than this and the cloud is not classified for it


def _scenery_index(stage: Stage) -> Path:
    return stage.area.data_dir / "scenery" / "index.json"  # not kind_dir: reading must not make the folder


def data_support(stage: Stage) -> dict:
    """Whether the stage has the data to place trees and buildings, without fetching anything: the point cloud
    provider that covers it, the classes it states, its density, a land cover provider (optional: the trees' kind),
    and what the last build found on the points themselves ("checked", None before one).

    {"ok", "trees", "buildings", "pointcloud", "pointcloud_title", "density", "classes", "landcover", "notes",
     "checked"}"""
    out = {"ok": False, "trees": False, "buildings": False, "pointcloud": None, "pointcloud_title": None,
           "density": None, "classes": None, "landcover": None, "notes": [], "checked": None}  # fmt: skip
    try:
        lc = registry.select("landcover", stage.area)
        out["landcover"] = lc.info.id
    except LookupError:
        out["notes"].append("no land cover map here: a tree's kind is told by its shape only")
    try:
        pc = registry.select("pointcloud", stage.area)
    except LookupError:
        out["notes"].append("no classified LiDAR point cloud covers this stage: no trees or buildings are placed")
        return out
    info = pc.info
    out.update(pointcloud=info.id, pointcloud_title=info.title, density=info.density or None,
               classes=list(info.classes) or None)  # fmt: skip
    least = min_density(info)
    out["min_density"] = least
    if info.density and info.density < least:
        out["notes"].append(f"{info.title}: {info.density:g} points/m², under {least:g}: too thin to find trees")
        return out
    cls = set(info.classes)
    out["trees"] = not cls or bool(cls & set(TREE_CLASSES))
    out["buildings"] = not cls or BUILDING_CLASS in cls
    if not cls:
        out["notes"].append(f"{info.title}: its classes are not stated; they are checked on the points at build")
    elif not out["trees"]:
        out["notes"].append(f"{info.title}: no vegetation classes (4, 5): no trees")
    elif not out["buildings"]:
        out["notes"].append(f"{info.title}: no building class (6): no buildings")
    idx = _scenery_index(stage)
    if idx.exists():
        try:
            chk = json.loads(idx.read_text(encoding="utf-8")).get("check")
        except (OSError, ValueError):
            chk = None
        if chk:
            # what the last build found is information: it depends on that build's line and distance. It decides only
            # for a provider whose classes are not stated, and only when points were read
            out["checked"] = chk
            if not cls and chk.get("points"):
                out["trees"] = out["trees"] and chk.get("trees", True)
                out["buildings"] = out["buildings"] and chk.get("buildings", True)
            out["notes"] += [f"last build: {n}" for n in chk.get("notes", [])]
    out["ok"] = out["trees"] or out["buildings"]
    return out


# --- detection -------------------------------------------------------------------------------------------------------

TILE = 256.0  # m: the grid the points are gathered on (as the corridor's)
EDGE_STEP = 0.25  # m between the centre line's points the distance to the road's edge is measured from (EdgeDistance)
NOISE_CLASSES = (7, 18)
TREE_MIN_H = 3.0  # m above the ground
PEAK_WINDOW = 3.5  # m: one tree per local maximum of the smoothed height in a window this wide
CROWN_CAP = (1.0, 0.45)  # a crown's radius at most a + b x the tree's height (the watershed can run on into a hedge)
MIN_CROWN_AREA = 0.5  # m²
BLD_MIN_H = 2.5  # m above the ground
BLD_SHARE = 0.4  # of the points above the ground (classes 3-6): building points
BLD_FLAT = 0.2  # m: a roof's surface bends less than this (Laplacian, 3 x 3 cells), where the building class is missing
BLD_FLAT_VEG = 0.3  # ... and at most this share of vegetation points among those off the ground
BLD_MIN_AREA = 20.0  # m²
RECT_FILL = 0.75  # a footprint filling less of its rectangle than this is split in two (along its long side) ...
RECT_SPLIT_MIN = 8.0  # m ... when that side is longer than this
RECT_DEPTH = 3  # times at most
# ground cover (export/scenery.py draws it within its own band of the road: grass clumps, bushes, stones and the rock
# texture on the terrain)
SHRUB_MIN_H = 0.6  # m: vegetation this high up to TREE_MIN_H is a bush; lower, grass (or the land cover's grassland)
ROCK_SLOPE = (50.0, 30.0, 20.0)  # degrees: bare ground this steep is rock; or this steep and rough; or rock on the
ROCK_ROUGH = 0.15  # land cover this steep. Rough: how far the ground bends (Laplacian, 3 x 3 cells, m)
ROCK_MIN_AREA = 4.0  # m²
# grass and stones are sampled out to [scenery] cover_band_m beyond the road's edge (bushes: as far as the trees);
# past the band, out to max_distance_m, FAR_SAMPLE of the grass samples are kept as well (the export's far grass)
FAR_SAMPLE = 0.2
GRASS_STEP = 1.0  # m between grass samples (a lattice, jittered): the densest; export/scenery.py keeps fewer
SHRUB_STEP = 2.5
HEDGE_STEP = 2.5  # m between organic bocage hedge bush samples along a landuse Haie polygon
STONE_STEP = 2.5
VERGE_GRASS_M = 4.0  # m beyond the road's edge: grass on any open ground (short grass is mostly classed as ground);
# out to cover_band_m where the land cover's open_grass_codes say so (forest, orchards, scrub: not fields or towns),
# under the trees' crowns as well (the forest floor)
SIDE_ROAD_HALF = 3.5  # m either side of a kept side road: no verge grass (a track, a drive)
# the far trees, past max_distance_m out to [scenery] far_trees_m (the horizon the game's own stages have: 100-170
# trees per 100 m of road 100-300 m out): found as the near ones, on a grid this coarse (m), a quarter of the cells
FAR_RES = 1.0


def _hash01(xy: np.ndarray) -> np.ndarray:
    """A number in [0, 1) of each plan point (n, 2), the same for the same point every build."""
    v = np.sin(np.asarray(xy, float) @ np.array([12.9898, 78.233])) * 43758.5453
    return v - np.floor(v)


def _cell(stage: Stage) -> float:
    from .pointcloud import cell_size

    try:
        return cell_size(registry.select("pointcloud", stage.area).info.density)
    except LookupError:
        return 1.0


def _of(c: np.ndarray, classes: tuple[int, ...]) -> np.ndarray:
    """Which points are of one of these few classes: np.isin, about ten times as fast on a file's class bytes."""
    out = c == classes[0]
    for k in classes[1:]:
        out |= c == k
    return out


class _Acc:
    """Points gathered on one TILE m tile at res m: the highest return, the ground's mean height and counts."""

    def __init__(self, ix: int, iy: int, res: float):
        n = int(round(TILE / res))
        self.x0, self.y1, self.n, self.res = ix * TILE, (iy + 1) * TILE, n, res
        self.top = np.full((n, n), -np.inf, np.float32)
        self.gsum = np.zeros((n, n), np.float32)
        # counts: all of a stated kind (not noise, overlap or a provider's own), ground, low vegetation (3), trees (4, 5),
        # building (6)
        self.cnt = np.zeros((5, n, n), np.uint16)

    def add(self, x, y, z, c) -> None:
        col = np.floor((x - self.x0) / self.res).astype(np.int64)
        row = np.floor((self.y1 - y) / self.res).astype(np.int64)
        k = (col >= 0) & (col < self.n) & (row >= 0) & (row < self.n)
        if not k.any():
            return
        idx, z = row * self.n + col, z.astype(np.float32)
        if not k.all():
            idx, z, c = idx[k], z[k], c[k]
        np.maximum.at(self.top.reshape(-1), idx, z)  # each cell's highest point
        g = _of(c, GROUND_CLASSES)
        self.gsum.reshape(-1)[:] += np.bincount(idx[g], z[g], minlength=self.n * self.n).astype(np.float32)
        cnt = self.cnt.reshape(5, -1)
        stated = ~_of(c, UNSTATED_CLASSES) & (c < OWN_CLASSES)  # else "off the ground" (off) would count them
        for j, sel in enumerate((stated, g, c == 3, _of(c, TREE_CLASSES), c == BUILDING_CLASS)):
            add = np.bincount(idx[sel], minlength=self.n * self.n)
            cnt[j] = np.minimum(cnt[j].astype(np.int64) + add, 65535).astype(np.uint16)


def _canvas(accs: dict, ix: int, iy: int, pad: int):
    """The tile's arrays with `pad` cells of its neighbours around (empty where there is none)."""
    a = accs[(ix, iy)]
    n = a.n
    top = np.full((n + 2 * pad,) * 2, -np.inf, np.float32)
    gsum = np.zeros(top.shape, np.float32)
    cnt = np.zeros((5, *top.shape), np.uint16)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            b = accs.get((ix + dx, iy + dy))
            if b is None:
                continue
            # rows grow southwards: the tile north (dy = +1) is above
            r0, c0 = pad - dy * n, pad + dx * n
            rs, cs = slice(max(r0, 0), min(r0 + n, n + 2 * pad)), slice(max(c0, 0), min(c0 + n, n + 2 * pad))
            sr, sc = slice(rs.start - r0, rs.stop - r0), slice(cs.start - c0, cs.stop - c0)
            top[rs, cs], gsum[rs, cs], cnt[:, rs, cs] = b.top[sr, sc], b.gsum[sr, sc], b.cnt[:, sr, sc]
    return top, gsum, cnt


def _ground(gsum: np.ndarray, gcnt: np.ndarray) -> np.ndarray:
    """The ground's height in every cell: the mean of its ground points, else the nearest cell's that has some."""
    from scipy import ndimage as ndi

    have = gcnt > 0
    g = np.where(have, gsum / np.maximum(gcnt, 1), np.nan).astype(np.float32)
    if not have.any():
        return g
    if not have.all():
        _, (r, c) = ndi.distance_transform_edt(~have, return_indices=True)
        g = g[r, c]
    return ndi.gaussian_filter(g, 1.0)  # the nearest-cell fill leaves steps


def min_rect(pts: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """The smallest rectangle around plan points: (centre, length, width, angle of the length from east, rad)."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = pts[ConvexHull(pts).vertices]
    except (QhullError, ValueError):
        hull = pts
    best = None
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    for a in np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 6)):
        r = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = hull @ r.T
        lo, hi = q.min(0), q.max(0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, a, lo, hi, r)
    _, a, lo, hi, r = best
    centre = ((lo + hi) / 2) @ r
    length, width = hi - lo
    if width > length:
        length, width, a = width, length, a + np.pi / 2
    return centre, float(length), float(width), float(a)


def rectangles(pts: np.ndarray, cell: float, depth: int = 0) -> list[tuple[np.ndarray, float, float, float]]:
    """A footprint (the centres of its cells) as oriented rectangles: its smallest rectangle, or split in two across
    its long side while it fills less than RECT_FILL of it."""
    c, length, width, a = min_rect(pts)
    fill = len(pts) * cell * cell / max((length + cell) * (width + cell), 1e-9)
    if fill >= RECT_FILL or depth >= RECT_DEPTH or length <= RECT_SPLIT_MIN:
        return [(c, length + cell, width + cell, a)]
    u = np.array([np.cos(a), np.sin(a)])
    t = (pts - c) @ u
    out = []
    for part in (pts[t < 0], pts[t >= 0]):
        if len(part) * cell * cell >= BLD_MIN_AREA / 4:
            out += rectangles(part, cell, depth + 1)
    return out


def detect_tile(top, gsum, cnt, res: float, kinds=None, grass_lc=None, rock_lc=None) -> tuple[dict, dict]:
    """Trees and buildings on one canvas (a tile and its pad): {"trees": [(row, col, height, crown_r, kind)],
    "buildings": [(cells (rows, cols), height)]} in canvas cells, and the masks: tree, building, grass, shrub, rock,
    seen, and the height above the ground (chm) and ground. grass_lc / rock_lc: the land cover's grassland and scrub /
    rock outcrops on the canvas (bool), where a land cover provider covers it."""
    from scipy import ndimage as ndi

    ground = _ground(gsum, cnt[1].astype(np.float32))
    seen = cnt[0] > 0
    surf = np.where(np.isfinite(top), top, ground)
    chm = np.clip(np.nan_to_num(surf - ground, nan=0.0), 0, 80)
    above = cnt[2].astype(np.float32) + cnt[3] + cnt[4]
    bld_share = cnt[4] / np.maximum(above, 1)
    # of all the points off the ground (a roof's are class 1 where the cloud has no building class)
    off = cnt[0].astype(np.float32) - cnt[1]
    veg_share = (cnt[2].astype(np.float32) + cnt[3]) / np.maximum(off, 1)
    # how far the surface bends: none on a plane (a roof, flat or pitched), much in a crown; a roof's edges are
    # closed again below
    rough = ndi.uniform_filter(np.abs(ndi.laplace(surf)), 3)

    bld = seen & (chm >= BLD_MIN_H) & ((bld_share >= BLD_SHARE) | ((rough < BLD_FLAT) & (veg_share <= BLD_FLAT_VEG)
                                                                   & (off > 0)))  # fmt: skip
    bld = ndi.binary_closing(ndi.binary_opening(bld), iterations=2)
    lab, nl = ndi.label(bld)
    sizes = ndi.sum(bld, lab, range(1, nl + 1)) * res * res
    keep = np.flatnonzero(sizes >= BLD_MIN_AREA) + 1
    bld = np.isin(lab, keep)
    buildings = []
    for i in keep:
        rr, cc = np.nonzero(lab == i)
        buildings.append(((rr, cc), float(np.percentile(chm[rr, cc], 90)), float(np.percentile(ground[rr, cc], 10))))

    tree = seen & (chm >= TREE_MIN_H) & (cnt[3] > 0) & (bld_share < 0.5) & ~bld
    tree = ndi.binary_opening(tree)
    chs = ndi.gaussian_filter(np.where(tree, chm, 0), 1.0)
    w = max(3, int(round(PEAK_WINDOW / res)) | 1)
    peaks = (chs == ndi.maximum_filter(chs, size=w)) & tree & (chs >= TREE_MIN_H)
    markers, nt = ndi.label(peaks)
    trees = []
    if nt:
        ws = ndi.watershed_ift((np.clip(80 - chs, 0, 80) * 800).astype(np.uint16), markers.astype(np.int32))
        ws[~tree] = 0
        area = ndi.sum(tree, ws, range(1, nt + 1)) * res * res
        for i, (r, c) in enumerate(ndi.maximum_position(chs, markers, range(1, nt + 1))):
            if area[i] < MIN_CROWN_AREA:
                continue
            h = float(chm[r, c])
            cr = min(float(np.sqrt(area[i] / np.pi)), CROWN_CAP[0] + CROWN_CAP[1] * h)
            kind = kinds(r, c) if kinds else None
            if kind is None:
                kind = "conifer" if h >= 8 and cr < 0.3 * h else "broadleaf"
            trees.append((int(r), int(c), h, cr, kind, float(ground[r, c])))
    # ground cover: grass (low vegetation points, or the land cover's grassland), bushes (vegetation SHRUB_MIN_H to
    # TREE_MIN_H high), rock (bare ground: steep, or steep and rough, or the land cover's rock and somewhat steep)
    veg = cnt[2].astype(np.float32) + cnt[3]
    free = seen & ~bld & ~tree & (bld_share < 0.3)
    gr = np.where(cnt[1] > 0, gsum / np.maximum(cnt[1], 1), ground)
    gy, gx = np.gradient(ground, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    grough = ndi.uniform_filter(np.abs(ndi.laplace(gr)), 3)
    bare = (ndi.maximum_filter(veg, 3) == 0) & (chm < 0.5)
    rock_rule = (slope > ROCK_SLOPE[0]) | ((slope > ROCK_SLOPE[1]) & (grough > ROCK_ROUGH))
    if rock_lc is not None:
        rock_rule |= rock_lc & (slope > ROCK_SLOPE[2])
    rock = ndi.binary_opening(free & bare & rock_rule)
    lab, nl = ndi.label(rock)
    if nl:
        sizes = ndi.sum(rock, lab, range(1, nl + 1)) * res * res
        rock = np.isin(lab, np.flatnonzero(sizes >= ROCK_MIN_AREA) + 1)
    shrub = ndi.binary_opening(free & (chm >= SHRUB_MIN_H) & (chm < TREE_MIN_H) & (veg > 0))
    low = (veg > 0) if grass_lc is None else (veg > 0) | grass_lc
    grass = free & ~rock & ~shrub & (chm < SHRUB_MIN_H) & low
    masks = {"tree": tree, "building": bld, "seen": seen, "grass": grass,
             "open": free & ~rock & ~shrub & ~grass & (chm < SHRUB_MIN_H), "shrub": shrub, "rock": rock, "chm": chm,
             "ground": ground}  # fmt: skip
    return {"trees": trees, "buildings": buildings}, masks


def _road(stage: Stage) -> dict:
    from .centreline import centreline_inputs

    ci = centreline_inputs(stage)
    if ci is None:
        raise FileNotFoundError(f"needs the centre line first; run: build {stage.name}")
    return ci


class EdgeDistance:
    """Metres from plan points to the road's edge (negative: on the road), from the built centre line and its half
    widths (left, right; or one for both) every EDGE_STEP m; also how far along the line, and on which side. The
    scenery step keeps what is within reach with it, the export keeps the clearance (export/scenery.py)."""

    def __init__(self, cl: np.ndarray, hw, s: np.ndarray | None = None):
        from scipy.spatial import cKDTree

        xy = np.asarray(cl, float)[:, :2]
        if s is None:
            s = arc_length(xy)
        if not isinstance(hw, tuple):
            hw = (hw, hw)
        hl, hr = (np.broadcast_to(np.asarray(h, float), (len(xy),)) for h in hw)
        t, self.p = resample(xy, EDGE_STEP, s)
        self.t = t
        self.tan = np.gradient(self.p, axis=0)
        self.hl, self.hr = np.interp(t, s, hl), np.interp(t, s, hr)
        self.tree = cKDTree(self.p)

    def __call__(self, pts: np.ndarray, with_along: bool = False, with_side: bool = False):
        """The distance beyond the edge; with_along: and the metres along the line; with_side: and the side (+1 left,
        -1 right)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        d, j = self.tree.query(pts, workers=-1 if len(pts) > 20000 else 1)  # all cores for many points: the same answer
        rel = pts - self.p[j]
        left = self.tan[j, 0] * rel[:, 1] - self.tan[j, 1] * rel[:, 0] > 0
        out = [d - np.where(left, self.hl[j], self.hr[j])]
        if with_along:
            out.append(self.t[j])
        if with_side:
            out.append(np.where(left, 1.0, -1.0))
        return out[0] if len(out) == 1 else tuple(out)


def gather(p, accs: dict, far_accs: dict, hist: dict[int, int]) -> None:
    """One point-cloud file's points (x, y, z, classification) into the tiles' accumulators, near and far, noise left
    out. hist counts the points of the near tiles by class, noise too: the data check sets them against the near
    tiles' cells (seen_m2), so the far tiles read for the far trees do not raise the density."""
    if not len(p.x):
        return
    ok = ~_of(p.classification, NOISE_CLASSES)
    tx, ty = np.floor(p.x / TILE).astype(np.int64), np.floor(p.y / TILE).astype(np.int64)
    tx0, ty0 = int(tx.min()), int(ty.min())
    w = int(ty.max()) - ty0 + 1
    code = (tx - tx0) * w + (ty - ty0)  # one number per tile
    del tx, ty
    # The points sorted by tile once, each tile's then a run of `order`. Stable: they keep the file's order, so the sums
    # round the same. In the smallest type that holds the codes (a byte or two), where numpy's stable sort is a radix sort.
    ends = np.cumsum(np.bincount(code)).tolist()
    order = np.argsort(code.astype(np.min_scalar_type(len(ends))), kind="stable")
    del code
    for cd, (start, end) in enumerate(zip([0, *ends], ends)):
        key = (tx0 + cd // w, ty0 + cd % w)
        near, far = accs.get(key), far_accs.get(key)
        if start == end or (near is None and far is None):
            continue
        sel = order[start:end]
        if near is not None:
            n = np.bincount(p.classification[sel])
            for c in np.flatnonzero(n).tolist():
                hist[c] = hist.get(c, 0) + int(n[c])
        sel = sel[ok[sel]]
        if not len(sel):  # only noise in this tile
            continue
        x, y, z, cl = p.x[sel], p.y[sel], p.z[sel], p.classification[sel]
        for acc in (near, far):
            if acc is not None:
                acc.add(x, y, z, cl)


def _data_check(hist: dict[int, int], accs: dict, res: float, least: float = MIN_DENSITY) -> dict:
    """What the point cloud can give here, from the points themselves: trees (enough vegetation and density),
    buildings (class 6), and notes saying why not. least: the fewest points per m² (min_density)."""
    total = sum(hist.values())
    seen_m2 = sum(float((a.cnt[0] > 0).sum()) for a in accs.values()) * res * res
    density = total / seen_m2 if seen_m2 else 0.0
    veg = sum(hist.get(c, 0) for c in TREE_CLASSES)
    check = {"points": total, "density": round(density, 1), "classes": {str(k): v for k, v in sorted(hist.items())},
             "trees": total > 0 and veg / total >= MIN_VEG_SHARE and density >= least,
             "buildings": hist.get(BUILDING_CLASS, 0) > 0 and density >= least, "notes": []}  # fmt: skip
    if total and density < least:
        check["notes"].append(f"the point cloud has {density:.1f} points/m² here, under {least:g}: nothing placed")
    elif total and not check["trees"]:
        check["notes"].append("the point cloud has (almost) no vegetation points (classes 4, 5) here: no trees")
    if total and not hist.get(BUILDING_CLASS) and density >= least:
        check["notes"].append("the point cloud has no building points (class 6) here: buildings only where flat-topped")
    if not total:
        check["notes"].append("no points were read along the road")
    return check


class _LandCover:
    """The land cover on the scenery's tiles, where a provider covers the stage: its codes per tile (fetched once and
    kept between builds, named by what they were fetched for: provider, cell, tile, pad) and the kind of tree they
    say. Only read when the point cloud has trees (check["trees"])."""

    def __init__(self, area, out_dir: Path, res: float, trees: bool):
        try:
            self.lc = registry.select("landcover", area)
        except LookupError:
            self.lc = None
        self.area, self.out_dir, self.trees = area, out_dir, trees
        tags = [f"lc_{self.lc.info.id}_{r_:g}_{TILE:g}_{PAD:g}_" for r_ in (res, FAR_RES)] if self.lc else []
        for f in out_dir.glob("lc_*.tif"):
            if not any(f.name.startswith(t) for t in tags):
                f.unlink()

    def codes(self, a: _Acc):
        """The land cover's codes on a tile and its pad at the tile's resolution, or None (none, or not fetched)."""
        lc = self.lc
        if lc is None or not self.trees:
            return None
        f = (
            self.out_dir
            / f"lc_{lc.info.id}_{a.res:g}_{TILE:g}_{PAD:g}_{round(a.x0 / TILE)}_{round(a.y1 / TILE) - 1}.tif"
        )
        x0, y1 = a.x0 - PAD, a.y1 + PAD
        if not f.exists():
            try:
                lc.fetch_bbox((x0, y1 - TILE - 2 * PAD, x0 + TILE + 2 * PAD, y1), a.res, f, self.area.crs)
            except Exception as e:  # noqa: BLE001 - the kind is optional: told by the shape instead
                print(f"  land cover {f.stem}: {e}")
        if not f.exists():
            return None
        import rasterio

        with rasterio.open(f) as r:
            return r.read(1)

    def kinds_on(self, codes):
        """(row, col) -> the kind of tree the land cover says there, or None."""
        if codes is None:
            return None
        table = self.lc.tree_kinds

        def kinds(r_, c_, codes=codes, table=table):
            v = codes[min(r_, codes.shape[0] - 1), min(c_, codes.shape[1] - 1)]
            return table.get(int(v)) if np.isfinite(v) else None

        return kinds


_VEG_CODES = {"broadleaf": 1, "conifer": 2, "mixed": 3, "orchard": 4}
_VEG_NAMES = {1: "broadleaf", 2: "conifer", 4: "orchard"}


def _geom_bounds(geom: dict) -> tuple[float, float, float, float]:
    def points(c):
        if isinstance(c[0], (int, float)):
            yield c
        else:
            for x in c:
                yield from points(x)

    xy = np.array([p[:2] for p in points(geom["coordinates"])], dtype=float)
    return float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max())


class _LandUseVeg:
    """Vegetation polygons from the fetched landuse layer (e.g. IGN BD TOPO zone_de_vegetation / Haie) when the
    provider exposes tree_kind() / is_hedge(): gives each tree its kind (when no landcover provider covers the stage)
    and identifies Haie polygons for oriented bocage hedges."""

    def __init__(self, area):
        from rasterio.features import is_valid_geom

        from .landuse import load_features

        self.provider_id: str | None = None
        self.shapes: list[tuple[dict, tuple[float, float, float, float], int, int, bool]] = []
        source = manifest.layer_path(area, "landuse")
        if source is None or not source.exists():
            return
        try:
            provider = registry.select("landuse", area)
        except LookupError:
            return
        tree_kind = getattr(provider, "tree_kind", None)
        is_hedge = getattr(provider, "is_hedge", None)
        if not callable(tree_kind) and not callable(is_hedge):
            return
        shapes = []
        for f in load_features(source):
            geom = f.get("geometry") or {}
            if "Polygon" not in geom.get("type", ""):
                continue
            kind = tree_kind(f) if callable(tree_kind) else None
            hedge = bool(is_hedge(f)) if callable(is_hedge) else False
            if kind is None and not hedge:
                continue
            if not is_valid_geom(geom):
                continue
            shapes.append((geom, _geom_bounds(geom), provider.level(f), _VEG_CODES.get(kind, 0), hedge))
        if shapes:
            shapes.sort(key=lambda s: s[2])
            self.shapes = shapes
            self.provider_id = provider.info.id

    @property
    def active(self) -> bool:
        return bool(self.shapes)

    def tile_grids(self, x0: float, y1: float, n: int, res: float) -> tuple[np.ndarray, np.ndarray]:
        """(veg uint8, haie bool) rasterized on the (n, n) canvas starting at (x0, y1) with cell size res."""
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        from scipy import ndimage as ndi

        veg = np.zeros((n, n), np.uint8)
        haie = np.zeros((n, n), bool)
        if not self.shapes:
            return veg, haie
        box = (x0, y1 - n * res, x0 + n * res, y1)
        here = [s for s in self.shapes if s[1][0] < box[2] and s[1][2] > box[0] and s[1][1] < box[3] and s[1][3] > box[1]]
        if not here:
            return veg, haie
        grid = {"out_shape": (n, n), "transform": from_origin(x0, y1, res, res), "dtype": "uint8"}
        for level in sorted({s[2] for s in here}):
            for code in (1, 2, 3, 4):
                geoms = [s[0] for s in here if s[2] == level and s[3] == code]
                if geoms:
                    veg[rasterize(geoms, **grid) > 0] = code
        h_geoms = [s[0] for s in here if s[4]]
        if h_geoms:
            haie = rasterize(h_geoms, **grid) > 0
            # tall hedgerow crowns can lean 1-1.5 m outside a narrow Haie polygon: dilate broadleaf into unmapped cells
            dil = ndi.binary_dilation(haie, iterations=max(1, int(round(1.5 / res))))
            veg[(veg == 0) & dil] = 1
        return veg, haie

    @staticmethod
    def kinds_on(veg: np.ndarray, x0: float, y1: float, res: float):
        """(row, col) -> tree kind from the rasterized landuse vegetation grid, or None."""

        def kinds(r_: int, c_: int, veg=veg, x0=x0, y1=y1, res=res):
            v = int(veg[min(r_, veg.shape[0] - 1), min(c_, veg.shape[1] - 1)])
            if v == 0:
                return None
            if v == 3:  # mixed forest: deterministic 70 % broadleaf / 30 % conifer by world position
                x, y = x0 + (c_ + 0.5) * res, y1 - (r_ + 0.5) * res
                return "conifer" if float(_hash01(np.array([[x, y]]))[0]) < 0.30 else "broadleaf"
            return _VEG_NAMES.get(v)

        return kinds


def _sample_hedges(haie_mask: np.ndarray, masks: dict, a: _Acc, pad: int, res: float) -> list[list[float]]:
    """Oriented bocage hedge samples [x, y, ground, chm, angle_rad] along BD TOPO Haie polygons where LiDAR confirms
    vegetation (>= SHRUB_MIN_H), spaced ~HEDGE_STEP m along the polygon's ridge."""
    from scipy import ndimage as ndi

    core = (slice(pad, pad + a.n), slice(pad, pad + a.n))
    hveg = haie_mask & masks["seen"] & ~masks["building"] & (masks["tree"] | masks["shrub"])
    if not hveg[core].any():
        return []
    smooth = ndi.gaussian_filter(haie_mask.astype(np.float32), sigma=2.0 / res)
    gy, gx = np.gradient(smooth)  # row grows southwards, so world (E, N) gradient is (gx, -gy)
    s2 = 3.0 / res
    jxx = ndi.gaussian_filter(gx * gx, s2)
    jyy = ndi.gaussian_filter(gy * gy, s2)
    jxy = ndi.gaussian_filter(gx * (-gy), s2)
    ang = (0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + np.pi / 2.0) % np.pi
    dt = ndi.distance_transform_edt(haie_mask)
    w_ridge = max(3, int(round(6.0 / res)) | 1)
    ridge = hveg & ((dt >= 0.65 * ndi.maximum_filter(dt, size=w_ridge)) | (dt <= 1.5 / res))
    rr, cc = np.nonzero(ridge[core])
    if not len(rr):
        return []
    rr, cc = rr + pad, cc + pad
    order = np.lexsort((cc, rr, -dt[rr, cc]))
    step_sq = (HEDGE_STEP / res) ** 2
    kept_r: list[int] = []
    kept_c: list[int] = []
    out: list[list[float]] = []
    for idx in order:
        r, c = int(rr[idx]), int(cc[idx])
        if any((r - kr) ** 2 + (c - kc) ** 2 < step_sq for kr, kc in zip(kept_r, kept_c)):
            continue
        kept_r.append(r)
        kept_c.append(c)
        x = a.x0 - PAD + (c + 0.5) * res
        y = a.y1 + PAD - (r + 0.5) * res
        out.append(
            [
                round(float(x), 2),
                round(float(y), 2),
                round(float(masks["ground"][r, c]), 2),
                round(float(masks["chm"][r, c]), 2),
                round(float(ang[r, c]), 4),
            ]
        )
    return out


def _detect_near(
    keys, accs: dict, res: float, check: dict, lcv: _LandCover, out_dir: Path, luveg: _LandUseVeg | None = None
) -> dict:
    """The trees, buildings and ground cover samples found on the near tiles (their own on each tile, not its pad),
    the bare rock written per tile (rock_*.npz) and the area of each kind of ground seen."""
    lc = lcv.lc
    pad = int(round(PAD / res))
    trees, buildings = [], []
    stats = {"tree_m2": 0.0, "building_m2": 0.0, "grass_m2": 0.0, "shrub_m2": 0.0, "rock_m2": 0.0, "seen_m2": 0.0}
    cover = {"grass": [], "shrub": [], "stone": [], "verge": [], "hedge": []}  # [x, y, ground, height(, angle)]
    verge_far = []  # per verge sample: open ground the land cover lets be grass out to cover_band_m (else VERGE_GRASS_M)
    for key in keys:
        a = accs[key]
        if not (a.cnt[0] > 0).any():
            continue
        top, gsum, cnt = _canvas(accs, *key, pad)
        kinds = grass_lc = rock_lc = open_lc = None
        codes = lcv.codes(a)
        if codes is not None:
            ci_ = np.where(np.isfinite(codes), codes, -1).astype(np.int64)
            grass_lc = np.isin(ci_, getattr(lc, "grass_codes", ()))
            rock_lc = np.isin(ci_, getattr(lc, "rock_codes", ()))
            open_lc = np.isin(ci_, getattr(lc, "open_grass_codes", ()))
            kinds = lcv.kinds_on(codes)
        if grass_lc is not None and grass_lc.shape != top.shape:
            grass_lc = rock_lc = open_lc = None
        haie_mask = None
        if luveg is not None and luveg.active:
            veg, haie_mask = luveg.tile_grids(a.x0 - PAD, a.y1 + PAD, top.shape[0], res)
            if kinds is None and veg.any():
                kinds = luveg.kinds_on(veg, a.x0 - PAD, a.y1 + PAD, res)
        found, masks = detect_tile(top, gsum, cnt, res, kinds, grass_lc, rock_lc)
        core = (slice(pad, pad + a.n), slice(pad, pad + a.n))
        for k in ("tree", "building", "grass", "shrub", "rock", "seen"):
            stats[f"{k}_m2"] += float(masks[k][core].sum()) * res * res
        if masks["rock"][core].any():
            np.savez_compressed(out_dir / f"rock_{key[0]}_{key[1]}.npz", mask=masks["rock"][core], x0=a.x0, y1=a.y1,
                                res=res)  # fmt: skip
        if haie_mask is not None and haie_mask.any():
            cover["hedge"] += _sample_hedges(haie_mask, masks, a, pad, res)
        rng = np.random.default_rng(key[0] * 100003 + key[1])
        for kind, step, mask in (("grass", GRASS_STEP, "grass"), ("shrub", SHRUB_STEP, "shrub"),
                                 ("stone", STONE_STEP, "rock"), ("verge", GRASS_STEP, "open")):  # fmt: skip
            m = masks[mask]
            if kind == "verge" and open_lc is not None:  # the forest floor too: under a crown the LiDAR sees no ground
                m = m | (masks["tree"] & ~masks["building"] & open_lc)
            g = np.arange(step / 2, TILE, step)
            ex_, ny_ = np.meshgrid(g, g)
            ex_ = ex_ + rng.uniform(-step / 2.5, step / 2.5, ex_.shape)
            ny_ = ny_ + rng.uniform(-step / 2.5, step / 2.5, ny_.shape)
            rr = np.clip((ny_ / res).astype(int), 0, a.n - 1) + pad
            cc = np.clip((ex_ / res).astype(int), 0, a.n - 1) + pad
            sel = m[rr, cc]
            if kind == "verge":
                verge_far.extend(
                    (open_lc[rr[sel], cc[sel]] if open_lc is not None else np.zeros(int(sel.sum()), bool)).tolist()
                )
            r_, c_ = rr[sel], cc[sel]
            cover[kind] += np.round(np.column_stack([a.x0 + ex_[sel], a.y1 - ny_[sel], masks["ground"][r_, c_],
                                                     masks["chm"][r_, c_]]).astype(float), 2).tolist()  # fmt: skip

        def en(r_, c_, a=a):
            return a.x0 - PAD + (np.asarray(c_) + 0.5) * res, a.y1 + PAD - (np.asarray(r_) + 0.5) * res

        if check["trees"]:  # all of them: [scenery] trees / buildings are the export's
            for r_, c_, h, cr, kind, gz in found["trees"]:
                if pad <= r_ < pad + a.n and pad <= c_ < pad + a.n:  # its top in this tile (not the pad)
                    x, y = en(r_, c_)
                    mapped = bool(kinds is not None and kinds(r_, c_) is not None)
                    trees.append([float(x), float(y), gz, h, cr, kind, mapped])
        if check["points"]:
            for (rr, cc), h, gz in found["buildings"]:
                rm, cm = rr.mean(), cc.mean()
                if not (pad <= rm < pad + a.n and pad <= cm < pad + a.n):
                    continue
                x, y = en(rr, cc)
                pts = np.column_stack([x, y])
                for c, length, width, ang in rectangles(pts, res):
                    buildings.append({"x": float(c[0]), "y": float(c[1]), "length": round(length, 2),
                                      "width": round(width, 2), "angle": round(ang, 5), "height": round(h, 2),
                                      "ground": round(gz, 2), "area_m2": round(len(pts) * res * res, 1)})  # fmt: skip
    return {"trees": trees, "buildings": buildings, "stats": stats, "cover": cover, "verge_far": verge_far}


def _detect_far(accs: dict, far_accs: dict, lcv: _LandCover, luveg: _LandUseVeg | None = None) -> list[list]:
    """The far trees: on the tiles beyond the near ones, found as there on the coarser grid (their tops in the tile)."""
    trees = []
    fpad = int(round(PAD / FAR_RES))
    for key in sorted(far_accs.keys() - accs.keys()):
        a = far_accs[key]
        if not (a.cnt[0] > 0).any():
            continue
        top, gsum, cnt = _canvas(far_accs, *key, fpad)
        kinds = lcv.kinds_on(lcv.codes(a))
        if kinds is None and luveg is not None and luveg.active:
            veg, _ = luveg.tile_grids(a.x0 - PAD, a.y1 + PAD, top.shape[0], FAR_RES)
            if veg.any():
                kinds = luveg.kinds_on(veg, a.x0 - PAD, a.y1 + PAD, FAR_RES)
        found, masks = detect_tile(top, gsum, cnt, FAR_RES, kinds)
        for r_, c_, h, cr, kind, gz in found["trees"]:
            if fpad <= r_ < fpad + a.n and fpad <= c_ < fpad + a.n:
                mapped = bool(kinds is not None and kinds(r_, c_) is not None)
                trees.append(
                    [a.x0 - PAD + (c_ + 0.5) * FAR_RES, a.y1 + PAD - (r_ + 0.5) * FAR_RES, gz, h, cr, kind, mapped]
                )
    return trees


def points_in_ring(x: np.ndarray, y: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting test: True where (x, y) lies inside closed polygon `ring` ((n, 2))."""
    rx, ry = ring[:, 0], ring[:, 1]
    x1, y1 = rx[:-1], ry[:-1]
    x2, y2 = rx[1:], ry[1:]
    px, py = x[:, None], y[:, None]
    cond = (y1 > py) != (y2 > py)
    dy = np.where(y2 != y1, y2 - y1, 1e-12)
    x_int = x1 + (py - y1) * (x2 - x1) / dy
    crossings = cond & (px < x_int)
    return (crossings.sum(axis=1) & 1).astype(bool)


def classify_floors(
    eave_h: float | None,
    ridge_h: float | None,
    bdtopo_floors: int | None = None,
    bdtopo_height: float | None = None,
    usage: str = "residential",
) -> int:
    """Classify building storey count (1 = RDC, 2 = RDC+1, 3 = RDC+2+) from LiDAR HD eave height, cross-checked with
    BD TOPO attributes."""
    if eave_h is not None and np.isfinite(eave_h):
        if usage in ("agricultural", "industrial", "outbuilding"):
            return 1 if eave_h < 6.5 else 2
        if eave_h < 4.2:
            return 1
        if eave_h < 7.0:
            return 2
        return 3
    if bdtopo_floors is not None and bdtopo_floors > 0:
        return max(1, min(3, int(bdtopo_floors)))
    if bdtopo_height is not None and bdtopo_height > 0:
        if usage in ("agricultural", "industrial", "outbuilding"):
            return 1 if bdtopo_height < 7.0 else 2
        if bdtopo_height < 4.5:
            return 1
        if bdtopo_height < 7.5:
            return 2
        return 3
    if ridge_h is not None and np.isfinite(ridge_h):
        if ridge_h < 5.5:
            return 1
        if ridge_h < 8.5:
            return 2
        return 3
    return 1


def obb_from_ring(ring: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    """Exact minimum-area oriented bounding box of a 2D polygon ring: (centre, length, width, angle, fill), with
    length >= width and angle in [0, pi)."""
    pts = ring[:-1] if len(ring) > 1 and np.allclose(ring[0], ring[-1]) else ring
    if len(pts) < 3:
        c = pts.mean(axis=0)
        return c, 2.0, 2.0, 0.0, 1.0
    x, y = pts[:, 0], pts[:, 1]
    poly_area = float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    edges = np.roll(pts, -1, axis=0) - pts
    lens = np.hypot(edges[:, 0], edges[:, 1])
    valid = lens > 1e-6
    angles = np.arctan2(edges[valid, 1], edges[valid, 0]) % np.pi if valid.any() else np.array([0.0])
    # deduplicate nearly-identical edge angles
    angles = np.unique(np.round(angles, 4))
    best_area = np.inf
    best = (pts.mean(axis=0), 2.0, 2.0, 0.0)
    for a in angles:
        ca, sa = np.cos(a), np.sin(a)
        u = pts[:, 0] * ca + pts[:, 1] * sa
        v = -pts[:, 0] * sa + pts[:, 1] * ca
        umin, umax = float(u.min()), float(u.max())
        vmin, vmax = float(v.min()), float(v.max())
        du, dv = max(umax - umin, 0.5), max(vmax - vmin, 0.5)
        area = du * dv
        if area < best_area:
            best_area = area
            uc, vc = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
            cx = uc * ca - vc * sa
            cy = uc * sa + vc * ca
            if dv > du:
                best = (np.array([cx, cy]), dv, du, float((a + np.pi / 2) % np.pi))
            else:
                best = (np.array([cx, cy]), du, dv, float(a % np.pi))
    c, L, W, ang = best
    fill = min(1.0, poly_area / max(L * W, 1e-6))
    return c, float(L), float(W), float(ang), float(fill)


def bdtopo_rectangles(ring: np.ndarray) -> list[tuple[np.ndarray, float, float, float]]:
    """Decompose a BD TOPO building polygon into 1 oriented rectangle (or 2-3 clean wings only for strongly L/U-shaped
    footprints with fill < 0.62 and size >= 10 x 7 m)."""
    c, L, W, ang, fill = obb_from_ring(ring)
    if fill >= 0.62 or L < 10.0 or W < 7.0:
        return [(c, L, W, ang)]
    step = 0.5
    xmin, ymin = ring.min(axis=0)
    xmax, ymax = ring.max(axis=0)
    xs = np.arange(xmin + step / 2, xmax, step)
    ys = np.arange(ymin + step / 2, ymax, step)
    if not len(xs) or not len(ys) or len(xs) * len(ys) > 80_000:
        return [(c, L, W, ang)]
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    inside = points_in_ring(gx, gy, ring)
    if inside.sum() < 16:
        return [(c, L, W, ang)]
    wings = rectangles(np.column_stack([gx[inside], gy[inside]]), step, depth=2)
    return wings if wings else [(c, L, W, ang)]


def _front_side(c: np.ndarray, width: float, angle: float, edge: EdgeDistance) -> int:
    """Return +1 if the +v side (-sin(angle), cos(angle)) faces closer to the road, else -1."""
    v = np.array([-np.sin(angle), np.cos(angle)])
    p_pos = c + v * (width * 0.5)
    p_neg = c - v * (width * 0.5)
    d = edge(np.vstack([p_pos, p_neg]))
    return 1 if float(d[0]) <= float(d[1]) else -1


class _BdTopoSampler:
    """Streams LiDAR HD class-6 (building) and class-2 (ground) points into IGN BD TOPO building polygons."""

    def __init__(self, polys: list[dict], line: np.ndarray, reach: float):
        from scipy.spatial import cKDTree

        self.items: list[dict] = []
        if not polys or len(line) < 2:
            return
        tree = cKDTree(line)
        for p in polys:
            ring = np.asarray(p["ring"], dtype=float)
            cx, cy = float(ring[:, 0].mean()), float(ring[:, 1].mean())
            dist, _ = tree.query([cx, cy])
            x0, y0 = float(ring[:, 0].min()), float(ring[:, 1].min())
            x1, y1 = float(ring[:, 0].max()), float(ring[:, 1].max())
            rad = 0.5 * float(np.hypot(x1 - x0, y1 - y0))
            if dist - rad > reach + 25.0:
                continue
            self.items.append(
                {
                    **p,
                    "ring": ring,
                    "bbox": (x0, y0, x1, y1),
                    "z_bld": [],
                    "z_gnd": [],
                }
            )

    @property
    def active(self) -> bool:
        return bool(self.items)

    def add(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, c: np.ndarray) -> None:
        if not self.items or not len(x):
            return
        px0, px1 = float(x.min()), float(x.max())
        py0, py1 = float(y.min()), float(y.max())
        bld_mask = c == BUILDING_CLASS
        gnd_mask = _of(c, GROUND_CLASSES)
        bx, by, bz = x[bld_mask], y[bld_mask], z[bld_mask]
        gx, gy, gz = x[gnd_mask], y[gnd_mask], z[gnd_mask]
        has_b, has_g = bool(len(bx)), bool(len(gx))
        for item in self.items:
            x0, y0, x1, y1 = item["bbox"]
            if x1 + 3.0 < px0 or x0 - 3.0 > px1 or y1 + 3.0 < py0 or y0 - 3.0 > py1:
                continue
            if has_b and len(item["z_bld"]) < 4000:
                sel = (bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1)
                if sel.any():
                    sx, sy, sz = bx[sel], by[sel], bz[sel]
                    inside = points_in_ring(sx, sy, item["ring"])
                    if inside.any():
                        take = sz[inside]
                        room = 4000 - len(item["z_bld"])
                        if len(take) > room:
                            step = max(1, len(take) // room)
                            take = take[::step][:room]
                        item["z_bld"].extend(take.astype(float).tolist())
            if has_g and len(item["z_gnd"]) < 1000:
                sel = (gx >= x0 - 2.5) & (gx <= x1 + 2.5) & (gy >= y0 - 2.5) & (gy <= y1 + 2.5)
                if sel.any():
                    take = gz[sel]
                    room = 1000 - len(item["z_gnd"])
                    if len(take) > room:
                        step = max(1, len(take) // room)
                        take = take[::step][:room]
                    item["z_gnd"].extend(take.astype(float).tolist())

    def finalize(self, edge: EdgeDistance, dtm=None) -> list[dict]:
        """Produce enriched building records (with LiDAR eave/ridge/mean heights, floors, usage, orientation)."""
        defaults = {
            "residential": (3.4, 5.8),
            "agricultural": (4.2, 6.2),
            "religious": (7.5, 12.0),
            "industrial": (5.0, 6.8),
            "outbuilding": (2.6, 3.8),
        }
        out: list[dict] = []
        for item in self.items:
            ring = item["ring"]
            cx, cy = float(ring[:, 0].mean()), float(ring[:, 1].mean())
            if item["z_gnd"]:
                ground = float(np.median(item["z_gnd"]))
            elif dtm is not None:
                val = float(dtm.sample(np.array([cx]), np.array([cy]))[0])
                ground = val if np.isfinite(val) else 0.0
            else:
                ground = 0.0
            eave_h = ridge_h = mean_h = None
            if len(item["z_bld"]) >= 3:
                dz = np.asarray(item["z_bld"], dtype=float) - ground
                dz = dz[(dz >= 1.5) & (dz <= 60.0)]
                if len(dz) >= 3:
                    eave_h = float(np.clip(np.percentile(dz, 22), 2.2, 40.0))
                    ridge_h = float(max(eave_h + 0.5, np.clip(np.percentile(dz, 94), 2.6, 45.0)))
                    mean_h = float(np.clip(dz.mean(), 2.2, 42.0))
            usage = item["usage"]
            h_bd = item.get("bdtopo_height")
            fl_bd = item.get("bdtopo_floors")
            floors = classify_floors(eave_h, ridge_h, fl_bd, h_bd, usage=usage)
            if eave_h is None or ridge_h is None:
                if h_bd is not None and h_bd >= 2.0:
                    ridge_h = float(h_bd)
                    eave_h = float(max(2.2, h_bd * 0.78))
                    mean_h = float(h_bd * 0.88)
                else:
                    eave_h, ridge_h = defaults.get(usage, (3.4, 5.8))
                    if fl_bd and fl_bd >= 2 and usage == "residential":
                        eave_h = 2.8 * fl_bd
                        ridge_h = eave_h + 2.4
                    mean_h = 0.5 * (eave_h + ridge_h)
            rects = bdtopo_rectangles(ring)
            for idx, (c, length, width, ang) in enumerate(rects):
                fs = _front_side(c, width, ang, edge)
                out.append(
                    {
                        "x": round(float(c[0]), 2),
                        "y": round(float(c[1]), 2),
                        "length": round(float(length), 2),
                        "width": round(float(width), 2),
                        "angle": round(float(ang), 5),
                        "front_side": fs,
                        "height": round(float(ridge_h), 2),
                        "eave_h": round(float(eave_h), 2),
                        "ridge_h": round(float(ridge_h), 2),
                        "mean_h": round(float(mean_h), 2),
                        "floors": int(floors),
                        "ground": round(float(ground), 2),
                        "area_m2": round(float(length * width), 1),
                        "usage": usage,
                        "remarkable": bool(item.get("remarkable")),
                        "nature": item.get("nature") or "",
                        "wall_mat": item.get("wall_mat") or "",
                        "roof_mat": item.get("roof_mat") or "",
                        "source": "bdtopo",
                        "bdtopo_id": f"{item['id']}#{idx}" if idx else item["id"],
                    }
                )
        return out

    def covers_point(self, x: float, y: float, margin: float = 2.0) -> bool:
        for item in self.items:
            x0, y0, x1, y1 = item["bbox"]
            if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
                if points_in_ring(np.array([x]), np.array([y]), item["ring"])[0]:
                    return True
                # also reject LiDAR fragments sitting right on the wall/eave edge
                d = np.hypot(item["ring"][:, 0] - x, item["ring"][:, 1] - y).min()
                if d <= margin:
                    return True
        return False


def _enrich_lidar_buildings(blds: list[dict], edge: EdgeDistance, sampler: _BdTopoSampler | None = None) -> list[dict]:
    """Attach normalized eave/ridge/floors/usage/front_side to LiDAR-only buildings and drop any already covered by
    BD TOPO."""
    out: list[dict] = []
    for b in blds:
        if sampler is not None and sampler.active and sampler.covers_point(b["x"], b["y"]):
            continue
        h = float(b["height"])
        eave_h = round(max(2.2, h * 0.78), 2)
        area = float(b.get("area_m2") or b["length"] * b["width"])
        usage = "outbuilding" if area < 28.0 and h < 4.5 else "residential"
        floors = classify_floors(eave_h, h, usage=usage)
        fs = _front_side(np.array([b["x"], b["y"]]), b["width"], b["angle"], edge)
        out.append(
            {
                **b,
                "front_side": fs,
                "eave_h": eave_h,
                "ridge_h": round(h, 2),
                "mean_h": round(0.88 * h, 2),
                "floors": floors,
                "usage": usage,
                "remarkable": False,
                "nature": "",
                "wall_mat": "",
                "roof_mat": "",
                "source": "lidar",
                "bdtopo_id": "",
            }
        )
    return out


def _within_reach(
    edge: EdgeDistance,
    trees: list,
    buildings: list,
    max_m: float,
    far_m: float,
    bld_max_m: float | None = None,
):
    """The trees (out to far_trees_m) and buildings (out to bld_max_m) within reach of the road's edge, with how far
    from it, how far along and on which side."""
    out_trees = []
    if trees:
        d, m, side = edge(np.array([t[:2] for t in trees]), with_along=True, with_side=True)
        for t, dd, mm, sd in zip(trees, d, m, side):
            if dd - t[4] <= max(max_m, far_m) + MARGIN:
                out_trees.append({"x": round(t[0], 2), "y": round(t[1], 2), "ground": round(t[2], 2),
                                  "height": round(t[3], 2), "crown_r": round(t[4], 2), "kind": t[5],
                                  **({"mapped": True} if len(t) > 6 and t[6] else {}),
                                  "edge_m": round(float(dd), 2), "along_m": round(float(mm), 1),
                                  "side": "left" if sd > 0 else "right"})  # fmt: skip
    out_bld = []
    b_lim = max_m if bld_max_m is None else max(max_m, bld_max_m)
    if buildings:
        d, m, side = edge(np.array([[b["x"], b["y"]] for b in buildings]), with_along=True, with_side=True)
        for b, dd, mm, sd in zip(buildings, d, m, side):
            if dd - max(b["length"], b["width"]) / 2 <= b_lim + MARGIN:
                out_bld.append({**b, "edge_m": round(float(dd), 2), "along_m": round(float(mm), 1),
                                "side": "left" if sd > 0 else "right"})  # fmt: skip
    return out_trees, out_bld


def _cover_within_reach(stage: Stage, edge: EdgeDistance, cover: dict, verge_far: list) -> dict:
    """The ground cover samples within their band of the road's edge: the grass out to cover_band_m (a share of it
    out to max_distance_m), the shrubs and hedges to max_distance_m; the verge's open ground is grass too, but not where
    a side road leaves (a track, a drive)."""
    cfg = stage.config.scenery
    out_cover = {}
    for kind, pts in cover.items():
        band = {"shrub": cfg.max_distance_m + MARGIN, "hedge": cfg.max_distance_m + MARGIN,
                "verge": VERGE_GRASS_M}.get(kind, cfg.cover_band_m)  # fmt: skip
        if not pts:
            out_cover[kind] = []
            continue
        xy = np.asarray(pts, float)[:, :2]
        d = edge(xy)
        if kind in ("grass", "verge"):  # past the band, a share of the grass (FAR_SAMPLE) out to max_distance_m
            far = np.where(_hash01(xy) < FAR_SAMPLE, cfg.max_distance_m, cfg.cover_band_m)
            band = far if kind == "grass" else np.where(np.array(verge_far, bool), far, VERGE_GRASS_M)
        # the verge: the land cover's open grass out to the band (and far), the rest of the open ground the verge's
        out_cover[kind] = [pts[i] for i in np.flatnonzero((d > 0) & (d <= band))]
    verge = out_cover.pop("verge")
    if verge:
        from scipy.spatial import cKDTree

        from .junctions import side_road_lines

        lines = side_road_lines(stage)
        if lines:
            dense = np.vstack([np.column_stack([np.interp(np.arange(0, s_[-1], 1.0), s_, ln[:, 0]),
                                                np.interp(np.arange(0, s_[-1], 1.0), s_, ln[:, 1])])
                               for ln in lines
                               for s_ in [arc_length(ln)] if s_[-1] > 1])  # fmt: skip
            dd, _ = cKDTree(dense).query(np.array([q[:2] for q in verge]))
            verge = [q for q, x in zip(verge, dd) if x > SIDE_ROAD_HALF]
        out_cover["grass"] = out_cover["grass"] + verge
    return out_cover


def needs_points(sup: dict, cfg) -> bool:
    """Whether the point cloud is worth reading: for trees or buildings the data can give (data_support's "ok"), or for
    the ground cover ([scenery] ground_cover), which is found in the ground points whatever the classes."""
    return bool(sup["ok"]) or bool(cfg.ground_cover)


def build_scenery(stage: Stage) -> Path:
    """Read the point cloud within [scenery] max_distance_m of the road and write the trees and buildings found."""
    from .corridor import route_tiles

    t0 = time.time()
    cfg = stage.config.scenery
    area = stage.area
    out_dir = area.kind_dir("scenery")
    sup = data_support(stage)
    provider = registry.select("pointcloud", area)  # data_support said there is one (the step is optional)
    res = _cell(stage)
    ci = _road(stage)
    line = ci["cl"][:, :2]
    hw_max = float(np.max([np.max(h) for h in ci["hw"]]) if isinstance(ci["hw"], tuple) else np.max(ci["hw"]))
    reach = hw_max + cfg.max_distance_m + MARGIN
    band = reach + PAD
    keys = route_tiles(line, band, TILE)
    accs = {k: _Acc(*k, res) for k in keys}
    # the far trees ([scenery] far_trees_m): every tile out to them gathered at FAR_RES as well, the trees found on the
    # tiles beyond the near ones (the near ones' own trees past max_distance_m are kept as they are found)
    far_m = cfg.far_m
    bld_reach = getattr(cfg, "bld_reach_m", cfg.max_distance_m)
    far_band = hw_max + far_m + MARGIN + PAD
    bld_band = hw_max + bld_reach + MARGIN + PAD if bld_reach else 0.0
    far_accs = {k: _Acc(*k, FAR_RES) for k in route_tiles(line, far_band, TILE)} if far_m else {}
    band = max(band, far_band if far_m else 0.0, bld_band)  # read this far
    bdtopo_polys = []
    if getattr(cfg, "buildings", False):
        from ..sources.buildings import fetch_buildings

        bdtopo_polys = fetch_buildings(area, line, hw_max + bld_reach + MARGIN, out_dir)
    bd_sampler = _BdTopoSampler(bdtopo_polys, line, hw_max + bld_reach + MARGIN)
    cache = pointcloud_cache(area)
    lo, hi = line.min(0) - band, line.max(0) + band
    hist: dict[int, int] = {}
    if needs_points(sup, cfg):
        files = provider.tiles((lo[0], lo[1], hi[0], hi[1]), cache)
    else:  # nothing to find in it: written empty, as for a stage the point cloud does not reach
        files = []
        print("  scenery: the point cloud is not read: " + "; ".join(sup["notes"]) + "; no ground cover asked")
    print(f"  scenery: {len(keys)} tiles of {TILE:.0f} m at {res} m, {reach:.0f} m from the line, {len(files)} point "
          f"cloud files" + (f"; trees out to {far_m:.0f} m on {len(far_accs)} tiles at {FAR_RES:g} m" if far_m else ""))  # fmt: skip
    for k, f in enumerate(files, 1):
        p, _ = provider.read_near(f["url"], line, band, cache)
        print(f"  {f['name']} ({k}/{len(files)}): {len(p.x):,} points", flush=True)
        if not len(p.x):
            continue
        gather(p, accs, far_accs, hist)
        if bd_sampler.active:
            bd_sampler.add(p.x, p.y, p.z, p.classification)
        del p

    check = _data_check(hist, accs, res, min_density(provider.info))
    if not needs_points(sup, cfg):  # said as it is, not as "no points were read along the road"
        check["notes"] = ["the point cloud was not read: nothing it can give here, and no ground cover asked"]
    for f in out_dir.glob("rock_*.npz"):
        f.unlink()
    lcv = _LandCover(area, out_dir, res, check["trees"])
    luveg = _LandUseVeg(area)
    near = _detect_near(keys, accs, res, check, lcv, out_dir, luveg)
    trees = near["trees"] + (_detect_far(accs, far_accs, lcv, luveg) if check["trees"] else [])
    del accs, far_accs

    edge = EdgeDistance(ci["cl"], ci["hw"], ci["s"])
    dtm = None
    if bd_sampler.active:
        try:
            from ..core.raster import load_terrain

            dtm = load_terrain(area)
        except Exception:  # noqa: BLE001
            dtm = None
    bd_blds = bd_sampler.finalize(edge, dtm=dtm) if bd_sampler.active else []
    lidar_blds = _enrich_lidar_buildings(near["buildings"], edge, sampler=bd_sampler)
    all_blds = bd_blds + lidar_blds
    out_trees, out_bld = _within_reach(edge, trees, all_blds, cfg.max_distance_m, far_m, bld_max_m=bld_reach)
    out_cover = _cover_within_reach(stage, edge, near["cover"], near["verge_far"])
    (out_dir / "cover.json").write_text(json.dumps({"crs": area.crs, **out_cover}), encoding="utf-8")
    (out_dir / "trees.json").write_text(json.dumps({"crs": area.crs, "trees": out_trees}), encoding="utf-8")
    (out_dir / "buildings.json").write_text(json.dumps({"crs": area.crs, "buildings": out_bld}), encoding="utf-8")
    kinds_n: dict[str, int] = {}
    for t in out_trees:
        kinds_n[t["kind"]] = kinds_n.get(t["kind"], 0) + 1
    hs = np.array([t["height"] for t in out_trees]) if out_trees else np.zeros(1)
    stats, lc = near["stats"], lcv.lc
    index = {
        "res": res,
        "tile_m": TILE,
        "max_distance_m": cfg.max_distance_m,
        "pointcloud": provider.info.id,
        "landcover": lc.info.id if lc else None,
        "landuse": luveg.provider_id,
        "check": check,
        "support": {k: sup[k] for k in ("trees", "buildings", "classes", "density")},
        "trees": len(out_trees),
        "far_trees": sum(t["edge_m"] - t["crown_r"] > cfg.max_distance_m for t in out_trees),
        "far_trees_m": far_m,
        "trees_by_kind": kinds_n,
        "tree_height_p10_p50_p90": [round(float(q), 1) for q in np.percentile(hs, [10, 50, 90])],
        "buildings": len(out_bld),
        "buildings_bdtopo": sum(1 for b in out_bld if b.get("source") == "bdtopo"),
        "cover_samples": {k: len(v) for k, v in out_cover.items()},
        "building_m2": round(sum(b["length"] * b["width"] for b in out_bld)),
        "cover_pct": {k: round(100 * v / stats["seen_m2"], 1) for k, v in stats.items() if k != "seen_m2"}
        if stats["seen_m2"]
        else {},
        "seconds": round(time.time() - t0, 1),
    }
    idx = out_dir / "index.json"
    idx.write_text(json.dumps(index, indent=1), encoding="utf-8")
    inputs = ["pointcloud", "centreline"] + (["landcover"] if lc else []) + (["landuse"] if luveg.active else [])
    manifest.record_derived(area, "scenery", idx, inputs=inputs,
                            osm_derived=False, stats={k: index[k] for k in ("trees", "buildings")})  # fmt: skip
    bd_n = index["buildings_bdtopo"]
    li_n = len(out_bld) - bd_n
    print(f"  scenery: {len(out_trees)} trees {kinds_n}, {len(out_bld)} building pieces ({bd_n} BD TOPO, {li_n} LiDAR), {index['seconds']} s")
    for n in check["notes"]:
        print(f"  NOTE: {n}")
    return idx


def scenery_view(stage: Stage) -> dict:
    """The app's map: the trees ([lon, lat, height, kind]) and building pieces (rings of [lon, lat]) of the last
    build, and its statistics; empty before one."""
    from pyproj import Transformer

    d = stage.area.data_dir / "scenery"
    try:
        trees = json.loads((d / "trees.json").read_text(encoding="utf-8"))["trees"]
        blds = json.loads((d / "buildings.json").read_text(encoding="utf-8"))["buildings"]
        stats = json.loads((d / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return {"trees": [], "buildings": [], "stats": None}
    inv = Transformer.from_crs(stage.area.crs, "EPSG:4326", always_xy=True)
    out_t = []
    if trees:
        lon, lat = inv.transform([t["x"] for t in trees], [t["y"] for t in trees])
        out_t = [[round(a, 7), round(b, 7), t["height"], t["kind"]] for a, b, t in zip(lon, lat, trees)]
    out_b = []
    out_b_meta = []
    for b in blds:
        u = np.array([np.cos(b["angle"]), np.sin(b["angle"])])
        v = np.array([-u[1], u[0]])
        c = np.array([b["x"], b["y"]])
        ring = [
            c + su * u * b["length"] / 2 + sv * v * b["width"] / 2 for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        lon, lat = inv.transform([p[0] for p in ring], [p[1] for p in ring])
        clon, clat = inv.transform(b["x"], b["y"])
        out_b.append([[round(a, 7), round(b_, 7)] for a, b_ in zip(lon, lat)])
        out_b_meta.append(
            {
                "at": [round(float(clon), 7), round(float(clat), 7)],
                "usage": b.get("usage", "residential"),
                "floors": int(b.get("floors", 1)),
                "height": float(b.get("height", 0.0)),
                "eave_h": float(b.get("eave_h", b.get("height", 0.0))),
                "length": float(b["length"]),
                "width": float(b["width"]),
                "angle": float(b["angle"]),
                "front_side": int(b.get("front_side", 1)),
                "edge_m": float(b.get("edge_m", 0.0)),
                "source": b.get("source", "lidar"),
                "nature": b.get("nature", ""),
                "wall_mat": b.get("wall_mat", ""),
                "roof_mat": b.get("roof_mat", ""),
                "bdtopo_id": b.get("bdtopo_id", ""),
            }
        )
    return {"trees": out_t, "buildings": out_b, "building_meta": out_b_meta, "stats": stats}


def town_lookup(stage: Stage):
    """(E, N arrays) -> int8 array: 1 where the land cover tiles the last build kept (lc_<provider>_*.tif) state a
    town (the provider's town_codes), 0 where they state something else, -1 where none covers; None when the stage's
    land cover provider has no town classes or no tile was kept."""
    d = stage.area.data_dir / "scenery"
    try:
        lc = registry.select("landcover", stage.area)
    except (LookupError, ValueError):
        return None
    codes = getattr(lc, "town_codes", ())
    files = sorted(d.glob(f"lc_{lc.info.id}_*.tif")) if d.is_dir() and codes else []
    if not files:
        return None
    import rasterio

    tiles = []
    for f in files:
        with rasterio.open(f) as r:
            a = r.read(1)
            tiles.append(
                (np.isin(np.where(np.isfinite(a), a, -1).astype(np.int64), codes), np.isfinite(a), ~r.transform)
            )

    def at(e, n):
        e, n = np.asarray(e, float), np.asarray(n, float)
        out = np.full(e.shape, -1, np.int8)
        for town, seen, inv in tiles:
            c, r_ = inv * (e, n)
            c, r_ = np.floor(c).astype(int), np.floor(r_).astype(int)
            ok = (out < 0) & (r_ >= 0) & (r_ < town.shape[0]) & (c >= 0) & (c < town.shape[1])
            ok[ok] = seen[r_[ok], c[ok]]
            out[ok] = town[r_[ok], c[ok]]
        return out

    return at


def rock_lookup(stage: Stage):
    """(E, N arrays) -> bool array: where the last build found bare rock (rock_<ix>_<iy>.npz); None without any."""
    d = stage.area.data_dir / "scenery"
    tiles = {}
    for f in d.glob("rock_*.npz") if d.is_dir() else ():
        with np.load(f) as z:
            tiles[(int(round(float(z["x0"]) / TILE)), int(round(float(z["y1"]) / TILE)) - 1)] = (
                z["mask"].copy(),
                float(z["x0"]),
                float(z["y1"]),
                float(z["res"]),
            )
    if not tiles:
        return None

    def at(e, n):
        e, n = np.asarray(e, float), np.asarray(n, float)
        out = np.zeros(e.shape, bool)
        ix, iy = np.floor(e / TILE).astype(int), np.floor(n / TILE).astype(int)
        for key in set(zip(ix.ravel().tolist(), iy.ravel().tolist())) & tiles.keys():
            m, x0, y1, res = tiles[key]
            sel = (ix == key[0]) & (iy == key[1])
            r = np.clip(((y1 - n[sel]) / res).astype(int), 0, m.shape[0] - 1)
            c = np.clip(((e[sel] - x0) / res).astype(int), 0, m.shape[1] - 1)
            out[sel] = m[r, c]
        return out

    return at


def rock_at(stage):
    """Bare rock the scenery step found, where the terrain on it drives (and is drawn) as rock: (E, N) -> bool
    (rock_lookup), or None: [scenery] off, its ground cover off, or no rock files (a scenery step from before them,
    or none run)."""
    cfg = stage.config.scenery
    if not (cfg.enabled and cfg.ground_cover):
        return None
    return rock_lookup(stage)
