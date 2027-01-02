"""France (incl. Corsica): IGN BD TOPO V3 buildings (`BDTOPO_V3:batiment`) via Géoplateforme WFS.

Fetches exact building footprint polygons and semantic attributes (`usage_1`, `usage_2`, `nature`, `hauteur`,
`nombre_d_etages`, `materiaux_des_murs`, `materiaux_de_la_toiture`) tiled on 4 km squares in EPSG:2154, cached locally
so subsequent builds are instant and offline-capable.

Licence: Etalab Licence Ouverte 2.0 (© IGN – BD TOPO).
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer

from ...core.files import write_atomic
from ..ign import MAINLAND
from ..landuse.outlines import get

CRS, ENVELOPE = MAINLAND.crs, MAINLAND.envelope

WFS_URL = "https://data.geopf.fr/wfs/ows"
TYPENAME = "BDTOPO_V3:batiment"
SQUARE = 4000.0  # m
PAGE = 5000
TIMEOUTS = ((10, 20), (10, 60))
CACHE_VERSION = 1

_REMARKABLE_NATURES = (
    "eglise",
    "chapelle",
    "cathedrale",
    "chateau",
    "tour",
    "donjon",
    "moulin",
    "mairie",
    "fort",
    "monument",
    "abbaye",
    "prieure",
    "calvaire",
)


def _norm(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return s.strip().lower()


def classify_usage(
    usage_1: str | None,
    usage_2: str | None = None,
    nature: str | None = None,
    area_m2: float = 0.0,
    height_m: float = 0.0,
) -> tuple[str, bool]:
    """Normalize IGN BD TOPO usage/nature into (usage, remarkable).

    usage in: 'residential', 'agricultural', 'religious', 'industrial', 'outbuilding'.
    """
    u1, u2, nat = _norm(usage_1), _norm(usage_2), _norm(nature)
    remarkable = any(k in nat for k in _REMARKABLE_NATURES)
    if "religieu" in u1 or "religieu" in u2 or any(k in nat for k in ("eglise", "chapelle", "cathedrale", "abbaye")):
        return "religious", True
    if "agricol" in u1 or "agricol" in u2 or any(k in nat for k in ("serre", "silo")):
        return "agricultural", remarkable
    if any(k in u1 for k in ("industriel", "commercial", "sportif")) or any(
        k in u2 for k in ("industriel", "commercial", "sportif")
    ):
        return "industrial", remarkable
    if "annexe" in u1 or "annexe" in u2:
        return "outbuilding", remarkable
    if "residentiel" in u1 or "residentiel" in u2:
        return "residential", remarkable
    # Indifférencié / unknown: small low structures are outbuildings (sheds, garages)
    if area_m2 > 0 and area_m2 < 28.0 and (height_m <= 0 or height_m < 4.2):
        return "outbuilding", remarkable
    return "residential", remarkable


def classify_wall_material(raw: str | None) -> str:
    """Normalize IGN `materiaux_des_murs` into a canonical token."""
    s = _norm(raw)
    if not s:
        return ""
    if any(k in s for k in ("pierre", "meuliere", "moellon", "granit", "schiste", "calcaire")):
        return "stone"
    if "brique" in s:
        return "brick"
    if "bois" in s or "colombage" in s or "pan de bois" in s:
        return "wood"
    if any(k in s for k in ("beton", "agglomere", "parpaing", "ciment")):
        return "concrete"
    if "metal" in s or "tole" in s or "fer" in s:
        return "metal"
    return "plaster"


def classify_roof_material(raw: str | None) -> str:
    """Normalize IGN `materiaux_de_la_toiture` into a canonical token."""
    s = _norm(raw)
    if not s:
        return ""
    if "ardoise" in s:
        return "slate"
    if "tuile" in s:
        return "tile"
    if any(k in s for k in ("zinc", "aluminium", "tole", "metal", "bac acier")):
        return "metal"
    if "beton" in s or "terrasse" in s:
        return "concrete"
    if "chaume" in s:
        return "thatch"
    return ""


def _num(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) and f > 0 else None
    except (TypeError, ValueError):
        return None


def _int(val) -> int | None:
    f = _num(val)
    return int(round(f)) if f is not None else None


def in_france(area) -> bool:
    """True when the stage area lies within IGN BD TOPO's metropolitan France + Corsica envelope."""
    if getattr(area, "country", None) == "FR":
        return True
    w, s, e, n = ENVELOPE
    # Real core.area.Area carries WGS84 west/south/east/north directly
    west = getattr(area, "west", None)
    south = getattr(area, "south", None)
    east = getattr(area, "east", None)
    north = getattr(area, "north", None)
    if west is not None and south is not None and east is not None and north is not None:
        cx, cy = 0.5 * (float(west) + float(east)), 0.5 * (float(south) + float(north))
        return w <= cx <= e and s <= cy <= n
    bbox = getattr(area, "bbox", None)
    crs = getattr(area, "crs", None)
    if bbox and crs:
        try:
            t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            lon0, lat0 = t.transform(bbox[0], bbox[1])
            lon1, lat1 = t.transform(bbox[2], bbox[3])
            cx, cy = 0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)
            return w <= cx <= e and s <= cy <= n
        except Exception:  # noqa: BLE001
            return False
    return getattr(area, "crs", None) == CRS


def _wfs_square(box: tuple[float, float, float, float]) -> list[dict]:
    """Fetch all `BDTOPO_V3:batiment` features intersecting `box` (EPSG:2154)."""
    out: list[dict] = []
    while True:
        params = {
            "SERVICE": "WFS",
            "VERSION": "2.0.0",
            "REQUEST": "GetFeature",
            "TYPENAMES": TYPENAME,
            "OUTPUTFORMAT": "application/json",
            "SRSNAME": CRS,
            "BBOX": ",".join(f"{v:.1f}" for v in box) + f",{CRS}",
            "COUNT": PAGE,
            "STARTINDEX": len(out),
        }
        page = get(WFS_URL, params, TIMEOUTS).json()
        got = page.get("features") or []
        out.extend(got)
        matched = int(page.get("numberMatched") or 0)
        if not got or len(out) >= matched:
            break
    return out


def _outer_rings(geom: dict) -> list[list[list[float]]]:
    """Extract outer rings [[x, y], ...] from a GeoJSON Polygon or MultiPolygon."""
    gtype = geom.get("type", "")
    coords = geom.get("coordinates") or []
    rings: list[list[list[float]]] = []
    if gtype == "Polygon" and coords:
        rings.append([[float(p[0]), float(p[1])] for p in coords[0]])
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly and poly[0]:
                rings.append([[float(p[0]), float(p[1])] for p in poly[0]])
    return [r for r in rings if len(r) >= 4]


def _ring_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def parse_features(
    raw_features: list[dict],
    target_crs: str,
    src_crs: str = CRS,
) -> list[dict]:
    """Normalize raw IGN WFS GeoJSON features into clean building dicts in `target_crs`."""
    reproj = Transformer.from_crs(src_crs, target_crs, always_xy=True) if target_crs != src_crs else None
    seen: set[str] = set()
    buildings: list[dict] = []
    for f in raw_features:
        geom = f.get("geometry")
        if not geom:
            continue
        props = f.get("properties") or {}
        fid = str(props.get("cleabs") or f.get("id") or "")
        if fid and fid in seen:
            continue
        if fid:
            seen.add(fid)
        rings = _outer_rings(geom)
        if not rings:
            continue
        h_bd = _num(props.get("hauteur"))
        fl_bd = _int(props.get("nombre_d_etages"))
        alt_min = _num(props.get("altitude_minimale_sol"))
        alt_max = _num(props.get("altitude_maximale_toit"))
        if h_bd is None and alt_min is not None and alt_max is not None and alt_max > alt_min:
            h_bd = round(alt_max - alt_min, 2)
        wall_mat = classify_wall_material(props.get("materiaux_des_murs"))
        roof_mat = classify_roof_material(props.get("materiaux_de_la_toiture"))
        nature = str(props.get("nature") or "")
        u1 = props.get("usage_1")
        u2 = props.get("usage_2")
        for idx, ring in enumerate(rings):
            arr = np.asarray(ring, dtype=float)
            if reproj is not None:
                rx, ry = reproj.transform(arr[:, 0], arr[:, 1])
                arr = np.column_stack([rx, ry])
            area_m2 = _ring_area(arr)
            if area_m2 < 6.0:
                continue
            usage, remarkable = classify_usage(u1, u2, nature, area_m2=area_m2, height_m=h_bd or 0.0)
            buildings.append(
                {
                    "id": f"{fid}_{idx}" if idx else fid,
                    "ring": arr,
                    "area_m2": round(area_m2, 1),
                    "usage": usage,
                    "remarkable": remarkable,
                    "nature": nature,
                    "bdtopo_height": round(h_bd, 2) if h_bd is not None else None,
                    "bdtopo_floors": fl_bd,
                    "wall_mat": wall_mat,
                    "roof_mat": roof_mat,
                }
            )
    return buildings


def _squares_for_line(line_2154: np.ndarray, band: float) -> list[tuple[int, int]]:
    """4 km squares (i, j) in EPSG:2154 within `band` m of `line_2154`."""
    squares: set[tuple[int, int]] = set()
    # sample every <= 500 m so no tile is skipped along a long straight segment
    pts = [line_2154[0]]
    for a, b in zip(line_2154[:-1], line_2154[1:]):
        dist = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(dist / 500.0)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * (k / n))
    arr = np.asarray(pts, dtype=float)
    for x, y in arr:
        i0, i1 = int(np.floor((x - band) / SQUARE)), int(np.floor((x + band) / SQUARE))
        j0, j1 = int(np.floor((y - band) / SQUARE)), int(np.floor((y + band) / SQUARE))
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                squares.add((i, j))
    return sorted(squares)


def fetch_buildings(
    area,
    line: np.ndarray,
    band: float,
    cache_root: Path,
    fetcher=_wfs_square,
) -> list[dict]:
    """Fetch and cache IGN BD TOPO buildings within `band` m of `line` (in `area.crs`).

    Returns normalized building records (each with `"ring"` as an `(n, 2)` ndarray in `area.crs`), or `[]` if outside
    France or if the WFS cannot be reached and nothing is cached.
    """
    if not in_france(area) or len(line) < 2:
        return []
    line_arr = np.asarray(line, dtype=float)[:, :2]
    if area.crs != CRS:
        to_2154 = Transformer.from_crs(area.crs, CRS, always_xy=True)
        lx, ly = to_2154.transform(line_arr[:, 0], line_arr[:, 1])
        line_2154 = np.column_stack([lx, ly])
    else:
        line_2154 = line_arr

    squares = _squares_for_line(line_2154, band + 100.0)
    bdir = cache_root / "bdtopo_buildings"
    bdir.mkdir(parents=True, exist_ok=True)

    raw_all: list[dict] = []
    downloaded = 0
    failed = False
    for i, j in squares:
        fp = bdir / f"sq_{i}_{j}.json"
        feats = None
        if fp.exists():
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                if d.get("version") == CACHE_VERSION and isinstance(d.get("features"), list):
                    feats = d["features"]
            except (OSError, ValueError):
                feats = None
        if feats is None and not failed:
            box = (i * SQUARE, j * SQUARE, (i + 1) * SQUARE, (j + 1) * SQUARE)
            try:
                feats = fetcher(box)
                write_atomic(fp, json.dumps({"version": CACHE_VERSION, "features": feats}, ensure_ascii=False))
                downloaded += 1
            except (requests.RequestException, ValueError, KeyError, OSError) as e:
                print(f"  bdtopo buildings: WARNING: WFS unavailable ({type(e).__name__}: {e}); falling back to LiDAR")
                failed = True
                feats = []
        if feats:
            raw_all.extend(feats)

    parsed = parse_features(raw_all, target_crs=area.crs, src_crs=CRS)
    if parsed:
        print(
            f"  bdtopo buildings: {len(parsed)} polygons across {len(squares)} square(s) "
            f"({downloaded} fetched, {len(squares) - downloaded} cached)"
        )
    return parsed
