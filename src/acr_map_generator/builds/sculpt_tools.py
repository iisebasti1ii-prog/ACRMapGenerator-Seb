"""Interactive 3D terrain sculpting and Blender Sculpt Mode `.glb` round-trip tools.

Lives under `builds/` (not `export/`) because it reads the built Stage IR (`collision.glb` + `stage.json` +
cached aerial ground texture) and writes the non-destructive Δz map `<stage>.sculpt.npz` consumed by
`export/sculpt.py` at the next Stage IR build.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..core.stage import StageError, load_stage
from ..export.sculpt import (
    SculptMap,
    blender_base_path,
    blender_glb_path,
    sculpt_path,
    sculpt_summary,
)
from . import view_cache
from .scene3d import ir_scene


def _stage_ir_folder(stage_id: str) -> tuple[Path, dict]:
    st = load_stage(stage_id)
    paths = [p for p in view_cache.ir_paths(st) if p.is_file()]
    if not paths:
        raise StageError(f"{stage_id}: no Stage IR yet — build the stage first (6 · Build)")
    ir_json = paths[0]
    return ir_json.parent, json.loads(ir_json.read_text(encoding="utf-8"))


def apply_3d_triangles(stage_id: str, tris_ir: list[list[float]], mode: str = "add") -> dict:
    """Apply modified 3D terrain triangles from `viewer3d.js` (`[x0,z0,dz0, x1,z1,dz1, x2,z2,dz2]` in IR coords)
    into `<stage>.sculpt.npz`."""
    _, j = _stage_ir_folder(stage_id)
    orig = j["coordinates"]["origin"]
    ox, oy = float(orig["easting"]), float(orig["northing"])
    arr = np.asarray(tris_ir, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 9 or len(arr) == 0:
        return sculpt_summary(stage_id)
    # Convert IR (x, z, dz) -> CRS (E = ox + x, N = oy - z, dz)
    tris = np.empty((len(arr), 3, 3), dtype=np.float64)
    for k in range(3):
        tris[:, k, 0] = ox + arr[:, k * 3 + 0]
        tris[:, k, 1] = oy - arr[:, k * 3 + 1]
        tris[:, k, 2] = arr[:, k * 3 + 2]
    p = sculpt_path(stage_id)
    sm = SculptMap.load(p)
    cells = sm.rasterize_triangles(tris, mode=mode)
    sm.save(p)
    return sculpt_summary(stage_id) | {"cells_updated": cells}


# --- minimal GLB reader / writer for Blender Sculpt Mode round-trip ------------------------------------------------


def _pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(b) % 4
    return b + (fill * (4 - rem) if rem else b"")


def _quat_to_mat4(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _node_mat4(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t[:3, 3] = node["translation"]
    r = _quat_to_mat4(node["rotation"]) if "rotation" in node else np.eye(4, dtype=np.float64)
    s = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s[0, 0], s[1, 1], s[2, 2] = node["scale"]
    return t @ r @ s


def _read_accessor(gltf: dict, bin_blob: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    ctype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[
        acc["componentType"]
    ]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_bytes = np.dtype(ctype).itemsize * ncomp
    if not stride or stride == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=ctype, count=count * ncomp, offset=offset)
        return arr.reshape((count, ncomp) if ncomp > 1 else (count,)).copy()
    out = np.empty((count, ncomp), dtype=ctype)
    for i in range(count):
        out[i] = np.frombuffer(bin_blob, dtype=ctype, count=ncomp, offset=offset + i * stride)
    return out if ncomp > 1 else out[:, 0]


def _read_glb_meshes(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Read all meshes from a `.glb` file as `[(name, positions_f64 (N,3), triangles_i64 (T,3)), ...]`
    with full glTF scene-graph transforms applied."""
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise StageError(f"{path.name}: not a valid binary glTF (.glb) file")
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        raise StageError(f"{path.name}: missing glTF JSON chunk")
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    if b_off + 8 > len(raw):
        raise StageError(f"{path.name}: missing glTF BIN chunk")
    b_len, b_type = struct.unpack_from("<II", raw, b_off)
    if b_type != 0x004E4942:
        raise StageError(f"{path.name}: unexpected glTF BIN chunk")
    bin_blob = raw[b_off + 8 : b_off + 8 + b_len]

    nodes = gltf.get("nodes") or []
    world = [np.eye(4, dtype=np.float64) for _ in nodes]
    visited = [False] * len(nodes)

    def walk(ni: int, parent: np.ndarray) -> None:
        visited[ni] = True
        world[ni] = parent @ _node_mat4(nodes[ni])
        for ch in nodes[ni].get("children") or ():
            walk(ch, world[ni])

    scenes = gltf.get("scenes") or []
    roots = scenes[gltf.get("scene", 0)].get("nodes") or [] if scenes else []
    for r in roots:
        walk(r, np.eye(4, dtype=np.float64))
    for i in range(len(nodes)):
        if not visited[i]:
            walk(i, np.eye(4, dtype=np.float64))

    meshes_out: list[tuple[str, np.ndarray, np.ndarray]] = []
    mesh_list = gltf.get("meshes") or []
    node_for_mesh: dict[int, list[int]] = {}
    for ni, nd in enumerate(nodes):
        if "mesh" in nd:
            node_for_mesh.setdefault(nd["mesh"], []).append(ni)

    for mi, m in enumerate(mesh_list):
        m_name = str(m.get("name") or f"mesh_{mi}")
        nis = node_for_mesh.get(mi) or [None]
        for ni in nis:
            mat = world[ni] if ni is not None else np.eye(4, dtype=np.float64)
            name = str(nodes[ni].get("name") or m_name) if ni is not None else m_name
            pos_parts, tri_parts, off = [], [], 0
            for prim in m.get("primitives") or ():
                if "POSITION" not in (prim.get("attributes") or {}):
                    continue
                p = _read_accessor(gltf, bin_blob, prim["attributes"]["POSITION"]).astype(np.float64)
                if "indices" in prim:
                    idx = _read_accessor(gltf, bin_blob, prim["indices"]).astype(np.int64).reshape(-1, 3)
                else:
                    idx = np.arange(len(p) - len(p) % 3, dtype=np.int64).reshape(-1, 3)
                ph = np.hstack([p, np.ones((len(p), 1), dtype=np.float64)]) @ mat.T
                pos_parts.append(ph[:, :3])
                tri_parts.append(idx + off)
                off += len(p)
            if pos_parts:
                meshes_out.append((name, np.vstack(pos_parts), np.vstack(tri_parts)))
    return meshes_out


def _weld_mesh(pos: np.ndarray, tris: np.ndarray, tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Weld duplicate vertices across material boundaries so Blender Sculpt Mode never tears seams."""
    q = np.round(pos / tol).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    welded_pos = pos[first[order]]
    welded_tris = remap[inv[tris]]
    good = (
        (welded_tris[:, 0] != welded_tris[:, 1])
        & (welded_tris[:, 1] != welded_tris[:, 2])
        & (welded_tris[:, 0] != welded_tris[:, 2])
    )
    return welded_pos, welded_tris[good]


def _vertex_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    nrm = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(nrm, tris[:, k], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.where(ln > 1e-9, nrm / np.maximum(ln, 1e-9), np.array([0.0, 1.0, 0.0])).astype(np.float32)


def _write_blender_glb(
    out_path: Path,
    terrain_pos: np.ndarray,
    terrain_tris: np.ndarray,
    terrain_uv: np.ndarray | None,
    aerial_jpeg: bytes | None,
    road_pos: np.ndarray | None,
    road_tris: np.ndarray | None,
    extras: dict,
) -> None:
    """Write a clean Blender-ready `.glb` containing `Terrain_Sculpt` (with optional aerial JPEG) and `Road_Guide`."""
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def push_view(data: bytes, target: int | None = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(data)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def push_acc(arr: np.ndarray, comp_type: int, acc_type: str, target: int, bounds: bool = False) -> int:
        vi = push_view(np.ascontiguousarray(arr).tobytes(), target)
        a: dict = {"bufferView": vi, "componentType": comp_type, "count": len(arr), "type": acc_type}
        if bounds:
            a["min"] = np.asarray(arr.min(axis=0), dtype=float).tolist()
            a["max"] = np.asarray(arr.max(axis=0), dtype=float).tolist()
        accessors.append(a)
        return len(accessors) - 1

    p32 = terrain_pos.astype(np.float32)
    n32 = _vertex_normals(terrain_pos, terrain_tris)
    i32 = terrain_tris.astype(np.uint32).ravel()
    attrs: dict[str, int] = {
        "POSITION": push_acc(p32, 5126, "VEC3", 34962, bounds=True),
        "NORMAL": push_acc(n32, 5126, "VEC3", 34962),
    }
    materials: list[dict] = []
    images: list[dict] = []
    textures: list[dict] = []
    if terrain_uv is not None and aerial_jpeg is not None:
        attrs["TEXCOORD_0"] = push_acc(terrain_uv.astype(np.float32), 5126, "VEC2", 34962)
        img_bv = push_view(aerial_jpeg)
        images.append({"bufferView": img_bv, "mimeType": "image/jpeg"})
        textures.append({"source": 0})
        materials.append({
            "name": "Terrain_Aerial",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.95},
        })
    else:
        materials.append({
            "name": "Terrain_Ground",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.42, 0.50, 0.34, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.95,
            },
        })

    meshes: list[dict] = [
        {
            "name": "Terrain_Sculpt",
            "primitives": [{"attributes": attrs, "indices": push_acc(i32, 5125, "SCALAR", 34963), "material": 0}],
        }
    ]
    nodes: list[dict] = [{"name": "Terrain_Sculpt", "mesh": 0}]

    if road_pos is not None and road_tris is not None and len(road_tris):
        materials.append({
            "name": "Road_Guide_Mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 0.82, 0.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.5,
            },
        })
        rp32 = road_pos.astype(np.float32)
        rn32 = _vertex_normals(road_pos, road_tris)
        ri32 = road_tris.astype(np.uint32).ravel()
        meshes.append({
            "name": "Road_Guide",
            "primitives": [
                {
                    "attributes": {
                        "POSITION": push_acc(rp32, 5126, "VEC3", 34962, bounds=True),
                        "NORMAL": push_acc(rn32, 5126, "VEC3", 34962),
                    },
                    "indices": push_acc(ri32, 5125, "SCALAR", 34963),
                    "material": 1,
                }
            ],
        })
        nodes.append({"name": "Road_Guide", "mesh": 1})

    bin_bytes = _pad4(bytes(blob), b"\x00")
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "acr-map-generator sculpt", "extras": {"acrmg_sculpt": extras}},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        f.write(bin_bytes)


def _road_guide_ribbon(
    centreline: list[list[float]], half_w: float = 0.25, lift: float = 0.08
) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(centreline, dtype=np.float64)
    if len(c) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    tang = np.gradient(c[:, [0, 2]], axis=0)
    ln = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    tang /= ln
    side = np.column_stack([-tang[:, 1], np.zeros(len(c)), tang[:, 0]]) * half_w
    up = np.array([0.0, lift, 0.0])
    left = c + side + up
    right = c - side + up
    pos = np.vstack([left, right])
    n = len(c)
    i = np.arange(n - 1, dtype=np.int64)
    t1 = np.column_stack([i, i + 1, n + i + 1])
    t2 = np.column_stack([i, n + i + 1, n + i])
    return pos, np.vstack([t1, t2])


def export_blender_glb(stage_id: str, out_path: Path | None = None) -> dict:
    """Export the stage's collision terrain mesh (welded + aerial orthophoto) and road guide as a Blender `.glb`."""
    ir_dir, j = _stage_ir_folder(stage_id)
    col_path = ir_dir / "collision.glb"
    if not col_path.is_file():
        raise StageError(f"{stage_id}: collision.glb not found — build the stage first")
    parts = _read_glb_meshes(col_path)
    pos_all, tri_all, off = [], [], 0
    for _, p, t in parts:
        pos_all.append(p)
        tri_all.append(t + off)
        off += len(p)
    pos_w, tris_w = _weld_mesh(np.vstack(pos_all), np.vstack(tri_all))

    uv = None
    jpeg_bytes = None
    try:
        sc = ir_scene(stage_id)
        ginfo = sc.get("ground") or {}
        gfile = Path(ginfo["file"]) if ginfo.get("file") else None
        if gfile is not None and gfile.is_file() and ginfo.get("bounds_xz"):
            x0, z0, x1, z1 = ginfo["bounds_xz"]
            u = (pos_w[:, 0] - x0) / max(x1 - x0, 1e-6)
            v = (pos_w[:, 2] - z0) / max(z1 - z0, 1e-6)
            uv = np.column_stack([u, v])
            jpeg_bytes = gfile.read_bytes()
    except Exception:
        uv, jpeg_bytes = None, None

    road_pos, road_tris = _road_guide_ribbon(j.get("centreline") or [])
    orig = j["coordinates"]["origin"]
    ox, oy = float(orig["easting"]), float(orig["northing"])
    crs = str(j["coordinates"].get("crs") or "")

    dest = out_path or blender_glb_path(stage_id)
    _write_blender_glb(
        dest,
        pos_w,
        tris_w,
        uv,
        jpeg_bytes,
        road_pos,
        road_tris,
        extras={"stage_id": stage_id, "ox": ox, "oy": oy, "crs": crs},
    )
    np.savez_compressed(
        blender_base_path(stage_id),
        pos=pos_w.astype(np.float32),
        ox=np.float64(ox),
        oy=np.float64(oy),
    )
    return {
        "path": str(dest),
        "vertices": len(pos_w),
        "triangles": len(tris_w),
        "textured": jpeg_bytes is not None,
    }


def import_blender_glb(stage_id: str, glb_path: Path) -> dict:
    """Import a sculpted `.glb` exported from Blender, diff it against the exported base mesh, and merge Δz into
    `<stage>.sculpt.npz`."""
    glb_path = Path(glb_path)
    if not glb_path.is_file():
        raise StageError(f"File not found: {glb_path}")
    meshes = _read_glb_meshes(glb_path)
    if not meshes:
        raise StageError(f"{glb_path.name}: no mesh geometry found")
    terrain_candidates = [m for m in meshes if m[0].lower().startswith("terrain_sculpt")]
    if terrain_candidates:
        _, pos_new, tris_new = max(terrain_candidates, key=lambda m: len(m[2]))
    else:
        non_guide = [m for m in meshes if not m[0].lower().startswith("road_guide")] or meshes
        _, pos_new, tris_new = max(non_guide, key=lambda m: len(m[2]))

    base_p = blender_base_path(stage_id)
    if base_p.is_file():
        with np.load(base_p) as b:
            pos0 = np.asarray(b["pos"], dtype=np.float64)
            ox, oy = float(b["ox"]), float(b["oy"])
    else:
        ir_dir, j = _stage_ir_folder(stage_id)
        parts = _read_glb_meshes(ir_dir / "collision.glb")
        pos_all, tri_all, off = [], [], 0
        for _, p, t in parts:
            pos_all.append(p)
            tri_all.append(t + off)
            off += len(p)
        pos0, _ = _weld_mesh(np.vstack(pos_all), np.vstack(tri_all))
        orig = j["coordinates"]["origin"]
        ox, oy = float(orig["easting"]), float(orig["northing"])

    if len(pos_new) == len(pos0) and float(np.hypot(pos_new[:, 0] - pos0[:, 0], pos_new[:, 2] - pos0[:, 2]).max()) < 0.25:
        dz = pos_new[:, 1] - pos0[:, 1]
    else:
        tree = cKDTree(pos0[:, [0, 2]])
        d, idx = tree.query(pos_new[:, [0, 2]], k=3)
        w = 1.0 / np.maximum(d, 1e-6)
        y0 = (pos0[idx, 1] * w).sum(axis=1) / w.sum(axis=1)
        dz = np.where(d[:, 0] < 8.0, pos_new[:, 1] - y0, 0.0)

    tri_dz = dz[tris_new]
    moved = np.abs(tri_dz).max(axis=1) > 0.008
    if not moved.any():
        return sculpt_summary(stage_id) | {"modified_tris": 0, "cells_updated": 0}
    sel_t = tris_new[moved]
    tris_en_dz = np.empty((len(sel_t), 3, 3), dtype=np.float64)
    for k in range(3):
        v = pos_new[sel_t[:, k]]
        tris_en_dz[:, k, 0] = ox + v[:, 0]
        tris_en_dz[:, k, 1] = oy - v[:, 2]
        tris_en_dz[:, k, 2] = dz[sel_t[:, k]]

    p = sculpt_path(stage_id)
    sm = SculptMap.load(p)
    cells = sm.rasterize_triangles(tris_en_dz, mode="add")
    sm.save(p)
    return sculpt_summary(stage_id) | {"modified_tris": int(moved.sum()), "cells_updated": cells}
