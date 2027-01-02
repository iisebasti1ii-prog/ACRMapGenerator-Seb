"""Personal .glb building library loader, automatic .dds PBR texture cooker, near/far matching (Option 2), and
lightweight Normandy gable-roof fallback volumes.

Library discovery order (first entry wins per `id`, so user models override bundled starter models):
1. `[scenery] building_library` explicit folder path (if configured),
2. `<project>/library/buildings/`,
3. `<work_root>/library/buildings/` (e.g. `Documents/ACR Map Generator/library/buildings/`),
4. Bundled starter pack `<package>/assets/buildings/normandie/` (for `bocage` palette or fallback).

Users can export `.glb` files directly from Blender with packed PNG/JPEG textures (BaseColor, optional Normal and ORM)
and declare them in `catalog.toml` — or simply drop `.glb` files in the folder for automatic discovery. At Stage IR
export time, embedded textures are automatically converted to BC1/BC5 `.dds` into `render/custom_tex/` and indexed in
`render/custom_materials.json` for `acr-ref` (`Visuals.CustomMaterials.cs`).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..core import paths
from .dds import write_bc1_dds, write_bc5_dds
from .gltf import TexturedMesh

# glTF component types -> numpy dtypes
_COMP_DTYPE = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

MAX_TEX_SIZE = 512  # px square power-of-two cap for cooked custom building textures (fast & sharp in UE5)
FOUNDATION_DEPTH_M = 2.0  # m underground plinth skirt so buildings on slopes never float
SIMPLE_SKIRT_RATIO = 0.45  # unit-space foundation depth below Y=0 on make_simple_gable_mesh
SIMPLE_TEMPLATE_PREFIX = "acrmg_bld_simple_"
LIB_TEMPLATE_PREFIX = "acrmg_bld_lib_"


@dataclass
class MaterialSource:
    """Raw material texture sources extracted from a .glb or procedural Normandy palette."""

    name: str
    base_color_bytes: bytes | None = None
    base_color_rgb: tuple[int, int, int] = (180, 175, 165)
    orm_bytes: bytes | None = None
    normal_bytes: bytes | None = None
    roughness: float = 0.85
    metallic: float = 0.0
    game_material: str | None = None


@dataclass
class LoadedGlb:
    """Parsed and node-baked glTF 2.0 mesh ready for IR export."""

    positions: np.ndarray  # (n, 3) float32, Y-up metres, centred in X/Z, min Y = 0
    normals: np.ndarray  # (n, 3) float32
    uvs: np.ndarray  # (n, 2) float32
    primitives: dict[str, np.ndarray]  # global material name -> (m, 3) uint32
    materials: dict[str, MaterialSource]  # global material name -> MaterialSource
    length: float  # X span (m)
    width: float  # Z span (m)
    height: float  # Y span above ground Y=0 (m)
    tris: int
    min_y: float = 0.0  # lowest Y (<= 0 when a foundation skirt reaches underground)

    def to_textured_mesh(self) -> TexturedMesh:
        return TexturedMesh(self.positions, self.normals, self.uvs, self.primitives)


@dataclass
class BuildingEntry:
    """One building entry from `catalog.toml` (or auto-discovered `.glb`)."""

    id: str
    file: Path
    label: str = ""
    lod_file: Path | None = None
    usage: tuple[str, ...] = ("residential",)
    floors: int | None = None  # 1 = RDC, 2 = RDC+1, 3 = RDC+2+ (None = infer from mesh height)
    front: str = "-Y"  # Blender front direction: -Y (Numpad 1), +Y, +X, -X, +Z, -Z
    style: tuple[str, ...] = ()  # e.g. ("stone", "slate", "brick", "wood", "tile", "metal", "plaster")
    scale_range: tuple[float, float] = (0.72, 1.38)
    always_detailed: bool = False
    user_owned: bool = False  # True when loaded from a user/project library (preferred over bundled starter pack)
    _mesh: LoadedGlb | None = field(default=None, repr=False, compare=False)
    _lod_mesh: LoadedGlb | None = field(default=None, repr=False, compare=False)

    def mesh(self) -> LoadedGlb:
        if self._mesh is None:
            self._mesh = load_building_glb(self.file, prefix=f"lib_{self.id}", front=self.front)
            if self.floors is None:
                self.floors = _infer_floors_from_height(self._mesh.height, self.usage)
        return self._mesh

    def lod_mesh(self) -> LoadedGlb | None:
        if self.lod_file is None or not self.lod_file.is_file():
            return None
        if self._lod_mesh is None:
            self._lod_mesh = load_building_glb(self.lod_file, prefix=f"lib_{self.id}_lod", front=self.front)
        return self._lod_mesh


def _infer_floors_from_height(height: float, usage: tuple[str, ...]) -> int:
    if any(u in ("agricultural", "industrial", "outbuilding") for u in usage):
        return 1 if height < 7.5 else 2
    if height < 6.4:
        return 1
    if height < 9.5:
        return 2
    return 3


def _clean_id(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
    return s or "mat"


# --- glTF 2.0 (.glb) binary reader -----------------------------------------------------------------------------------


def _quat_to_mat4(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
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


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
    r = _quat_to_mat4(node["rotation"]) if "rotation" in node else np.eye(4, dtype=np.float64)
    s = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s[0, 0], s[1, 1], s[2, 2] = [float(v) for v in node["scale"]]
    return t @ r @ s


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    comp = acc["componentType"]
    dtype = _COMP_DTYPE[comp]
    ncomp = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_size = dtype.itemsize * ncomp
    stride = int(bv.get("byteStride") or elem_size)
    if stride == elem_size:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * ncomp, offset=offset)
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr.reshape((count,))
    else:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=count * stride, offset=offset).reshape(count, stride)
        arr = np.ascontiguousarray(raw[:, :elem_size]).view(dtype)
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr.reshape((count,))
    if acc.get("normalized") and comp != 5126:
        denom = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}[comp]
        return np.clip(arr.astype(np.float32) / denom, -1.0, 1.0)
    return arr.copy()


def _extract_image_bytes(gltf: dict, bin_data: bytes, img_idx: int, base_dir: Path) -> bytes | None:
    images = gltf.get("images") or []
    if not (0 <= img_idx < len(images)):
        return None
    img = images[img_idx]
    if "bufferView" in img:
        bv = gltf["bufferViews"][img["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv["byteLength"])
        return bin_data[off : off + ln]
    uri = img.get("uri")
    if not uri:
        return None
    if uri.startswith("data:"):
        import base64

        _, payload = uri.split(",", 1)
        return base64.b64decode(payload)
    p = base_dir / uri
    return p.read_bytes() if p.is_file() else None


def _compute_flat_normals(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pos, dtype=np.float32)
    if len(tri):
        a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        fn = np.cross(b - a, c - a)
        np.add.at(nrm, tri[:, 0], fn)
        np.add.at(nrm, tri[:, 1], fn)
        np.add.at(nrm, tri[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.where(ln > 1e-8, nrm / np.maximum(ln, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))


def _box_uvs(pos: np.ndarray, nrm: np.ndarray, scale: float = 0.25) -> np.ndarray:
    """Fallback tri-planar box UVs when a primitive has no TEXCOORD_0."""
    an = np.abs(nrm)
    uv = np.zeros((len(pos), 2), dtype=np.float32)
    top = (an[:, 1] >= an[:, 0]) & (an[:, 1] >= an[:, 2])
    side_x = (~top) & (an[:, 0] >= an[:, 2])
    side_z = (~top) & (~side_x)
    uv[top] = pos[top][:, [0, 2]] * scale
    uv[side_x] = pos[side_x][:, [2, 1]] * scale
    uv[side_z] = pos[side_z][:, [0, 1]] * scale
    return uv


def _front_yaw_rad(front: str) -> float:
    """Rotation (rad, around +Y) mapping the author's front axis onto canonical IR front `-Z`.

    In Blender (Z-up) exported to glTF (Y-up):
    - Blender `-Y` (Numpad 1 front view) -> glTF `+Z` -> rotate 180 deg to face `-Z`.
    - Blender `+Y` -> glTF `-Z` -> rotate 0 deg.
    - Blender `+X` -> glTF `+X` -> rotate +90 deg so `+X` maps to `-Z`.
    - Blender `-X` -> glTF `-X` -> rotate -90 deg so `-X` maps to `-Z`.
    Explicit glTF aliases `+Z` (= Blender `-Y`) and `-Z` (= Blender `+Y`) are also accepted.
    """
    key = (front or "-Y").strip().upper()
    return {
        "-Y": np.pi,
        "+Z": np.pi,
        "+Y": 0.0,
        "-Z": 0.0,
        "+X": np.pi / 2.0,
        "-X": -np.pi / 2.0,
    }.get(key, np.pi)


def load_building_glb(path: Path, prefix: str = "bld", front: str = "-Y") -> LoadedGlb:
    """Read a binary glTF 2.0 (`.glb`) building, bake node transforms, align front to `-Z`, centre X/Z and ground Y=0."""
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"{path}: not a binary glTF (.glb) file")
    gltf = None
    bin_data = b""
    p = 12
    while p + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, p)
        chunk = raw[p + 8 : p + 8 + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_data = chunk
        p += 8 + clen
    if gltf is None:
        raise ValueError(f"{path}: missing JSON chunk")

    # Collect (mesh_index, world_matrix) pairs from scene graph
    nodes = gltf.get("nodes") or []
    mesh_draws: list[tuple[int, np.ndarray]] = []

    def walk(ni: int, parent_m: np.ndarray) -> None:
        node = nodes[ni]
        wm = parent_m @ _node_matrix(node)
        if "mesh" in node:
            mesh_draws.append((int(node["mesh"]), wm))
        for ch in node.get("children") or ():
            walk(int(ch), wm)

    scenes = gltf.get("scenes") or []
    if scenes:
        sc = scenes[int(gltf.get("scene", 0))]
        for root_ni in sc.get("nodes") or ():
            walk(int(root_ni), np.eye(4, dtype=np.float64))
    else:
        for mi in range(len(gltf.get("meshes") or [])):
            mesh_draws.append((mi, np.eye(4, dtype=np.float64)))

    # Extract materials
    textures = gltf.get("textures") or []
    gltf_mats = gltf.get("materials") or []
    mat_sources: dict[int, tuple[str, MaterialSource]] = {}
    used_names: set[str] = set()

    def mat_entry(mi: int | None) -> tuple[str, MaterialSource]:
        key = -1 if mi is None else int(mi)
        if key in mat_sources:
            return mat_sources[key]
        raw_m = gltf_mats[key] if 0 <= key < len(gltf_mats) else {}
        base_name = _clean_id(raw_m.get("name") or f"mat_{max(0, key)}")
        gname = f"{_clean_id(prefix)}_{base_name}"
        suffix = 1
        while gname in used_names:
            gname = f"{_clean_id(prefix)}_{base_name}_{suffix}"
            suffix += 1
        used_names.add(gname)

        pbr = raw_m.get("pbrMetallicRoughness") or {}
        bcf = pbr.get("baseColorFactor") or [0.72, 0.70, 0.66, 1.0]
        # glTF baseColorFactor is linear; convert approximate sRGB for solid fallback
        rgb = tuple(int(np.clip(round((max(0.0, float(c)) ** (1 / 2.2)) * 255), 0, 255)) for c in bcf[:3])
        bc_bytes = orm_bytes = nrm_bytes = None
        if "baseColorTexture" in pbr:
            ti = int(pbr["baseColorTexture"]["index"])
            if 0 <= ti < len(textures) and "source" in textures[ti]:
                bc_bytes = _extract_image_bytes(gltf, bin_data, int(textures[ti]["source"]), path.parent)
        if "metallicRoughnessTexture" in pbr:
            ti = int(pbr["metallicRoughnessTexture"]["index"])
            if 0 <= ti < len(textures) and "source" in textures[ti]:
                orm_bytes = _extract_image_bytes(gltf, bin_data, int(textures[ti]["source"]), path.parent)
        if "normalTexture" in raw_m:
            ti = int(raw_m["normalTexture"]["index"])
            if 0 <= ti < len(textures) and "source" in textures[ti]:
                nrm_bytes = _extract_image_bytes(gltf, bin_data, int(textures[ti]["source"]), path.parent)
        src = MaterialSource(
            name=gname,
            base_color_bytes=bc_bytes,
            base_color_rgb=rgb,
            orm_bytes=orm_bytes,
            normal_bytes=nrm_bytes,
            roughness=float(pbr.get("roughnessFactor", 0.85)),
            metallic=float(pbr.get("metallicFactor", 0.0)),
        )
        mat_sources[key] = (gname, src)
        return gname, src

    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    prims_by_mat: dict[str, list[np.ndarray]] = {}
    materials_out: dict[str, MaterialSource] = {}
    v_offset = 0
    gmeshes = gltf.get("meshes") or []

    for mi, wm in mesh_draws:
        if not (0 <= mi < len(gmeshes)):
            continue
        lin = wm[:3, :3]
        det = float(np.linalg.det(lin))
        nrm_m = np.linalg.inv(lin).T if abs(det) > 1e-12 else np.eye(3)
        for prim in gmeshes[mi].get("primitives") or ():
            if int(prim.get("mode", 4)) != 4:
                continue
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(gltf, bin_data, int(attrs["POSITION"])).astype(np.float64)
            pos = (pos @ lin.T + wm[:3, 3]).astype(np.float32)
            if "indices" in prim:
                idx = _read_accessor(gltf, bin_data, int(prim["indices"])).astype(np.uint32).ravel()
            else:
                idx = np.arange(len(pos), dtype=np.uint32)
            n_tri = len(idx) // 3
            if n_tri == 0:
                continue
            tri = idx[: n_tri * 3].reshape(-1, 3)
            if det < 0:
                tri = tri[:, [0, 2, 1]]
            if "NORMAL" in attrs:
                nrm = _read_accessor(gltf, bin_data, int(attrs["NORMAL"])).astype(np.float64)
                nrm = (nrm @ nrm_m.T).astype(np.float32)
                ln = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = np.where(ln > 1e-8, nrm / np.maximum(ln, 1e-8), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
            else:
                nrm = _compute_flat_normals(pos, tri)
            if "TEXCOORD_0" in attrs:
                uv = _read_accessor(gltf, bin_data, int(attrs["TEXCOORD_0"])).astype(np.float32)
            else:
                uv = _box_uvs(pos, nrm)

            gname, msrc = mat_entry(prim.get("material"))
            materials_out[gname] = msrc
            prims_by_mat.setdefault(gname, []).append(tri + v_offset)
            all_pos.append(pos)
            all_nrm.append(nrm)
            all_uv.append(uv)
            v_offset += len(pos)

    if not all_pos:
        raise ValueError(f"{path}: no triangle geometry found")

    pos = np.vstack(all_pos).astype(np.float32)
    nrm = np.vstack(all_nrm).astype(np.float32)
    uv = np.vstack(all_uv).astype(np.float32)
    prims = {k: np.vstack(v).astype(np.uint32) for k, v in prims_by_mat.items()}

    # Rotate so front façade faces canonical `-Z`
    ang = _front_yaw_rad(front)
    if abs(ang) > 1e-6:
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        rot = np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]], dtype=np.float32)
        pos = pos @ rot.T
        nrm = nrm @ rot.T

    # Centre X/Z footprint; keep authored foundation below Y=0 or auto-add a -FOUNDATION_DEPTH_M plinth skirt
    mn, mx = pos.min(axis=0), pos.max(axis=0)
    pos[:, 0] -= 0.5 * (mn[0] + mx[0])
    pos[:, 2] -= 0.5 * (mn[2] + mx[2])
    dims = mx - mn
    length = max(0.5, float(dims[0]))
    width = max(0.5, float(dims[2]))
    if float(mn[1]) >= -0.05:
        pos[:, 1] -= mn[1]
        height = max(0.5, float(mx[1] - mn[1]))
        min_y = -FOUNDATION_DEPTH_M
        # Append a 4-wall outward-CCW foundation skirt from Y=-FOUNDATION_DEPTH_M to Y=+0.02 (inset slightly)
        hx = max(0.2, length * 0.5 - 0.04)
        hz = max(0.2, width * 0.5 - 0.04)
        s_pos, s_nrm, s_uv, s_tri = _foundation_skirt_quads(-hx, hx, min_y, 0.02, -hz, hz)
        base_v = len(pos)
        pos = np.vstack([pos, s_pos]).astype(np.float32)
        nrm = np.vstack([nrm, s_nrm]).astype(np.float32)
        uv = np.vstack([uv, s_uv]).astype(np.float32)
        plinth_mat = "norm_plinth"
        if plinth_mat not in materials_out:
            materials_out[plinth_mat] = normandy_materials()["norm_plinth"]
        prims[plinth_mat] = (
            np.vstack([prims[plinth_mat], s_tri + base_v]).astype(np.uint32)
            if plinth_mat in prims
            else (s_tri + base_v).astype(np.uint32)
        )
    else:
        height = max(0.5, float(mx[1]))
        min_y = float(mn[1])
    tris = sum(len(t) for t in prims.values())
    return LoadedGlb(
        positions=pos,
        normals=nrm,
        uvs=uv,
        primitives=prims,
        materials=materials_out,
        length=length,
        width=width,
        height=height,
        tris=int(tris),
        min_y=min_y,
    )


# --- Automatic PNG/JPEG -> BC1/BC5 .dds cooking ----------------------------------------------------------------------


def _pow2_size(w: int, h: int, cap: int = MAX_TEX_SIZE) -> int:
    side = max(w, h)
    p = 64
    while p < side and p < cap:
        p *= 2
    return min(p, cap)


def _decode_rgb_square(raw: bytes, cap: int = MAX_TEX_SIZE) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        side = _pow2_size(im.width, im.height, cap)
        if im.width != side or im.height != side:
            im = im.resize((side, side), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


class CustomMaterialBank:
    """Collects MaterialSource objects (custom buildings, sidewalks, road markings) and custom vehicle liveries
    (cloned from ACR's M_NonDriveableVehicleMain) and writes `render/custom_tex/*.dds` + `render/custom_materials.json`
    for `acr-ref`."""

    def __init__(self) -> None:
        self.materials: dict[str, MaterialSource] = {}
        self.vehicle_liveries: dict[str, dict] = {}

    def register(self, name: str, src: MaterialSource) -> None:
        self.materials.setdefault(name, src)

    def register_many(self, mats: dict[str, MaterialSource]) -> None:
        for k, v in mats.items():
            self.register(k, v)

    def register_vehicle_livery(
        self,
        name: str,
        livery_kind: str,
        mask_01_bytes: bytes,
        mask_02_bytes: bytes,
        colors: dict[str, list[float]],
    ) -> None:
        self.vehicle_liveries.setdefault(
            name,
            {
                "vehicle_livery": livery_kind,
                "mask_01_bytes": mask_01_bytes,
                "mask_02_bytes": mask_02_bytes,
                "colors": colors,
            },
        )

    def write(self, ir_dir: Path) -> Path | None:
        if not self.materials and not self.vehicle_liveries:
            return None
        tex_dir = ir_dir / "render" / "custom_tex"
        tex_dir.mkdir(parents=True, exist_ok=True)
        cache_by_hash: dict[str, str] = {}
        manifest: dict[str, dict] = {}

        def cook_bc1(
            tag: str, img_bytes: bytes | None, solid_rgb: tuple[int, int, int], cap: int = MAX_TEX_SIZE
        ) -> str:
            if img_bytes is not None:
                h = hashlib.sha1(f"bc1:{cap}:".encode() + img_bytes).hexdigest()[:12]
                if h in cache_by_hash:
                    return cache_by_hash[h]
                arr = _decode_rgb_square(img_bytes, cap=cap)
            else:
                key = f"solid:{solid_rgb}"
                h = hashlib.sha1(key.encode()).hexdigest()[:12]
                if h in cache_by_hash:
                    return cache_by_hash[h]
                arr = np.empty((4, 4, 3), dtype=np.uint8)
                arr[:, :] = solid_rgb
            fname = f"{_clean_id(tag)}_{h}.dds"
            write_bc1_dds(tex_dir / fname, arr)
            rel = f"render/custom_tex/{fname}"
            cache_by_hash[h] = rel
            return rel

        def cook_bc5(tag: str, img_bytes: bytes) -> str:
            h = hashlib.sha1(b"bc5:" + img_bytes).hexdigest()[:12]
            if h in cache_by_hash:
                return cache_by_hash[h]
            arr = _decode_rgb_square(img_bytes)
            fname = f"{_clean_id(tag)}_{h}.dds"
            write_bc5_dds(tex_dir / fname, arr)
            rel = f"render/custom_tex/{fname}"
            cache_by_hash[h] = rel
            return rel

        for name, src in sorted(self.materials.items()):
            if src.game_material:
                manifest[name] = {"game_material": src.game_material}
                continue
            entry: dict[str, str] = {
                "base_color": cook_bc1(f"{name}_bc", src.base_color_bytes, src.base_color_rgb),
            }
            if src.orm_bytes is not None:
                entry["orm"] = cook_bc1(f"{name}_orm", src.orm_bytes, (255, int(src.roughness * 255), int(src.metallic * 255)))
            if src.normal_bytes is not None:
                entry["normal"] = cook_bc5(f"{name}_nrm", src.normal_bytes)
            manifest[name] = entry

        for name, spec in sorted(self.vehicle_liveries.items()):
            manifest[name] = {
                "vehicle_livery": spec["vehicle_livery"],
                "mask_01": cook_bc1(f"{name}_id01", spec["mask_01_bytes"], (255, 0, 0), cap=2048),
                "mask_02": cook_bc1(f"{name}_id02", spec["mask_02_bytes"], (255, 0, 0), cap=2048),
                "colors": spec["colors"],
            }

        out = ir_dir / "render" / "custom_materials.json"
        out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out


# --- Procedural Normandy textures & simplified gable-roof fallback (Option 2) ----------------------------------------


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_stone_texture(size: int = 256, seed: int = 11, tint=(162, 152, 134)) -> tuple[bytes, bytes]:
    """Procedural Normandy limestone/granite coursed rubble stone wall (BaseColor + Normal PNG bytes)."""
    rng = np.random.default_rng(seed)
    h = np.zeros((size, size), dtype=np.float32)
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:] = np.array([138, 132, 120], dtype=np.float32)  # lime mortar
    rows = 12
    row_h = size // rows
    for r in range(rows):
        y0 = r * row_h
        y1 = size if r == rows - 1 else (r + 1) * row_h
        x = int(rng.integers(0, row_h))
        cols = rng.integers(5, 9)
        w_step = size // int(cols)
        for c in range(int(cols) + 2):
            x0 = (x + c * w_step) % size
            bw = max(10, int(w_step * rng.uniform(0.78, 0.96)))
            bh = max(6, int((y1 - y0) * rng.uniform(0.76, 0.90)))
            tone = np.array(tint, dtype=np.float32) * rng.uniform(0.82, 1.16)
            tone += rng.uniform(-10, 10, size=3)
            for dy in range(1, bh):
                yy = (y0 + dy) % size
                for dx in range(1, bw):
                    xx = (x0 + dx) % size
                    img[yy, xx] = tone
                    h[yy, xx] = 0.75
    noise = rng.normal(0.0, 7.0, (size, size, 1)).astype(np.float32)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    # Derive subtle tangent-space normal from heightfield
    gx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nx = np.clip(128.0 - gx * 48.0, 0, 255)
    ny = np.clip(128.0 - gy * 48.0, 0, 255)
    nz = np.full_like(nx, 240.0)
    nrm = np.stack([nx, ny, nz], axis=-1).astype(np.uint8)
    return _png_bytes(img), _png_bytes(nrm)


def _make_plaster_texture(size: int = 256, seed: int = 22, tint=(214, 204, 184)) -> tuple[bytes, bytes]:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), tint, dtype=np.float32)
    grain = rng.normal(0.0, 5.5, (size, size, 1)).astype(np.float32)
    # Subtle vertical weathering gradient (darker near damp ground at bottom V=1)
    v = np.linspace(1.03, 0.90, size, dtype=np.float32)[:, None, None]
    img = np.clip(base * v + grain, 0, 255).astype(np.uint8)
    nrm = np.full((size, size, 3), (128, 128, 255), dtype=np.uint8)
    return _png_bytes(img), _png_bytes(nrm)


def _make_colombage_texture(size: int = 256, seed: int = 33) -> tuple[bytes, bytes]:
    """Normandy half-timbered wall: cream cob infill with dark oak vertical & diagonal beams."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (218, 208, 186), dtype=np.float32)
    img += rng.normal(0.0, 5.0, (size, size, 1))
    h = np.zeros((size, size), dtype=np.float32)
    wood = np.array([76, 56, 42], dtype=np.float32)
    # Horizontal sill, mid-rail, top beam
    for y0, y1 in ((0, 12), (size // 2 - 6, size // 2 + 6), (size - 12, size)):
        img[y0:y1, :] = wood + rng.normal(0, 4, (y1 - y0, size, 3))
        h[y0:y1, :] = 0.8
    # Vertical studs
    for x in range(0, size, size // 6):
        x1 = min(size, x + 10)
        img[:, x:x1] = wood + rng.normal(0, 4, (size, x1 - x, 3))
        h[:, x:x1] = 0.8
    # Diagonal braces in alternating bays
    yy, xx = np.mgrid[0:size, 0:size]
    diag = (np.abs((xx % (size // 2)) - (yy % (size // 2))) < 6) & (yy < size // 2)
    img[diag] = wood
    h[diag] = 0.8
    gx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nrm = np.stack([np.clip(128 - gx * 40, 0, 255), np.clip(128 - gy * 40, 0, 255), np.full_like(h, 240)], axis=-1)
    return _png_bytes(np.clip(img, 0, 255).astype(np.uint8)), _png_bytes(nrm.astype(np.uint8))


def _make_brick_texture(size: int = 256, seed: int = 44) -> tuple[bytes, bytes]:
    """Normandy red-ochre brick with pale lime mortar."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (186, 178, 164), dtype=np.float32)
    h = np.zeros((size, size), dtype=np.float32)
    rows = 16
    rh = size // rows
    bw = size // 8
    for r in range(rows):
        y0 = r * rh
        off = (bw // 2) if (r % 2) else 0
        for c in range(9):
            x0 = (c * bw + off) % size
            col = np.array([154, 82, 62], dtype=np.float32) * rng.uniform(0.84, 1.14)
            for dy in range(1, rh - 1):
                for dx in range(1, bw - 2):
                    img[(y0 + dy) % size, (x0 + dx) % size] = col
                    h[(y0 + dy) % size, (x0 + dx) % size] = 0.7
    img = np.clip(img + rng.normal(0, 5, (size, size, 1)), 0, 255).astype(np.uint8)
    gx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nrm = np.stack([np.clip(128 - gx * 45, 0, 255), np.clip(128 - gy * 45, 0, 255), np.full_like(h, 240)], axis=-1)
    return _png_bytes(img), _png_bytes(nrm.astype(np.uint8))


def _make_barn_wood_texture(size: int = 256, seed: int = 55) -> tuple[bytes, bytes]:
    """Weathered vertical timber planks for Norman barns & sheds."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    h = np.ones((size, size), dtype=np.float32) * 0.6
    planks = 16
    pw = size // planks
    for p in range(planks):
        x0, x1 = p * pw, (p + 1) * pw
        tone = np.array([118, 96, 74], dtype=np.float32) * rng.uniform(0.78, 1.18)
        img[:, x0:x1] = tone
        img[:, x0 : x0 + 2] *= 0.45
        h[:, x0 : x0 + 2] = 0.0
    img = np.clip(img + rng.normal(0, 6, (size, size, 1)), 0, 255).astype(np.uint8)
    gx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
    nrm = np.stack([np.clip(128 - gx * 50, 0, 255), np.full_like(h, 128), np.full_like(h, 240)], axis=-1)
    return _png_bytes(img), _png_bytes(nrm.astype(np.uint8))


def _make_slate_roof_texture(size: int = 256, seed: int = 66) -> tuple[bytes, bytes]:
    """Dark blue-grey Normandy slate shingles."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    h = np.zeros((size, size), dtype=np.float32)
    rows = 16
    rh = size // rows
    sw = size // 12
    for r in range(rows):
        y0 = r * rh
        off = (sw // 2) if (r % 2) else 0
        for c in range(13):
            x0 = (c * sw + off) % size
            col = np.array([62, 68, 76], dtype=np.float32) * rng.uniform(0.82, 1.18)
            for dy in range(rh):
                yy = (y0 + dy) % size
                shade = 0.85 if dy == rh - 1 else 1.0
                for dx in range(sw):
                    xx = (x0 + dx) % size
                    img[yy, xx] = col * (0.78 if dx == 0 else shade)
                    h[yy, xx] = dy / max(rh, 1)
    img = np.clip(img + rng.normal(0, 4, (size, size, 1)), 0, 255).astype(np.uint8)
    gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nrm = np.stack([np.full_like(h, 128), np.clip(128 - gy * 55, 0, 255), np.full_like(h, 240)], axis=-1)
    return _png_bytes(img), _png_bytes(nrm.astype(np.uint8))


def _make_tile_roof_texture(size: int = 256, seed: int = 77) -> tuple[bytes, bytes]:
    """Aged Norman brown-terracotta flat roof tiles."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.float32)
    h = np.zeros((size, size), dtype=np.float32)
    rows = 18
    rh = size // rows
    sw = size // 14
    for r in range(rows):
        y0 = r * rh
        off = (sw // 2) if (r % 2) else 0
        for c in range(15):
            x0 = (c * sw + off) % size
            col = np.array([124, 72, 54], dtype=np.float32) * rng.uniform(0.80, 1.18)
            for dy in range(rh):
                yy = (y0 + dy) % size
                for dx in range(sw):
                    xx = (x0 + dx) % size
                    img[yy, xx] = col * (0.82 if dy == rh - 1 else 1.0)
                    h[yy, xx] = dy / max(rh, 1)
    img = np.clip(img + rng.normal(0, 5, (size, size, 1)), 0, 255).astype(np.uint8)
    gy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
    nrm = np.stack([np.full_like(h, 128), np.clip(128 - gy * 50, 0, 255), np.full_like(h, 240)], axis=-1)
    return _png_bytes(img), _png_bytes(nrm.astype(np.uint8))


def _make_metal_roof_texture(size: int = 256, seed: int = 88) -> tuple[bytes, bytes]:
    """Corrugated galvanized steel roof for agricultural hangars."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 24 * 2 * np.pi, size, dtype=np.float32)
    wave = np.sin(x)[None, :]
    base = np.full((size, size, 3), (122, 128, 132), dtype=np.float32)
    img = base * (1.0 + 0.14 * wave[:, :, None]) + rng.normal(0, 5, (size, size, 1))
    # slight rust patches
    rust = (np.sin(np.linspace(0, 7, size))[:, None] * np.cos(np.linspace(0, 5, size))[None, :]) > 0.65
    img[rust] = img[rust] * 0.6 + np.array([135, 82, 54]) * 0.4
    nx = np.clip(128.0 - np.cos(x)[None, :] * 50.0, 0, 255)
    nrm = np.stack([np.broadcast_to(nx, (size, size)), np.full((size, size), 128.0), np.full((size, size), 235.0)], axis=-1)
    return _png_bytes(np.clip(img, 0, 255).astype(np.uint8)), _png_bytes(nrm.astype(np.uint8))


_NORMANDY_MAT_CACHE: dict[str, MaterialSource] | None = None


def normandy_materials() -> dict[str, MaterialSource]:
    """Cached procedural Normandy PBR materials for simplified distant volumes and starter buildings."""
    global _NORMANDY_MAT_CACHE
    if _NORMANDY_MAT_CACHE is not None:
        return _NORMANDY_MAT_CACHE
    builders = {
        "norm_wall_stone": _make_stone_texture,
        "norm_wall_plaster": _make_plaster_texture,
        "norm_wall_colombage": _make_colombage_texture,
        "norm_wall_brick": _make_brick_texture,
        "norm_wall_barn": _make_barn_wood_texture,
        "norm_roof_slate": _make_slate_roof_texture,
        "norm_roof_tile": _make_tile_roof_texture,
        "norm_roof_metal": _make_metal_roof_texture,
    }
    out: dict[str, MaterialSource] = {}
    for name, fn in builders.items():
        bc, nrm = fn()
        out[name] = MaterialSource(name=name, base_color_bytes=bc, normal_bytes=nrm)
    out["norm_window"] = MaterialSource(name="norm_window", base_color_rgb=(42, 50, 60), roughness=0.25)
    out["norm_trim"] = MaterialSource(name="norm_trim", base_color_rgb=(218, 212, 200), roughness=0.75)
    out["norm_door"] = MaterialSource(name="norm_door", base_color_rgb=(84, 60, 44), roughness=0.7)
    bc_pl, nrm_pl = _make_plinth_texture()
    out["norm_plinth"] = MaterialSource(name="norm_plinth", base_color_bytes=bc_pl, normal_bytes=nrm_pl, roughness=0.88)
    _NORMANDY_MAT_CACHE = out
    return out


def _foundation_skirt_quads(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Outward-CCW 4-wall foundation skirt in right-handed +Y-up glTF."""
    dx = max(0.5, x1 - x0)
    dz = max(0.5, z1 - z0)
    dy = max(0.2, y1 - y0)
    faces = [
        ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0.0, 0.0, -1.0), dx / 2.0),  # Front (-Z)
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0), dx / 2.0),   # Back (+Z)
        ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1.0, 0.0, 0.0), dz / 2.0),  # Left (-X)
        ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1.0, 0.0, 0.0), dz / 2.0),   # Right (+X)
    ]
    pos, nrm, uv, tri = [], [], [], []
    v_rep = dy / 2.0
    for p0, p1, p2, p3, n, u_rep in faces:
        i0 = len(pos)
        pos.extend([p0, p1, p2, p3])
        nrm.extend([n, n, n, n])
        uv.extend([[0.0, v_rep], [u_rep, v_rep], [u_rep, 0.0], [0.0, 0.0]])
        tri.append([i0, i0 + 1, i0 + 2])
        tri.append([i0, i0 + 2, i0 + 3])
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uv, dtype=np.float32),
        np.asarray(tri, dtype=np.uint32),
    )


def _make_plinth_texture(size: int = 256) -> tuple[bytes, bytes]:
    """Dark weathered stone/concrete foundation plinth texture (base color + normal)."""
    rng = np.random.default_rng(7701)
    grain = rng.normal(0.0, 7.5, (size, size))
    y = np.linspace(0, 1, size)[:, None]
    damp = 1.0 - 0.16 * np.exp(-((1.0 - y) / 0.35))  # slightly darker near soil
    base = np.array([112.0, 108.0, 102.0]) * damp[..., None] + grain[..., None]
    nrm = np.zeros((size, size, 3), dtype=np.float32)
    gx = np.gradient(grain, axis=1)
    gy = np.gradient(grain, axis=0)
    nrm[..., 0] = np.clip(128.0 - gx * 4.5, 0, 255)
    nrm[..., 1] = np.clip(128.0 - gy * 4.5, 0, 255)
    nrm[..., 2] = 242.0
    return _png_bytes(np.clip(base, 0, 255).astype(np.uint8)), _png_bytes(nrm.astype(np.uint8))


_SIDEWALK_MAT_CACHE: dict[str, MaterialSource] | None = None


def sidewalk_materials() -> dict[str, MaterialSource]:
    """Cached PBR materials for French sidewalks:
    - `sidewalk_curb_1m`: photorealistic 1024x1024 weathered precast concrete curb & CS2 gutter with crisp darker
      vertical mortar joints every 1.00 m (u = 0/1), plus matching normal and ORM maps
    - `sidewalk_asphalt`: clean uniform fine grey-anthracite sidewalk asphalt (no road tire tracks or painted lines)
    """
    global _SIDEWALK_MAT_CACHE
    if _SIDEWALK_MAT_CACHE is not None:
        return _SIDEWALK_MAT_CACHE

    from PIL import Image

    # 1. Precast concrete curb / CS2 gutter (u = 1.00 m along road -> vertical mortar joint at u near 0 and 1)
    tex_path = Path(__file__).resolve().parents[1] / "data" / "textures" / "sidewalk_concrete_albedo.jpg"
    if tex_path.is_file():
        c_size = 1024
        curb_rgb = np.asarray(
            Image.open(tex_path).convert("RGB").resize((c_size, c_size), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
        # Derive real micro-relief height directly from the concrete photograph's luminance
        lum = 0.299 * curb_rgb[..., 0] + 0.587 * curb_rgb[..., 1] + 0.114 * curb_rgb[..., 2]
        micro_h = (lum - float(lum.mean())) * 0.45
    else:
        c_size = 512
        rng = np.random.default_rng(98302)  # NF P 98-302 fallback
        u0 = np.linspace(0.0, 1.0, c_size, endpoint=False)[None, :]
        v0 = np.linspace(0.0, 1.0, c_size, endpoint=False)[:, None]
        low = np.sin(2 * np.pi * u0 * 2.0 + 0.5) * np.cos(2 * np.pi * v0 * 3.0) * 4.5
        low += np.cos(2 * np.pi * u0 * 5.0 - 1.1) * np.sin(2 * np.pi * v0 * 4.0) * 3.0
        speck = rng.normal(0.0, 6.0, (c_size, c_size))
        curb_rgb = np.array([174.0, 171.0, 165.0]) + low[..., None] + speck[..., None]
        micro_h = speck * 0.25 + low * 0.15

    # 1b. Smooth poured/brushed concrete slab (no 1 m block joints, for closed concrete traffic islands)
    slab_rgb = curb_rgb.copy()
    slab_gx = np.gradient(micro_h, axis=1)
    slab_gy = np.gradient(micro_h, axis=0)
    slab_nrm = np.stack([
        np.clip(128.0 - slab_gx * 4.5, 0, 255),
        np.clip(128.0 - slab_gy * 4.5, 0, 255),
        np.full((c_size, c_size), 240.0),
    ], axis=-1)
    slab_orm = np.stack([
        np.full((c_size, c_size), 245.0),
        np.clip(212.0 - micro_h * 1.4, 180, 245),
        np.zeros((c_size, c_size)),
    ], axis=-1)

    u_c = np.linspace(0.0, 1.0, c_size, endpoint=False)[None, :]
    # Crisp 1.00 m precast block joint along u = 0 / 1 (~1.8 cm mortar groove + subtle chamfer shadow)
    d_joint = np.minimum(u_c, 1.0 - u_c)
    joint_mask = np.broadcast_to(np.clip(1.0 - d_joint / 0.018, 0.0, 1.0), (c_size, c_size))
    chamfer = np.broadcast_to(np.clip(1.0 - d_joint / 0.036, 0.0, 1.0), (c_size, c_size))
    joint_shade = (1.0 - 0.62 * (joint_mask**1.25)) * (1.0 - 0.12 * chamfer)
    curb_rgb = curb_rgb * joint_shade[..., None]
    curb_h = micro_h - joint_mask * 40.0 - chamfer * 6.0
    gx = np.gradient(curb_h, axis=1)
    gy = np.gradient(curb_h, axis=0)
    curb_nrm = np.stack([
        np.clip(128.0 - gx * 5.0, 0, 255),
        np.clip(128.0 - gy * 5.0, 0, 255),
        np.full((c_size, c_size), 238.0),
    ], axis=-1)
    curb_orm = np.stack([
        np.clip(255.0 * (1.0 - 0.50 * joint_mask - 0.08 * chamfer), 0, 255),
        np.clip(212.0 - micro_h * 1.4 + joint_mask * 34.0, 175, 250),
        np.zeros((c_size, c_size)),
    ], axis=-1)

    # 2. Clean fine sidewalk asphalt (uniform fine-grained charcoal-grey bituminous walkway)
    size = 512
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    rng2 = np.random.default_rng(98303)
    fine = rng2.normal(0.0, 5.5, (size, size))
    # Fine light/dark mineral aggregate dots
    agg = np.where(rng2.random((size, size)) < 0.08, rng2.uniform(8.0, 18.0, (size, size)), 0.0)
    agg -= np.where(rng2.random((size, size)) < 0.08, rng2.uniform(6.0, 14.0, (size, size)), 0.0)
    macro = (
        np.sin(2 * np.pi * u * 3.0 + 0.3) * np.sin(2 * np.pi * v * 2.0 + 1.2) * 3.0
        + np.cos(2 * np.pi * u * 1.0 + 2 * np.pi * v * 1.0) * 2.5
    )
    asp_rgb = np.array([82.0, 82.0, 84.0]) + macro[..., None] + fine[..., None] + agg[..., None]
    asp_h = fine * 0.35 + agg * 0.25
    agx = np.gradient(asp_h, axis=1)
    agy = np.gradient(asp_h, axis=0)
    asp_nrm = np.stack([
        np.clip(128.0 - agx * 7.5, 0, 255),
        np.clip(128.0 - agy * 7.5, 0, 255),
        np.full((size, size), 240.0),
    ], axis=-1)
    asp_orm = np.stack([
        np.full((size, size), 245.0),
        np.clip(212.0 + fine * 1.6, 185, 242),
        np.zeros((size, size)),
    ], axis=-1)

    # 3. Natural Normandy lawn grass for landscaped traffic islands (closed sidewalk fill = "grass")
    rng3 = np.random.default_rng(98304)
    g_fine = rng3.normal(0.0, 10.5, (size, size))
    g_blades = rng3.normal(0.0, 6.5, (size, size))
    g_macro = (
        np.sin(2 * np.pi * u * 2.0 + 0.7) * np.cos(2 * np.pi * v * 3.0 - 0.4) * 8.0
        + np.cos(2 * np.pi * u * 5.0 - 2 * np.pi * v * 4.0) * 5.0
    )
    grass_rgb = np.stack([
        74.0 + g_macro * 0.8 + g_fine * 0.75 + g_blades * 0.4,
        104.0 + g_macro * 1.0 + g_fine * 0.95 + g_blades * 0.6,
        52.0 + g_macro * 0.5 + g_fine * 0.55 + g_blades * 0.3,
    ], axis=-1)
    grass_h = g_fine * 0.45 + g_blades * 0.55
    ggx = np.gradient(grass_h, axis=1)
    ggy = np.gradient(grass_h, axis=0)
    grass_nrm = np.stack([
        np.clip(128.0 - ggx * 6.0, 0, 255),
        np.clip(128.0 - ggy * 6.0, 0, 255),
        np.full((size, size), 236.0),
    ], axis=-1)
    grass_orm = np.stack([
        np.clip(236.0 + g_macro * 1.2, 195, 255),
        np.clip(226.0 + g_fine * 0.9, 195, 250),
        np.zeros((size, size)),
    ], axis=-1)

    _SIDEWALK_MAT_CACHE = {
        "sidewalk_curb_1m": MaterialSource(
            name="sidewalk_curb_1m",
            base_color_bytes=_png_bytes(np.clip(curb_rgb, 0, 255).astype(np.uint8)),
            orm_bytes=_png_bytes(curb_orm.astype(np.uint8)),
            normal_bytes=_png_bytes(curb_nrm.astype(np.uint8)),
            roughness=0.82,
        ),
        "sidewalk_asphalt": MaterialSource(
            name="sidewalk_asphalt",
            base_color_bytes=_png_bytes(np.clip(asp_rgb, 0, 255).astype(np.uint8)),
            orm_bytes=_png_bytes(asp_orm.astype(np.uint8)),
            normal_bytes=_png_bytes(asp_nrm.astype(np.uint8)),
            roughness=0.84,
        ),
        "sidewalk_concrete": MaterialSource(
            name="sidewalk_concrete",
            base_color_bytes=_png_bytes(np.clip(slab_rgb, 0, 255).astype(np.uint8)),
            orm_bytes=_png_bytes(slab_orm.astype(np.uint8)),
            normal_bytes=_png_bytes(slab_nrm.astype(np.uint8)),
            roughness=0.84,
        ),
        "sidewalk_grass": MaterialSource(
            name="sidewalk_grass",
            base_color_bytes=_png_bytes(np.clip(grass_rgb, 0, 255).astype(np.uint8)),
            orm_bytes=_png_bytes(grass_orm.astype(np.uint8)),
            normal_bytes=_png_bytes(grass_nrm.astype(np.uint8)),
            roughness=0.90,
        ),
    }
    return _SIDEWALK_MAT_CACHE


_ROAD_MARKING_MAT_CACHE: dict[str, MaterialSource] | None = None


def road_marking_materials() -> dict[str, MaterialSource]:
    """Cached PBR material for weathered white French road markings (STOP bar, yield dashes, crosswalks):
    slightly worn matte off-white thermoplastic paint with realistic asphalt grain peeking through."""
    global _ROAD_MARKING_MAT_CACHE
    if _ROAD_MARKING_MAT_CACHE is not None:
        return _ROAD_MARKING_MAT_CACHE

    size = 256
    rng = np.random.default_rng(74051)
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    # Soft uneven wear patches + subtle tyre-scuff streaks
    wear = (
        np.sin(2 * np.pi * u * 2.0 + 0.4) * np.cos(2 * np.pi * v * 3.0 - 0.7) * 8.0
        + np.cos(2 * np.pi * u * 5.0 - 1.2) * np.sin(2 * np.pi * v * 4.0 + 0.9) * 5.0
    )
    grain = rng.normal(0.0, 6.5, (size, size))
    # Tiny worn pits where dark asphalt aggregate shows slightly through the paint
    pits = np.where(rng.random((size, size)) < 0.09, rng.uniform(-42.0, -16.0, (size, size)), 0.0)
    base = np.array([216.0, 213.0, 206.0])  # realistic weathered off-white (not neon white)
    rgb = base + wear[..., None] + grain[..., None] + pits[..., None]
    h = grain * 0.28 + pits * 0.14
    gx = np.gradient(h, axis=1)
    gy = np.gradient(h, axis=0)
    nrm = np.stack([
        np.clip(128.0 - gx * 6.0, 0, 255),
        np.clip(128.0 - gy * 6.0, 0, 255),
        np.full((size, size), 242.0),
    ], axis=-1)
    orm = np.stack([
        np.clip(248.0 + pits * 0.5, 215, 255),
        np.clip(226.0 - wear * 0.6 + grain * 1.1, 200, 248),  # matte ~0.88 roughness
        np.zeros((size, size)),
    ], axis=-1)
    _ROAD_MARKING_MAT_CACHE = {
        "road_marking_paint": MaterialSource(
            name="road_marking_paint",
            base_color_bytes=_png_bytes(np.clip(rgb, 0, 255).astype(np.uint8)),
            orm_bytes=_png_bytes(orm.astype(np.uint8)),
            normal_bytes=_png_bytes(nrm.astype(np.uint8)),
            roughness=0.88,
        ),
    }
    return _ROAD_MARKING_MAT_CACHE


def pick_normandy_wall_roof(usage: str, wall_mat: str, roof_mat: str, seed: float) -> tuple[str, str]:
    """Pick matching Normandy wall & roof material names from BD TOPO attributes + deterministic variation."""
    u = int(abs(seed * 997.0)) % 100
    if usage == "agricultural":
        w = "norm_wall_stone" if wall_mat == "stone" else "norm_wall_barn"
        r = "norm_roof_slate" if roof_mat == "slate" else "norm_roof_metal"
        return w, r
    if usage == "religious":
        return "norm_wall_stone", "norm_roof_slate"
    if usage == "industrial":
        return "norm_wall_plaster", "norm_roof_metal"
    # Residential / outbuilding
    if wall_mat == "stone":
        w = "norm_wall_stone"
    elif wall_mat == "brick":
        w = "norm_wall_brick"
    elif wall_mat == "wood":
        w = "norm_wall_colombage"
    elif wall_mat in ("concrete", "plaster"):
        w = "norm_wall_plaster"
    else:
        w = ("norm_wall_stone", "norm_wall_plaster", "norm_wall_brick", "norm_wall_colombage")[
            0 if u < 45 else (1 if u < 75 else (2 if u < 90 else 3))
        ]
    if roof_mat == "slate":
        r = "norm_roof_slate"
    elif roof_mat == "tile":
        r = "norm_roof_tile"
    elif roof_mat == "metal":
        r = "norm_roof_metal"
    else:
        r = "norm_roof_slate" if u < 70 else "norm_roof_tile"
    return w, r


def make_simple_gable_mesh(
    eave_ratio: float = 0.65,
    wall_mat: str = "norm_wall_stone",
    roof_mat: str = "norm_roof_slate",
    overhang: float = 0.04,
) -> TexturedMesh:
    """Lightweight unit-box gable-roof Normandy volume (28 triangles, real UVs) scaled to (length, height, width)
    per instance: X in [-0.5, 0.5], Z in [-0.5, 0.5], Y in [0, 1] with eaves at `eave_ratio` and ridge at `1.0`.
    """
    e = float(np.clip(eave_ratio, 0.40, 0.85))
    oh = overhang
    pos: list[list[float]] = []
    nrm: list[list[float]] = []
    uv: list[list[float]] = []
    w_tris: list[list[int]] = []
    r_tris: list[list[int]] = []

    def add_quad(p0, p1, p2, p3, u_rep: float, v_rep: float, target: list[list[int]]) -> None:
        a, b, c, d = [np.asarray(q, dtype=np.float32) for q in (p0, p1, p2, p3)]
        n = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(n)) or 1.0
        n = (n / ln).tolist()
        i0 = len(pos)
        pos.extend([a.tolist(), b.tolist(), c.tolist(), d.tolist()])
        nrm.extend([n, n, n, n])
        uv.extend([[0.0, v_rep], [u_rep, v_rep], [u_rep, 0.0], [0.0, 0.0]])
        target.append([i0, i0 + 1, i0 + 2])
        target.append([i0, i0 + 2, i0 + 3])

    def add_tri(p0, p1, p2, uv0, uv1, uv2, target: list[list[int]]) -> None:
        a, b, c = [np.asarray(q, dtype=np.float32) for q in (p0, p1, p2)]
        n = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(n)) or 1.0
        n = (n / ln).tolist()
        i0 = len(pos)
        pos.extend([a.tolist(), b.tolist(), c.tolist()])
        nrm.extend([n, n, n])
        uv.extend([uv0, uv1, uv2])
        target.append([i0, i0 + 1, i0 + 2])

    # 4 vertical walls (CCW outward in right-handed +Y up glTF)
    # Front (-Z)
    add_quad((0.5, 0, -0.5), (-0.5, 0, -0.5), (-0.5, e, -0.5), (0.5, e, -0.5), 3.0, 2.0, w_tris)
    # Back (+Z)
    add_quad((-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, e, 0.5), (-0.5, e, 0.5), 3.0, 2.0, w_tris)
    # Left (-X)
    add_quad((-0.5, 0, -0.5), (-0.5, 0, 0.5), (-0.5, e, 0.5), (-0.5, e, -0.5), 2.0, 2.0, w_tris)
    # Right (+X)
    add_quad((0.5, 0, 0.5), (0.5, 0, -0.5), (0.5, e, -0.5), (0.5, e, 0.5), 2.0, 2.0, w_tris)
    # 2 gable triangles (-X and +X)
    add_tri((-0.5, e, -0.5), (-0.5, e, 0.5), (-0.5, 1.0, 0.0), [0.0, 1.0], [2.0, 1.0], [1.0, 0.0], w_tris)
    add_tri((0.5, e, 0.5), (0.5, e, -0.5), (0.5, 1.0, 0.0), [0.0, 1.0], [2.0, 1.0], [1.0, 0.0], w_tris)
    # 2 sloped roof planes (with small eave overhang)
    # Front slope (-Z, outward normal +Y/-Z)
    add_quad(
        (0.5 + oh, e - 0.02, -0.5 - oh),
        (-0.5 - oh, e - 0.02, -0.5 - oh),
        (-0.5 - oh, 1.0, 0.0),
        (0.5 + oh, 1.0, 0.0),
        3.5,
        2.0,
        r_tris,
    )
    # Back slope (+Z, outward normal +Y/+Z)
    add_quad(
        (-0.5 - oh, e - 0.02, 0.5 + oh),
        (0.5 + oh, e - 0.02, 0.5 + oh),
        (0.5 + oh, 1.0, 0.0),
        (-0.5 - oh, 1.0, 0.0),
        3.5,
        2.0,
        r_tris,
    )
    # Underground foundation skirt (y in [-SIMPLE_SKIRT_RATIO, 0]) so sloped ground never leaves a gap
    p_tris: list[list[int]] = []
    ys = -SIMPLE_SKIRT_RATIO
    add_quad((0.49, ys, -0.49), (-0.49, ys, -0.49), (-0.49, 0.01, -0.49), (0.49, 0.01, -0.49), 3.0, 1.0, p_tris)
    add_quad((-0.49, ys, 0.49), (0.49, ys, 0.49), (0.49, 0.01, 0.49), (-0.49, 0.01, 0.49), 3.0, 1.0, p_tris)
    add_quad((-0.49, ys, -0.49), (-0.49, ys, 0.49), (-0.49, 0.01, 0.49), (-0.49, 0.01, -0.49), 2.0, 1.0, p_tris)
    add_quad((0.49, ys, 0.49), (0.49, ys, -0.49), (0.49, 0.01, -0.49), (0.49, 0.01, 0.49), 2.0, 1.0, p_tris)
    return TexturedMesh(
        positions=np.asarray(pos, dtype=np.float32),
        normals=np.asarray(nrm, dtype=np.float32),
        uvs=np.asarray(uv, dtype=np.float32),
        primitives={
            wall_mat: np.asarray(w_tris, dtype=np.uint32),
            roof_mat: np.asarray(r_tris, dtype=np.uint32),
            "norm_plinth": np.asarray(p_tris, dtype=np.uint32),
        },
    )


# --- Library discovery, catalog.toml parsing & matching --------------------------------------------------------------


def bundled_normandy_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "buildings" / "normandie"


def user_library_dirs(stage=None, extra_dir: str = "") -> list[Path]:
    """Candidate building library folders in priority order (highest priority first)."""
    dirs: list[Path] = []
    if extra_dir:
        p = Path(extra_dir).expanduser()
        if p.is_dir():
            dirs.append(p)
    if stage is not None:
        st_path = getattr(stage, "path", None) or getattr(stage, "file", None)
        if st_path is not None:
            proj_lib = Path(st_path).parent.parent / "library" / "buildings"
            if proj_lib.is_dir():
                dirs.append(proj_lib)
    for candidate in (
        paths.work_dir() / "library" / "buildings",
        Path.home() / "Documents" / paths.APP_NAME / "library" / "buildings",
    ):
        if candidate.is_dir():
            dirs.append(candidate)
    bundled = bundled_normandy_dir()
    if bundled.is_dir():
        dirs.append(bundled)
    # deduplicate preserving order
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        rp = d.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(d)
    return out


def _infer_usage_from_name(stem: str) -> tuple[str, ...]:
    s = stem.lower()
    if any(k in s for k in ("eglise", "chapelle", "church", "clocher")):
        return ("religious",)
    if any(k in s for k in ("hangar", "grange", "barn", "ferme", "etable", "stabulation")):
        return ("agricultural",)
    if any(k in s for k in ("garage", "abri", "remise", "annexe", "cabanon", "shed")):
        return ("outbuilding",)
    if any(k in s for k in ("usine", "entrepot", "atelier", "commerce", "mairie")):
        return ("industrial",)
    return ("residential",)


def _infer_floors_from_name(stem: str) -> int | None:
    s = stem.lower()
    if any(k in s for k in ("rdc2", "r2", "r+2", "3etages")):
        return 3
    if any(k in s for k in ("rdc1", "r1", "r+1", "etage")):
        return 2
    if any(k in s for k in ("rdc", "longere", "plain_pied")):
        return 1
    return None


def _load_catalog_dir(folder: Path, user_owned: bool = False) -> list[BuildingEntry]:
    entries: list[BuildingEntry] = []
    seen_files: set[Path] = set()
    cat_path = folder / "catalog.toml"
    if cat_path.is_file():
        data = tomllib.loads(cat_path.read_text(encoding="utf-8"))
        for row in data.get("building") or ():
            bid = _clean_id(str(row.get("id") or Path(row["file"]).stem))
            fp = (folder / str(row["file"])).resolve()
            if not fp.is_file():
                continue
            seen_files.add(fp)
            lod_fp = None
            if row.get("lod_file"):
                cand = (folder / str(row["lod_file"])).resolve()
                if cand.is_file():
                    lod_fp = cand
                    seen_files.add(cand)
            else:
                auto_lod = fp.with_name(fp.stem + "_low.glb")
                if auto_lod.is_file():
                    lod_fp = auto_lod.resolve()
                    seen_files.add(lod_fp)
            usage_raw = row.get("usage", ["residential"])
            usage = tuple(usage_raw) if isinstance(usage_raw, list) else (str(usage_raw),)
            style_raw = row.get("style", [])
            style = tuple(style_raw) if isinstance(style_raw, list) else (str(style_raw),)
            sr = row.get("scale_range", [0.72, 1.38])
            entries.append(
                BuildingEntry(
                    id=bid,
                    file=fp,
                    label=str(row.get("label") or bid.replace("_", " ").capitalize()),
                    lod_file=lod_fp,
                    usage=usage,
                    floors=int(row["floors"]) if row.get("floors") is not None else None,
                    front=str(row.get("front") or "-Y"),
                    style=style,
                    scale_range=(float(sr[0]), float(sr[1])),
                    always_detailed=bool(row.get("always_detailed", False)),
                    user_owned=user_owned,
                )
            )
    # Auto-discover loose .glb files not listed in catalog.toml (ignoring *_low.glb companions)
    for fp in sorted(folder.glob("*.glb")):
        rp = fp.resolve()
        if rp in seen_files or fp.stem.endswith("_low"):
            continue
        lod_cand = fp.with_name(fp.stem + "_low.glb")
        entries.append(
            BuildingEntry(
                id=_clean_id(fp.stem),
                file=rp,
                label=fp.stem.replace("_", " ").capitalize(),
                lod_file=lod_cand.resolve() if lod_cand.is_file() else None,
                usage=_infer_usage_from_name(fp.stem),
                floors=_infer_floors_from_name(fp.stem),
                user_owned=user_owned,
            )
        )
    return entries


class BuildingLibrary:
    """Loaded catalog of custom `.glb` buildings with nearest-match scoring by `(usage, floors, size, style)`."""

    def __init__(self, entries: list[BuildingEntry]) -> None:
        self.by_id: dict[str, BuildingEntry] = {}
        for e in entries:
            if e.id not in self.by_id:
                self.by_id[e.id] = e
        self.entries: list[BuildingEntry] = list(self.by_id.values())

    @classmethod
    def discover(cls, stage=None, extra_dir: str = "") -> BuildingLibrary:
        bundled = bundled_normandy_dir().resolve()
        all_entries: list[BuildingEntry] = []
        for d in user_library_dirs(stage, extra_dir):
            all_entries.extend(_load_catalog_dir(d, user_owned=(d.resolve() != bundled)))
        return cls(all_entries)

    def __bool__(self) -> bool:
        return bool(self.entries)

    def catalog_summary(self) -> list[dict]:
        """Lightweight metadata list for the GUI picker."""
        return [
            {
                "id": e.id,
                "label": e.label or e.id,
                "usage": list(e.usage),
                "floors": e.floors,
                "has_lod": e.lod_file is not None,
                "always_detailed": e.always_detailed,
            }
            for e in self.entries
        ]

    def match(
        self,
        usage: str,
        floors: int,
        length: float,
        width: float,
        height: float,
        wall_mat: str = "",
        roof_mat: str = "",
        rng: np.random.Generator | None = None,
        prefer_lod: bool = False,
    ) -> tuple[BuildingEntry, tuple[float, float, float]] | None:
        """Pick the best `.glb` model for a building footprint + LiDAR height.

        Returns `(entry, (sx, sy, sz))` where `sx, sy, sz` are the scale factors to apply to the model in IR frame
        (X = length, Y = height, Z = width), or `None` if no model fits within its `scale_range`.
        """
        if not self.entries:
            return None
        scored: list[tuple[float, BuildingEntry, tuple[float, float, float]]] = []
        for e in self.entries:
            # Usage match filter: religious only matches religious; agricultural prefers agricultural
            if usage == "religious" and "religious" not in e.usage:
                continue
            if usage != "religious" and "religious" in e.usage and len(e.usage) == 1:
                continue
            m = e.mesh()
            sx = length / m.length
            sz = width / m.width
            sy = height / m.height
            lo, hi = e.scale_range
            if not (lo <= sx <= hi and lo <= sz <= hi and lo * 0.85 <= sy <= hi * 1.15):
                continue
            # Also reject extreme distortion between X and Z scaling
            if max(sx / sz, sz / sx) > 1.55:
                continue
            cost = 0.0
            if usage not in e.usage:
                # allow residential <-> outbuilding / agricultural fallback with penalty
                cost += 2.5 if usage in ("agricultural", "industrial") else 1.4
            if e.floors is not None:
                cost += 1.8 * abs(int(e.floors) - int(floors))
            cost += abs(np.log(sx)) + abs(np.log(sz)) + 0.8 * abs(np.log(sy))
            cost += 0.7 * abs(np.log(sx / sz))
            if wall_mat and e.style and wall_mat in e.style:
                cost -= 0.35
            if roof_mat and e.style and roof_mat in e.style:
                cost -= 0.25
            if e.user_owned:
                cost -= 0.50
            if prefer_lod and e.lod_file is not None:
                cost -= 0.40
            scored.append((cost, e, (round(sx, 4), round(sy, 4), round(sz, 4))))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0])
        best_cost = scored[0][0]
        # Deterministic variety among near-tied models (within 0.35 score of the best)
        pool = [item for item in scored if item[0] <= best_cost + 0.35]
        pick = pool[int(rng.integers(len(pool)))] if (rng is not None and len(pool) > 1) else pool[0]
        return pick[1], pick[2]
