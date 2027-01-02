"""Generate the bundled Normandy starter `.glb` building pack (with embedded PNG textures + `catalog.toml`).

Run `python -m acr_map_generator.export.normandy_starter` to regenerate `assets/buildings/normandie/`.
Each `.glb` uses standard Blender glTF 2.0 conventions (+Y up, metres, front facing `+Z` = Blender `-Y` Numpad 1) so
users can open any starter house directly in Blender as a scale/orientation reference for their own 20-30 models.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .building_library import bundled_normandy_dir, normandy_materials


class _MeshBuilder:
    """Minimal multi-material glTF 2.0 mesh builder (Y-up, metres, front = +Z = Blender -Y)."""

    def __init__(self) -> None:
        self.pos: list[list[float]] = []
        self.nrm: list[list[float]] = []
        self.uv: list[list[float]] = []
        self.tris: dict[str, list[list[int]]] = {}

    def quad(self, p0, p1, p2, p3, mat: str, u_scale: float = 0.25, v_scale: float = 0.25) -> None:
        a, b, c, d = [np.asarray(q, dtype=np.float32) for q in (p0, p1, p2, p3)]
        n = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(n)) or 1.0
        n = (n / ln).tolist()
        u_len = float(np.linalg.norm(b - a)) * u_scale
        v_len = float(np.linalg.norm(d - a)) * v_scale
        i0 = len(self.pos)
        self.pos.extend([a.tolist(), b.tolist(), c.tolist(), d.tolist()])
        self.nrm.extend([n, n, n, n])
        self.uv.extend([[0.0, v_len], [u_len, v_len], [u_len, 0.0], [0.0, 0.0]])
        t = self.tris.setdefault(mat, [])
        t.append([i0, i0 + 1, i0 + 2])
        t.append([i0, i0 + 2, i0 + 3])

    def tri(self, p0, p1, p2, mat: str, u_scale: float = 0.25, v_scale: float = 0.25) -> None:
        a, b, c = [np.asarray(q, dtype=np.float32) for q in (p0, p1, p2)]
        n = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(n)) or 1.0
        n = (n / ln).tolist()
        u_len = float(np.linalg.norm(b - a)) * u_scale
        v_len = float(np.linalg.norm(c - 0.5 * (a + b))) * v_scale
        i0 = len(self.pos)
        self.pos.extend([a.tolist(), b.tolist(), c.tolist()])
        self.nrm.extend([n, n, n])
        self.uv.extend([[0.0, v_len], [u_len, v_len], [0.5 * u_len, 0.0]])
        self.tris.setdefault(mat, []).append([i0, i0 + 1, i0 + 2])

    def box(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
        mat: str,
        top: bool = True,
        u_scale: float = 0.25,
        v_scale: float = 0.25,
    ) -> None:
        # Front (+Z), Back (-Z), Right (+X), Left (-X), Top (+Y)
        self.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), mat, u_scale, v_scale)
        self.quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), mat, u_scale, v_scale)
        self.quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), mat, u_scale, v_scale)
        self.quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), mat, u_scale, v_scale)
        if top:
            self.quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), mat, u_scale, v_scale)

    def gable_body(
        self,
        length: float,
        width: float,
        eave_h: float,
        ridge_h: float,
        wall_mat: str,
        roof_mat: str,
        oh_x: float = 0.25,
        oh_z: float = 0.35,
        cx: float = 0.0,
        cz: float = 0.0,
        y_base: float = 0.0,
    ) -> None:
        hx, hz = length / 2.0, width / 2.0
        x0, x1 = cx - hx, cx + hx
        z0, z1 = cz - hz, cz + hz
        ye, yr = y_base + eave_h, y_base + ridge_h
        # 4 main walls
        self.box(x0, x1, y_base, ye, z0, z1, wall_mat, top=False)
        # 2 gable triangles (+X and -X)
        self.tri((x1, ye, z1), (x1, ye, z0), (x1, yr, cz), wall_mat)
        self.tri((x0, ye, z0), (x0, ye, z1), (x0, yr, cz), wall_mat)
        # 2 sloped roof planes with eave overhang
        rx0, rx1 = x0 - oh_x, x1 + oh_x
        rz0, rz1 = z0 - oh_z, z1 + oh_z
        drop = oh_z * (ridge_h - eave_h) / max(hz, 0.5)
        self.quad((rx0, ye - drop, rz1), (rx1, ye - drop, rz1), (rx1, yr, cz), (rx0, yr, cz), roof_mat, 0.35, 0.35)
        self.quad((rx1, ye - drop, rz0), (rx0, ye - drop, rz0), (rx0, yr, cz), (rx1, yr, cz), roof_mat, 0.35, 0.35)
        # Under-eave soffit strip so underside of overhang looks closed
        self.quad((rx0, ye - drop, rz1), (rx0, ye - drop, z1), (rx1, ye - drop, z1), (rx1, ye - drop, rz1), "norm_trim")
        self.quad((rx1, ye - drop, rz0), (rx1, ye - drop, z0), (rx0, ye - drop, z0), (rx0, ye - drop, rz0), "norm_trim")

    def add_window(
        self,
        cx: float,
        cy: float,
        z_wall: float,
        side: int,
        w: float = 1.05,
        h: float = 1.45,
        trim: bool = True,
    ) -> None:
        """Add recessed-look window + pale stone frame on front (+1 -> +Z) or back (-1 -> -Z) wall."""
        d = 0.04 * side
        if trim:
            pad = 0.10
            z_t = z_wall + 0.02 * side
            if side > 0:
                self.quad((cx - w / 2 - pad, cy - h / 2 - pad, z_t), (cx + w / 2 + pad, cy - h / 2 - pad, z_t),
                          (cx + w / 2 + pad, cy + h / 2 + pad, z_t), (cx - w / 2 - pad, cy + h / 2 + pad, z_t), "norm_trim")
            else:
                self.quad((cx + w / 2 + pad, cy - h / 2 - pad, z_t), (cx - w / 2 - pad, cy - h / 2 - pad, z_t),
                          (cx - w / 2 - pad, cy + h / 2 + pad, z_t), (cx + w / 2 + pad, cy + h / 2 + pad, z_t), "norm_trim")
        z_g = z_wall + d
        if side > 0:
            self.quad((cx - w / 2, cy - h / 2, z_g), (cx + w / 2, cy - h / 2, z_g),
                      (cx + w / 2, cy + h / 2, z_g), (cx - w / 2, cy + h / 2, z_g), "norm_window")
        else:
            self.quad((cx + w / 2, cy - h / 2, z_g), (cx - w / 2, cy - h / 2, z_g),
                      (cx - w / 2, cy + h / 2, z_g), (cx + w / 2, cy + h / 2, z_g), "norm_window")

    def add_door(self, cx: float, z_wall: float, side: int = 1, w: float = 1.15, h: float = 2.15) -> None:
        z_t = z_wall + 0.025 * side
        z_d = z_wall + 0.045 * side
        pad = 0.12
        if side > 0:
            self.quad((cx - w / 2 - pad, 0.0, z_t), (cx + w / 2 + pad, 0.0, z_t),
                      (cx + w / 2 + pad, h + pad, z_t), (cx - w / 2 - pad, h + pad, z_t), "norm_trim")
            self.quad((cx - w / 2, 0.0, z_d), (cx + w / 2, 0.0, z_d),
                      (cx + w / 2, h, z_d), (cx - w / 2, h, z_d), "norm_door")
        else:
            self.quad((cx + w / 2 + pad, 0.0, z_t), (cx - w / 2 - pad, 0.0, z_t),
                      (cx - w / 2 - pad, h + pad, z_t), (cx + w / 2 + pad, h + pad, z_t), "norm_trim")
            self.quad((cx + w / 2, 0.0, z_d), (cx - w / 2, 0.0, z_d),
                      (cx - w / 2, h, z_d), (cx + w / 2, h, z_d), "norm_door")

    def add_chimney(self, cx: float, cz: float, y0: float, y1: float, mat: str = "norm_wall_brick") -> None:
        self.box(cx - 0.35, cx + 0.35, y0, y1, cz - 0.35, cz + 0.35, mat)
        self.box(cx - 0.42, cx + 0.42, y1, y1 + 0.12, cz - 0.42, cz + 0.42, "norm_trim")

    def write_glb(self, path: Path, mesh_name: str) -> None:
        """Write a self-contained binary glTF 2.0 `.glb` with packed PNG BaseColor & Normal textures."""
        mats_lib = normandy_materials()
        pos = np.asarray(self.pos, dtype=np.float32)
        nrm = np.asarray(self.nrm, dtype=np.float32)
        uv = np.asarray(self.uv, dtype=np.float32)

        blobs: list[bytes] = []
        views: list[dict] = []
        accessors: list[dict] = []
        images: list[dict] = []
        textures: list[dict] = []
        materials: list[dict] = []
        offset = 0

        def add_blob(raw: bytes, target: int | None = None) -> int:
            nonlocal offset
            pad = (-len(raw)) % 4
            bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
            if target is not None:
                bv["target"] = target
            views.append(bv)
            blobs.append(raw + b"\0" * pad)
            offset += len(raw) + pad
            return len(views) - 1

        def add_acc(arr: np.ndarray, target: int, acc: dict) -> int:
            bv = add_blob(arr.tobytes(), target)
            accessors.append({"bufferView": bv, **acc})
            return len(accessors) - 1

        def add_png(png_bytes: bytes) -> int:
            bv = add_blob(png_bytes)
            images.append({"bufferView": bv, "mimeType": "image/png"})
            textures.append({"source": len(images) - 1})
            return len(textures) - 1

        a_pos = add_acc(
            pos,
            34962,
            {
                "componentType": 5126,
                "count": len(pos),
                "type": "VEC3",
                "min": pos.min(axis=0).tolist(),
                "max": pos.max(axis=0).tolist(),
            },
        )
        a_nrm = add_acc(nrm, 34962, {"componentType": 5126, "count": len(pos), "type": "VEC3"})
        a_uv = add_acc(uv, 34962, {"componentType": 5126, "count": len(pos), "type": "VEC2"})
        attrs = {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv}

        prims = []
        for mat_name, tri_list in self.tris.items():
            idx = np.asarray(tri_list, dtype=np.uint32).ravel()
            a_idx = add_acc(
                idx,
                34963,
                {
                    "componentType": 5125,
                    "count": len(idx),
                    "type": "SCALAR",
                    "min": [int(idx.min())],
                    "max": [int(idx.max())],
                },
            )
            msrc = mats_lib[mat_name]
            pbr: dict = {"metallicFactor": msrc.metallic, "roughnessFactor": msrc.roughness}
            if msrc.base_color_bytes is not None:
                pbr["baseColorTexture"] = {"index": add_png(msrc.base_color_bytes)}
            else:
                r, g, b = msrc.base_color_rgb
                pbr["baseColorFactor"] = [round((r / 255) ** 2.2, 4), round((g / 255) ** 2.2, 4), round((b / 255) ** 2.2, 4), 1.0]
            mat_json: dict = {"name": mat_name, "pbrMetallicRoughness": pbr}
            if msrc.normal_bytes is not None:
                mat_json["normalTexture"] = {"index": add_png(msrc.normal_bytes)}
            materials.append(mat_json)
            prims.append({"attributes": dict(attrs), "indices": a_idx, "material": len(materials) - 1, "mode": 4})

        gltf = {
            "asset": {"version": "2.0", "generator": "acr-map-generator normandy-starter"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": mesh_name, "mesh": 0}],
            "meshes": [{"name": mesh_name, "primitives": prims}],
            "materials": materials,
            "textures": textures,
            "images": images,
            "buffers": [{"byteLength": offset}],
            "bufferViews": views,
            "accessors": accessors,
        }
        js = json.dumps(gltf, separators=(",", ":")).encode()
        js += b" " * ((-len(js)) % 4)
        bin_ = b"".join(blobs)
        total = 12 + 8 + len(js) + 8 + len(bin_)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js)
            f.write(struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)


def _build_longere_pierre_rdc() -> _MeshBuilder:
    m = _MeshBuilder()
    L, W, ye, yr = 14.0, 6.8, 3.2, 6.2
    m.gable_body(L, W, ye, yr, "norm_wall_stone", "norm_roof_slate")
    m.add_door(-1.5, W / 2, 1)
    for x in (-4.8, 1.5, 4.5):
        m.add_window(x, 1.65, W / 2, 1)
        m.add_window(x, 1.65, -W / 2, -1)
    m.add_chimney(-5.6, 0.0, ye, yr + 1.1, "norm_wall_stone")
    m.add_chimney(5.6, 0.0, ye, yr + 1.1, "norm_wall_brick")
    return m


def _build_maison_normande_pierre_r1() -> _MeshBuilder:
    m = _MeshBuilder()
    L, W, ye, yr = 11.5, 7.5, 5.6, 8.8
    m.gable_body(L, W, ye, yr, "norm_wall_stone", "norm_roof_slate")
    m.add_door(0.0, W / 2, 1)
    for x in (-3.6, 3.6):
        m.add_window(x, 1.65, W / 2, 1)
        m.add_window(x, 1.65, -W / 2, -1)
    for x in (-3.6, 0.0, 3.6):
        m.add_window(x, 4.25, W / 2, 1, w=1.0, h=1.35)
        m.add_window(x, 4.25, -W / 2, -1, w=1.0, h=1.35)
    m.add_chimney(-4.6, 0.0, ye, yr + 1.2, "norm_wall_brick")
    m.add_chimney(4.6, 0.0, ye, yr + 1.2, "norm_wall_brick")
    return m


def _build_maison_colombages_r1() -> _MeshBuilder:
    m = _MeshBuilder()
    L, W, ye, yr = 10.5, 6.8, 5.5, 8.6
    # Stone plinth + half-timbered upper
    m.box(-L / 2, L / 2, 0.0, 0.7, -W / 2, W / 2, "norm_wall_stone", top=False)
    m.gable_body(L, W, ye - 0.7, yr - 0.7, "norm_wall_colombage", "norm_roof_tile", y_base=0.7)
    m.add_door(-1.2, W / 2, 1)
    for x in (-3.4, 2.2):
        m.add_window(x, 1.75, W / 2, 1, trim=False)
        m.add_window(x, 1.75, -W / 2, -1, trim=False)
    for x in (-3.4, 0.0, 3.4):
        m.add_window(x, 4.2, W / 2, 1, w=0.95, h=1.3, trim=False)
        m.add_window(x, 4.2, -W / 2, -1, w=0.95, h=1.3, trim=False)
    m.add_chimney(3.8, 0.0, ye, yr + 1.1, "norm_wall_brick")
    return m


def _build_maison_plaster_r2() -> _MeshBuilder:
    m = _MeshBuilder()
    L, W, ye, yr = 12.0, 8.2, 8.0, 11.2
    m.gable_body(L, W, ye, yr, "norm_wall_plaster", "norm_roof_slate")
    m.add_door(0.0, W / 2, 1)
    for x in (-3.8, 3.8):
        m.add_window(x, 1.65, W / 2, 1)
        m.add_window(x, 1.65, -W / 2, -1)
    for fy in (4.2, 6.6):
        for x in (-3.8, 0.0, 3.8):
            m.add_window(x, fy, W / 2, 1, w=1.0, h=1.3)
            m.add_window(x, fy, -W / 2, -1, w=1.0, h=1.3)
    m.add_chimney(-4.8, 0.0, ye, yr + 1.1, "norm_wall_brick")
    return m


def _build_hangar_agricole() -> _MeshBuilder:
    m = _MeshBuilder()
    L, W, ye, yr = 18.0, 10.5, 4.5, 6.8
    m.gable_body(L, W, ye, yr, "norm_wall_barn", "norm_roof_metal", oh_x=0.2, oh_z=0.45)
    # Wide sliding barn door on front façade
    m.add_door(0.0, W / 2, 1, w=4.4, h=3.6)
    return m


def _build_grange_annexe() -> _MeshBuilder:
    m = _MeshBuilder()
    L, W, ye, yr = 6.8, 4.6, 2.8, 4.6
    m.gable_body(L, W, ye, yr, "norm_wall_stone", "norm_roof_slate")
    m.add_door(-1.2, W / 2, 1, w=2.2, h=2.3)
    m.add_window(1.8, 1.6, W / 2, 1, w=0.9, h=1.0)
    return m


def _build_eglise_rurale() -> _MeshBuilder:
    m = _MeshBuilder()
    # Nave
    L, W, ye, yr = 18.0, 9.0, 6.5, 11.2
    m.gable_body(L, W, ye, yr, "norm_wall_stone", "norm_roof_slate")
    # Tall gothic-ish nave windows
    for x in (-4.5, 0.0, 4.5):
        m.add_window(x, 3.6, W / 2, 1, w=1.0, h=2.8)
        m.add_window(x, 3.6, -W / 2, -1, w=1.0, h=2.8)
    # Square bell tower at -X end + slate spire
    tx0, tx1, tz0, tz1 = -L / 2 - 1.0, -L / 2 + 3.4, -2.2, 2.2
    ty_top = 14.5
    m.box(tx0, tx1, 0.0, ty_top, tz0, tz1, "norm_wall_stone", top=True)
    # Spire pyramid
    tcx, tcz = 0.5 * (tx0 + tx1), 0.5 * (tz0 + tz1)
    apex = (tcx, ty_top + 7.5, tcz)
    m.tri((tx0 - 0.15, ty_top, tz1 + 0.15), (tx1 + 0.15, ty_top, tz1 + 0.15), apex, "norm_roof_slate")
    m.tri((tx1 + 0.15, ty_top, tz1 + 0.15), (tx1 + 0.15, ty_top, tz0 - 0.15), apex, "norm_roof_slate")
    m.tri((tx1 + 0.15, ty_top, tz0 - 0.15), (tx0 - 0.15, ty_top, tz0 - 0.15), apex, "norm_roof_slate")
    m.tri((tx0 - 0.15, ty_top, tz0 - 0.15), (tx0 - 0.15, ty_top, tz1 + 0.15), apex, "norm_roof_slate")
    # Main entrance portal
    m.add_door(0.0, W / 2, 1, w=1.8, h=3.0)
    return m


CATALOG_TOML = """# Pack de démarrage Normandie — bibliothèque de bâtiments .glb
#
# Pour utiliser vos propres modèles Blender (20-30 maisons normandes, corps de ferme, églises...) :
#   1. Créez le dossier : Documents\\ACR Map Generator\\library\\buildings\\
#      (ou <votre_projet>\\library\\buildings\\ pour une spéciale précise)
#   2. Exportez depuis Blender en glTF Binary (.glb) avec textures empaquetées (BaseColor + Normal/ORM optionnels)
#      - Orientation : façade avant tournée vers -Y dans Blender (vue Numpad 1)
#      - Origine : base du bâtiment à Z = 0, échelle réelle en mètres
#   3. Copiez un catalog.toml (ou laissez les .glb en détection automatique).
#      Un id identique à celui ci-dessous remplace automatiquement le modèle de démarrage.

[[building]]
id = "longere_pierre_rdc"
label = "Longère normande pierre (RDC)"
file = "longere_pierre_rdc.glb"
usage = ["residential"]
floors = 1
front = "-Y"
style = ["stone", "slate"]
scale_range = [0.68, 1.45]

[[building]]
id = "maison_normande_pierre_r1"
label = "Maison normande pierre (RDC+1)"
file = "maison_normande_pierre_r1.glb"
usage = ["residential"]
floors = 2
front = "-Y"
style = ["stone", "brick", "slate"]
scale_range = [0.68, 1.45]

[[building]]
id = "maison_colombages_r1"
label = "Maison colombages (RDC+1)"
file = "maison_colombages_r1.glb"
usage = ["residential"]
floors = 2
front = "-Y"
style = ["wood", "plaster", "tile"]
scale_range = [0.68, 1.45]

[[building]]
id = "maison_bourg_r2"
label = "Maison de bourg (RDC+2)"
file = "maison_bourg_r2.glb"
usage = ["residential", "industrial"]
floors = 3
front = "-Y"
style = ["plaster", "stone", "slate"]
scale_range = [0.68, 1.45]

[[building]]
id = "hangar_agricole"
label = "Hangar agricole bois/tôle"
file = "hangar_agricole.glb"
usage = ["agricultural", "industrial"]
floors = 1
front = "-Y"
style = ["wood", "metal"]
scale_range = [0.60, 1.65]

[[building]]
id = "grange_annexe"
label = "Grange / Annexe pierre (RDC)"
file = "grange_annexe.glb"
usage = ["outbuilding", "agricultural"]
floors = 1
front = "-Y"
style = ["stone", "slate"]
scale_range = [0.60, 1.55]

[[building]]
id = "eglise_rurale"
label = "Église rurale normande"
file = "eglise_rurale.glb"
usage = ["religious"]
floors = 2
front = "-Y"
style = ["stone", "slate"]
scale_range = [0.65, 1.65]
always_detailed = true
"""


def generate_normandy_starter_pack(out_dir: Path | None = None) -> Path:
    """Write the 7 starter Normandy `.glb` files and `catalog.toml` into `out_dir`."""
    dst = out_dir or bundled_normandy_dir()
    dst.mkdir(parents=True, exist_ok=True)
    builders = {
        "longere_pierre_rdc": _build_longere_pierre_rdc,
        "maison_normande_pierre_r1": _build_maison_normande_pierre_r1,
        "maison_colombages_r1": _build_maison_colombages_r1,
        "maison_bourg_r2": _build_maison_plaster_r2,
        "hangar_agricole": _build_hangar_agricole,
        "grange_annexe": _build_grange_annexe,
        "eglise_rurale": _build_eglise_rurale,
    }
    for name, fn in builders.items():
        fn().write_glb(dst / f"{name}.glb", name)
    (dst / "catalog.toml").write_text(CATALOG_TOML, encoding="utf-8")
    return dst


if __name__ == "__main__":
    p = generate_normandy_starter_pack()
    print(f"Generated Normandy starter pack in {p}")
