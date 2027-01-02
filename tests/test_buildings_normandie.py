"""Tests for Normandy buildings: IGN BD TOPO footprints, LiDAR HD floor classification, .glb library loader,
automatic BC1/BC5 .dds cooking, near/far Option 2 matching, building overrides, and free custom_building placement."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acr_map_generator.core import rally as rally_mod
from acr_map_generator.core.stage import SceneryConfig, read_scenery, set_scenery
from acr_map_generator.export.building_library import (
    BuildingLibrary,
    CustomMaterialBank,
    bundled_normandy_dir,
    make_simple_gable_mesh,
)
from acr_map_generator.export.dds import write_bc5_dds
from acr_map_generator.export.gltf import TexturedMesh, write_glb_meshes
from acr_map_generator.export.scenery import build_objects, place
from acr_map_generator.process.scenery import (
    EdgeDistance,
    _BdTopoSampler,
    bdtopo_rectangles,
    classify_floors,
    obb_from_ring,
    points_in_ring,
)
from acr_map_generator.sources.buildings import (
    classify_roof_material,
    classify_usage,
    classify_wall_material,
    fetch_buildings,
)
from acr_map_generator.sources.buildings.france_ign import parse_features


def _rect_ring(cx: float, cy: float, length: float, width: float, angle: float = 0.0) -> np.ndarray:
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]])
    c = np.array([cx, cy])
    pts = [c + su * u * length / 2 + sv * v * width / 2 for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    return np.asarray(pts, dtype=float)


def test_bdtopo_attribute_classification():
    assert classify_usage("Résidentiel", None, "Indifférenciée", 90.0, 6.0) == ("residential", False)
    assert classify_usage("Agricole", None, None, 180.0, 5.5) == ("agricultural", False)
    assert classify_usage("Religieux", None, "Eglise", 200.0, 14.0) == ("religious", True)
    assert classify_usage("Annexe", None, None, 22.0, 3.0) == ("outbuilding", False)
    assert classify_usage("Indifférencié", None, None, 18.0, 3.2) == ("outbuilding", False)
    assert classify_usage("Résidentiel", None, "Château", 350.0, 11.0) == ("residential", True)

    assert classify_wall_material("PIERRES") == "stone"
    assert classify_wall_material("BRIQUES") == "brick"
    assert classify_wall_material("BOIS") == "wood"
    assert classify_wall_material("AGGLOMERE") == "concrete"
    assert classify_roof_material("ARDOISES") == "slate"
    assert classify_roof_material("TUILES") == "tile"
    assert classify_roof_material("ZINC ALUMINIUM") == "metal"


def test_bdtopo_parse_and_cache(tmp_path: Path):
    raw_feat = {
        "id": "batiment.1",
        "properties": {
            "cleabs": "BATIMENT0001",
            "usage_1": "Résidentiel",
            "nature": "Indifférenciée",
            "hauteur": 7.4,
            "nombre_d_etages": 2,
            "materiaux_des_murs": "PIERRES",
            "materiaux_de_la_toiture": "ARDOISES",
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [437000.0, 6869000.0],
                [437012.0, 6869000.0],
                [437012.0, 6869007.0],
                [437000.0, 6869007.0],
                [437000.0, 6869000.0],
            ]],
        },
    }
    parsed = parse_features([raw_feat, raw_feat], target_crs="EPSG:2154")
    assert len(parsed) == 1  # deduplicated by cleabs
    b = parsed[0]
    assert b["usage"] == "residential"
    assert b["wall_mat"] == "stone"
    assert b["roof_mat"] == "slate"
    assert b["bdtopo_floors"] == 2
    assert abs(b["area_m2"] - 84.0) < 0.2

    calls = {"n": 0}

    def fake_fetcher(_box):
        calls["n"] += 1
        return [raw_feat]

    area = SimpleNamespace(country="FR", crs="EPSG:2154", bbox=(436900, 6868900, 437100, 6869100))
    line = np.array([[436980.0, 6869000.0], [437020.0, 6869000.0]])
    first = fetch_buildings(area, line, band=120.0, cache_root=tmp_path, fetcher=fake_fetcher)
    assert len(first) == 1
    assert calls["n"] >= 1
    n_after_first = calls["n"]
    # Second call must hit cache with 0 fetcher calls
    second = fetch_buildings(area, line, band=120.0, cache_root=tmp_path, fetcher=fake_fetcher)
    assert len(second) == 1
    assert calls["n"] == n_after_first


def test_lidar_floor_classification_and_sampler():
    assert classify_floors(3.1, 5.8, usage="residential") == 1  # RDC
    assert classify_floors(5.4, 8.5, usage="residential") == 2  # RDC+1
    assert classify_floors(8.1, 11.2, usage="residential") == 3  # RDC+2+
    assert classify_floors(5.0, 7.0, usage="agricultural") == 1  # tall single-bay hangar
    assert classify_floors(None, None, bdtopo_floors=2, usage="residential") == 2

    # Simple rectangular house -> stays 1 rectangle (no artificial splitting!)
    ring = _rect_ring(100.0, 20.0, 14.0, 7.0, angle=0.2)
    c, L, W, ang, fill = obb_from_ring(ring)
    assert abs(L - 14.0) < 0.1 and abs(W - 7.0) < 0.1 and fill > 0.98
    assert len(bdtopo_rectangles(ring)) == 1

    # Strongly L-shaped farmhouse -> splits into multiple wings
    l_ring = np.array([
        [0.0, 0.0], [18.0, 0.0], [18.0, 6.0], [6.0, 6.0], [6.0, 16.0], [0.0, 16.0], [0.0, 0.0]
    ])
    assert len(bdtopo_rectangles(l_ring)) >= 2

    # Stream synthetic LiDAR HD class 6 + class 2 points into _BdTopoSampler
    road = np.array([[0.0, 0.0, 100.0], [200.0, 0.0, 100.0]])
    edge = EdgeDistance(road, np.full(2, 3.0))
    poly = {
        "id": "BAT1",
        "ring": _rect_ring(100.0, 18.0, 12.0, 7.0, angle=0.0),
        "area_m2": 84.0,
        "usage": "residential",
        "remarkable": False,
        "nature": "",
        "bdtopo_height": None,
        "bdtopo_floors": None,
        "wall_mat": "stone",
        "roof_mat": "slate",
    }
    sampler = _BdTopoSampler([poly], road[:, :2], reach=100.0)
    # 40 class-6 points on a RDC+1 pitched roof (eaves ~5.5 m, ridge ~8.5 m above ground 100.0 m)
    gx, gy = np.meshgrid(np.linspace(95.0, 105.0, 8), np.linspace(15.0, 21.0, 5))
    gx, gy = gx.ravel(), gy.ravel()
    assert points_in_ring(gx, gy, poly["ring"]).all()
    # Roof rises from y=15/21 (eave 5.5 m) to y=18 (ridge 8.5 m)
    gz = 100.0 + 8.5 - np.abs(gy - 18.0)
    # Add ground points around building at z=100.0
    gnd_x = np.linspace(92.0, 108.0, 10)
    gnd_y = np.full_like(gnd_x, 13.5)
    gnd_z = np.full_like(gnd_x, 100.0)
    sampler.add(
        np.concatenate([gx, gnd_x]),
        np.concatenate([gy, gnd_y]),
        np.concatenate([gz, gnd_z]),
        np.concatenate([np.full(len(gx), 6, np.uint8), np.full(len(gnd_x), 2, np.uint8)]),
    )
    blds = sampler.finalize(edge)
    assert len(blds) == 1
    b = blds[0]
    assert b["floors"] == 2  # RDC+1 detected from LiDAR!
    assert 5.0 <= b["eave_h"] <= 6.2
    assert 8.0 <= b["ridge_h"] <= 9.0
    assert b["front_side"] == -1  # road is at y=0, building at y=18 -> -v (south) faces road!


def test_starter_glb_library_and_dds_cooking(tmp_path: Path):
    starter_dir = bundled_normandy_dir()
    assert (starter_dir / "catalog.toml").is_file()
    lib = BuildingLibrary.discover()
    assert len(lib.entries) >= 7
    assert "longere_pierre_rdc" in lib.by_id
    assert "eglise_rurale" in lib.by_id

    # Every bundled .glb must parse cleanly with valid UVs, normals, and materials
    bank = CustomMaterialBank()
    meshes = {}
    for entry in lib.entries:
        loaded = entry.mesh()
        assert loaded.tris > 12
        assert loaded.length > 2.0 and loaded.width > 2.0 and loaded.height > 2.0
        assert loaded.uvs.shape == (len(loaded.positions), 2)
        bank.register_many(loaded.materials)
        meshes[entry.id] = loaded.to_textured_mesh()

    # Cook textures to BC1/BC5 .dds + render/custom_materials.json
    (tmp_path / "render").mkdir()
    mat_json = bank.write(tmp_path)
    assert mat_json is not None and mat_json.is_file()
    data = json.loads(mat_json.read_text(encoding="utf-8"))
    assert len(data) >= 6
    for spec in data.values():
        bc = tmp_path / spec["base_color"]
        assert bc.is_file() and bc.read_bytes()[:4] == b"DDS "
        if "normal" in spec:
            nrm = tmp_path / spec["normal"]
            assert nrm.is_file() and nrm.read_bytes()[84:88] == b"ATI2"

    # Write multi-material objects.glb with TexturedMesh and verify binary header + TEXCOORD_0
    glb_path = tmp_path / "render" / "objects.glb"
    write_glb_meshes(glb_path, meshes)
    raw = glb_path.read_bytes()
    assert raw[:4] == b"glTF"
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    assert len(gltf["meshes"]) == len(meshes)
    assert "TEXCOORD_0" in gltf["meshes"][0]["primitives"][0]["attributes"]

    # Matching checks: RDC longere vs RDC+1 house vs hangar vs church
    rng = np.random.default_rng(42)
    m_rdc = lib.match("residential", 1, 13.5, 6.8, 6.0, "stone", "slate", rng)
    assert m_rdc is not None and m_rdc[0].id == "longere_pierre_rdc"
    m_r1 = lib.match("residential", 2, 11.0, 7.2, 8.6, "stone", "slate", rng)
    assert m_r1 is not None and m_r1[0].floors == 2
    m_barn = lib.match("agricultural", 1, 17.5, 10.0, 6.5, "wood", "metal", rng)
    assert m_barn is not None and m_barn[0].id == "hangar_agricole"
    m_church = lib.match("religious", 2, 18.0, 9.0, 18.0, "stone", "slate", rng)
    assert m_church is not None and m_church[0].id == "eglise_rurale"


def test_bc5_dds_writer(tmp_path: Path):
    img = np.full((32, 32, 3), (128, 128, 255), dtype=np.uint8)
    img[:, :16, 0] = 180
    out = tmp_path / "nrm.dds"
    size = write_bc5_dds(out, img)
    raw = out.read_bytes()
    assert size == len(raw) and raw[:4] == b"DDS " and raw[84:88] == b"ATI2"


def test_simple_gable_mesh_and_option2_near_far_and_overrides(tmp_path: Path):
    gm = make_simple_gable_mesh(0.65, "norm_wall_stone", "norm_roof_slate")
    assert isinstance(gm, TexturedMesh)
    # 4 walls(8) + 2 gables(2) + 2 roof slopes(4) + 4 foundation skirt walls(8) = 22 tris
    assert sum(len(t) for t in gm.primitives.values()) == 22
    assert float(gm.positions[:, 1].min()) < -0.4  # underground foundation skirt present
    # Verify EVERY triangle of make_simple_gable_mesh has outward-pointing CCW normal!
    centre = np.array([0.0, 0.25, 0.0], dtype=np.float32)
    for mat, tris in gm.primitives.items():
        for t in tris:
            a, b, c = gm.positions[t[0]], gm.positions[t[1]], gm.positions[t[2]]
            fn = np.cross(b - a, c - a)
            mid = (a + b + c) / 3.0
            if mat == "norm_roof_slate":
                assert fn[1] > 0.0, f"roof triangle points downward: {fn}"
            else:
                out = mid - centre
                out[1] = 0.0
                assert float(np.dot(fn, out)) > 0.0, f"wall/skirt triangle inverted ({mat}): fn={fn} out={out}"

    # Create a mini library with 1 model that HAS a lod_file and 1 without, to test Option 2!
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    starter = bundled_normandy_dir()
    (lib_dir / "house_with_lod.glb").write_bytes((starter / "longere_pierre_rdc.glb").read_bytes())
    (lib_dir / "house_with_lod_low.glb").write_bytes((starter / "grange_annexe.glb").read_bytes())
    (lib_dir / "house_no_lod.glb").write_bytes((starter / "maison_normande_pierre_r1.glb").read_bytes())
    (lib_dir / "eglise_rurale.glb").write_bytes((starter / "eglise_rurale.glb").read_bytes())
    (lib_dir / "catalog.toml").write_text(
        '[[building]]\nid = "house_with_lod"\nfile = "house_with_lod.glb"\nlod_file = "house_with_lod_low.glb"\n'
        'usage = ["residential"]\nfloors = 1\nscale_range = [0.65, 1.5]\n\n'
        '[[building]]\nid = "house_no_lod"\nfile = "house_no_lod.glb"\n'
        'usage = ["residential"]\nfloors = 2\nscale_range = [0.65, 1.5]\n\n'
        '[[building]]\nid = "eglise_rurale"\nfile = "eglise_rurale.glb"\n'
        'usage = ["religious"]\nfloors = 2\nscale_range = [0.65, 1.65]\nalways_detailed = true\n',
        encoding="utf-8",
    )

    from pyproj import Transformer

    to_wgs = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
    # Stage along x=437000..437200, y=6869000
    cl = np.array([[437000.0, 6869000.0, 100.0], [437200.0, 6869000.0, 100.0]])
    hw = np.full(2, 3.0)
    edge = EdgeDistance(cl, hw)

    ov_hide_lon, ov_hide_lat = to_wgs.transform(437060.0, 6869020.0)
    free_lon, free_lat = to_wgs.transform(437140.0, 6869022.0)

    sc_cfg = SceneryConfig(
        enabled=True,
        trees=False,
        buildings=True,
        palette="bocage",
        max_distance_m=60.0,
        building_detail_m=40.0,
        far_buildings_m=120.0,
        building_library=str(lib_dir),
        building_overrides=[{"at": (ov_hide_lon, ov_hide_lat), "hide": True}],
    )
    rally_cfg = rally_mod.RallyConfig(
        objects=[
            rally_mod.RallyObject(
                kind="custom_building",
                at=(free_lon, free_lat),
                heading=90.0,
                model="eglise_rurale",
                scale=1.1,
            )
        ]
    )
    stage_dir = tmp_path / "proj" / "ss1"
    (stage_dir / "build" / "scenery").mkdir(parents=True)
    stage = SimpleNamespace(
        file=stage_dir / "ss1.toml",
        area=SimpleNamespace(
            name="ss1",
            crs="EPSG:2154",
            data_dir=stage_dir / "build",
            sources={},
            bbox=(436900.0, 6868900.0, 437300.0, 6869200.0),
            west=-0.62,
            east=-0.60,
            south=48.85,
            north=48.87,
            country="FR",
        ),
        config=SimpleNamespace(
            location=SimpleNamespace(country="FR"),
            scenery=sc_cfg,
            rally=rally_cfg,
            planting=SimpleNamespace(trees=[]),
        ),
    )

    blds = [
        # 1. Near (17 m) RDC -> detailed house_with_lod
        {"x": 437030.0, "y": 6869020.0, "length": 13.5, "width": 6.8, "angle": 0.0, "front_side": -1,
         "height": 6.0, "eave_h": 3.2, "ridge_h": 6.0, "floors": 1, "ground": 100.0, "usage": "residential"},
        # 2. Hidden by BuildingOverride
        {"x": 437060.0, "y": 6869020.0, "length": 11.0, "width": 7.0, "angle": 0.0, "front_side": -1,
         "height": 8.4, "eave_h": 5.5, "ridge_h": 8.4, "floors": 2, "ground": 100.0, "usage": "residential"},
        # 3. Far (75 m) RDC matching house_with_lod -> Option 2 uses lod_file!
        {"x": 437080.0, "y": 6869080.0, "length": 13.5, "width": 6.8, "angle": 0.0, "front_side": -1,
         "height": 6.0, "eave_h": 3.2, "ridge_h": 6.0, "floors": 1, "ground": 100.0, "usage": "residential"},
        # 4. Far (75 m) RDC+1 matching house_no_lod (no lod_file) -> Option 2 falls back to lightweight gable!
        {"x": 437110.0, "y": 6869080.0, "length": 11.5, "width": 7.5, "angle": 0.0, "front_side": -1,
         "height": 8.5, "eave_h": 5.6, "ridge_h": 8.5, "floors": 2, "ground": 100.0, "usage": "residential"},
        # 5. Far (85 m) religious church -> ALWAYS detailed!
        {"x": 437150.0, "y": 6869090.0, "length": 18.0, "width": 9.0, "angle": 0.0, "front_side": -1,
         "height": 18.0, "eave_h": 6.5, "ridge_h": 18.0, "floors": 2, "ground": 100.0, "usage": "religious", "remarkable": True},
        # 6. Overlapped by free-placed custom_building at (437140, 6869022) -> auto-suppressed!
        {"x": 437141.0, "y": 6869021.0, "length": 10.0, "width": 6.0, "angle": 0.0, "front_side": -1,
         "height": 6.0, "eave_h": 3.2, "ridge_h": 6.0, "floors": 1, "ground": 100.0, "usage": "residential"},
    ]

    placed = place(stage, [], blds, edge, (-20.0, 220.0), by_ref=True)
    assert placed["left_out"].get("hidden") == 1
    assert placed["left_out"].get("overridden") == 1
    pb = placed["buildings"]
    # Zero ACR houses, zero Mediterranean facades in bocage mode!
    assert all(b["house"] is None and b["facade"] is None for b in pb)
    # Expect: 1 near detailed + 1 far LOD + 1 far gable + 1 far church detailed + 1 free-placed church = 5 buildings
    assert len(pb) == 5
    detailed = [b for b in pb if b.get("custom_lib") and not b["custom_lib"]["lod"]]
    lod_used = [b for b in pb if b.get("custom_lib") and b["custom_lib"]["lod"]]
    simplified = [b for b in pb if b.get("custom_simple")]
    assert len(detailed) == 3  # near RDC + far church + free-placed church
    assert len(lod_used) == 1 and lod_used[0]["custom_lib"]["id"] == "house_with_lod"
    assert len(simplified) == 1

    # Full build_objects round-trip writing custom_materials.json and DDS files
    (stage_dir / "build" / "scenery" / "trees.json").write_text(json.dumps({"trees": []}), encoding="utf-8")
    (stage_dir / "build" / "scenery" / "buildings.json").write_text(json.dumps({"buildings": blds}), encoding="utf-8")
    ir_out = tmp_path / "ir"
    (ir_out / "render").mkdir(parents=True)

    class _FlatGround:
        def sample(self, x, y):
            return np.full(np.asarray(x).shape, 100.0)

    obj, protos, _ = build_objects(stage, _FlatGround(), cl, hw, (437100.0, 6869000.0), 0.0, 200.0, out_dir=ir_out)
    assert obj is not None
    assert obj["scenery"]["game_houses"] == 0
    assert obj["scenery"]["facades"] == 0
    assert obj["scenery"]["custom_detailed"] == 3
    assert obj["scenery"]["custom_lod"] == 1
    assert obj["scenery"]["custom_simple"] == 1
    assert (ir_out / "render" / "custom_materials.json").is_file()
    write_glb_meshes(ir_out / "render" / "objects.glb", protos)
    assert (ir_out / "render" / "objects.glb").is_file()


def test_scenery_toml_roundtrip_with_overrides():
    text = set_scenery(
        "",
        {
            "enabled": True,
            "palette": "bocage",
            "building_detail_m": 45.0,
            "far_buildings_m": 130.0,
            "building_library": r"C:\Users\test\library\buildings",
            "building_overrides": [
                {"at": (-0.5123456, 48.9123456), "model": "eglise_rurale", "yaw_offset_deg": 90.0, "scale": 1.15},
                {"at": (-0.5130000, 48.9130000), "hide": True},
            ],
        },
    )
    parsed = read_scenery(text)
    assert parsed["building_detail_m"] == 45.0
    assert parsed["far_buildings_m"] == 130.0
    assert parsed["building_library"] == r"C:\Users\test\library\buildings"
    assert len(parsed["building_overrides"]) == 2
    assert parsed["building_overrides"][0]["model"] == "eglise_rurale"
    assert parsed["building_overrides"][0]["yaw_offset_deg"] == 90.0
    assert parsed["building_overrides"][1]["hide"] is True


def test_rally_custom_building_serialization():
    cfg = rally_mod.RallyConfig(
        objects=[
            rally_mod.RallyObject(
                kind="custom_building",
                at=(-0.512, 48.912),
                heading=135.0,
                model="longere_pierre_rdc",
                scale=1.2,
            )
        ]
    )
    toml_text = rally_mod.block(cfg)
    assert 'kind = "custom_building"' in toml_text
    assert 'model = "longere_pierre_rdc"' in toml_text
    assert "scale = 1.200" in toml_text
    parsed = rally_mod.read(toml_text)
    assert len(parsed.objects) == 1
    assert parsed.objects[0].model == "longere_pierre_rdc"
    assert parsed.objects[0].scale == 1.2


def test_glb_auto_foundation_skirt():
    lib = BuildingLibrary.discover()
    assert lib
    for e in lib.entries:
        m = e.mesh()
        assert m.min_y <= -1.9, f"{e.id}: expected underground foundation skirt <= -1.9 m, got {m.min_y}"
        assert float(m.positions[:, 1].min()) <= -1.9


def test_gravel_cut_density_and_physics_split():
    from acr_map_generator.export.stage_ir import _gravel_cut_split

    # All 4 density levels validate cleanly on RallyObject
    for dens in ("light", "medium", "dense", "heavy"):
        obj = rally_mod.RallyObject(
            kind="gravel_cut",
            line=[(-0.512, 48.912), (-0.511, 48.912)],
            model="alsace_fine",
            color=dens,
        )
        assert obj.color == dens
    # Physics split moves road triangles under gravel_cut polylines to gravel_cut_hard / gravel_cut_fine
    pos = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [11.0, 1.0, 0.0], [10.0, 1.0, 0.0],
    ], dtype=np.float64)
    mats = {"road_TarmacSmooth": np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)}
    cuts = [(np.array([[0.0, 0.5], [1.5, 0.5]], dtype=np.float64), 0.8, "gravel_cut_fine")]
    out, moved = _gravel_cut_split(mats, pos, lambda x, y: (x, y), cuts)
    assert moved == 2
    assert len(out["road_TarmacSmooth"]) == 2
    assert len(out["gravel_cut_fine"]) == 2


def test_sidewalk_t2_a2_cs2_and_extruded_mesh(tmp_path: Path):
    from acr_map_generator.core.area import Area
    from acr_map_generator.core.stage import RoadsideRun, set_roadside_runs
    from acr_map_generator.export.building_library import CustomMaterialBank, sidewalk_materials
    from acr_map_generator.export.roadside import _build_sidewalk_mesh
    from acr_map_generator.export.terrain_mesh import verge_height
    from acr_map_generator.sources.buildings import in_france

    # Regression: real core.area.Area detection in France vs outside France
    assert in_france(Area("ss1", "SS1", -0.55, 48.85, -0.45, 48.95, "EPSG:2154", 1.0)) is True
    assert in_france(Area("wal", "WAL", -4.0, 52.0, -3.5, 52.5, "EPSG:27700", 1.0)) is False

    # Regression: sidewalk PBR textures generate and cook cleanly to .dds without shape errors
    sw_mats = sidewalk_materials()
    assert set(sw_mats) == {"sidewalk_curb_1m", "sidewalk_asphalt", "sidewalk_concrete", "sidewalk_grass"}
    bank = CustomMaterialBank()
    bank.register_many(sw_mats)
    manifest = bank.write(tmp_path)
    assert manifest is not None and manifest.is_file()

    # Schema & TOML roundtrip
    r_a2 = RoadsideRun(kind="sidewalk", side="right", start=(-0.512, 48.912), end=(-0.511, 48.912), profile="a2", gutter=True)
    assert r_a2.profile == "a2" and r_a2.gutter is True
    toml_txt = set_roadside_runs(
        "[roadside]\nenabled = true\n",
        [{"kind": "sidewalk", "side": "right", "start": [-0.512, 48.912], "end": [-0.511, 48.912], "profile": "a2", "gutter": True}],
    )
    assert 'profile = "a2"' in toml_txt and "gutter = true" in toml_txt

    # Collision cross-section heights: T2 (14 cm) vs A2 (6 cm) with/without CS2 (-2.5 cm gutter)
    z_t2 = verge_height(np.array([0.0, 0.03, 0.15, 0.80]), 10.0, 10.0, 0.14, 0.15, 1.0, "t2", False)
    assert np.allclose(z_t2, [10.0, 10.14, 10.14, 10.14], atol=1e-3)
    z_a2 = verge_height(np.array([0.0, 0.04, 0.08, 0.50]), 10.0, 10.0, 0.06, 0.15, 1.0, "a2", False)
    assert np.allclose(z_a2, [10.0, 10.03, 10.06, 10.06], atol=1e-3)
    z_cs2 = verge_height(np.array([0.0, 0.25, 0.28, 0.80]), 10.0, 10.0, 0.14, 0.40, 1.0, "t2", True)
    assert np.allclose(z_cs2, [10.0, 9.975, 10.115, 10.115], atol=1e-3)
    # Regression: end-ramp (w=0.5) beside a tall grass bank (+0.50 m) must NOT rise above the 3D sidewalk deck
    z_ramp_bank = verge_height(np.array([0.0, 0.25, 0.28, 1.30, 1.50]), 10.0, 10.50, 0.14, 0.40, 0.5, "t2", True)
    assert np.allclose(z_ramp_bank, [10.0, 9.9875, 10.0575, 10.0575, 10.50], atol=1e-3)
    # Regression: verge_offsets snaps T2+CS2 inner rows to exact [0.25, 0.28, 0.40] break-points
    from acr_map_generator.export.terrain_mesh import verge_offsets

    offs_t2_cs2 = verge_offsets(np.array([0.40]), None, np.array([1.30]), (np.array([0.25]), np.array([0.03])))[0]
    assert np.allclose(offs_t2_cs2, [1.50, 1.30, 0.85, 0.40, 0.28, 0.25], atol=1e-4)

    # Extruded 3D mesh with exact 1.00 m UVs and outward normals on both left & right sides
    def fake_point(t_arr, sg, off):
        en = np.column_stack([t_arr, np.full_like(t_arr, sg * off)])
        z = np.full_like(t_arr, 100.0)
        away = np.column_stack([np.zeros_like(t_arr), np.full_like(t_arr, sg)])
        return en, z, away

    for side_sg in (1.0, -1.0):
        for prof in ("t2", "a2"):
            for gut in (False, True):
                mesh, _ = _build_sidewalk_mesh(np.linspace(0.0, 10.0, 21), fake_point, side_sg, 0.0, 0.0, prof, gut, 0.0, 10.0)
                assert "sidewalk_curb_1m" in mesh.primitives
                assert "sidewalk_asphalt" in mesh.primitives
                # Curb U coordinate runs 0..10 m (1.00 m exact repeat per concrete element)
                curb_verts = np.unique(mesh.primitives["sidewalk_curb_1m"])
                assert np.isclose(mesh.uvs[curb_verts, 0].max(), 10.0, atol=0.05)


def test_bocage_hedge_three_styles():
    for style in ("dense", "coppice", "airy"):
        o = rally_mod.RallyObject(kind="bocage_hedge", line=[(-0.512, 48.912), (-0.511, 48.912)], model=style)
        assert o.model == style


def test_session_set_roadside_runs_keeps_sidewalk_profile_and_gutter():
    """Regression: Session.set_roadside_runs must preserve sidewalk profile (T2/A2) and CS2 gutter."""
    from acr_map_generator.core.stage import RoadsideConfig
    from acr_map_generator.export import roadside as rs
    from acr_map_generator.session import Session

    captured = {"text": "[roadside]\nenabled = true\n"}

    class FakeSession:
        def _roadside_stage(self, key):
            return SimpleNamespace(name=key)

        def _edit_stage_file(self, name, fn):
            captured["text"] = fn(captured["text"])

        def roadside_view(self, key):
            return {"text": captured["text"]}

    Session.set_roadside_runs(
        FakeSession(),
        "ss1",
        [
            {
                "kind": "sidewalk",
                "side": "right",
                "start": [-0.512, 48.912],
                "end": [-0.511, 48.912],
                "profile": "a2",
                "gutter": True,
            }
        ],
    )
    assert 'profile = "a2"' in captured["text"]
    assert "gutter = true" in captured["text"]

    # Also verify verge_mid() tapers sidewalk INSIDE [a, b] and stays 0 outside [a, b]
    class Flat:
        def sample(self, e, n):
            return np.full(np.shape(e), 100.0, dtype=float)

    cl = np.column_stack([np.arange(0.0, 100.0, 2.0), np.zeros(50), np.full(50, 100.0)])
    hw = np.full(50, 3.0)
    cf = np.zeros(50)
    plan = rs.plan_roadside(
        Flat(),
        cl,
        hw,
        cf,
        RoadsideConfig(enabled=True),
        runs=[{"kind": "sidewalk", "side": "left", "from_m": 20.0, "to_m": 60.0, "profile": "a2", "gutter": True}],
        rule_kinds=set(),
    )
    vp_l, _ = plan.verge_mid()
    sw_mask = plan.sidewalk["left"]
    assert np.all(vp_l.w[~sw_mask] == 0.0)
    # Endpoints of the sidewalk run ramp from 0.0 up to 1.0 in the interior
    sw_idx = np.flatnonzero(sw_mask)
    assert np.isclose(vp_l.w[sw_idx[0]], 0.0)
    assert np.isclose(vp_l.w[sw_idx[-1]], 0.0)
    assert np.isclose(vp_l.w[sw_idx[len(sw_idx) // 2]], 1.0)


def test_service_park_config_and_spec_args(tmp_path: Path):
    from acr_map_generator.core.stage import read_service_park, set_service_park, with_terrain
    from acr_map_generator.core.terrain_edits import read_terrain_edits, set_terrain_edits
    from acr_map_generator.install.stage_spec import spec_args

    txt = '[stage]\nname = "SS1"\n\n[terrain]\ncrs = "EPSG:2154"\n'
    txt2 = set_service_park(txt, {"park": "AlsaceServicePark", "at": [-0.512, 48.912], "heading": 125.4})
    assert 'park = "AlsaceServicePark"' in txt2
    assert "heading = 125.4" in txt2
    cfg = read_service_park(txt2)
    assert cfg["park"] == "AlsaceServicePark" and cfg["heading"] == 125.4
    assert np.allclose(cfg["at"], [-0.512, 48.912], atol=1e-6)
    # Regression: with_terrain (draft -> read & save) MUST keep [service_park] and [terrain_edits]!
    draft = set_terrain_edits(
        txt2,
        {
            "surface_patches": [
                {"surface": "grass", "polygon": [[-0.512, 48.912], [-0.511, 48.912], [-0.511, 48.913]]}
            ],
            "terrain_patches": [
                {
                    "mode": "flatten",
                    "polygon": [[-0.512, 48.912], [-0.511, 48.912], [-0.511, 48.913]],
                    "blend_m": 4.0,
                }
            ],
        },
    )
    merged = with_terrain(txt, draft)
    assert read_service_park(merged)["park"] == "AlsaceServicePark"
    assert np.allclose(read_service_park(merged)["at"], [-0.512, 48.912], atol=1e-6)
    te_merged = read_terrain_edits(merged)
    assert len(te_merged["surface_patches"]) == 1 and len(te_merged["terrain_patches"]) == 1
    # Reset back to defaults removes the [service_park] table cleanly (including through with_terrain)
    txt3 = set_service_park(txt2, {"park": "auto", "at": None, "heading": 0.0})
    assert "[service_park]" not in txt3
    assert "[service_park]" not in with_terrain(merged, txt3)

    args = spec_args(tmp_path, "AcrMgTestSS1", {}, service_park="AlsaceServicePark", out_dir=tmp_path)
    i = args.index("-ServicePark")
    assert args[i + 1] == "AlsaceServicePark"


def test_surface_patches_and_terrain_sculpting():
    from pyproj import Transformer

    from acr_map_generator.core.terrain_edits import (
        SurfacePatch,
        TerrainPatch,
        read_terrain_edits,
        set_terrain_edits,
    )
    from acr_map_generator.export.terrain_edits import (
        SculptedGround,
        apply_land_cover_patches,
        wrap_extra_road,
    )

    to_wgs = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)

    def box_lonlat(e0, n0, e1, n1):
        pts = [(e0, n0), (e1, n0), (e1, n1), (e0, n1)]
        return [tuple(to_wgs.transform(e, n)) for e, n in pts]

    # 1. TOML round-trip
    poly_grass = box_lonlat(437010.0, 6869010.0, 437030.0, 6869030.0)
    poly_tarmac = box_lonlat(437060.0, 6869010.0, 437080.0, 6869030.0)
    txt = set_terrain_edits(
        "[stage]\nname = \"SS1\"\n",
        {
            "surface_patches": [
                {"surface": "grass", "polygon": poly_grass},
                {"surface": "tarmac", "polygon": poly_tarmac},
            ],
            "terrain_patches": [
                {"mode": "flatten", "polygon": poly_grass, "delta_m": 0.0, "blend_m": 4.0},
            ],
        },
    )
    assert "[terrain_edits]" in txt and 'surface = "grass"' in txt and 'mode = "flatten"' in txt
    parsed = read_terrain_edits(txt)
    assert len(parsed["surface_patches"]) == 2 and len(parsed["terrain_patches"]) == 1

    # 2. wrap_extra_road: grass erases annex asphalt, tarmac adds it
    ox, oy = 437000.0, 6869000.0
    to_proj = lambda sx, sy: (sx + ox, oy - sy)  # noqa: E731
    base_extra = lambda sx, sy: np.where(sx < 50.0, "TarmacSmooth", None).astype(object)  # noqa: E731
    wrapped = wrap_extra_road(
        base_extra,
        [SurfacePatch(surface="grass", polygon=poly_grass), SurfacePatch(surface="tarmac", polygon=poly_tarmac)],
        "EPSG:2154",
        to_proj,
    )
    # (20, -20) -> E=437020, N=6869020 (inside grass patch -> erased from TarmacSmooth to None)
    # (5, -5)   -> E=437005, N=6869005 (outside patch -> stays TarmacSmooth)
    # (70, -20) -> E=437070, N=6869020 (inside tarmac patch -> forced to TarmacSmooth)
    res = wrapped(np.array([20.0, 5.0, 70.0, 90.0]), np.array([-20.0, -5.0, -20.0, -20.0]))
    assert res[0] is None and res[1] == "TarmacSmooth" and res[2] == "TarmacSmooth" and res[3] is None

    # 3. apply_land_cover_patches
    classes = ["", "soil", "straw", "crop", "meadow", "forest", "yard"]
    grid = np.zeros((50, 100), dtype=np.uint8)
    grid2 = apply_land_cover_patches(
        grid, classes, min_x=0.0, min_z=-50.0, cell=1.0, ox=ox, oy=oy,
        patches=[SurfacePatch(surface="grass", polygon=poly_grass)], crs="EPSG:2154",
    )
    # E=437020 -> x=20 -> col 20; N=6869020 -> z=-20 -> row (-20 - (-50)) = 30
    assert grid2[30, 20] == classes.index("meadow")
    assert grid2[5, 5] == 0

    # 4. SculptedGround: flatten removes a +3 m LiDAR spike, raise shifts by +1.5 m, smooth reduces a bump
    class SpikyGround:
        bounds = (436950.0, 6868950.0, 437150.0, 6869100.0)
        res = 0.5

        def sample(self, e, n):
            e, n = np.asarray(e, dtype=float), np.asarray(n, dtype=float)
            spike = 3.0 * np.exp(-(((e - 437020.0) ** 2 + (n - 6869020.0) ** 2) / (4.0**2)))
            bump = 2.0 * np.exp(-(((e - 437100.0) ** 2 + (n - 6869020.0) ** 2) / (1.5**2)))
            return 100.0 + spike + bump

    base = SpikyGround()
    poly_raise = box_lonlat(437055.0, 6869010.0, 437075.0, 6869030.0)
    poly_smooth = box_lonlat(437090.0, 6869010.0, 437110.0, 6869030.0)
    sg = SculptedGround(
        base,
        [
            TerrainPatch(mode="flatten", polygon=poly_grass, delta_m=0.0, blend_m=4.0),
            TerrainPatch(mode="raise", polygon=poly_raise, delta_m=1.5, blend_m=4.0),
            TerrainPatch(mode="smooth", polygon=poly_smooth, strength=4.0, blend_m=4.0),
        ],
        "EPSG:2154",
    )
    z_flat = float(sg.sample(437020.0, 6869020.0))
    z_raised = float(sg.sample(437065.0, 6869020.0))
    z_smoothed = float(sg.sample(437100.0, 6869020.0))
    z_far = float(sg.sample(437000.0, 6868970.0))
    assert abs(z_flat - 100.0) < 0.15  # +3 m LiDAR spike flattened right down to surrounding 100 m!
    assert np.isclose(z_raised, 101.5, atol=0.05)  # raised by exact +1.5 m
    assert z_smoothed < float(base.sample(437100.0, 6869020.0)) - 0.8  # sharp bump smoothed down
    assert np.isclose(z_far, 100.0, atol=1e-4)  # far ground completely untouched


def test_sculpt3d_map_and_blender_glb_roundtrip(tmp_path: Path):
    from acr_map_generator.builds.sculpt_tools import (
        _read_glb_meshes,
        _weld_mesh,
        _write_blender_glb,
    )
    from acr_map_generator.export.sculpt import SculptMap
    from acr_map_generator.export.terrain_edits import SculptedGround

    # 1. Sparse 0.5 m SculptMap barycentric triangle rasterization + save/load + bilinear sampling
    sm = SculptMap()
    # Square 10x10 m at (437010..437020, 6869010..6869020) raised by +1.25 m (two triangles sharing diagonal)
    tris = np.array(
        [
            [[437010.0, 6869010.0, 1.25], [437020.0, 6869010.0, 1.25], [437020.0, 6869020.0, 1.25]],
            [[437010.0, 6869010.0, 1.25], [437020.0, 6869020.0, 1.25], [437010.0, 6869020.0, 1.25]],
        ],
        dtype=np.float64,
    )
    cells = sm.rasterize_triangles(tris, mode="add")
    assert cells >= 380  # ~100 m² at 0.5 m = 400 cells
    npz_path = tmp_path / "ss1.sculpt.npz"
    sm.save(npz_path)
    sm2 = SculptMap.load(npz_path)
    assert sm2.summary()["exists"] is True and np.isclose(sm2.summary()["max_abs_dz"], 1.25, atol=1e-3)
    # Interior samples exactly +1.25 m (no double-counting on shared diagonal!), far point is 0.0 m
    assert np.isclose(float(sm2.sample(437015.0, 6869015.0)), 1.25, atol=1e-3)
    assert np.isclose(float(sm2.sample(437080.0, 6869080.0)), 0.0, atol=1e-5)

    # 2. SculptedGround composes SculptMap seamlessly on top of base DTM
    class FlatDTM:
        bounds = (436900.0, 6868900.0, 437200.0, 6869200.0)
        res = 0.5

        def sample(self, e, n):
            return np.full(np.shape(e), 100.0, dtype=float)

    sg = SculptedGround(FlatDTM(), [], "EPSG:2154", sculpt_map=sm2)
    assert np.isclose(float(sg.sample(437015.0, 6869015.0)), 101.25, atol=1e-3)
    assert np.isclose(float(sg.sample(437080.0, 6869080.0)), 100.0, atol=1e-5)

    # 3. Blender GLB export/read/weld round-trip (Terrain_Sculpt + Road_Guide)
    pos = np.array(
        [[0.0, 100.0, 0.0], [10.0, 100.0, 0.0], [10.0, 100.0, -10.0], [0.0, 100.0, -10.0], [0.0, 100.0, 0.0]],
        dtype=np.float64,
    )
    t_idx = np.array([[0, 1, 2], [4, 2, 3]], dtype=np.int64)
    pw, tw = _weld_mesh(pos, t_idx)
    assert len(pw) == 4 and len(tw) == 2
    glb = tmp_path / "terrain_blender.glb"
    _write_blender_glb(glb, pw, tw, None, None, None, None, extras={"stage_id": "ss1", "ox": 437000.0, "oy": 6869000.0})
    loaded = _read_glb_meshes(glb)
    assert len(loaded) == 1 and loaded[0][0] == "Terrain_Sculpt"
    assert np.allclose(loaded[0][1], pw, atol=1e-4) and np.array_equal(loaded[0][2], tw)


def test_road_lines_editable_runs_and_transversal_markings():
    from pyproj import Transformer

    from acr_map_generator.core.rally import RallyConfig, RallyObject
    from acr_map_generator.core.rally import block as rally_block
    from acr_map_generator.core.rally import read as rally_read
    from acr_map_generator.core.stage import RoadLinesConfig, set_road_line_runs
    from acr_map_generator.export.building_library import CustomMaterialBank
    from acr_map_generator.export.rally import Track
    from acr_map_generator.export.rally_objects import build as build_rally
    from acr_map_generator.export.road_lines import STYLE, plan_lines

    # 1. Editable [road_lines].runs TOML round-trip (including T2 edge & T3 dissuasion styles) + reset to auto
    to_ll = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True).transform
    s0 = list(to_ll(437000.0, 6869000.0))
    s1 = list(to_ll(437050.0, 6869000.0))
    s2 = list(to_ll(437100.0, 6869000.0))
    txt = set_road_line_runs(
        "[road_lines]\nenabled = true\n",
        [
            {"track": "left", "style": "t2", "start": s0, "end": s2},
            {"track": "centre", "style": "t3", "start": s0, "end": s1},
            {"track": "centre", "style": "solid", "start": s1, "end": s2},
        ],
    )
    import tomllib

    cfg = RoadLinesConfig(**tomllib.loads(txt)["road_lines"])
    assert cfg.runs is not None and len(cfg.runs) == 3
    assert cfg.runs[0].style == "t2" and cfg.runs[1].style == "t3"
    cl = np.column_stack([np.linspace(437000.0, 437100.0, 101), np.full(101, 6869000.0), np.full(101, 100.0)])
    rl = plan_lines(cl, np.full(101, 3.0), "TarmacSmooth", cfg, crs="EPSG:2154")
    assert rl is not None
    assert (rl.left == STYLE["t2"]).all()
    assert (rl.centre[:50] == STYLE["t3"]).all()
    assert (rl.centre[51:] == STYLE["solid"]).all()
    assert not rl.right.any()
    txt_auto = set_road_line_runs(txt, None)
    assert RoadLinesConfig(**tomllib.loads(txt_auto)["road_lines"]).runs is None

    # 2. Transversal road markings: STOP, yield (with perpendicular 25 cm offset approach line & side flip), crosswalk
    objs = [
        RallyObject(kind="road_marking", model="stop", line=[tuple(s0), tuple(to_ll(437000.0, 6869004.0))], length_m=12.0, side="left"),
        RallyObject(kind="road_marking", model="yield", line=[tuple(s1), tuple(to_ll(437050.0, 6869004.0))], length_m=0.0),
        RallyObject(
            kind="road_marking",
            model="crosswalk",
            line=[tuple(s2), tuple(to_ll(437100.0, 6869006.0))],
            gap_m=0.6,
            length_m=3.2,
        ),
    ]
    r_txt = rally_block(RallyConfig(objects=objs))
    r_cfg = rally_read(r_txt)
    assert r_cfg.objects is not None and len(r_cfg.objects) == 3
    assert r_cfg.objects[0].length_m == 12.0 and r_cfg.objects[0].side == "left"
    assert r_cfg.objects[1].length_m == 0.0
    assert r_cfg.objects[2].gap_m == 0.6 and r_cfg.objects[2].length_m == 3.2

    class FlatGround:
        def sample(self, e, n):
            return np.full(np.shape(e), 100.0, dtype=float)

    track = Track(cl, (np.full(101, 3.0), np.full(101, 3.0)), np.zeros(101), FlatGround())
    bank = CustomMaterialBank()
    built_objs = [
        {"kind": "road_marking", "model": "stop", "line": np.array([[437010.0, 6868998.0], [437010.0, 6869002.0]]), "length_m": 10.0},
        {"kind": "road_marking", "model": "stop", "line": np.array([[437025.0, 6868998.0], [437025.0, 6869002.0]]), "length_m": 12.0, "side": "left"},
        {"kind": "road_marking", "model": "yield", "line": np.array([[437040.0, 6868998.0], [437040.0, 6869002.0]])},
        {"kind": "road_marking", "model": "yield", "line": np.array([[437055.0, 6868998.0], [437055.0, 6869002.0]]), "length_m": 0.0},
        {
            "kind": "road_marking",
            "model": "crosswalk",
            "line": np.array([[437070.0, 6868997.0], [437070.0, 6869003.0]]),
            "gap_m": 0.6,
            "length_m": 3.2,
        },
    ]
    ir_blk, meshes = build_rally(built_objs, track, (437050.0, 6869000.0), mat_bank=bank)
    assert ir_blk is not None and len(ir_blk["instances"]) == 5
    assert "road_marking_paint" in bank.materials
    # Line runs South->North (u = +N -> IR -Z; v = -E -> IR -X; right side = -v = +E = +X, left side = +v = -E = -X)
    stop_r = meshes["acrmg_rally_road_marking_stop_0"]
    stop_l = meshes["acrmg_rally_road_marking_stop_1"]
    yield_r = meshes["acrmg_rally_road_marking_yield_2"]
    yield_no_app = meshes["acrmg_rally_road_marking_yield_3"]
    cw_mesh = meshes["acrmg_rally_road_marking_crosswalk_4"]
    # STOP right: approach line extends 10 m to +X (from -0.25 to +9.75), flush at P2 with 0 m gap (-Z = 4.0 + 0.12 = 4.12)
    assert np.isclose(float(stop_r.positions[:, 0].max() - stop_r.positions[:, 0].min()), 10.0, atol=0.05)
    assert float(stop_r.positions[:, 0].max()) > 9.0
    assert np.isclose(float(-stop_r.positions[:, 2].min()), 4.12, atol=0.02)
    # STOP left: flipped to -X, 12 m long
    assert np.isclose(float(stop_l.positions[:, 0].max() - stop_l.positions[:, 0].min()), 12.0, atol=0.05)
    assert float(stop_l.positions[:, 0].min()) < -11.0
    # Yield default: 4 squares (0..3.5 m, centered 0.25..3.75 m -> u_last = 3.75 m) + 0.25 m gap + 0.12 m width = 4.12 m, default 5 m long
    assert np.isclose(float(yield_r.positions[:, 0].max() - yield_r.positions[:, 0].min()), 5.0, atol=0.05)
    assert np.isclose(float(-yield_r.positions[:, 2].min()), 4.12, atol=0.02)
    # Yield with length_m=0 omits the perpendicular approach line (X span stays 0.50 m)
    assert np.isclose(float(yield_no_app.positions[:, 0].max() - yield_no_app.positions[:, 0].min()), 0.50, atol=0.02)
    # Crosswalk length along X (perpendicular to N-S drawn line) must match 3.2 m
    assert np.isclose(float(cw_mesh.positions[:, 0].max() - cw_mesh.positions[:, 0].min()), 3.2, atol=0.05)


def test_field_vertical_vegetation_from_ground_classes(tmp_path: Path):
    import rasterio
    from rasterio.transform import from_origin

    from acr_map_generator.core import manifest
    from acr_map_generator.core.stage import SceneryConfig
    from acr_map_generator.export.land_cover import class_lookup
    from acr_map_generator.export.scenery import (
        GROUND_COVER,
        decor_templates,
        place_cover,
        place_fields,
    )

    area = SimpleNamespace(
        name="ss1",
        data_dir=tmp_path,
        crs="EPSG:2154",
        west=-0.62,
        east=-0.60,
        south=48.85,
        north=48.87,
        sources={},
    )
    gc_dir = tmp_path / "ground_classes"
    gc_dir.mkdir(parents=True)
    # 1 tile of 256x256 m at 1 m: ix=0, iy=0 -> E in [0, 256], N in [0, 256]
    classes = ["", "meadow", "crop", "straw", "forest", "soil", "yard", "scrub"]
    grid = np.zeros((256, 256), dtype=np.uint8)
    # Road runs West->East along N=128 (row 128). North side (rows 60..124 -> N=132..196):
    #   E in [20, 90]  -> meadow (1)
    #   E in [95, 165] -> crop (2)
    #   E in [170, 220]-> straw (3)
    #   E in [220, 250]-> scrub (7)
    # South side (rows 132..196 -> N=60..124): forest (4), soil (5), yard (6) -> must get 0 field patches!
    grid[60:124, 20:90] = 1
    grid[60:124, 95:165] = 2
    grid[60:124, 170:220] = 3
    grid[60:124, 220:250] = 7
    grid[132:196, 20:90] = 4
    grid[132:196, 95:165] = 5
    grid[132:196, 170:235] = 6
    tif = gc_dir / "tile_0_0.tif"
    with rasterio.open(
        tif, "w", driver="GTiff", height=256, width=256, count=1, dtype="uint8",
        crs="EPSG:2154", transform=from_origin(0.0, 256.0, 1.0, 1.0),
    ) as ds:
        ds.write(grid, 1)
    idx_path = gc_dir / "index.json"
    idx_path.write_text(
        json.dumps({"cell_m": 1.0, "tile_m": 256.0, "classes": classes, "tiles": [{"ix": 0, "iy": 0, "file": "tile_0_0.tif"}]}),
        encoding="utf-8",
    )
    manifest.record_derived(area, "ground_classes", idx_path, inputs=[], osm_derived=False)

    stage = SimpleNamespace(
        area=area,
        config=SimpleNamespace(
            scenery=SceneryConfig(enabled=True, palette="bocage", ground_cover=True, grass_density="normal", max_distance_m=60.0),
            location=SimpleNamespace(country="FR"),
            terrain_edits=None,
        ),
    )
    cl = np.column_stack([np.linspace(0.0, 256.0, 129), np.full(129, 128.0), np.full(129, 100.0)])
    edge = EdgeDistance(cl, 3.0)
    blds = [{"x": 55.0, "y": 150.0, "length": 14.0, "width": 8.0, "angle": 0.0}]

    class FlatGround:
        def sample(self, e, n):
            return np.full(np.shape(e), 100.0, dtype=float)

    # Option A: official place_fields() fills crop/meadow/straw; _field_cover() adds wildflowers + scrub/wetland
    cls = class_lookup(area)
    assert cls is not None
    f_res = place_fields(stage, cls, edge, (0.0, 256.0), FlatGround().sample, 100_000, buildings=blds)
    assert len(f_res["grass"]) > 200
    for item in f_res["grass"]:
        assert item["y"] > 129.0
        assert not (48.0 < item["x"] < 62.0 and 146.0 < item["y"] < 154.0)
    straw_meshes = {it["mesh"] for it in f_res["grass"] if 170.0 <= it["x"] < 220.0}
    assert straw_meshes <= {"Drygrass03", "Drygrass04"}
    crop_meshes = {it["mesh"] for it in f_res["grass"] if 95.0 <= it["x"] <= 165.0}
    assert "GreengrassExtendedLong_01" in crop_meshes

    res = place_cover(stage, {}, edge, (0.0, 256.0), by_ref=True, buildings=blds, ground=FlatGround())
    fc = res["field_cover"]
    assert fc.get("wildflower", 0) > 0
    assert fc.get("scrub", 0) > 0
    assert "forest" not in fc and "soil" not in fc and "yard" not in fc
    for item in res["grass"]:
        assert item["y"] > 131.0
        assert not (46.0 < item["x"] < 64.0 and 144.0 < item["y"] < 156.0)
    # WildGrass01Wide keeps its non-RVT MI_WildGrass02 material override
    tpls = decor_templates({
        "acrmg_decor_WildGrass01Wide": (GROUND_COVER["WildGrass01Wide"].path, "grass", "WildGrass01Wide", 0.3)
    })
    assert tpls["acrmg_decor_WildGrass01Wide"]["acr_render"]["materials"] == [
        "/Game/Foliage/GroundCover/WildGrass/MI_WildGrass02"
    ]
    # Non-reference fallback skips field cover cleanly
    res_noref = place_cover(stage, {}, edge, (0.0, 256.0), by_ref=False, buildings=blds, ground=FlatGround())
    assert res_noref["field_cover"] == {} and res_noref["grass"] == []


def test_mixed_free_roadside_polylines_and_closed_sidewalk_islands(tmp_path: Path):
    import pytest

    from acr_map_generator.core.stage import RoadsideConfig, RoadsideRun, set_roadside_runs
    from acr_map_generator.export import roadside as rs
    from acr_map_generator.export.building_library import CustomMaterialBank
    from acr_map_generator.session import Session

    tri_ll = [(-0.512, 48.912), (-0.5119, 48.912), (-0.51195, 48.9121)]

    # 1. Schema validation
    r_island = RoadsideRun(
        kind="sidewalk",
        side="right",
        start=tri_ll[0],
        end=tri_ll[-1],
        line=tri_ll,
        closed=True,
        profile="a2",
        gutter=True,
        fill="grass",
    )
    assert r_island.closed is True and r_island.fill == "grass" and len(r_island.line) == 3

    with pytest.raises(ValueError, match="ditch"):
        RoadsideRun(kind="ditch", side="left", start=tri_ll[0], end=tri_ll[1], line=tri_ll[:2])
    with pytest.raises(ValueError, match="at least 3"):
        RoadsideRun(kind="sidewalk", side="left", start=tri_ll[0], end=tri_ll[1], line=tri_ll[:2], closed=True)
    with pytest.raises(ValueError, match="only sidewalk"):
        RoadsideRun(kind="guardrail", side="left", start=tri_ll[0], end=tri_ll[1], fill="concrete")

    # 2. TOML serialization & Session.set_roadside_runs roundtrip
    toml_txt = set_roadside_runs(
        "[roadside]\nenabled = true\n",
        [
            {
                "kind": "sidewalk",
                "side": "right",
                "start": list(tri_ll[0]),
                "end": list(tri_ll[-1]),
                "line": [list(p) for p in tri_ll],
                "closed": True,
                "profile": "a2",
                "gutter": True,
                "fill": "concrete",
            }
        ],
    )
    assert "closed = true" in toml_txt and 'fill = "concrete"' in toml_txt and "line = [" in toml_txt

    captured = {"text": "[roadside]\nenabled = true\n"}

    class FakeSession:
        def _roadside_stage(self, key):
            return SimpleNamespace(name=key)

        def _edit_stage_file(self, name, fn):
            captured["text"] = fn(captured["text"])

        def roadside_view(self, key):
            return {"text": captured["text"]}

    Session.set_roadside_runs(
        FakeSession(),
        "ss1",
        [
            {
                "kind": "sidewalk",
                "side": "left",
                "start": list(tri_ll[0]),
                "end": list(tri_ll[-1]),
                "line": [list(p) for p in tri_ll],
                "closed": True,
                "fill": "grass",
            }
        ],
    )
    assert "closed = true" in captured["text"] and 'fill = "grass"' in captured["text"]

    # 3. 3D visual meshes + driveable collision triangles for open & closed free sidewalks
    def flat_ground(q):
        return np.full(len(q), 100.0, dtype=np.float64)

    # Open mixed/free L-shaped sidewalk
    open_pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0]], dtype=np.float64)
    mesh_open, orig_open, col_open = rs._build_free_sidewalk_mesh(
        open_pts, 1.0, 0.0, 0.0, "t2", True, False, "asphalt", flat_ground
    )
    assert mesh_open is not None and orig_open is not None
    assert "sidewalk_curb_1m" in mesh_open.primitives and "sidewalk_asphalt" in mesh_open.primitives
    assert "DitchConcreteHard" in col_open and len(col_open["DitchConcreteHard"][1]) > 0

    # Closed traffic island (both CCW and CW polygons) with all 3 fill choices
    ccw_island = np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 5.0], [3.0, 7.0], [0.0, 5.0]], dtype=np.float64)
    cw_island = ccw_island[::-1].copy()
    for pts_in in (ccw_island, cw_island):
        for fill, expected_vis, expected_col in (
            ("asphalt", "sidewalk_asphalt", "DitchConcreteHard"),
            ("concrete", "sidewalk_concrete", "DitchConcreteHard"),
            ("grass", "sidewalk_grass", "GRS+"),
        ):
            mesh_i, orig_i, col_i = rs._build_free_sidewalk_mesh(
                pts_in, 1.0, 0.0, 0.0, "t2", True, True, fill, flat_ground
            )
            assert mesh_i is not None and orig_i is not None
            assert "sidewalk_curb_1m" in mesh_i.primitives
            assert expected_vis in mesh_i.primitives
            assert expected_col in col_i
            c_verts, c_tris = col_i[expected_col]
            assert len(c_tris) > 0
            # Verify collision winding is upward (+Y in IR coordinates)
            v0, v1, v2 = c_verts[c_tris[:, 0]], c_verts[c_tris[:, 1]], c_verts[c_tris[:, 2]]
            ny = np.cross(v1 - v0, v2 - v0)[:, 1]
            assert np.all(ny >= -1e-6)

    # 4. End-to-end plan_roadside + build_objects + append_free_sidewalk_collision + tape_lines
    class FlatDTM:
        def sample(self, e, n):
            return np.full(np.shape(e), 100.0, dtype=float)

    cl = np.column_stack([np.arange(0.0, 60.0, 2.0), np.zeros(30), np.full(30, 100.0)])
    hw = np.full(30, 3.0)
    cf = np.zeros(30)
    free_runs = [
        {
            "kind": "sidewalk",
            "side": "right",
            "from_m": 10.0,
            "to_m": 20.0,
            "line_en": np.array([[10.0, -5.0], [18.0, -5.0], [18.0, -10.0], [10.0, -10.0]]),
            "closed": True,
            "profile": "a2",
            "gutter": False,
            "fill": "grass",
        },
        {
            "kind": "guardrail",
            "side": "left",
            "from_m": 5.0,
            "to_m": 25.0,
            "line_en": np.array([[5.0, 4.0], [15.0, 4.0], [20.0, 10.0]]),
            "closed": False,
        },
        {
            "kind": "wire_fence",
            "side": "left",
            "from_m": 25.0,
            "to_m": 40.0,
            "line_en": np.array([[25.0, 5.0], [35.0, 5.0], [40.0, 12.0]]),
            "closed": False,
        },
        {
            "kind": "wall",
            "side": "right",
            "from_m": 25.0,
            "to_m": 35.0,
            "line_en": np.array([[25.0, -4.0], [35.0, -6.0]]),
            "closed": False,
        },
        {
            "kind": "hedge",
            "side": "left",
            "from_m": 40.0,
            "to_m": 50.0,
            "line_en": np.array([[40.0, 5.0], [50.0, 8.0]]),
            "closed": False,
        },
        {
            "kind": "barbed_wire",
            "side": "right",
            "from_m": 38.0,
            "to_m": 46.0,
            "line_en": np.array([[38.0, -5.0], [44.0, -5.0], [44.0, -9.0], [38.0, -9.0]]),
            "closed": True,
            "poles": "post",
        },
    ]
    plan = rs.plan_roadside(
        FlatDTM(), cl, hw, cf, RoadsideConfig(enabled=True), runs=free_runs, rule_kinds=set()
    )
    assert len(plan.runs) == len(free_runs)
    # Free sidewalk must NOT carve main road verge
    assert not np.any(plan.sidewalk["left"]) and not np.any(plan.sidewalk["right"])

    bank = CustomMaterialBank()
    block, protos, lines = rs.build_objects(plan, FlatDTM(), cl, hw, cf, (0.0, 0.0), 0.0, 60.0, mat_bank=bank)
    assert block is not None
    # Regression: both stage.json objects block and roadside.geojson must serialize cleanly to JSON (no ndarray)
    assert json.dumps(block)
    geojson_path = tmp_path / "roadside.geojson"
    rs.write_preview(geojson_path, "EPSG:2154", plan, lines, cl, hw)
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert len(gj["features"]) >= len(free_runs)
    tpl_names = set(block["templates"].keys())
    assert any(n.startswith("acrmg_sidewalk_") for n in tpl_names)
    assert "acrmg_guardrail" in tpl_names
    assert "acrmg_line_wire_fence" in tpl_names
    assert "acrmg_retaining_wall" in tpl_names
    assert any(n.startswith("acrmg_hedge_") for n in tpl_names)
    assert {"sidewalk_curb_1m", "sidewalk_grass"} <= set(bank.materials.keys())

    # append_free_sidewalk_collision appends both curb (DitchConcreteHard) and grass deck (GRS+)
    base_pos = np.array([[0.0, 100.0, 0.0], [1.0, 100.0, 0.0], [0.0, 100.0, -1.0]], dtype=np.float64)
    base_mats = {"GRS+": np.array([[0, 1, 2]], dtype=np.int64)}
    surfaces = {"terrain": "GRS+"}
    new_pos, new_mats = rs.append_free_sidewalk_collision(
        base_pos, base_mats, plan, FlatDTM(), None, (0.0, 0.0), surfaces
    )
    assert "DitchConcreteHard" in new_mats and len(new_mats["DitchConcreteHard"]) > 0
    assert len(new_mats["GRS+"]) > 1 and len(new_pos) > len(base_pos)

    # tape_lines + runs_in_metres build a closed loop for a free closed barbed_wire run via CRS projection
    from pyproj import Transformer

    to_en = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    e0, n0 = to_en.transform(-0.512, 48.912)
    cl_fr = np.column_stack([np.linspace(e0 - 30.0, e0 + 30.0, 31), np.full(31, n0), np.full(31, 100.0)])
    s_fr = np.linspace(0.0, 60.0, 31)
    hw_fr = np.full(31, 3.0)
    bw_run = RoadsideRun(
        kind="barbed_wire",
        side="right",
        start=tri_ll[0],
        end=tri_ll[-1],
        line=tri_ll,
        closed=True,
        poles="post",
    )
    fake_stage = SimpleNamespace(
        area=SimpleNamespace(crs="EPSG:2154"),
        config=SimpleNamespace(roadside=RoadsideConfig(enabled=True, runs=[bw_run])),
    )
    tapes = rs.tape_lines(fake_stage, cl_fr, hw_fr, s_fr, 0.0, 60.0)
    assert len(tapes) == 1 and tapes[0]["kind"] == "barbed_wire" and tapes[0]["poles"] == "post"
    # Closed loop returns back to its first point
    assert np.allclose(tapes[0]["line"][0], tapes[0]["line"][-1], atol=1e-6)


def test_vsav_ambulance_livery_assets_and_manifest(tmp_path: Path):
    from acr_map_generator.core.rally import MODELS, OWN_LIVERY, RallyObject
    from acr_map_generator.export import rally_objects as ro
    from acr_map_generator.export.building_library import CustomMaterialBank
    from acr_map_generator.export.rally import Track

    # "vsav" is an additional choice alongside "france" (FR default stays "france")
    assert "vsav" in MODELS["ambulance"] and "france" in MODELS["ambulance"]
    assert OWN_LIVERY["FR"] == "france"
    obj = RallyObject(kind="ambulance", at=(-0.512, 48.912), model="vsav")
    assert obj.model == "vsav"

    # Both PNG assets exist at full 2048x2048 resolution
    veh_dir = Path(__file__).resolve().parents[1] / "src" / "acr_map_generator" / "assets" / "vehicles"
    for fn in ("vsav_id01.png", "vsav_id02.png"):
        assert (veh_dir / fn).is_file()

    # Building a rally_objects block with ambulance model="vsav" emits custom:ambulance_vsav & registers livery in bank
    class FlatDTM:
        def sample(self, e, n):
            return np.full(np.shape(e), 100.0, dtype=float)

    cl = np.column_stack([np.arange(0.0, 60.0, 2.0), np.zeros(30), np.full(30, 100.0)])
    s = np.arange(0.0, 60.0, 2.0)
    hw = np.full(30, 3.0)
    track = Track(cl, (hw, hw), s, FlatDTM())
    bank = CustomMaterialBank()
    block, _ = ro.build(
        [{"kind": "ambulance", "xy": (20.0, 5.0), "heading": 90.0, "model": "vsav"}],
        track,
        (0.0, 0.0),
        livery="france",
        mat_bank=bank,
    )
    assert block is not None
    assert json.dumps(block)
    van_tpl = block["templates"]["acrmg_rally_ambulance_vsav"]
    assert van_tpl["acr_render"]["materials"] == [None, None, "custom:ambulance_vsav"]
    lights_tpl = block["templates"]["acrmg_rally_ambulance_vsav_lights"]
    assert "MI_AmbulanceAccessoriesGlassFrance" in lights_tpl["acr_render"]["materials"][0]
    assert "ambulance_vsav" in bank.vehicle_liveries

    # CustomMaterialBank.write cooks both 2048x2048 BC1 DDS masks and writes custom_materials.json
    manifest_path = bank.write(tmp_path)
    assert manifest_path is not None and manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["ambulance_vsav"]
    assert entry["vehicle_livery"] == "ambulance"
    assert (tmp_path / entry["mask_01"]).is_file()
    assert (tmp_path / entry["mask_02"]).is_file()
    assert set(entry["colors"]) == {
        "BodyColor(R)", "BodyColor(G)", "BodyColor(B)", "BodyColor(C)", "BodyColor(M)", "BodyColor(Y)"
    }


def test_closed_island_smooth_corners_and_domed_ground_fill():
    """Closed traffic islands round sharp clicked corners smoothly and tessellate their interior so a convex ground
    bump inside the island never pokes through the top fill."""
    from acr_map_generator.export.roadside import _build_free_sidewalk_mesh, _smooth_polyline_corners

    tri = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 6.0]], dtype=np.float64)
    smooth = _smooth_polyline_corners(tri, closed=True, max_cut_m=1.1, passes=3)
    assert len(smooth) > len(tri) * 2
    # Bounded Chaikin stays inside the original triangle's bounding box
    assert smooth[:, 0].min() >= -1e-6 and smooth[:, 0].max() <= 10.0 + 1e-6
    assert smooth[:, 1].min() >= -1e-6 and smooth[:, 1].max() <= 6.0 + 1e-6
    # Sharp ~120 deg corners are rounded into gentle consecutive steps (< 35 deg)
    segs = np.roll(smooth, -1, axis=0) - smooth
    segs /= np.maximum(np.hypot(segs[:, 0], segs[:, 1]), 1e-9)[:, None]
    dots = (segs * np.roll(segs, -1, axis=0)).sum(axis=1)
    assert float(dots.min()) > 0.75

    # Domed terrain: +0.35 m bump centered at (5, 2) well above the 0.06 m A2 curb height
    def domed_ground(en: np.ndarray) -> np.ndarray:
        r2 = (en[:, 0] - 5.0) ** 2 + (en[:, 1] - 2.0) ** 2
        return 100.0 + 0.35 * np.exp(-r2 / 4.0)

    mesh, origin, col_map = _build_free_sidewalk_mesh(
        tri,
        sg=1.0,
        ox=0.0,
        oy=0.0,
        profile="a2",
        gutter=False,
        closed=True,
        fill="asphalt",
        ground_fn=domed_ground,
    )
    assert mesh is not None and origin is not None
    # Visual top vertices near the center (5, 2) must rise above 100.35 + 0.06 = 100.41 m
    world_y = mesh.positions[:, 1] + origin[1]
    assert float(world_y.max()) > 100.38
    # Collision vertices must also follow the interior dome
    col_v, _ = col_map["DitchConcreteHard"]
    assert float(col_v[:, 1].max()) > 100.37


def test_road_feel_config_and_micro_relief_layers():
    """Verify [road_feel] TOML persistence and all 4 physical micro-relief layers + terrain_mesh integration."""
    from acr_map_generator.core.road_feel import RoadFeelConfig, read_road_feel, set_road_feel
    from acr_map_generator.export.road_surface_feel import (
        RoadFeelContext,
        braking_corners_from_pacenotes,
        compute_road_relief,
    )
    from acr_map_generator.export.terrain_mesh import Frame, build_tiles

    # 1. Config TOML round-trip
    base_toml = 'schema = "acrmg/stage"\nversion = 1\n'
    assert read_road_feel(base_toml) == RoadFeelConfig().model_dump()
    updated = set_road_feel(base_toml, {"preset": "worn", "intensity": 1.35, "micro_grain": False})
    assert "[road_feel]" in updated
    parsed = read_road_feel(updated)
    assert parsed["preset"] == "worn" and parsed["intensity"] == 1.35 and parsed["micro_grain"] is False
    reset = set_road_feel(updated, RoadFeelConfig().model_dump())
    assert "[road_feel]" not in reset

    # 2. Pacenotes braking-corner extraction (handles make_pacenotes dict)
    pn = {
        "tokens": [
            {"kind": "corner", "severity": "5", "corner_start_gate": 80.0},
            {"kind": "corner", "severity": "2", "corner_start_gate": 160.0},
            {"kind": "corner", "severity": "hairpin", "corner_start_gate": 260.0},
            {"kind": "finish", "distance_m": 400.0},
        ]
    }
    brakes = braking_corners_from_pacenotes(pn, s0=10.0)
    assert brakes == (170.0, 270.0)

    # 3. Direct relief layer tests on a 300 m straight road
    st = np.arange(0.0, 300.0, 0.5)
    hl = np.full((len(st), 1), 3.0)
    hr = np.full((len(st), 1), 3.0)
    cols = np.array([-3.0, -2.25, -1.5, -0.75, 0.0, 0.75, 1.5, 2.25, 3.0])
    road_offs = np.broadcast_to(cols, (len(st), len(cols))).copy()
    px = np.broadcast_to(st[:, None], road_offs.shape)
    py = road_offs.copy()
    z_planar = np.full_like(road_offs, 100.0)

    class BumpyDTM:
        def sample(self, e, n):
            e_a = np.asarray(e, dtype=np.float64)
            # Real 6 m undulation (2 cm) + huge 2 m ravine drop on bridge [100..120] + single LiDAR spike at s=50
            z = 100.0 + 0.020 * np.sin(2.0 * np.pi * e_a / 6.0)
            z = np.where((e_a >= 100.0) & (e_a <= 120.0), 96.0, z)
            z = np.where(np.abs(e_a - 50.0) < 0.3, 104.0, z)
            return z

    sw_left = (st >= 200.0) & (st <= 220.0)
    ctx = RoadFeelContext(
        config=RoadFeelConfig(preset="normandy", intensity=1.0),
        seed="suisse_normande_ss1",
        raw_ground=BumpyDTM(),
        structures=((100.0, 120.0),),
        braking_zones_s=brakes,
        start_s=20.0,
    )
    dz, stats = compute_road_relief(
        ctx, st, road_offs, hl, hr, px, py, z_planar, lambda x, y: (x, -y), sw_left=sw_left
    )
    assert stats["lidar_rms_mm"] > 1.0
    assert stats["profile_rms_mm"] > 3.0
    assert stats["grain_rms_mm"] > 1.0
    assert stats["defects_rms_mm"] > 0.3
    # Start line window [12..28] is smoothly tapered to 0 at s=20
    assert float(np.max(np.abs(dz[st == 20.0]))) < 1e-6
    # Single 4 m LiDAR spike at s=50 was rejected cleanly (< 4.5 cm cap)
    assert float(np.max(np.abs(dz[np.abs(st - 50.0) < 2.0]))) < 0.045
    # Bridge ravine (-4 m) did NOT sink the road; instead bridge expansion joint gives positive pulse near s=100
    assert float(dz[(st >= 108.0) & (st <= 112.0)].min()) > -0.045
    # Left sidewalk edge [200..220] has zero displacement at outermost left column
    assert float(np.max(np.abs(dz[sw_left, 0]))) < 1e-6
    # Left vs right wheel tracks are genuinely asymmetric (L/R micro-grain decorrelation)
    assert float(np.std(dz[:, 2] - dz[:, 6])) > 0.001

    # 4. Full terrain_mesh.build_tiles integration (active vs off)
    class FlatGround:
        bounds = (-20.0, -40.0, 100.0, 40.0)
        res = 1.0

        def sample(self, x, y):
            return np.full(np.shape(x), 100.0, dtype=np.float64)

    cl = np.column_stack([np.arange(0.0, 82.0, 2.0), np.zeros(41)])
    frame = Frame(0.0, 0.0)
    tiles_off = build_tiles(
        FlatGround(), frame, cl, 3.0, "TarmacSmooth", road_z=np.full(41, 100.0), verbose=False,
        road_feel=RoadFeelContext(config=RoadFeelConfig(preset="off"), seed="t"),
    )
    tiles_on = build_tiles(
        FlatGround(), frame, cl, 3.0, "TarmacSmooth", road_z=np.full(41, 100.0), verbose=False,
        road_feel=RoadFeelContext(config=RoadFeelConfig(preset="normandy"), seed="t", raw_ground=FlatGround()),
    )
    road_z_off = np.concatenate([t.positions[t.materials["road_TarmacSmooth"].ravel(), 2] for t in tiles_off if "road_TarmacSmooth" in t.materials])
    road_z_on = np.concatenate([t.positions[t.materials["road_TarmacSmooth"].ravel(), 2] for t in tiles_on if "road_TarmacSmooth" in t.materials])
    assert float(np.ptp(road_z_off)) < 1e-6
    assert float(np.ptp(road_z_on)) > 0.015  # live crown + ruts + micro-grain in collision mesh
    assert len(road_z_on) > len(road_z_off)  # 0.50 m high-res road ribbon
