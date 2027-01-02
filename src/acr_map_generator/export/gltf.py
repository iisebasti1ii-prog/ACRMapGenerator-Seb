"""Minimal binary glTF 2.0 (.glb) writers: one mesh with shared vertex attributes and one primitive per material
(write_glb), or several named meshes, one node each (write_glb_meshes: object prototypes)."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FLOAT, UINT32 = 5126, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def write_glb(
    path: Path,
    positions: np.ndarray,  # (n, 3) float, glTF frame (Y-up, metres)
    normals: np.ndarray | None,  # (n, 3) float, unit; None = positions only
    uvs: np.ndarray | None,  # (n, 2) float; None = none
    primitives: dict[str, np.ndarray],  # material name -> (m, 3) uint32 triangle indices
    mesh_name: str = "mesh",
) -> None:
    blobs: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    offset = 0

    def add(arr: np.ndarray, target: int, acc: dict) -> int:
        nonlocal offset
        data = arr.tobytes()
        pad = (-len(data)) % 4
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
        accessors.append({"bufferView": len(views) - 1, **acc})
        return len(accessors) - 1

    pos = positions.astype(np.float32)
    a_pos = add(
        pos,
        ARRAY_BUFFER,
        {
            "componentType": FLOAT,
            "count": len(pos),
            "type": "VEC3",
            "min": pos.min(axis=0).tolist(),
            "max": pos.max(axis=0).tolist(),
        },
    )
    attrs = {"POSITION": a_pos}
    if normals is not None:
        attrs["NORMAL"] = add(
            normals.astype(np.float32), ARRAY_BUFFER, {"componentType": FLOAT, "count": len(pos), "type": "VEC3"}
        )
    if uvs is not None:
        attrs["TEXCOORD_0"] = add(
            uvs.astype(np.float32), ARRAY_BUFFER, {"componentType": FLOAT, "count": len(pos), "type": "VEC2"}
        )

    materials, prims = [], []
    for name, tris in primitives.items():
        if len(tris) == 0:
            continue
        idx = tris.astype(np.uint32).ravel()
        a_idx = add(
            idx,
            ELEMENT_ARRAY_BUFFER,
            {
                "componentType": UINT32,
                "count": len(idx),
                "type": "SCALAR",
                "min": [int(idx.min())],
                "max": [int(idx.max())],
            },
        )
        materials.append({"name": name, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}})
        prims.append(
            {
                "attributes": dict(attrs),
                "indices": a_idx,
                "material": len(materials) - 1,
                "mode": 4,
            }
        )

    gltf = {
        "asset": {"version": "2.0", "generator": "acr-map-generator"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": mesh_name, "mesh": 0}],
        "meshes": [{"name": mesh_name, "primitives": prims}],
        "materials": materials,
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    bin_ = b"".join(blobs)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)


@dataclass(frozen=True)
class TexturedMesh:
    """Multi-material mesh with TEXCOORD_0 UVs for write_glb_meshes (glTF frame: Y-up, metres)."""

    positions: np.ndarray  # (n, 3) float32
    normals: np.ndarray  # (n, 3) float32
    uvs: np.ndarray | None  # (n, 2) float32 or None
    primitives: dict[str, np.ndarray]  # material name -> (m, 3) uint32 triangle indices


def write_glb_meshes(path: Path, meshes: dict[str, tuple | TexturedMesh]) -> None:
    """Several meshes, one node each, named by key: either a 4/5-tuple (positions (n, 3), normals (n, 3),
    triangles (m, 3), material name[, UVs (n, 2)]) or a TexturedMesh (with optional TEXCOORD_0 and multiple
    material primitives). Positions in the glTF frame (Y-up, metres)."""
    blobs: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    offset = 0

    def add(arr: np.ndarray, target: int, acc: dict) -> int:
        nonlocal offset
        data = arr.tobytes()
        pad = (-len(data)) % 4
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
        accessors.append({"bufferView": len(views) - 1, **acc})
        return len(accessors) - 1

    materials: dict[str, int] = {}
    nodes, gmeshes = [], []
    for name, entry in meshes.items():
        if isinstance(entry, TexturedMesh):
            pos = np.asarray(entry.positions, dtype=np.float32)
            nrm = np.asarray(entry.normals, dtype=np.float32)
            uv = np.asarray(entry.uvs, dtype=np.float32) if entry.uvs is not None else None
            prims_in = entry.primitives
        else:
            pos_, nrm_, tri_, mat_, *uv_ = entry
            pos = np.asarray(pos_, dtype=np.float32)
            nrm = np.asarray(nrm_, dtype=np.float32)
            uv = np.asarray(uv_[0], dtype=np.float32) if uv_ else None
            prims_in = {mat_: np.asarray(tri_, dtype=np.uint32)}
        if not len(pos):
            continue
        attrs = {
            "POSITION": add(
                pos,
                ARRAY_BUFFER,
                {
                    "componentType": FLOAT,
                    "count": len(pos),
                    "type": "VEC3",
                    "min": pos.min(axis=0).tolist(),
                    "max": pos.max(axis=0).tolist(),
                },
            ),
            "NORMAL": add(
                nrm,
                ARRAY_BUFFER,
                {"componentType": FLOAT, "count": len(pos), "type": "VEC3"},
            ),
        }
        if uv is not None and len(uv) == len(pos):
            attrs["TEXCOORD_0"] = add(
                uv,
                ARRAY_BUFFER,
                {"componentType": FLOAT, "count": len(pos), "type": "VEC2"},
            )
        prims = []
        for mat, tri in prims_in.items():
            idx = np.asarray(tri, dtype=np.uint32).ravel()
            if not len(idx):
                continue
            a_idx = add(
                idx,
                ELEMENT_ARRAY_BUFFER,
                {
                    "componentType": UINT32,
                    "count": len(idx),
                    "type": "SCALAR",
                    "min": [int(idx.min())],
                    "max": [int(idx.max())],
                },
            )
            m = materials.setdefault(mat, len(materials))
            prims.append({"attributes": attrs, "indices": a_idx, "material": m, "mode": 4})
        if not prims:
            continue
        gmeshes.append({"name": name, "primitives": prims})
        nodes.append({"name": name, "mesh": len(gmeshes) - 1})

    gltf = {
        "asset": {"version": "2.0", "generator": "acr-map-generator"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gmeshes,
        "materials": [
            {"name": n, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}} for n in materials
        ],
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    bin_ = b"".join(blobs)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)
