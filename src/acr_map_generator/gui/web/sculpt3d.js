// Standalone live 3D terrain brush sculptor (extracted from viewer3d.js for clean upstream upgrades).
import * as THREE from "three";

export function createSculpt3d({ v3, status, wake, setDrive, getStatusShown }) {
  // --- live 3D terrain brush sculptor (non-destructive Δz saved to <stage>.sculpt.npz) ---
  // Accelerated with a 2D XZ spatial triangle grid (DDA raycast < 0.5 ms), local normal recomputation (< 0.3 ms),
  // a local cursor wireframe spotlight (no full-stage 1M-tri wireframe cost), and rAF-coalesced pointer moves.
  const SCULPT_BUCKET = 4.0;
  const TRI_CELL = 16.0;
  const GATE_BUCKET = 32.0;
  const MAX_WIRE_SEGS = 9000;
  const cellId = (x, z) => (x + 32768) * 65536 + (z + 32768);
  const sculpt = {
    on: false,
    wantOn: false,
    clay: true,
    wire: true,
    lockRoad: true,
    brush: "raise", // raise | lower | smooth | flatten | toroad
    radius: 8.0,
    strength: 0.5,
    meshes: [],
    grid: null, // Map(cellId -> [mi, vi, ...]) for 4 m vertex lookup
    triGrid: null, // Map(cellId -> { minY, maxY, tris: [mi, ti, ...] }) for 16 m DDA raycast & local normals
    gateSegs: [], // precomputed main-road gate quads for exact road-lock & "Road level" height
    gateGrid: null, // Map(cellId -> [gi, ...]) 32 m spatial buckets of gate segments
    bounds: null, // { minX, maxX, minY, maxY, minZ, maxZ }
    stamp: 0,
    ring: null,
    wireObj: null,
    wirePos: null,
    wireCenter: null,
    ray: new THREE.Raycaster(),
    ndc: new THREE.Vector2(),
    painting: false,
    pointerId: null,
    targetY: 0,
    strokeMap: null,
    strokeMeshes: new Set(),
    pendingEvt: null,
    lastHit: null,
    undo: [],
    dirty: false,
    resetIndex() {
      this.meshes = [];
      this.grid = null;
      this.triGrid = null;
      this.gateSegs = [];
      this.gateGrid = null;
      this.bounds = null;
      this.undo = [];
      this.dirty = false;
      this.painting = false;
      this.pendingEvt = null;
      this.lastHit = null;
      this.wireCenter = null;
      this.strokeMeshes.clear();
      if (this.ring) this.ring.visible = false;
      if (this.wireObj) this.wireObj.visible = false;
      this.syncButtons();
    },
    ensureIndex() {
      if ((this.triGrid && this.meshes.length) || !v3.root) return;
      // Deduplicate across inPieces() meshes that share the same userData & full vertex/index buffers
      const meshes = [];
      const seenUd = new Set();
      v3.root.traverse((o) => {
        if (o.isMesh && o.userData.isTerrain && !seenUd.has(o.userData)) {
          seenUd.add(o.userData);
          meshes.push(o);
        }
      });
      if (!meshes.length) return;
      const gateSegs = [];
      const gateGrid = new Map();
      const rawGates = v3.gates || [];
      for (let i = 0; i + 1 < rawGates.length; i++) {
        const L0 = rawGates[i][0], R0 = rawGates[i][1];
        const L1 = rawGates[i + 1][0], R1 = rawGates[i + 1][1];
        const c0x = (L0[0] + R0[0]) * 0.5, c0z = (L0[2] + R0[2]) * 0.5;
        const c1x = (L1[0] + R1[0]) * 0.5, c1z = (L1[2] + R1[2]) * 0.5;
        const seg = {
          L0, R0, L1, R1,
          c0x, c0z, dx: c1x - c0x, dz: c1z - c0z,
          len2: (c1x - c0x) ** 2 + (c1z - c0z) ** 2,
          hw: Math.max(Math.hypot(L0[0] - R0[0], L0[2] - R0[2]), Math.hypot(L1[0] - R1[0], L1[2] - R1[2])) * 0.5,
        };
        const gi = gateSegs.length;
        gateSegs.push(seg);
        const x0 = Math.floor(Math.min(L0[0], R0[0], L1[0], R1[0]) / GATE_BUCKET);
        const x1 = Math.floor(Math.max(L0[0], R0[0], L1[0], R1[0]) / GATE_BUCKET);
        const z0 = Math.floor(Math.min(L0[2], R0[2], L1[2], R1[2]) / GATE_BUCKET);
        const z1 = Math.floor(Math.max(L0[2], R0[2], L1[2], R1[2]) / GATE_BUCKET);
        for (let gx = x0; gx <= x1; gx++) {
          for (let gz = z0; gz <= z1; gz++) {
            const gk = cellId(gx, gz);
            let gl = gateGrid.get(gk);
            if (!gl) { gl = []; gateGrid.set(gk, gl); }
            gl.push(gi);
          }
        }
      }
      this.gateSegs = gateSegs;
      this.gateGrid = gateGrid;
      const grid = new Map();
      const triGrid = new Map();
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (let mi = 0; mi < meshes.length; mi++) {
        const o = meshes[mi];
        const g = o.geometry;
        const pa = g.attributes.position.array;
        const na = g.attributes.normal.array;
        const ia = g.index ? g.index.array : null;
        const vCount = pa.length / 3;
        const tCount = (ia ? ia.length : vCount) / 3;
        const lock = new Uint8Array(vCount);
        for (let vi = 0; vi < vCount; vi++) {
          const x = pa[3 * vi], y = pa[3 * vi + 1], z = pa[3 * vi + 2];
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;
          const ri = roadInfoAt(x, z, true);
          if (ri && ri.inRoad) lock[vi] = 1;
          const k = cellId(Math.floor(x / SCULPT_BUCKET), Math.floor(z / SCULPT_BUCKET));
          let list = grid.get(k);
          if (!list) {
            list = [];
            grid.set(k, list);
          }
          list.push(mi, vi);
        }
        o.userData.posArr = pa;
        o.userData.nrmArr = na;
        o.userData.idxArr = ia;
        o.userData.roadLock = lock;
        o.userData.triStamp = new Uint32Array(tCount);
        for (let ti = 0; ti < tCount; ti++) {
          const k3 = ti * 3;
          const a = ia ? ia[k3] : k3;
          const b = ia ? ia[k3 + 1] : k3 + 1;
          const c = ia ? ia[k3 + 2] : k3 + 2;
          const ax = pa[3 * a], ay = pa[3 * a + 1], az = pa[3 * a + 2];
          const bx = pa[3 * b], by = pa[3 * b + 1], bz = pa[3 * b + 2];
          const cx = pa[3 * c], cy = pa[3 * c + 1], cz = pa[3 * c + 2];
          const tMinX = ax < bx ? (ax < cx ? ax : cx) : (bx < cx ? bx : cx);
          const tMaxX = ax > bx ? (ax > cx ? ax : cx) : (bx > cx ? bx : cx);
          const tMinZ = az < bz ? (az < cz ? az : cz) : (bz < cz ? bz : cz);
          const tMaxZ = az > bz ? (az > cz ? az : cz) : (bz > cz ? bz : cz);
          const tMinY = ay < by ? (ay < cy ? ay : cy) : (by < cy ? by : cy);
          const tMaxY = ay > by ? (ay > cy ? ay : cy) : (by > cy ? by : cy);
          const x0 = Math.floor(tMinX / TRI_CELL), x1 = Math.floor(tMaxX / TRI_CELL);
          const z0 = Math.floor(tMinZ / TRI_CELL), z1 = Math.floor(tMaxZ / TRI_CELL);
          for (let gx = x0; gx <= x1; gx++) {
            for (let gz = z0; gz <= z1; gz++) {
              const ck = cellId(gx, gz);
              let cell = triGrid.get(ck);
              if (!cell) {
                cell = { minY: tMinY, maxY: tMaxY, tris: [] };
                triGrid.set(ck, cell);
              } else {
                if (tMinY < cell.minY) cell.minY = tMinY;
                if (tMaxY > cell.maxY) cell.maxY = tMaxY;
              }
              cell.tris.push(mi, ti);
            }
          }
        }
      }
      this.meshes = meshes;
      this.grid = grid;
      this.triGrid = triGrid;
      this.bounds = { minX, maxX, minY, maxY, minZ, maxZ };
      if (!this.ring) {
        const n = 48;
        const pts = [];
        for (let i = 0; i < n; i++) {
          const a = (i / n) * Math.PI * 2;
          pts.push(new THREE.Vector3(Math.cos(a), 0.15, Math.sin(a)));
        }
        const g = new THREE.BufferGeometry().setFromPoints(pts);
        this.ring = new THREE.LineLoop(g, new THREE.LineBasicMaterial({ color: 0x00e5ff, depthTest: false }));
        this.ring.renderOrder = 20;
        this.ring.visible = false;
        v3.scene.add(this.ring);
      }
      if (!this.wireObj) {
        const wp = new Float32Array(MAX_WIRE_SEGS * 6);
        const wg = new THREE.BufferGeometry();
        wg.setAttribute("position", new THREE.BufferAttribute(wp, 3));
        wg.setDrawRange(0, 0);
        this.wirePos = wp;
        this.wireObj = new THREE.LineSegments(
          wg,
          new THREE.LineBasicMaterial({ color: 0x111111, transparent: true, opacity: 0.24, depthWrite: false })
        );
        this.wireObj.frustumCulled = false;
        this.wireObj.renderOrder = 5;
        this.wireObj.visible = false;
        v3.scene.add(this.wireObj);
      }
    },
    syncButtons() {
      const u = document.getElementById("v3-sculpt-undo");
      const s = document.getElementById("v3-sculpt-save");
      if (u) u.disabled = !this.undo.length;
      if (s) s.disabled = !this.dirty;
    },
  };

  function refreshPieceBounds(mesh) {
    const pieces = mesh.userData.pieces && mesh.userData.pieces.length ? mesh.userData.pieces : [mesh];
    const pa = mesh.userData.posArr;
    const ia = mesh.userData.idxArr;
    for (const p of pieces) {
      const geo = p.geometry;
      const dr = geo.drawRange;
      if (!ia || dr.count === Infinity || !geo.boundingBox) {
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        continue;
      }
      const end = Math.min(ia.length, dr.start + dr.count);
      let yMin = Infinity, yMax = -Infinity;
      for (let k = dr.start; k < end; k++) {
        const y = pa[3 * ia[k] + 1];
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
      if (yMin <= yMax) {
        geo.boundingBox.min.y = yMin;
        geo.boundingBox.max.y = yMax;
        geo.boundingSphere = geo.boundingBox.getBoundingSphere(geo.boundingSphere || new THREE.Sphere());
      }
    }
  }

  function setClayColorAt(mesh, vi) {
    const cc = mesh.userData.clayColors;
    const origY = mesh.userData.origY;
    const base = mesh.userData.clayBaseRGB;
    if (!cc || !origY || !base) return;
    const dz = mesh.userData.posArr[3 * vi + 1] - origY[vi];
    let r = base[0], g = base[1], b = base[2];
    if (dz > 0.015) {
      const k = Math.min(1, dz / 1.2);
      r = r + (0.96 - r) * k;
      g = g + (0.40 - g) * k;
      b = b + (0.08 - b) * k;
    } else if (dz < -0.015) {
      const k = Math.min(1, -dz / 1.2);
      r = r + (0.12 - r) * k;
      g = g + (0.52 - g) * k;
      b = b + (0.95 - b) * k;
    }
    cc[3 * vi] = r;
    cc[3 * vi + 1] = g;
    cc[3 * vi + 2] = b;
  }

  function applySculptLook() {
    if (!v3.root) return;
    const showClay = sculpt.on && sculpt.clay;
    if (sculpt.wireObj) sculpt.wireObj.visible = sculpt.on && sculpt.wire && !!sculpt.lastHit;
    v3.root.traverse((o) => {
      if (!o.isMesh || !o.userData.isTerrain) return;
      const g = o.geometry;
      if (showClay && o.userData.clayMat && o.userData.clayColorAttr) {
        g.setAttribute("color", o.userData.clayColorAttr);
        o.material = o.userData.clayMat;
      } else {
        if (o.userData.nativeColorAttr) {
          g.setAttribute("color", o.userData.nativeColorAttr);
        } else if (g.attributes.color) {
          g.deleteAttribute("color");
        }
        const l = o.userData.looks;
        if (l) o.material = (v3.groundChoice ?? l.own) ? l.native : l.aerial;
        else if (o.userData.aerialMat) o.material = o.userData.aerialMat;
      }
    });
    wake();
  }

  function setSculpt(on) {
    sculpt.wantOn = !!on;
    const want = !!on && !v3.many && !!v3.stageKey && !!v3.root;
    sculpt.on = want;
    if (want && v3.drive.on) setDrive(false);
    const bar = document.getElementById("v3-sculpt-bar");
    const btn = document.getElementById("v3-mode-sculpt");
    const orb = document.getElementById("v3-mode-orbit");
    const dzOut = document.getElementById("v3-sculpt-dz");
    if (bar) bar.hidden = !want;
    if (btn) btn.classList.toggle("on", want);
    if (orb) orb.classList.toggle("on", !want && !v3.drive.on);
    if (dzOut && !want) dzOut.textContent = "";
    if (v3.controls) {
      v3.controls.enableRotate = !want;
      if (want) sculpt.ensureIndex();
    }
    applySculptLook();
    if (sculpt.ring) sculpt.ring.visible = false;
    if (sculpt.wireObj && !want) sculpt.wireObj.visible = false;
    if (!want) sculpt.pendingEvt = null;
    if (v3.renderer) v3.renderer.domElement.style.cursor = want ? "crosshair" : "";
    if (want) status("map.v3.sculpt.hint");
    else if (getStatusShown() && getStatusShown()[0] === "map.v3.sculpt.hint") status(null);
    sculpt.syncButtons();
    wake();
  }

  // Fast 2D DDA + Möller-Trumbore raycaster over the 16 m spatial triangle grid (< 0.5 ms on 1M+ triangles)
  function fastTerrainHit(e) {
    sculpt.ensureIndex();
    if (!sculpt.triGrid || !sculpt.bounds) return null;
    const r = v3.renderer.domElement.getBoundingClientRect();
    sculpt.ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    sculpt.ray.setFromCamera(sculpt.ndc, v3.camera);
    const o = sculpt.ray.ray.origin, d = sculpt.ray.ray.direction;
    const ox = o.x, oy = o.y, oz = o.z;
    const dx = d.x, dy = d.y, dz = d.z;
    const B = sculpt.bounds;
    let tMin = 0, tMax = 1e9;
    const clip = (orig, dir, lo, hi) => {
      if (Math.abs(dir) < 1e-12) return orig >= lo && orig <= hi;
      let t1 = (lo - orig) / dir, t2 = (hi - orig) / dir;
      if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
      if (t1 > tMin) tMin = t1;
      if (t2 < tMax) tMax = t2;
      return tMin <= tMax;
    };
    if (!clip(ox, dx, B.minX - 1, B.maxX + 1)) return null;
    if (!clip(oy, dy, B.minY - 50, B.maxY + 50)) return null;
    if (!clip(oz, dz, B.minZ - 1, B.maxZ + 1)) return null;

    let bestT = Infinity, bestMi = -1, bestA = 0, bestB = 0, bestC = 0;
    const testCell = (gx, gz, t0, t1) => {
      const cell = sculpt.triGrid.get(cellId(gx, gz));
      if (!cell) return;
      const ry0 = oy + dy * t0, ry1 = oy + dy * t1;
      const rLo = ry0 < ry1 ? ry0 : ry1, rHi = ry0 > ry1 ? ry0 : ry1;
      if (rHi < cell.minY - 2.0 || rLo > cell.maxY + 2.0) return;
      const tris = cell.tris;
      for (let k = 0; k < tris.length; k += 2) {
        const mi = tris[k], ti = tris[k + 1];
        const m = sculpt.meshes[mi];
        const pa = m.userData.posArr, ia = m.userData.idxArr;
        const k3 = ti * 3;
        const a = ia ? ia[k3] : k3, b = ia ? ia[k3 + 1] : k3 + 1, c = ia ? ia[k3 + 2] : k3 + 2;
        const ax = pa[3 * a], ay = pa[3 * a + 1], az = pa[3 * a + 2];
        const e1x = pa[3 * b] - ax, e1y = pa[3 * b + 1] - ay, e1z = pa[3 * b + 2] - az;
        const e2x = pa[3 * c] - ax, e2y = pa[3 * c + 1] - ay, e2z = pa[3 * c + 2] - az;
        const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (det > -1e-9 && det < 1e-9) continue;
        const inv = 1 / det;
        const tx = ox - ax, ty = oy - ay, tz = oz - az;
        const u = (tx * px + ty * py + tz * pz) * inv;
        if (u < -1e-5 || u > 1.00001) continue;
        const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
        const v = (dx * qx + dy * qy + dz * qz) * inv;
        if (v < -1e-5 || u + v > 1.00001) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (t > 0.01 && t < bestT) {
          bestT = t;
          bestMi = mi;
          bestA = a;
          bestB = b;
          bestC = c;
        }
      }
    };

    if (Math.abs(dx) < 1e-9 && Math.abs(dz) < 1e-9) {
      testCell(Math.floor(ox / TRI_CELL), Math.floor(oz / TRI_CELL), tMin, tMax);
    } else {
      const startX = ox + dx * tMin, startZ = oz + dz * tMin;
      let gx = Math.floor(startX / TRI_CELL);
      let gz = Math.floor(startZ / TRI_CELL);
      const stepX = dx > 0 ? 1 : -1;
      const stepZ = dz > 0 ? 1 : -1;
      const tDeltaX = Math.abs(dx) > 1e-12 ? Math.abs(TRI_CELL / dx) : 1e30;
      const tDeltaZ = Math.abs(dz) > 1e-12 ? Math.abs(TRI_CELL / dz) : 1e30;
      let tMaxX = Math.abs(dx) > 1e-12 ? tMin + ((gx + (dx > 0 ? 1 : 0)) * TRI_CELL - startX) / dx : 1e30;
      let tMaxZ = Math.abs(dz) > 1e-12 ? tMin + ((gz + (dz > 0 ? 1 : 0)) * TRI_CELL - startZ) / dz : 1e30;
      let tCur = tMin;
      for (let step = 0; step < 450 && tCur <= tMax && tCur < bestT; step++) {
        const tNext = tMaxX < tMaxZ ? tMaxX : tMaxZ;
        testCell(gx, gz, tCur, tNext < tMax ? tNext : tMax);
        if (bestT <= tNext) break;
        tCur = tNext;
        if (tMaxX < tMaxZ) {
          gx += stepX;
          tMaxX += tDeltaX;
        } else {
          gz += stepZ;
          tMaxZ += tDeltaZ;
        }
      }
    }
    if (bestMi < 0) return null;
    return {
      point: new THREE.Vector3(ox + dx * bestT, oy + dy * bestT, oz + dz * bestT),
      object: sculpt.meshes[bestMi],
      face: { a: bestA, b: bestB, c: bestC },
    };
  }

  function updateLocalWire(pt, force = false) {
    if (!sculpt.wireObj || !sculpt.on || !sculpt.wire || !sculpt.triGrid) {
      if (sculpt.wireObj) sculpt.wireObj.visible = false;
      return;
    }
    if (!force && sculpt.wireCenter && Math.hypot(pt.x - sculpt.wireCenter[0], pt.z - sculpt.wireCenter[1]) < 3.0) {
      sculpt.wireObj.visible = true;
      return;
    }
    sculpt.wireCenter = [pt.x, pt.z];
    const R = Math.max(18, Math.min(42, sculpt.radius * 2.8));
    const R2 = R * R;
    const x0 = Math.floor((pt.x - R) / TRI_CELL), x1 = Math.floor((pt.x + R) / TRI_CELL);
    const z0 = Math.floor((pt.z - R) / TRI_CELL), z1 = Math.floor((pt.z + R) / TRI_CELL);
    const wp = sculpt.wirePos;
    const stamp = ++sculpt.stamp;
    let seg = 0;
    for (let gx = x0; gx <= x1 && seg < MAX_WIRE_SEGS - 3; gx++) {
      for (let gz = z0; gz <= z1 && seg < MAX_WIRE_SEGS - 3; gz++) {
        const cell = sculpt.triGrid.get(cellId(gx, gz));
        if (!cell) continue;
        const tris = cell.tris;
        for (let k = 0; k < tris.length && seg < MAX_WIRE_SEGS - 3; k += 2) {
          const mi = tris[k], ti = tris[k + 1];
          const m = sculpt.meshes[mi];
          if (m.userData.triStamp[ti] === stamp) continue;
          m.userData.triStamp[ti] = stamp;
          const pa = m.userData.posArr, ia = m.userData.idxArr;
          const k3 = ti * 3;
          const a = ia ? ia[k3] : k3, b = ia ? ia[k3 + 1] : k3 + 1, c = ia ? ia[k3 + 2] : k3 + 2;
          const ax = pa[3 * a], ay = pa[3 * a + 1] + 0.03, az = pa[3 * a + 2];
          const dx = ax - pt.x, dz = az - pt.z;
          if (dx * dx + dz * dz > R2) continue;
          const bx = pa[3 * b], by = pa[3 * b + 1] + 0.03, bz = pa[3 * b + 2];
          const cx = pa[3 * c], cy = pa[3 * c + 1] + 0.03, cz = pa[3 * c + 2];
          let o = seg * 6;
          wp[o++] = ax; wp[o++] = ay; wp[o++] = az; wp[o++] = bx; wp[o++] = by; wp[o++] = bz;
          wp[o++] = bx; wp[o++] = by; wp[o++] = bz; wp[o++] = cx; wp[o++] = cy; wp[o++] = cz;
          wp[o++] = cx; wp[o++] = cy; wp[o++] = cz; wp[o++] = ax; wp[o++] = ay; wp[o++] = az;
          seg += 3;
        }
      }
    }
    const wg = sculpt.wireObj.geometry;
    wg.setDrawRange(0, seg * 2);
    wg.attributes.position.needsUpdate = true;
    sculpt.wireObj.visible = seg > 0;
  }

  function recomputeLocalNormals(cx, cz, radius) {
    const innerR = radius + 2.5;
    const innerR2 = innerR * innerR;
    const outerR = radius + 10.0;
    const bx0 = Math.floor((cx - innerR) / SCULPT_BUCKET), bx1 = Math.floor((cx + innerR) / SCULPT_BUCKET);
    const bz0 = Math.floor((cz - innerR) / SCULPT_BUCKET), bz1 = Math.floor((cz + innerR) / SCULPT_BUCKET);
    const nrmVerts = [];
    const touched = new Set();
    for (let bx = bx0; bx <= bx1; bx++) {
      for (let bz = bz0; bz <= bz1; bz++) {
        const list = sculpt.grid.get(cellId(bx, bz));
        if (!list) continue;
        for (let k = 0; k < list.length; k += 2) {
          const mi = list[k], vi = list[k + 1];
          const m = sculpt.meshes[mi];
          const pa = m.userData.posArr;
          const dx = pa[3 * vi] - cx, dz = pa[3 * vi + 2] - cz;
          if (dx * dx + dz * dz > innerR2) continue;
          const na = m.userData.nrmArr;
          na[3 * vi] = 0;
          na[3 * vi + 1] = 0;
          na[3 * vi + 2] = 0;
          nrmVerts.push(mi, vi);
          touched.add(mi);
        }
      }
    }
    if (!nrmVerts.length) return;
    const gx0 = Math.floor((cx - outerR) / TRI_CELL), gx1 = Math.floor((cx + outerR) / TRI_CELL);
    const gz0 = Math.floor((cz - outerR) / TRI_CELL), gz1 = Math.floor((cz + outerR) / TRI_CELL);
    const stamp = ++sculpt.stamp;
    for (let gx = gx0; gx <= gx1; gx++) {
      for (let gz = gz0; gz <= gz1; gz++) {
        const cell = sculpt.triGrid.get(cellId(gx, gz));
        if (!cell) continue;
        const tris = cell.tris;
        for (let k = 0; k < tris.length; k += 2) {
          const mi = tris[k], ti = tris[k + 1];
          const m = sculpt.meshes[mi];
          if (m.userData.triStamp[ti] === stamp) continue;
          m.userData.triStamp[ti] = stamp;
          const pa = m.userData.posArr, na = m.userData.nrmArr, ia = m.userData.idxArr;
          const k3 = ti * 3;
          const a = ia ? ia[k3] : k3, b = ia ? ia[k3 + 1] : k3 + 1, c = ia ? ia[k3 + 2] : k3 + 2;
          const ax = pa[3 * a], ay = pa[3 * a + 1], az = pa[3 * a + 2];
          const bx = pa[3 * b], by = pa[3 * b + 1], bz = pa[3 * b + 2];
          const cxp = pa[3 * c], cyp = pa[3 * c + 1], czp = pa[3 * c + 2];
          const inA = (ax - cx) * (ax - cx) + (az - cz) * (az - cz) <= innerR2;
          const inB = (bx - cx) * (bx - cx) + (bz - cz) * (bz - cz) <= innerR2;
          const inC = (cxp - cx) * (cxp - cx) + (czp - cz) * (czp - cz) <= innerR2;
          if (!inA && !inB && !inC) continue;
          const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
          const e2x = cxp - ax, e2y = cyp - ay, e2z = czp - az;
          const nx = e1y * e2z - e1z * e2y;
          const ny = e1z * e2x - e1x * e2z;
          const nz = e1x * e2y - e1y * e2x;
          if (inA) { na[3 * a] += nx; na[3 * a + 1] += ny; na[3 * a + 2] += nz; }
          if (inB) { na[3 * b] += nx; na[3 * b + 1] += ny; na[3 * b + 2] += nz; }
          if (inC) { na[3 * c] += nx; na[3 * c + 1] += ny; na[3 * c + 2] += nz; }
        }
      }
    }
    for (let k = 0; k < nrmVerts.length; k += 2) {
      const mi = nrmVerts[k], vi = nrmVerts[k + 1];
      const na = sculpt.meshes[mi].userData.nrmArr;
      const o = 3 * vi;
      const len = Math.hypot(na[o], na[o + 1], na[o + 2]);
      if (len > 1e-9) {
        na[o] /= len; na[o + 1] /= len; na[o + 2] /= len;
      } else {
        na[o] = 0; na[o + 1] = 1; na[o + 2] = 0;
      }
    }
    for (const mi of touched) {
      sculpt.meshes[mi].geometry.attributes.normal.needsUpdate = true;
    }
  }

  function roadInfoAt(x, z, nearOnly = false) {
    const segs = sculpt.gateSegs;
    const ggrid = sculpt.gateGrid;
    if (!segs || !segs.length || !ggrid) return null;
    const cx = Math.floor(x / GATE_BUCKET), cz = Math.floor(z / GATE_BUCKET);
    let bestD2 = Infinity, bestSeg = null, bestT = 0;
    const evalSeg = (gi) => {
      const s = segs[gi];
      let t = 0;
      if (s.len2 > 1e-9) {
        t = ((x - s.c0x) * s.dx + (z - s.c0z) * s.dz) / s.len2;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
      }
      const qx = s.c0x + t * s.dx, qz = s.c0z + t * s.dz;
      const d2 = (x - qx) * (x - qx) + (z - qz) * (z - qz);
      if (d2 < bestD2) {
        bestD2 = d2;
        bestSeg = s;
        bestT = t;
      }
    };
    const maxRad = nearOnly ? 1 : 3;
    for (let rad = 0; rad <= maxRad; rad++) {
      for (let dx = -rad; dx <= rad; dx++) {
        for (let dz = -rad; dz <= rad; dz++) {
          if (rad > 0 && Math.abs(dx) !== rad && Math.abs(dz) !== rad) continue;
          const list = ggrid.get(cellId(cx + dx, cz + dz));
          if (!list) continue;
          for (let k = 0; k < list.length; k++) evalSeg(list[k]);
        }
      }
      if (bestSeg && rad >= 1) break;
    }
    if (!bestSeg && !nearOnly) {
      for (let i = 0; i < segs.length; i++) evalSeg(i);
    }
    if (!bestSeg) return null;
    const t = bestT;
    const lx = bestSeg.L0[0] + t * (bestSeg.L1[0] - bestSeg.L0[0]);
    const ly = bestSeg.L0[1] + t * (bestSeg.L1[1] - bestSeg.L0[1]);
    const lz = bestSeg.L0[2] + t * (bestSeg.L1[2] - bestSeg.L0[2]);
    const rx = bestSeg.R0[0] + t * (bestSeg.R1[0] - bestSeg.R0[0]);
    const ry = bestSeg.R0[1] + t * (bestSeg.R1[1] - bestSeg.R0[1]);
    const rz = bestSeg.R0[2] + t * (bestSeg.R1[2] - bestSeg.R0[2]);
    const vx = lx - rx, vz = lz - rz;
    const v2 = vx * vx + vz * vz;
    const u = v2 > 1e-9 ? ((x - rx) * vx + (z - rz) * vz) / v2 : 0.5;
    const inRoad = u >= -0.02 && u <= 1.02 && bestD2 <= (bestSeg.hw + 0.35) ** 2;
    const edgeY = u >= 1 ? ly : u <= 0 ? ry : ry + u * (ly - ry);
    return { inRoad, edgeY };
  }

  function nearestRoadY(x, z) {
    const ri = roadInfoAt(x, z, false);
    if (ri) return ri.edgeY;
    if (v3.line && v3.line.pts && v3.line.pts.length) {
      let bestD2 = Infinity, bestY = null;
      for (const p of v3.line.pts) {
        const ex = p.x - x, ez = p.z - z;
        const d2 = ex * ex + ez * ez;
        if (d2 < bestD2) {
          bestD2 = d2;
          bestY = p.y - 0.15;
        }
      }
      return bestY;
    }
    return null;
  }

  function showRingAt(hit) {
    if (!sculpt.ring) return;
    sculpt.lastHit = hit;
    const pt = hit.point;
    sculpt.ring.position.set(pt.x, pt.y + 0.18, pt.z);
    sculpt.ring.scale.set(sculpt.radius, 1, sculpt.radius);
    sculpt.ring.material.color.setHex(
      sculpt.brush === "lower"
        ? 0x29b6f6
        : sculpt.brush === "smooth"
        ? 0x26a69a
        : sculpt.brush === "flatten"
        ? 0xce93d8
        : sculpt.brush === "toroad"
        ? 0x00e676
        : 0xffb300
    );
    sculpt.ring.visible = true;
    const dzOut = document.getElementById("v3-sculpt-dz");
    if (dzOut && hit.face && hit.object.userData.origY) {
      if (sculpt.brush === "toroad") {
        const ry = nearestRoadY(pt.x, pt.z);
        if (ry !== null) {
          const dr = pt.y - ry;
          dzOut.textContent = `ΔR ${dr >= 0 ? "+" : ""}${dr.toFixed(2)} m`;
          return;
        }
      }
      const m = hit.object;
      const pa = m.userData.posArr;
      const oy = m.userData.origY;
      const dz = (pa[3 * hit.face.a + 1] - oy[hit.face.a] + pa[3 * hit.face.b + 1] - oy[hit.face.b] + pa[3 * hit.face.c + 1] - oy[hit.face.c]) / 3;
      dzOut.textContent = `Δz ${dz >= 0 ? "+" : ""}${dz.toFixed(2)} m`;
    }
  }

  function applyBrushAt(pt, altInvert) {
    sculpt.ensureIndex();
    if (!sculpt.grid) return;
    const R = sculpt.radius;
    const R2 = R * R;
    const cx = pt.x, cz = pt.z;
    const bx0 = Math.floor((cx - R) / SCULPT_BUCKET), bx1 = Math.floor((cx + R) / SCULPT_BUCKET);
    const bz0 = Math.floor((cz - R) / SCULPT_BUCKET), bz1 = Math.floor((cz + R) / SCULPT_BUCKET);
    const hits = [];
    let sumW = 0, sumY = 0;
    const lockRoad = sculpt.lockRoad;
    for (let bx = bx0; bx <= bx1; bx++) {
      for (let bz = bz0; bz <= bz1; bz++) {
        const list = sculpt.grid.get(cellId(bx, bz));
        if (!list) continue;
        for (let k = 0; k < list.length; k += 2) {
          const mi = list[k], vi = list[k + 1];
          const m = sculpt.meshes[mi];
          const pa = m.userData.posArr;
          const dx = pa[3 * vi] - cx, dz = pa[3 * vi + 2] - cz;
          const d2 = dx * dx + dz * dz;
          if (d2 >= R2) continue;
          const u = Math.sqrt(d2) / R;
          const f =
            sculpt.brush === "toroad" || sculpt.brush === "flatten"
              ? u <= 0.45
                ? 1.0
                : 0.5 * (1 + Math.cos((Math.PI * (u - 0.45)) / 0.55))
              : 0.5 * (1 + Math.cos(Math.PI * u));
          const y = pa[3 * vi + 1];
          sumW += f;
          sumY += f * y;
          if (lockRoad && m.userData.roadLock && m.userData.roadLock[vi]) continue;
          hits.push(mi, vi, f, y);
        }
      }
    }
    if (!hits.length) return;
    const avgY = sumW > 0 ? sumY / sumW : pt.y;
    const touched = new Set();
    const mode = sculpt.brush;
    const st = sculpt.strength;
    let yLo = Infinity, yHi = -Infinity;
    for (let k = 0; k < hits.length; k += 4) {
      const mi = hits[k], vi = hits[k + 1], f = hits[k + 2], y = hits[k + 3];
      const sk = `${mi}:${vi}`;
      if (sculpt.strokeMap && !sculpt.strokeMap.has(sk)) sculpt.strokeMap.set(sk, y);
      let ny = y;
      if (mode === "raise" || mode === "lower") {
        const sign = (mode === "raise" ? 1 : -1) * (altInvert ? -1 : 1);
        ny = y + sign * st * 0.45 * f;
      } else if (mode === "flatten") {
        ny = y + (sculpt.targetY - y) * Math.min(1, st * 0.55 * f);
      } else if (mode === "smooth") {
        ny = y + (avgY - y) * Math.min(1, st * 0.55 * f);
      } else if (mode === "toroad") {
        const pa = sculpt.meshes[mi].userData.posArr;
        const ry = nearestRoadY(pa[3 * vi], pa[3 * vi + 2]);
        if (ry !== null && (!altInvert || y > ry)) {
          ny = y + (ry - y) * Math.min(1, st * 0.65 * f);
        }
      }
      if (ny !== y) {
        const m = sculpt.meshes[mi];
        m.userData.posArr[3 * vi + 1] = ny;
        setClayColorAt(m, vi);
        touched.add(mi);
        sculpt.strokeMeshes.add(mi);
        if (ny < yLo) yLo = ny;
        if (ny > yHi) yHi = ny;
      }
    }
    if (!touched.size) return;
    if (yLo < sculpt.bounds.minY) sculpt.bounds.minY = yLo;
    if (yHi > sculpt.bounds.maxY) sculpt.bounds.maxY = yHi;
    const gx0 = Math.floor((cx - R) / TRI_CELL), gx1 = Math.floor((cx + R) / TRI_CELL);
    const gz0 = Math.floor((cz - R) / TRI_CELL), gz1 = Math.floor((cz + R) / TRI_CELL);
    for (let gx = gx0; gx <= gx1; gx++) {
      for (let gz = gz0; gz <= gz1; gz++) {
        const cell = sculpt.triGrid.get(cellId(gx, gz));
        if (!cell) continue;
        if (yLo < cell.minY) cell.minY = yLo;
        if (yHi > cell.maxY) cell.maxY = yHi;
      }
    }
    for (const mi of touched) {
      const m = sculpt.meshes[mi];
      m.geometry.attributes.position.needsUpdate = true;
      if (sculpt.clay && m.userData.clayColorAttr) m.userData.clayColorAttr.needsUpdate = true;
    }
    recomputeLocalNormals(cx, cz, R);
    updateLocalWire(pt, true);
    sculpt.dirty = true;
    sculpt.syncButtons();
    wake();
  }

  function stepSculptFrame() {
    const e = sculpt.pendingEvt;
    if (!e || !sculpt.on || v3.drive.on) return;
    sculpt.pendingEvt = null;
    const hit = fastTerrainHit(e);
    if (!hit) {
      if (sculpt.ring) sculpt.ring.visible = false;
      if (sculpt.wireObj) sculpt.wireObj.visible = false;
      wake();
      return;
    }
    showRingAt(hit);
    updateLocalWire(hit.point, false);
    if (sculpt.painting && e.pointerId === sculpt.pointerId) {
      applyBrushAt(hit.point, e.altKey);
    }
    wake();
  }

  function wireSculpt(canvas) {
    canvas.addEventListener(
      "pointerdown",
      (e) => {
        if (!sculpt.on || v3.drive.on) return;
        if (e.button !== 0 || e.ctrlKey || e.shiftKey || e.metaKey) return;
        sculpt.ensureIndex();
        const hit = fastTerrainHit(e);
        if (!hit) return;
        e.stopPropagation();
        sculpt.painting = true;
        sculpt.pointerId = e.pointerId;
        sculpt.targetY = hit.point.y;
        sculpt.strokeMap = new Map();
        sculpt.strokeMeshes.clear();
        canvas.setPointerCapture(e.pointerId);
        showRingAt(hit);
        applyBrushAt(hit.point, e.altKey);
      },
      { capture: true }
    );
    canvas.addEventListener("pointermove", (e) => {
      if (!sculpt.on || v3.drive.on) return;
      sculpt.pendingEvt = { clientX: e.clientX, clientY: e.clientY, altKey: e.altKey, pointerId: e.pointerId };
      wake();
    });
    const finish = (e) => {
      if (!sculpt.painting || e.pointerId !== sculpt.pointerId) return;
      sculpt.painting = false;
      sculpt.pointerId = null;
      if (sculpt.strokeMap && sculpt.strokeMap.size) {
        sculpt.undo.push(sculpt.strokeMap);
        if (sculpt.undo.length > 40) sculpt.undo.shift();
      }
      sculpt.strokeMap = null;
      for (const mi of sculpt.strokeMeshes) refreshPieceBounds(sculpt.meshes[mi]);
      sculpt.strokeMeshes.clear();
      sculpt.syncButtons();
      wake();
    };
    canvas.addEventListener("pointerup", finish);
    canvas.addEventListener("pointercancel", finish);
    document.addEventListener("keydown", (e) => {
      if (!sculpt.on || !v3.visible) return;
      if (e.key === "[" || e.key === "]") {
        const step = sculpt.radius < 3 ? 0.5 : sculpt.radius < 10 ? 1 : 2;
        sculpt.radius = Math.max(0.5, Math.min(30, +(sculpt.radius + (e.key === "]" ? step : -step)).toFixed(2)));
        const sr = document.getElementById("v3-sculpt-r");
        if (sr) sr.value = String(sculpt.radius);
        const srv = document.getElementById("v3-sculpt-rv");
        if (srv) srv.textContent = `${Number(sculpt.radius.toFixed(2))} m`;
        if (sculpt.lastHit) {
          showRingAt(sculpt.lastHit);
          updateLocalWire(sculpt.lastHit.point, true);
        }
        wake();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        sculptUndo();
      }
    });
  }

  function sculptUndo() {
    const last = sculpt.undo.pop();
    if (!last) return;
    const touched = new Set();
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const [sk, oldY] of last.entries()) {
      const [mi, vi] = sk.split(":").map(Number);
      const m = sculpt.meshes[mi];
      const pa = m.userData.posArr;
      pa[3 * vi + 1] = oldY;
      const x = pa[3 * vi], z = pa[3 * vi + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
      setClayColorAt(m, vi);
      touched.add(mi);
    }
    for (const mi of touched) {
      const m = sculpt.meshes[mi];
      m.geometry.attributes.position.needsUpdate = true;
      if (sculpt.clay && m.userData.clayColorAttr) m.userData.clayColorAttr.needsUpdate = true;
      refreshPieceBounds(m);
    }
    if (minX <= maxX) {
      const cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
      recomputeLocalNormals(cx, cz, Math.hypot(maxX - minX, maxZ - minZ) / 2 + 2);
    }
    if (sculpt.lastHit) updateLocalWire(sculpt.lastHit.point, true);
    sculpt.dirty = sculpt.undo.length > 0;
    sculpt.syncButtons();
    wake();
  }

  async function sculptSave() {
    if (!v3.stageKey || !sculpt.meshes.length) return;
    const tris = [];
    for (const m of sculpt.meshes) {
      const g = m.geometry;
      const pos = g.attributes.position;
      const baseY = m.userData.baseY;
      if (!baseY) continue;
      const idx = g.index;
      const count = idx ? idx.count : pos.count;
      for (let k = 0; k + 2 < count; k += 3) {
        const a = idx ? idx.getX(k) : k;
        const b = idx ? idx.getX(k + 1) : k + 1;
        const c = idx ? idx.getX(k + 2) : k + 2;
        const da = pos.getY(a) - baseY[a];
        const db = pos.getY(b) - baseY[b];
        const dc = pos.getY(c) - baseY[c];
        if (Math.abs(da) < 0.005 && Math.abs(db) < 0.005 && Math.abs(dc) < 0.005) continue;
        tris.push([
          +pos.getX(a).toFixed(3), +pos.getZ(a).toFixed(3), +da.toFixed(4),
          +pos.getX(b).toFixed(3), +pos.getZ(b).toFixed(3), +db.toFixed(4),
          +pos.getX(c).toFixed(3), +pos.getZ(c).toFixed(3), +dc.toFixed(4),
        ]);
      }
    }
    if (!tris.length) {
      sculpt.dirty = false;
      sculpt.syncButtons();
      return;
    }
    const btn = document.getElementById("v3-sculpt-save");
    if (btn) btn.disabled = true;
    try {
      const res = await window.pywebview.api.apply_sculpt_3d(v3.stageKey, tris);
      if (res && res.error) throw new Error(res.error);
      for (const m of sculpt.meshes) {
        const pos = m.geometry.attributes.position;
        const by = m.userData.baseY;
        for (let i = 0; i < pos.count; i++) by[i] = pos.getY(i);
      }
      sculpt.undo = [];
      sculpt.dirty = false;
      sculpt.syncButtons();
      status("map.v3.sculpt.saved", { area: Math.round(res.area_m2 || 0), dz: Number(res.max_abs_dz || 0).toFixed(2) });
      if (window.viewer3d && window.viewer3d.onSculptChanged) window.viewer3d.onSculptChanged(res);
    } catch (e) {
      status("map.v3.cannotShow", { error: e.message });
      sculpt.syncButtons();
    }
  }

  async function sculptReset() {
    if (!v3.stageKey) return;
    if (!confirm(t("terrain.sculpt3d.clearConfirm"))) return;
    try {
      const res = await window.pywebview.api.clear_sculpt(v3.stageKey);
      if (res && res.error) throw new Error(res.error);
      for (const m of sculpt.meshes) {
        const g = m.geometry;
        const pos = g.attributes.position;
        const oy = m.userData.origY;
        if (!oy) continue;
        for (let i = 0; i < pos.count; i++) {
          pos.setY(i, oy[i]);
          setClayColorAt(m, i);
        }
        m.userData.baseY = oy.slice();
        pos.needsUpdate = true;
        if (sculpt.clay && m.userData.clayColorAttr) m.userData.clayColorAttr.needsUpdate = true;
        g.computeVertexNormals();
        refreshPieceBounds(m);
      }
      if (sculpt.lastHit) updateLocalWire(sculpt.lastHit.point, true);
      sculpt.undo = [];
      sculpt.dirty = false;
      sculpt.syncButtons();
      status("terrain.sculpt3d.cleared");
      wake();
      if (window.viewer3d && window.viewer3d.onSculptChanged) window.viewer3d.onSculptChanged(res);
    } catch (e) {
      status("map.v3.cannotShow", { error: e.message });
    }
  }

  function initTerrainMesh(o, g, code, aerial, stencil) {
    o.userData.aerialMat = aerial;
    o.userData.isTerrain = true;
    o.userData.surfaceCode = code || "";
    o.userData.pieces = [];
    const pa = g.attributes.position;
    const by = new Float32Array(pa.count);
    for (let k = 0; k < pa.count; k++) by[k] = pa.getY(k);
    o.userData.baseY = by;
    o.userData.origY = by.slice();
    o.userData.nativeColorAttr = g.attributes.color ? new THREE.BufferAttribute(g.attributes.color.array.slice(), 3) : null;
    const isRoad = /^(TSD|GD0|CAT|RoadLine|DitchConcrete)/i.test(code || "");
    o.userData.isRoad = isRoad;
    const baseRGB = isRoad ? [0.30, 0.31, 0.33] : [0.64, 0.67, 0.59];
    o.userData.clayBaseRGB = baseRGB;
    const cc = new Float32Array(pa.count * 3);
    for (let k = 0; k < pa.count; k++) {
      cc[3 * k] = baseRGB[0];
      cc[3 * k + 1] = baseRGB[1];
      cc[3 * k + 2] = baseRGB[2];
    }
    o.userData.clayColors = cc;
    o.userData.clayColorAttr = new THREE.BufferAttribute(cc, 3);
    o.userData.clayMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.0,
      ...stencil,
    });
  }

  function wireSculptHud() {
    const scBtn = document.getElementById("v3-mode-sculpt");
    if (scBtn) scBtn.onclick = () => setSculpt(!sculpt.on);
    for (const b of document.querySelectorAll("#v3-sculpt-bar [data-brush]")) {
      b.onclick = () => {
        sculpt.brush = b.dataset.brush;
        for (const x of document.querySelectorAll("#v3-sculpt-bar [data-brush]")) x.classList.toggle("on", x === b);
        wake();
      };
    }
    const sr = document.getElementById("v3-sculpt-r");
    const ss = document.getElementById("v3-sculpt-s");
    if (sr) {
      sr.oninput = () => {
        sculpt.radius = Number(sr.value);
        document.getElementById("v3-sculpt-rv").textContent = `${Number(sculpt.radius.toFixed(2))} m`;
        if (sculpt.lastHit) {
          showRingAt(sculpt.lastHit);
          updateLocalWire(sculpt.lastHit.point, true);
        }
        wake();
      };
    }
    if (ss) {
      ss.oninput = () => {
        sculpt.strength = Number(ss.value);
        document.getElementById("v3-sculpt-sv").textContent = `${Math.round(sculpt.strength * 100)}%`;
      };
    }
    const scLock = document.getElementById("v3-sculpt-lockroad");
    if (scLock) scLock.onchange = () => { sculpt.lockRoad = scLock.checked; };
    const su = document.getElementById("v3-sculpt-undo");
    const sv = document.getElementById("v3-sculpt-save");
    const sx = document.getElementById("v3-sculpt-reset");
    const scClay = document.getElementById("v3-sculpt-clay");
    const scWire = document.getElementById("v3-sculpt-wire");
    if (su) su.onclick = () => sculptUndo();
    if (sv) sv.onclick = () => sculptSave();
    if (sx) sx.onclick = () => sculptReset();
    if (scClay) {
      scClay.onclick = () => {
        sculpt.clay = !sculpt.clay;
        scClay.classList.toggle("on", sculpt.clay);
        applySculptLook();
      };
    }
    if (scWire) {
      scWire.onclick = () => {
        sculpt.wire = !sculpt.wire;
        scWire.classList.toggle("on", sculpt.wire);
        if (sculpt.wireObj) sculpt.wireObj.visible = sculpt.on && sculpt.wire;
        if (sculpt.on && sculpt.wire && sculpt.lastHit) updateLocalWire(sculpt.lastHit.point, true);
        wake();
      };
    }
  }

  return {
    get on() { return sculpt.on; },
    get wantOn() { return sculpt.wantOn; },
    get clay() { return sculpt.clay; },
    set clay(val) { sculpt.clay = val; },
    get triGrid() { return sculpt.triGrid; },
    initTerrainMesh,
    resetIndex: () => sculpt.resetIndex(),
    setSculpt,
    applySculptLook,
    fastTerrainHit,
    stepSculptFrame,
    wireSculpt,
    wireSculptHud,
  };
}
