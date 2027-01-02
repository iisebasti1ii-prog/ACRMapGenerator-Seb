"use strict";
// Normandy / Bocage terrain tools (extracted from terrain.js for clean upstream upgrades):
// building override cards, manual Service Park, annex surface patches, 3D sculptor panel,
// editable road lines, and physical road_feel settings.

// find the manual override matching a building centre [lon, lat], if any
terrain.findBuildingOverride = function (at) {
  const ovs = (terrain.scenery && terrain.scenery.config && terrain.scenery.config.building_overrides) || [];
  let best = -1;
  let bestD = 0.00018; // ~15-20 m in degrees
  for (let k = 0; k < ovs.length; k++) {
    const o = ovs[k];
    if (!o.at) continue;
    const d = Math.hypot(o.at[0] - at[0], o.at[1] - at[1]);
    if (d < bestD) {
      bestD = d;
      best = k;
    }
  }
  return best >= 0 ? { index: best, ov: ovs[best] } : null;
};

// right-hand card for clicking an existing BD TOPO / LiDAR building in 3 · Props
terrain.buildingCard = function (idx) {
  const v = terrain.sceneryView;
  const meta = v && v.building_meta && v.building_meta[idx];
  if (!meta) return;
  terrain.gap.close();
  rally.unpick();
  planting.unpick();
  const hit = terrain.findBuildingOverride(meta.at);
  const ov = hit ? { ...hit.ov } : { at: meta.at };
  const detailM = (terrain.scenery && terrain.scenery.config && terrain.scenery.config.building_detail_m) ?? 40;
  const catalog = (terrain.scenery && terrain.scenery.building_catalog) || (rally.data && rally.data.building_catalog) || [];
  const saveOv = (nextOv, msg) => {
    const cur = [...((terrain.scenery && terrain.scenery.config && terrain.scenery.config.building_overrides) || [])];
    const isEmpty = !nextOv || (!nextOv.model && !nextOv.hide && !nextOv.yaw_offset_deg && nextOv.yaw_deg == null && nextOv.scale == null);
    if (hit) {
      if (isEmpty) cur.splice(hit.index, 1);
      else cur[hit.index] = nextOv;
    } else if (!isEmpty) {
      cur.push(nextOv);
    }
    terrain.setScenery({ building_overrides: cur }, msg).then(() => {
      terrain.drawScenery();
      if (!isEmpty) terrain.buildingCard(idx);
      else rally.closeCard();
    });
  };
  const floorLabel = meta.floors >= 3 ? `RDC+${meta.floors - 1}` : meta.floors === 2 ? "RDC+1" : "RDC";
  const nearLabel = meta.edge_m <= detailM || meta.usage === "religious" ? t("terrain.building.detailed") : t("terrain.building.far");
  const info = el("div", {
    className: "muted small",
    textContent: `${(meta.source || "lidar").toUpperCase()} · ${meta.usage} · ${floorLabel} · ${meta.eave_h.toFixed(1)}/${meta.height.toFixed(1)} m · ${Math.round(meta.edge_m)} m (${nearLabel})`,
  });
  const sel = el("select");
  sel.append(el("option", { value: "", textContent: t("terrain.building.auto") }));
  for (const b of catalog) {
    const fl = b.floors ? ` · ${b.floors === 1 ? "RDC" : `RDC+${b.floors - 1}`}` : "";
    sel.append(el("option", { value: b.id, textContent: `${b.label || b.id}${fl}` }));
  }
  sel.value = ov.model || "";
  sel.onchange = () => {
    const next = { ...ov, at: meta.at };
    if (sel.value) {
      next.model = sel.value;
      delete next.hide;
    } else {
      delete next.model;
    }
    saveOv(next, sel.value ? `building -> ${sel.value}` : "building -> auto");
  };
  const rotRow = el("div", { className: "row tight" }, `${t("terrain.building.rotate")} `);
  for (const step of [-90, 90, 180]) {
    const btn = el("button", { textContent: `${step > 0 ? "+" : ""}${step}°` });
    btn.onclick = () => {
      const nextOff = ((((ov.yaw_offset_deg || 0) + step) % 360) + 360) % 360;
      const next = { ...ov, at: meta.at, yaw_offset_deg: nextOff };
      saveOv(next, `building rotated ${nextOff}°`);
    };
    rotRow.append(btn);
  }
  const scInput = el("input", {
    type: "number",
    min: 0.3,
    max: 3.0,
    step: 0.05,
    placeholder: "auto",
    value: ov.scale != null ? ov.scale : "",
    style: "width:4.5em",
  });
  scInput.onchange = () => {
    const next = { ...ov, at: meta.at };
    const val = parseFloat(scInput.value);
    if (Number.isFinite(val) && val >= 0.3 && val <= 3.0) next.scale = val;
    else delete next.scale;
    saveOv(next, next.scale ? `building scale ${next.scale.toFixed(2)}×` : "building scale auto");
  };
  const hideBtn = el("button", { textContent: ov.hide ? t("terrain.building.restore") : t("terrain.building.hide") });
  hideBtn.onclick = () => {
    const next = { ...ov, at: meta.at, hide: !ov.hide };
    if (!next.hide) delete next.hide;
    saveOv(next, next.hide ? "building hidden" : "building restored");
  };
  const resetBtn = el("button", { textContent: t("terrain.building.reset"), disabled: !hit });
  resetBtn.onclick = () => saveOv(null, "building reset to auto");
  const rows = [
    info,
    el("label", { className: "row tight" }, `${t("terrain.building.model")} `, sel),
    rotRow,
    el("div", { className: "row tight" }, `${t("terrain.building.scale")} `, scInput, "×"),
    el("div", { className: "row tight" }, hideBtn, resetBtn),
  ];
  rally.showCard(meta.nature || t("terrain.building.title", { floors: floorLabel }), ov.hide ? "#e53935" : ov.model ? "#f9a825" : "#6d4c41", rows);
};

// --- manual Service Park placement (style, [lon, lat] pad centre, compass heading) ---
terrain.sp = {
  layer: L.layerGroup(),
  data: null,
  placing: false,
  clear() {
    this.cancel(true);
    this.data = null;
    this.layer.clearLayers();
    map.removeLayer(this.layer);
    const info = $("sp-info");
    if (info) info.textContent = "";
    const reset = $("sp-reset");
    if (reset) reset.hidden = true;
  },
  async load(o) {
    this.cancel(true);
    this.data = null;
    this.render();
    try {
      const d = await api("service_park", o.label);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
    } catch (_) {
      /* stage without file yet */
    }
  },
  async save(change, what) {
    const o = state.stage;
    if (!o) return;
    try {
      const d = await api("set_service_park", o.label, change);
      if (d.file) terrain.markUnsaved(o);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
      setStatus(t("terrain.status.edit", { stage: shown(o), what }));
    } catch (e) {
      reportError(e.message);
      this.render();
    }
  },
  startPlace() {
    if (!this.data || !this.data.file) return setStatus(t("terrain.add.fetchFirst"));
    if (this.placing) return this.cancel();
    terrain.cancelAdd(true);
    this.placing = true;
    $("sp-place").classList.add("active");
    map.getContainer().style.cursor = "crosshair";
    map.on("click", this._onClick);
    setStatus(t("terrain.servicePark.clickStatus"));
  },
  cancel(quiet = false) {
    if (!this.placing) return;
    this.placing = false;
    const btn = $("sp-place");
    if (btn) btn.classList.remove("active");
    map.off("click", this._onClick);
    map.getContainer().style.cursor = "";
    if (!quiet) setStatus(t("terrain.servicePark.cancelled"));
  },
  _onClick(e) {
    const sp = terrain.sp;
    sp.cancel(true);
    const h = sp.data && sp.data.config ? sp.data.config.heading || 0 : 0;
    sp.save({ at: [+e.latlng.lng.toFixed(7), +e.latlng.lat.toFixed(7)], heading: h }, t("terrain.servicePark.placed"));
  },
  footprintOf(park) {
    const fps = (this.data && this.data.footprints) || {};
    if (fps[park]) return fps[park];
    return fps.AlsaceServicePark || [568, 129, -223, -21];
  },
  toLatLon(at, headingDeg, lx, ly) {
    const [lon0, lat0] = at;
    const rad = (headingDeg * Math.PI) / 180;
    const sinH = Math.sin(rad), cosH = Math.cos(rad);
    const dE = lx * sinH + ly * cosH;
    const dN = lx * cosH - ly * sinH;
    const dLat = dN / 111320;
    const dLon = dE / (111320 * Math.cos((lat0 * Math.PI) / 180));
    return [lat0 + dLat, lon0 + dLon];
  },
  rect(at, headingDeg, halfL, halfW) {
    return [
      this.toLatLon(at, headingDeg, -halfL, -halfW),
      this.toLatLon(at, headingDeg, halfL, -halfW),
      this.toLatLon(at, headingDeg, halfL, halfW),
      this.toLatLon(at, headingDeg, -halfL, halfW),
    ];
  },
  render() {
    const sel = $("sp-park"), place = $("sp-place"), reset = $("sp-reset"), info = $("sp-info");
    if (!sel) return;
    this.layer.clearLayers();
    if (!this.data || !this.data.file) {
      sel.disabled = place.disabled = true;
      reset.hidden = true;
      info.textContent = "";
      map.removeLayer(this.layer);
      return;
    }
    const c = this.data.config;
    sel.disabled = false;
    place.disabled = c.park === "none";
    sel.replaceChildren(
      ...this.data.parks.map((p) => el("option", { value: p, textContent: t(`terrain.servicePark.opt.${p}`, { defaultValue: p }) }))
    );
    sel.value = c.park || "auto";
    reset.hidden = !c.at;
    if (!c.at || c.park === "none") {
      info.textContent = t(c.park === "none" ? "terrain.servicePark.off" : "terrain.servicePark.autoInfo");
      map.removeLayer(this.layer);
      return;
    }
    info.textContent = t("terrain.servicePark.manualInfo", { heading: Math.round(c.heading || 0) });
    this.draw(c);
  },
  draw(c) {
    this.layer.clearLayers();
    if (!onTerrainStep() || terrain.part() !== "terrain" || !c.at || c.park === "none") return map.removeLayer(this.layer);
    const [L_m, W_m, tpDx, tpDy] = this.footprintOf(c.park);
    const h = c.heading || 0;
    const pad = L.polygon(this.rect(c.at, h, L_m / 2, W_m / 2), {
      color: "#ff9800", weight: 2.5, fillColor: "#ffb74d", fillOpacity: 0.25, interactive: false,
    }).addTo(this.layer);
    const blend = L.polygon(this.rect(c.at, h, L_m / 2 + 40, W_m / 2 + 40), {
      color: "#ff9800", weight: 1.2, dashArray: "6 5", fill: false, interactive: false,
    }).addTo(this.layer);
    const tpDot = L.circleMarker(this.toLatLon(c.at, h, tpDx, tpDy), {
      radius: 5, color: "#fff", weight: 1.5, fillColor: "#e65100", fillOpacity: 1, interactive: false,
    }).addTo(this.layer);
    const ctr = L.marker([c.at[1], c.at[0]], {
      draggable: true,
      zIndexOffset: 850,
      icon: L.divIcon({
        className: "rally-mk rk-badge",
        iconSize: [22, 22],
        html: '<b style="background:#ff9800;color:#111">P</b>',
      }),
    })
      .bindTooltip(t("terrain.servicePark.tip"), { sticky: true })
      .addTo(this.layer);
    const tipAt = (at, deg) => this.toLatLon(at, deg, L_m / 2 + 55, 0);
    const stem = L.polyline([[c.at[1], c.at[0]], tipAt(c.at, h)], { color: "#ffd400", weight: 2, interactive: false }).addTo(this.layer);
    const knob = L.marker(tipAt(c.at, h), {
      draggable: true,
      zIndexOffset: 900,
      title: t("props.map.turn"),
      icon: L.divIcon({ className: "rally-turn", html: "<span></span>", iconSize: [14, 14] }),
    }).addTo(this.layer);
    const liveUpdate = (at, deg) => {
      pad.setLatLngs(this.rect(at, deg, L_m / 2, W_m / 2));
      blend.setLatLngs(this.rect(at, deg, L_m / 2 + 40, W_m / 2 + 40));
      tpDot.setLatLng(this.toLatLon(at, deg, tpDx, tpDy));
      const tip = tipAt(at, deg);
      stem.setLatLngs([[at[1], at[0]], tip]);
      return tip;
    };
    ctr.on("drag", () => {
      const q = ctr.getLatLng();
      knob.setLatLng(liveUpdate([q.lng, q.lat], h));
    });
    ctr.on("dragend", () => {
      const q = ctr.getLatLng();
      this.save({ at: [+q.lng.toFixed(7), +q.lat.toFixed(7)] }, t("terrain.servicePark.moved"));
    });
    ctr.on("contextmenu", (e) => {
      L.DomEvent.preventDefault(e.originalEvent);
      this.save({ at: null, heading: 0 }, t("terrain.servicePark.resetDone"));
    });
    const headingFrom = (ll2) => {
      const a = map.latLngToLayerPoint([c.at[1], c.at[0]]);
      const b = map.latLngToLayerPoint(ll2);
      return (Math.round((Math.atan2(b.x - a.x, a.y - b.y) * 180) / Math.PI) + 360) % 360;
    };
    knob.on("drag", () => liveUpdate(c.at, headingFrom(knob.getLatLng())));
    knob.on("dragend", () => {
      const deg = headingFrom(knob.getLatLng());
      this.save({ heading: deg }, t("terrain.servicePark.turned", { heading: deg }));
    });
    this.layer.addTo(map);
  },
};
if ($("sp-park")) {
  $("sp-park").onchange = (e) => terrain.sp.save({ park: e.target.value }, `${t("terrain.servicePark")}: ${e.target.selectedOptions[0]?.textContent || e.target.value}`);
  $("sp-place").onclick = () => terrain.sp.startPlace();
  $("sp-reset").onclick = () => terrain.sp.save({ at: null, heading: 0 }, t("terrain.servicePark.resetDone"));
}

// --- manual annex surface zones ([terrain_edits] surface_patches) ---
const SPATCH_COLOR = {
  grass: "#43a047",
  forest: "#1b5e20",
  crop: "#c0a040",
  yard: "#8d6e63",
  tarmac: "#455a64",
  gravel: "#a1887f",
};
terrain.edits = {
  layer: L.layerGroup(),
  data: null,
  sel: null,
  drawing: null,
  clear() {
    this.cancel(true);
    this.data = null;
    this.sel = null;
    this.layer.clearLayers();
    map.removeLayer(this.layer);
    if ($("spatch-list")) $("spatch-list").replaceChildren();
  },
  async load(o) {
    this.cancel(true);
    this.data = null;
    this.sel = null;
    this.render();
    try {
      const d = await api("terrain_edits", o.label);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
    } catch (_) {
      /* stage without file yet */
    }
  },
  async save(change, what) {
    const o = state.stage;
    if (!o) return;
    try {
      const d = await api("set_terrain_edits", o.label, change);
      if (d.file) terrain.markUnsaved(o);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
      setStatus(t("terrain.status.edit", { stage: shown(o), what }));
    } catch (e) {
      reportError(e.message);
      this.render();
    }
  },
  items() {
    return (this.data && this.data.config && this.data.config.surface_patches) || [];
  },
  startDraw() {
    if (!this.data || !this.data.file) return setStatus(t("terrain.add.fetchFirst"));
    if (this.drawing) return this.cancel();
    terrain.cancelAdd(true);
    this.sel = null;
    this.drawing = { pts: [], preview: null, markers: [] };
    $("spatch-draw").classList.add("active");
    map.doubleClickZoom.disable();
    map.getContainer().style.cursor = "crosshair";
    map.on("click", this._onClick);
    map.on("dblclick", this._onDblClick);
    map.on("mousemove", this._onMove);
    document.addEventListener("keydown", this._onKey);
    setStatus(t("terrain.edits.drawStatus"));
  },
  cancel(quiet = false) {
    const d = this.drawing;
    if (!d) return;
    this.drawing = null;
    if (d.preview) this.layer.removeLayer(d.preview);
    d.markers.forEach((m) => this.layer.removeLayer(m));
    if ($("spatch-draw")) $("spatch-draw").classList.remove("active");
    map.off("click", this._onClick);
    map.off("dblclick", this._onDblClick);
    map.off("mousemove", this._onMove);
    document.removeEventListener("keydown", this._onKey);
    map.doubleClickZoom.enable();
    map.getContainer().style.cursor = "";
    if (!quiet) setStatus(t("terrain.edits.cancelled"));
  },
  _onKey(e) {
    const ed = terrain.edits;
    if (!ed.drawing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      ed.finishDraw();
    } else if (e.key === "Escape") {
      e.preventDefault();
      ed.cancel();
    }
  },
  _onClick(e) {
    const ed = terrain.edits;
    const d = ed.drawing;
    if (!d) return;
    const llPt = [e.latlng.lat, e.latlng.lng];
    if (d.pts.length >= 3) {
      const p0 = map.latLngToLayerPoint(d.pts[0]);
      const p1 = map.latLngToLayerPoint(e.latlng);
      if (p0.distanceTo(p1) < 14) return ed.finishDraw();
    }
    if (d.pts.length) {
      const prev = map.latLngToLayerPoint(d.pts[d.pts.length - 1]);
      if (prev.distanceTo(map.latLngToLayerPoint(e.latlng)) < 4) return;
    }
    d.pts.push(llPt);
    const col = SPATCH_COLOR[$("spatch-kind").value] || "#43a047";
    const mk = L.circleMarker(llPt, { radius: 4.5, color: "#fff", weight: 1.5, fillColor: col, fillOpacity: 1, interactive: false }).addTo(ed.layer);
    d.markers.push(mk);
    ed.layer.addTo(map);
    ed._updatePreview(llPt);
  },
  _onDblClick(e) {
    L.DomEvent.stop(e);
    terrain.edits.finishDraw();
  },
  _onMove(e) {
    const ed = terrain.edits;
    if (!ed.drawing || !ed.drawing.pts.length) return;
    ed._updatePreview([e.latlng.lat, e.latlng.lng]);
  },
  _updatePreview(cursorPt) {
    const d = this.drawing;
    if (!d) return;
    const pts = [...d.pts, cursorPt];
    const col = SPATCH_COLOR[$("spatch-kind").value] || "#43a047";
    if (!d.preview) {
      d.preview = L.polygon(pts, { color: col, weight: 2, dashArray: "5 4", fillColor: col, fillOpacity: 0.2, interactive: false }).addTo(this.layer);
    } else {
      d.preview.setLatLngs(pts);
    }
  },
  finishDraw() {
    const d = this.drawing;
    if (!d) return;
    const pts = d.pts.slice();
    this.cancel(true);
    if (pts.length < 3) return setStatus(t("terrain.edits.needThree"));
    const poly = pts.map(([lat, lon]) => [+lon.toFixed(7), +lat.toFixed(7)]);
    const list = this.items().map((x) => ({ ...x, polygon: x.polygon.map((p) => [...p]) }));
    const surface = $("spatch-kind").value || "grass";
    list.push({ surface, polygon: poly });
    this.sel = list.length - 1;
    this.save({ surface_patches: list }, t("terrain.surfPatch.added"));
  },
  remove(idx) {
    const list = this.items().filter((_, i) => i !== idx);
    if (this.sel === idx) this.sel = null;
    else if (this.sel !== null && this.sel > idx) this.sel--;
    this.save({ surface_patches: list }, t("terrain.surfPatch.removed"));
  },
  patchItem(idx, patch, what) {
    const list = this.items().map((x, i) => (i === idx ? { ...x, ...patch } : x));
    this.save({ surface_patches: list }, what);
  },
  select(idx, fit = false) {
    this.sel = idx;
    const item = this.items()[idx];
    if (item) {
      if ($("spatch-kind")) $("spatch-kind").value = item.surface;
      if (fit && item.polygon.length) map.fitBounds(L.latLngBounds(item.polygon.map(ll)).pad(0.4));
    }
    this.render();
  },
  render() {
    const spSel = $("spatch-kind"), spDraw = $("spatch-draw"), spList = $("spatch-list");
    if (!spSel) return;
    if (!this.data || !this.data.file) {
      spSel.disabled = spDraw.disabled = true;
      spList.replaceChildren();
      this.layer.clearLayers();
      map.removeLayer(this.layer);
      return;
    }
    spSel.disabled = spDraw.disabled = false;
    const prevS = spSel.value || "grass";
    spSel.replaceChildren(
      ...this.data.surfaces.map((s) => el("option", { value: s, textContent: t(`terrain.surfPatch.opt.${s}`, { defaultValue: s }) }))
    );
    spSel.value = this.data.surfaces.includes(prevS) ? prevS : "grass";
    const items = this.items();
    spList.replaceChildren(
      ...items.map((item, idx) => {
        const col = SPATCH_COLOR[item.surface] || "#43a047";
        const isSel = this.sel === idx;
        const del = el("button", { className: "icon", textContent: "×", title: t("terrain.list.remove.title") });
        del.onclick = (e) => {
          e.stopPropagation();
          this.remove(idx);
        };
        const li = el(
          "li",
          { className: isSel ? "active" : "" },
          el("span", { className: "swatch", style: `background:${col}` }),
          el("span", { textContent: t(`terrain.surfPatch.opt.${item.surface}`, { defaultValue: item.surface }) }),
          del
        );
        li.onclick = () => this.select(idx, true);
        return li;
      })
    );
    this.draw();
  },
  draw() {
    this.layer.clearLayers();
    if (!onTerrainStep() || terrain.part() !== "terrain" || !this.data || !this.data.file) return map.removeLayer(this.layer);
    const items = this.items();
    items.forEach((item, idx) => {
      const pts = item.polygon.map(ll);
      const col = SPATCH_COLOR[item.surface] || "#43a047";
      const isSel = this.sel === idx;
      const poly = L.polygon(pts, {
        color: isSel ? "#ffd400" : col,
        weight: isSel ? 3 : 2,
        fillColor: col,
        fillOpacity: isSel ? 0.34 : 0.22,
      })
        .bindTooltip(`${t("terrain.surfPatch")}: ${t(`terrain.surfPatch.opt.${item.surface}`, { defaultValue: item.surface })}`, { sticky: true })
        .addTo(this.layer);
      poly.on("click", (e) => {
        if (this.drawing || terrain.adding || rally.adding || planting.adding) return;
        L.DomEvent.stop(e);
        this.select(idx, false);
      });
      poly.on("contextmenu", (e) => {
        L.DomEvent.preventDefault(e.originalEvent);
        this.remove(idx);
      });
      if (!isSel) return;
      pts.forEach((p, k) => {
        const mk = L.marker(p, {
          draggable: true,
          zIndexOffset: 900,
          icon: L.divIcon({ className: "rally-turn", html: "<span></span>", iconSize: [14, 14] }),
        }).addTo(this.layer);
        mk.on("dragend", () => {
          const q = mk.getLatLng();
          const np = item.polygon.map((pt, j) => (j === k ? [+q.lng.toFixed(7), +q.lat.toFixed(7)] : pt));
          this.patchItem(idx, { polygon: np }, t("terrain.edits.moved"));
        });
        mk.on("contextmenu", (e) => {
          L.DomEvent.preventDefault(e.originalEvent);
          if (item.polygon.length > 3) {
            const np = item.polygon.filter((_, j) => j !== k);
            this.patchItem(idx, { polygon: np }, t("terrain.edits.moved"));
          }
        });
        const next = pts[(k + 1) % pts.length];
        const mid = L.marker([(p[0] + next[0]) / 2, (p[1] + next[1]) / 2], {
          draggable: true,
          zIndexOffset: 880,
          icon: L.divIcon({ className: "rally-turn faint", html: "<span></span>", iconSize: [14, 14] }),
        }).addTo(this.layer);
        mid.on("dragend", () => {
          const q = mid.getLatLng();
          const np = [...item.polygon];
          np.splice(k + 1, 0, [+q.lng.toFixed(7), +q.lat.toFixed(7)]);
          this.patchItem(idx, { polygon: np }, t("terrain.edits.moved"));
        });
      });
    });
    if (items.length || this.drawing) this.layer.addTo(map);
    else map.removeLayer(this.layer);
  },
};
if ($("spatch-draw")) {
  $("spatch-draw").onclick = () => terrain.edits.startDraw();
  $("spatch-kind").onchange = () => {
    if (terrain.edits.sel !== null) {
      terrain.edits.patchItem(terrain.edits.sel, { surface: $("spatch-kind").value }, t("terrain.surfPatch.updated"));
    }
  };
}

// --- 3D terrain sculpting (live 3D brush + Blender .glb round-trip) ---
terrain.sculpt3d = {
  data: null,
  clear() {
    this.data = null;
    this.render();
  },
  async load(o) {
    this.data = null;
    this.render();
    try {
      const d = await api("sculpt_info", o.label);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
    } catch (_) {
      /* stage without file yet */
    }
  },
  render() {
    if (window.viewer3d && !window.viewer3d.onSculptChanged) {
      window.viewer3d.onSculptChanged = (res) => {
        terrain.sculpt3d.data = res;
        terrain.sculpt3d.render();
      };
    }
    const info = $("s3d-info"), open3d = $("s3d-open3d"), exp = $("s3d-export"), imp = $("s3d-import"), clr = $("s3d-clear"), frow = $("s3d-folder-row");
    if (!info) return;
    const d = this.data;
    const hasIr = !!(state.stage && terrain.canShow("3d"));
    const ready = !!(d && d.file && hasIr);
    open3d.disabled = exp.disabled = imp.disabled = !ready;
    if (!d || !d.file) {
      info.textContent = "";
      clr.hidden = true;
      frow.hidden = true;
      return;
    }
    clr.hidden = !d.exists;
    frow.hidden = !d.blender_glb;
    info.textContent = d.exists
      ? t("terrain.sculpt3d.stats", { area: Math.round(d.area_m2 || 0), dz: Number(d.max_abs_dz || 0).toFixed(2) })
      : t("terrain.sculpt3d.none");
  },
};
if ($("s3d-open3d")) {
  $("s3d-open3d").onclick = () => {
    terrain.setShow("3d");
    if (window.viewer3d && window.viewer3d.sculpt) window.viewer3d.sculpt(true);
  };
  $("s3d-export").onclick = async () => {
    const o = state.stage;
    if (!o) return;
    try {
      const r = await api("export_blender_sculpt", o.label);
      setStatus(t("terrain.sculpt3d.exported", { tris: r.triangles, path: r.path }));
      await terrain.sculpt3d.load(o);
    } catch (e) {
      reportError(e.message);
    }
  };
  $("s3d-import").onclick = async () => {
    const o = state.stage;
    if (!o) return;
    try {
      const r = await api("import_blender_sculpt", o.label);
      if (r && r.cancelled) return;
      terrain.sculpt3d.data = r;
      terrain.sculpt3d.render();
      if (window.viewer3d) window.viewer3d.stale();
      setStatus(
        r.modified_tris > 0
          ? t("terrain.sculpt3d.imported", { tris: r.modified_tris, dz: Number(r.max_abs_dz || 0).toFixed(2) })
          : t("terrain.sculpt3d.noChange")
      );
    } catch (e) {
      reportError(e.message);
    }
  };
  $("s3d-folder").onclick = () => state.stage && api("open_sculpt_folder", state.stage.label);
  $("s3d-clear").onclick = async () => {
    const o = state.stage;
    if (!o || !confirm(t("terrain.sculpt3d.clearConfirm"))) return;
    try {
      const r = await api("clear_sculpt", o.label);
      terrain.sculpt3d.data = r;
      terrain.sculpt3d.render();
      if (window.viewer3d) window.viewer3d.stale();
      setStatus(t("terrain.sculpt3d.cleared"));
    } catch (e) {
      reportError(e.message);
    }
  };
  if (window.viewer3d) {
    window.viewer3d.onSculptChanged = (res) => {
      terrain.sculpt3d.data = res;
      terrain.sculpt3d.render();
    };
  }
}

// --- Editable / splittable painted road lines ([road_lines].runs, 2 · Terrain) ---
const RL_DASH = { solid: null, dashed: "8 12", t2: "8 8", t3: "8 3" };
terrain.roadLines = {
  layer: L.layerGroup(),
  data: null,
  editing: false,
  sel: null,
  adding: null,
  splitting: false,
  clear() {
    this.cancel(true);
    this.data = null;
    this.sel = null;
    this.layer.clearLayers();
    map.removeLayer(this.layer);
    this.render();
  },
  async load(o) {
    this.cancel(true);
    this.data = null;
    this.sel = null;
    this.render();
    try {
      const d = await api("road_lines_view", o.label);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
    } catch (_) {
      /* stage not fetched yet */
    }
  },
  rawRuns() {
    return ((this.data && this.data.runs) || []).map((r) => ({
      track: r.track,
      style: r.style || "solid",
      start: r.start,
      end: r.end,
    }));
  },
  async save(runs, msg) {
    const o = state.stage;
    if (!o) return;
    try {
      const d = await api("set_road_line_runs", o.label, runs);
      terrain.markUnsaved(o);
      if (state.stage !== o) return;
      this.data = d;
      if (this.sel !== null && (!d.runs || this.sel >= d.runs.length)) this.sel = null;
      this.render();
      setStatus(t("terrain.status.edit", { stage: shown(o), what: msg || t("terrain.roadLines.saved") }));
    } catch (e) {
      reportError(e.message);
      this.render();
    }
  },
  cancel(quiet = false) {
    if (!this.adding && !this.splitting) return;
    if (this.adding && this.adding.marker) this.layer.removeLayer(this.adding.marker);
    this.adding = null;
    this.splitting = false;
    if ($("rl-add")) $("rl-add").classList.remove("active");
    if ($("rl-sel-split")) $("rl-sel-split").classList.remove("active");
    map.off("click", this._onClick);
    document.removeEventListener("keydown", this._onKey);
    map.getContainer().style.cursor = "";
    if (!quiet) setStatus("");
  },
  _onKey(e) {
    if (e.key === "Escape") terrain.roadLines.cancel();
  },
  startAdd() {
    if (!this.data || !this.data.built) return setStatus(t("terrain.roadLines.notBuilt"));
    if (this.adding) return this.cancel();
    terrain.cancelAdd(true);
    const track = $("rl-add-track").value;
    const style = $("rl-add-style").value;
    this.adding = { track, style, first: null, marker: null };
    this.sel = null;
    $("rl-add").classList.add("active");
    map.getContainer().style.cursor = "crosshair";
    map.on("click", this._onClick);
    document.addEventListener("keydown", this._onKey);
    setStatus(t("terrain.roadLines.addStatus", { track: t(`terrain.roadLines.track.${track}`) }));
  },
  startSplit() {
    if (this.sel === null || !this.data || !this.data.runs[this.sel]) return;
    if (this.splitting) return this.cancel();
    terrain.cancelAdd(true);
    this.splitting = true;
    $("rl-sel-split").classList.add("active");
    map.getContainer().style.cursor = "crosshair";
    map.on("click", this._onClick);
    document.addEventListener("keydown", this._onKey);
    setStatus(t("terrain.roadLines.splitStatus"));
  },
  _onClick(e) {
    const rl = terrain.roadLines;
    if (!terrain.view || !terrain.view.built || !terrain.view.line) return;
    const L_ = terrain.view.line;
    const p = terrain.at(e.latlng);
    const pt = terrain.pointAt(p.i); // [lon, lat]
    const ptLL = [L_.lat[p.i], L_.lon[p.i]];
    const ps = L_.m[p.i];
    if (rl.splitting && rl.sel !== null) {
      const idx = rl.sel;
      const cur = rl.data.runs[idx];
      rl.cancel(true);
      if (!cur || ps <= cur.from_m + 1.0 || ps >= cur.to_m - 1.0) return;
      const runs = rl.rawRuns();
      runs.splice(
        idx,
        1,
        { track: cur.track, style: cur.style, start: cur.start, end: pt },
        { track: cur.track, style: cur.style, start: pt, end: cur.end }
      );
      rl.sel = idx;
      rl.save(runs);
      return;
    }
    if (rl.adding) {
      if (!rl.adding.first) {
        rl.adding.first = pt;
        rl.adding.marker = L.circleMarker(ptLL, { radius: 5, color: "#fff", weight: 2, fillColor: "#ffd400", fillOpacity: 1, interactive: false }).addTo(rl.layer);
        setStatus(t("terrain.roadLines.addSecond", { track: t(`terrain.roadLines.track.${rl.adding.track}`) }));
      } else {
        const { track, style, first } = rl.adding;
        rl.cancel(true);
        const runs = rl.rawRuns();
        runs.push({ track, style, start: first, end: pt });
        rl.sel = runs.length - 1;
        rl.save(runs);
      }
    }
  },
  render() {
    const btn = $("rl-edit-toggle"), box = $("rl-box"), info = $("rl-info"), selRow = $("rl-sel-row"), rst = $("rl-reset");
    if (!btn || !box) return;
    const onTerrain = terrain.part() === "terrain";
    const d = this.data;
    btn.classList.toggle("active", this.editing && onTerrain);
    box.hidden = !this.editing || !onTerrain;
    if (!onTerrain || !this.editing) {
      this.layer.clearLayers();
      map.removeLayer(this.layer);
      return;
    }
    if (!d || !d.built) {
      info.textContent = t("terrain.roadLines.notBuilt");
      selRow.hidden = true;
      rst.hidden = true;
      this.layer.clearLayers();
      return;
    }
    const n = (d.runs || []).length;
    info.textContent = t(d.auto ? "terrain.roadLines.infoAuto" : "terrain.roadLines.infoManual", { count: n });
    rst.hidden = !!d.auto;
    const hasSel = this.sel !== null && d.runs && d.runs[this.sel];
    selRow.hidden = !hasSel;
    if (hasSel) $("rl-sel-style").value = d.runs[this.sel].style || "solid";
    this.draw();
  },
  draw() {
    this.layer.clearLayers();
    if (!this.editing || terrain.part() !== "terrain" || !this.data || !this.data.built) {
      map.removeLayer(this.layer);
      return;
    }
    this.layer.addTo(map);
    const runs = this.data.runs || [];
    runs.forEach((r, idx) => {
      const sel = idx === this.sel;
      const pts = r.line;
      if (!pts || pts.length < 2) return;
      const col = r.track === "centre" ? "#fff176" : "#ffffff";
      const dash = RL_DASH[r.style || "solid"] || null;
      if (sel) L.polyline(pts, { color: "#ff9800", weight: 11, opacity: 0.7, interactive: false }).addTo(this.layer);
      L.polyline(pts, { color: "#1b2631", weight: sel ? 7 : 5, opacity: 0.85, interactive: false }).addTo(this.layer);
      L.polyline(pts, { color: col, weight: sel ? 4 : 2.5, dashArray: dash, interactive: false }).addTo(this.layer);
      const hit = L.polyline(pts, { color: "#000", weight: 14, opacity: 0 }).addTo(this.layer);
      const tip = t("terrain.roadLines.tip", {
        track: t(`terrain.roadLines.track.${r.track}`),
        style: t(`terrain.roadLines.style.${r.style || "solid"}`),
        m: Math.max(1, Math.round(r.to_m - r.from_m)),
      });
      hit.bindTooltip(tip, { sticky: true });
      hit.on("click", (e) => {
        if (this.adding || this.splitting) return;
        L.DomEvent.stop(e);
        this.sel = idx;
        this.render();
      });
      hit.on("contextmenu", (e) => {
        L.DomEvent.preventDefault(e.originalEvent);
        const next = this.rawRuns();
        next.splice(idx, 1);
        if (this.sel === idx) this.sel = null;
        this.save(next);
      });
      if (sel) {
        for (const endKey of ["start", "end"]) {
          const llPt = endKey === "start" ? pts[0] : pts[pts.length - 1];
          const mk = L.marker(llPt, {
            draggable: true,
            icon: L.divIcon({
              className: "surface-cut",
              html: '<span style="background:#ff9800;border-radius:50%"></span>',
              iconSize: [14, 14],
              iconAnchor: [7, 7],
            }),
          }).addTo(this.layer);
          mk.on("dragend", () => {
            const p = terrain.at(mk.getLatLng());
            const next = this.rawRuns();
            next[idx][endKey] = terrain.pointAt(p.i);
            this.save(next);
          });
        }
      }
    });
  },
};
if ($("rl-edit-toggle")) {
  $("rl-edit-toggle").onclick = () => {
    terrain.roadLines.editing = !terrain.roadLines.editing;
    if (!terrain.roadLines.editing) terrain.roadLines.cancel(true);
    terrain.roadLines.render();
  };
  $("rl-add").onclick = () => terrain.roadLines.startAdd();
  $("rl-sel-split").onclick = () => terrain.roadLines.startSplit();
  $("rl-sel-style").onchange = () => {
    const idx = terrain.roadLines.sel;
    if (idx === null) return;
    const next = terrain.roadLines.rawRuns();
    next[idx].style = $("rl-sel-style").value;
    terrain.roadLines.save(next);
  };
  $("rl-sel-del").onclick = () => {
    const idx = terrain.roadLines.sel;
    if (idx === null) return;
    const next = terrain.roadLines.rawRuns();
    next.splice(idx, 1);
    terrain.roadLines.sel = null;
    terrain.roadLines.save(next);
  };
  $("rl-reset").onclick = () => terrain.roadLines.save(null, t("terrain.roadLines.resetDone"));
}

// --- physical road micro-relief & FFB ([road_feel]) ---
terrain.roadFeel = {
  data: null,
  clear() {
    this.data = null;
    this.render();
  },
  async load(o) {
    this.data = null;
    this.render();
    try {
      const d = await api("road_feel", o.label);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
    } catch (_) {
      /* stage without file yet */
    }
  },
  async save(change, what) {
    const o = state.stage;
    if (!o) return;
    try {
      const d = await api("set_road_feel", o.label, change);
      if (d.file) terrain.markUnsaved(o);
      if (state.stage !== o) return;
      this.data = d;
      this.render();
      setStatus(t("terrain.status.edit", { stage: shown(o), what }));
    } catch (e) {
      reportError(e.message);
      this.render();
    }
  },
  render() {
    const sel = $("rf-preset"), det = $("rf-details"), rng = $("rf-intensity"), out = $("rf-intensity-v");
    const cL = $("rf-lidar"), cC = $("rf-crown"), cG = $("rf-grain"), cD = $("rf-defects");
    if (!sel) return;
    if (!this.data || !this.data.file) {
      sel.disabled = rng.disabled = cL.disabled = cC.disabled = cG.disabled = cD.disabled = true;
      return;
    }
    const c = this.data.config;
    sel.disabled = false;
    sel.value = c.preset || "normandy";
    const off = sel.value === "off";
    det.hidden = off;
    rng.disabled = cL.disabled = cC.disabled = cG.disabled = cD.disabled = off;
    const pct = Math.round((c.intensity ?? 1.0) * 100);
    rng.value = String(pct);
    out.textContent = `${pct}%`;
    cL.checked = !!c.lidar_undulations;
    cC.checked = !!c.crown_and_ruts;
    cG.checked = !!c.micro_grain;
    cD.checked = !!c.localized_defects;
  },
};
if ($("rf-preset")) {
  $("rf-preset").onchange = (e) => {
    const v = e.target.value;
    terrain.roadFeel.save({ preset: v }, `${t("terrain.roadFeel")}: ${t(`terrain.roadFeel.opt.${v}`, { defaultValue: v })}`);
  };
  $("rf-intensity").oninput = (e) => {
    $("rf-intensity-v").textContent = `${e.target.value}%`;
  };
  $("rf-intensity").onchange = (e) => {
    const pct = Number(e.target.value);
    terrain.roadFeel.save({ intensity: +(pct / 100).toFixed(2) }, `${t("terrain.roadFeel.intensity")}: ${pct}%`);
  };
  $("rf-lidar").onchange = (e) => terrain.roadFeel.save({ lidar_undulations: e.target.checked }, t("terrain.roadFeel.lidar"));
  $("rf-crown").onchange = (e) => terrain.roadFeel.save({ crown_and_ruts: e.target.checked }, t("terrain.roadFeel.crown"));
  $("rf-grain").onchange = (e) => terrain.roadFeel.save({ micro_grain: e.target.checked }, t("terrain.roadFeel.grain"));
  $("rf-defects").onchange = (e) => terrain.roadFeel.save({ localized_defects: e.target.checked }, t("terrain.roadFeel.defects"));
}
