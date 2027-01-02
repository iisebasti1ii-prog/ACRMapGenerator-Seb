// Terrain and Props: per stage the road's surfaces along the route, its look in the game per surface kind, and what the
// build puts beside the road (guardrails, stone parapets, ditches, retaining walls, rockfaces of the game's boulders).
// One editor for two steps, the same stage, map and draft: Terrain (2) has the ground's part (surfaces, painted lines,
// ground look, ditches, walls, rockfaces, trees and buildings), Props (3) what stands along the road (guardrails,
// parapets). Each edits its own roadside kinds; the other step's are drawn faintly on the map.
// - Surfaces: the stretches of the route's surface placemarks (the same as 1 · Route's): Detect suggests them from OSM,
//   then each stretch's surface is picked in the list and each change dragged along the road, added or removed on the
//   map. They are route edits (set_marks): Save keeps them, Build writes them into the stage file.
// - Road look: one per surface stretch, picked with its surface (a word on its placemark: "GravelHard wales").
// - Beside the road: a row per kind. Place by terrain puts that kind by the rules on the LiDAR terrain
//   (export/roadside.py), keeping clear of the other kinds on the map, and writes where they go ([roadside] runs);
//   on the map they are then moved (drag an end along the road), added (the map's Roadside tool of the kind, then two
//   clicks along the road, on its side) or removed (right-click; Clear: the whole kind). What is on the map is what the build makes.
//   An older stage file with kinds turned on and none placed is built by the rules: the panel says so and offers to
//   place them. A ditch clicked (list or map) shows its depth (by the terrain, or its own) and lining.
// - Trees and buildings (LiDAR): [scenery], found in the stage's classified point cloud and placed by the build;
//   turned on only where the data can place them (scenery().support); what the last build placed shows on the map
//   when asked (scenery_view).
// - Advanced settings: the rest of [roadside] and [road_lines] the app shows (core.stage.ADVANCED); Defaults takes
//   them out.
// Every change but the surfaces goes into the stage's Terrain draft (<stage>.terrain.~draft.toml, core.stage
// edit_terrain); the one Save (Ctrl+S), with the rest of the project, puts it into the stage file.
// Ctrl+Z undoes a surface or roadside edit. Uses the globals of app.js and the files loaded after it (map, state, api, el, ...).
"use strict";

const ROADSIDE = {
  guardrail: { color: "#cfd8dc", casing: "#37474f", key: "guardrails" },
  ditch: { color: "#29b6f6", casing: "#01579b", key: "ditches" },
  wall: { color: "#bcaaa4", casing: "#4e342e", key: "walls" },
  parapet: { color: "#ffe0b2", casing: "#e65100", key: "parapets" },
  rockface: { color: "#8d6e63", casing: "#212121", key: "rockfaces" },
  sidewalk: { color: "#546e7a", casing: "#cfd8dc" },
  // the game's pieces in a line, by hand only (export/roadside.py LINE_PROPS): no rule, no toggle
  wire_fence: { color: "#81c784", casing: "#1b5e20" },
  wooden_fence: { color: "#a1887f", casing: "#3e2723" },
  barbed_net: { color: "#90a4ae", casing: "#263238" },
  hedge: { color: "#43a047", casing: "#1b5e20" },
  crowd_barrier_line: { color: "#e0e0e0", casing: "#424242" },
  tape_line: { color: "#d50000", casing: "#ffffff" }, // the rally day's tape along the road
  barbed_wire: { color: "#78909c", casing: "#eceff1" }, // the game's barbed wire on branches or posts, as the tape
  safety_net: { color: "#ff6d00", casing: "#3e2723" }, // the game's orange safety netting on stakes, as the tape
  concrete_block: { color: "#fafafa", casing: "#6d6d6d" }, // worn white blocks along the edge (export/concrete_blocks.py)
  ...RALLY, // the rally day's (rally_kinds.js): not runs along the road, free on the map (rally.js)
  ...TREES, // planted by hand (planting.js)
};
// a kind's name and plural in the language chosen (locales terrain.kind.<kind>): asked for when drawn, never at load
for (const kind of ["guardrail", "ditch", "wall", "parapet", "rockface", "sidewalk", "wire_fence", "wooden_fence", "barbed_net", "hedge", "crowd_barrier_line", "tape_line", "barbed_wire", "safety_net", "concrete_block"])
  Object.defineProperties(ROADSIDE[kind], {
    name: { get: () => t(`terrain.kind.${kind}`), enumerable: true, configurable: true },
    plural: { get: () => t(`terrain.kind.${kind}.plural`), enumerable: true, configurable: true },
  });
// the panel's rows: the ground's kinds (Terrain), then what stands beside the road (Props)
const ROADSIDE_ORDER = ["ditch", "wall", "rockface", "guardrail", "parapet"];
const PART_KINDS = { terrain: ["ditch", "wall", "rockface"], props: ["guardrail", "parapet", "sidewalk", "wire_fence", "wooden_fence", "barbed_net", "hedge", "crowd_barrier_line", "tape_line", "barbed_wire", "safety_net", "concrete_block"] };
// the kinds the rules can place (Place by terrain); the others are placed by hand only
const byRule = (kind) => ROADSIDE_ORDER.includes(kind);
// a ditch's lining: its colour on the map (the ditch's blue casing kept)
const DITCH_FINISH = { concrete: { color: "#b0bec5" }, gravel: { color: "#a1887f" }, earth: { color: "#8d6e3f" } };
for (const [k, f] of Object.entries(DITCH_FINISH)) Object.defineProperty(f, "name", { get: () => t(`terrain.finish.${k}`), enumerable: true });
const SIDEWALK_FILL_COLOR = { asphalt: "#546e7a", concrete: "#cfd8dc", grass: "#66bb6a" };
const OFFSET_KINDS = ["wire_fence", "wooden_fence", "barbed_net", "hedge", "crowd_barrier_line", "tape_line", "barbed_wire", "safety_net"];

const terrain = {
  layer: L.layerGroup(),
  saved: [], // the Route step's overlays, hidden while this step shows
  view: null, // roadside_view() of the selected stage
  look: null, // looks() row of the selected stage
  lookFor: null, // the stage that look and view were read for (another while a newly picked one is being read)
  previewFor: null, // the stage whose surfaces are being read (loadPreview), null when none is
  roadLooks: {}, // core.stage.ROAD_LOOKS: look -> {surface: [builder style, text]}
  roadAuto: {}, // the builder's own road per surface
  preview: null, // preview() of the selected stage: its route and surface stretches
  undo: {}, // stage label -> [{runs} or {marks}]: what was there before each edit (Ctrl+Z)
  adding: null, // {kind, ...}: placing a new run (road-snapped or mixed/free/closed)
  magnet: true, // road-edge magnet active by default for roadside tools (toggleable via card button or M)
  cutting: false, // Add a change: the next click on the road starts a new surface
  show: "", // under the roadside: "" the map, "terrain" the LiDAR terrain shaded, "3d" the last build in 3D
  on3d: false, // the 3D view is up (this step's)
  picked: null, // the ditch whose depth and lining show (its index in the stage file's runs)
  hl: null, // the run picked in the list or on the map: drawn with a glow (its index in the stage file's runs)
  scenery: null, // scenery() of the selected stage: its [scenery] choices and whether its data can place them
  sceneryView: null, // scenery_view() of the selected stage: the trees and buildings its last build placed
  sceneryLayer: L.layerGroup(), // those on the map (Show on the map)
  sceneryFor: null, // the stage whose scenery is loaded (Pacenotes loads it when it is another)
};

// which step's part shows: "terrain" or "props"; a kind of it is edited here, the others only drawn
terrain.part = () => (state.stepNo === STEP.props ? "props" : "terrain");
terrain.kindsHere = () => PART_KINDS[terrain.part()];
terrain.here = (kind) => terrain.kindsHere().includes(kind);
// the panel's part of the step: its sections, its advanced settings, its heading and Place all's words
terrain.showPart = function () {
  const part = terrain.part();
  for (const e of document.querySelectorAll("#terrain-box [data-part]")) e.hidden = e.dataset.part !== part;
  // the advanced settings: in Terrain right under Ground look, whose details they hold; in Props after its sections
  const adv = $("terrain-advanced");
  if (part === "terrain") $("roadside-head").before(adv);
  else $("rally-box").after(adv);
  $("roadside-head").textContent = t(part === "props" ? "terrain.roadside.head.props" : "terrain.roadside.head");
  $("terrain-generate").title = t(part === "props" ? "terrain.generate.title.props" : "terrain.generate.title");
};
// Terrain <-> Props: the same stage and map, the other part
terrain.switchPart = function () {
  terrain.cancelAdd(true);
  terrain.picked = terrain.hl = null;
  terrain.showPart();
  if (!state.stage) terrain.none();
  else if (terrain.look) terrain.render();
  if (state.stage && terrain.view && terrain.part() === "props") rally.load(state.stage); // the guardrails may have moved
  if (terrain.sceneryView && terrain.sceneryFor === state.stage) terrain.drawScenery();
  else terrain.applyScenery();
  if (terrain.sp) terrain.sp.render();
  if (terrain.edits) terrain.edits.render();
  if (terrain.roadLines) terrain.roadLines.render();
  if (terrain.roadFeel) terrain.roadFeel.render();
  redrawProfile(); // the variant picked's part in Props, the full stage's in Terrain
  if (terrain.on3d) set3d(true); // over the map again, which setStep has shown
};

// of the map's tools, Terrain keeps the line (L) and the road's edges (W): the roadside goes along them
const TERRAIN_HIDDEN_TOOLS = ["tools-view", "tool-edit", "tool-sideadd", "tool-zone"];
terrain.enter = function () {
  terrain.showPart();
  for (const id of TERRAIN_HIDDEN_TOOLS) {
    const b = document.getElementById(id);
    if (b) b.style.display = "none";
  }
  $("route-views").hidden = true;
  state.routeStale = true;
  const step1 = [layers.route, layers.overview, layers.marks, layers.osm, layers.drawn, layers.side, layers.variant, ...Object.values(lidarLayers), highlight];
  terrain.saved = step1.filter((g) => map.hasLayer(g));
  terrain.saved.forEach((g) => map.removeLayer(g));
  terrain.layer.addTo(map);
  for (const id of ["stage-box", "location-edit", "toml-panel"]) $(id).hidden = true;
  $("legend").hidden = true;
  $("terrain-box").hidden = false;
  map.invalidateSize();
  if (state.stage) terrain.select(state.stage, true);
  else terrain.none();
};

terrain.leave = function () {
  terrain.cancelAdd(true);
  if (terrain.gap.i !== null) terrain.hl = null;
  terrain.gap.hide();
  if (state.lineEdit) toggleLine(false);
  if (isOn(() => edgeEdit.on)) edgeEdit.toggle(false);
  if (measure.on) measure.finish();
  measure.clear(); // the distance measured here stays here
  for (const id of TERRAIN_HIDDEN_TOOLS) {
    const b = document.getElementById(id);
    if (b) b.style.display = "";
  }
  map.closePopup();
  map.removeLayer(terrain.layer);
  map.removeLayer(terrain.sceneryLayer);
  if (terrain.sp) map.removeLayer(terrain.sp.layer);
  if (terrain.edits) map.removeLayer(terrain.edits.layer);
  if (terrain.roadLines) map.removeLayer(terrain.roadLines.layer);
  terrain.saved.forEach((g) => g.addTo(map));
  terrain.saved = [];
  terrain.clearShow();
  $("legend").hidden = true; // its side roads' box: each step draws its own legend
  $("terrain-views").hidden = true;
  $("terrain-box").hidden = true;
  $("route-views").hidden = false;
};

// the line edited here (L), as in Route; done, the stage's stretches and roadside are read again along the new line
terrain.lineEdit = function (on) {
  terrain.cancelAdd(true);
  const was = state.lineEdit;
  toggleLine(on);
  if (was && !state.lineEdit && state.stage) {
    state.preview = null; // read again along the line as edited
    state.routeStale = true;
    terrain.select(state.stage, true);
  }
};

// --- the view under the roadside (the switch over the map): the map, one of Route's LiDAR pictures (the terrain
// shaded, the canopy, the land cover, the Stage IR, the road surface, the point cloud: LIDAR), or the last build in 3D; each once the
// stage has what it is made from (VIEW_NEEDS: Fetch; the surface, the Stage IR and 3D: Build) ---
terrain.canShow = function (k) {
  const f = state.stage && state.fetch[state.stage.label];
  return !k || !!(f && (f.have || []).includes(VIEW_NEEDS[k]));
};
terrain.setShow = function (k) {
  terrain.show = k;
  terrain.applyShow();
};
// the switch's buttons: each on once the selected stage has what it is made from (again when the fetch states come in)
terrain.markViews = function () {
  for (const b of document.querySelectorAll("#terrain-views button")) {
    const k = b.dataset.tview;
    const ok = terrain.canShow(k);
    b.disabled = !ok;
    const none = !ok && state.stage && ((state.fetch[state.stage.label] || {}).none || []).includes(VIEW_NEEDS[k]); // no source here
    b.title = t(b.dataset.i18nTitle) + (ok ? "" : ` ${none ? `(${t(VIEW_WHY[0])})` : t(VIEW_BUILT.includes(k) ? "terrain.view.buildFirst" : "terrain.view.fetchFirst")}`);
  }
};
// the chosen view for the selected stage (the map when it has no such view yet)
terrain.applyShow = function () {
  const o = state.stage;
  terrain.markViews();
  const k = o && terrain.canShow(terrain.show) ? terrain.show : "";
  for (const b of document.querySelectorAll("#terrain-views button")) b.classList.toggle("on", b.dataset.tview === k);
  for (const kind of Object.keys(LIDAR)) {
    if (kind !== k) map.removeLayer(lidarLayers[kind]);
    else {
      lidarLayers[kind].addTo(map);
      fillLidar(kind); // the selected stage's (another stage chosen: its own)
    }
  }
  if (k === "3d") terrain.cancelAdd(true); // adding is on the map
  if (k === "3d" || terrain.on3d) set3d(k === "3d");
  terrain.on3d = k === "3d";
  terrain.legend(); // the view's own rows gone (the Stage IR's), and back from 3D (it hid the legend) at once
  const built = terrain.view && terrain.view.built;
  terrain.addButtons().forEach((b) => b.classList.toggle("disabled", !built || k === "3d"));
};
// back to the map alone (leaving the step, or no stage chosen); the choice stays for the next stage
terrain.clearShow = function () {
  for (const g of Object.values(lidarLayers)) map.removeLayer(g);
  if (terrain.on3d) set3d(false);
  terrain.on3d = false;
};
for (const b of document.querySelectorAll("#terrain-views button")) b.onclick = () => terrain.setShow(b.dataset.tview);

// no stage chosen: every stage's line, each one a click away
terrain.none = function (keepView = true) {
  terrain.cancelAdd(true);
  terrain.hl = null;
  terrain.gap.hide();
  terrain.view = null;
  terrain.look = null;
  terrain.lookFor = null;
  terrain.preview = null;
  $("legend").hidden = true; // the side roads' box is a stage's
  terrain.scenery = null;
  terrain.sceneryView = null;
  if (terrain.sp) terrain.sp.clear();
  if (terrain.edits) terrain.edits.clear();
  if (terrain.sculpt3d) terrain.sculpt3d.clear();
  if (terrain.roadLines) terrain.roadLines.clear();
  if (terrain.roadFeel) terrain.roadFeel.clear();
  terrain.layer.clearLayers();
  terrain.drawScenery();
  terrain.clearShow();
  $("terrain-views").hidden = true;
  $("terrain-title").textContent = t(terrain.part() === "props" ? "steps.props" : "steps.terrain");
  $("terrain-meta").replaceChildren(el("div", { className: "muted", textContent: t("terrain.pickStage") }));
  $("terrain-controls").hidden = true;
  const shownStages = state.outlines.filter((o) => state.visible.has(o.label) && o.trace && o.trace.length > 1);
  for (const o of shownStages) {
    L.polyline(o.trace.map(ll), { color: stageColor(o), weight: 4, opacity: 0.9 })
      .bindTooltip(`${shown(o)} · ${km(o.length_km)}`, { sticky: true })
      .on("click", () => selectStage(o))
      .addTo(terrain.layer);
  }
  const all = shownStages.flatMap((o) => o.trace.map(ll));
  if (!keepView && all.length > 1) map.fitBounds(L.latLngBounds(all).pad(0.08));
};

terrain.select = async function (o, keepView = false) {
  stageProfile(o); // the elevation graph under the map, as in Route
  terrain.cancelAdd(true);
  terrain.gap.hide();
  terrain.picked = terrain.hl = null;
  state.stage = o;
  markSelected();
  if (terrain.part() === "props") variants.load(o); // its variants as they are now (the line may have moved): the list on the left
  $("terrain-title").textContent = shown(o);
  $("terrain-meta").replaceChildren(el("div", { className: "muted", textContent: t("terrain.reading") }));
  let looks, v;
  try {
    looks = await api("looks");
    const row = looks.stages[o.label];
    v = row && row.file && !row.error ? await api("roadside_view", o.label) : null; // a file that does not read: its error shown
  } catch (e) {
    if (state.stage === o) $("terrain-meta").replaceChildren(el("div", { className: "warning small", textContent: e.message }));
    return;
  }
  if (state.stage !== o || !onTerrainStep()) return;
  terrain.look = looks.stages[o.label];
  terrain.lookFor = o;
  terrain.roadLooks = looks.road_looks;
  terrain.roadAuto = looks.road_auto || {};
  terrain.view = v;
  // the surfaces: Route's preview when it is this stage's, else read now (the first time matches it to OSM roads)
  terrain.preview = state.preview && state.preview.label === o.label ? state.preview : null;
  terrain.loadScenery(o); // its own calls: the rest does not wait for them
  if (nativeGround.label === o.label) nativeGround.load(o); // built since: its land cover map may be there now
  boxes.load(o); // the rally items Terrain shows (the legend's counts)
  if (v && terrain.part() === "props") rally.load(o);
  terrain.render(!keepView);
  $("terrain-views").hidden = false;
  terrain.applyShow();
  if (!terrain.preview) await terrain.loadPreview(o);
};

terrain.loadPreview = async function (o) {
  terrain.previewFor = o;
  $("terrain-surf-source").textContent = t("terrain.surf.reading");
  try {
    const p = await api("preview", o.label, state.opts);
    state.matched[o.label] = p.route;
    if (state.stage !== o) return;
    state.preview = p; // Route's too: the same stage, the same options
    terrain.preview = p;
  } catch (e) {
    if (state.stage === o) $("terrain-surf-source").textContent = e.message;
    return;
  } finally {
    if (terrain.previewFor === o) terrain.previewFor = null;
  }
  if (onTerrainStep()) terrain.render();
};

// the panel and the map from terrain.view / terrain.look
terrain.render = function (fit = false) {
  const o = state.stage;
  const v = terrain.view;
  const look = terrain.look;
  $("terrain-controls").hidden = false;
  terrain.renderSurfaces();
  for (const b of document.querySelectorAll("#terrain-paint input")) b.checked = !!look[b.dataset.kind];
  terrain.renderAdvanced(look);
  const built = v && v.built;
  const meta = [];
  if (look.error) meta.push(el("div", { className: "warning small", textContent: t("terrain.meta.unreadable", { error: look.error }) }));
  else if (!look.file) meta.push(el("div", { className: "muted", textContent: t("terrain.meta.noFile") }));
  else if (!built) meta.push(el("div", { className: "muted", textContent: t("terrain.meta.fetchFirst") }));
  else if (v.runs === null && terrain.byRules().length) {
    // an older stage file: kinds turned on, none placed: the build places them by the rules, not shown on the map
    const now = el("button", { textContent: t("terrain.meta.placeNow"), title: t("terrain.meta.placeNow.title") });
    now.onclick = () => terrain.generate(terrain.byRules());
    const names = terrain.byRules().map((k) => ROADSIDE[k].plural.toLowerCase()).join(", ");
    meta.push(el("div", { className: "warning small" }, `${t("terrain.meta.byRules", { names })} `, now));
  }
  $("terrain-meta").replaceChildren(...meta);
  $("terrain-generate").disabled = !built;
  terrain.renderRows();
  terrain.addButtons().forEach((b) => b.classList.toggle("disabled", !built || terrain.show === "3d"));
  terrain.renderList();
  terrain.renderDitch();
  terrain.renderScenery();
  nativeGround.render(o); // Ground look (native_ground.js)
  rally.render(); // the rally day (rally.js)
  terrain.draw();
  if (fit) {
    const pts = built ? v.line.lat.map((la, i) => [la, v.line.lon[i]]) : (o.trace || []).map(ll);
    if (pts.length > 1) map.fitBounds(L.latLngBounds(pts).pad(0.08));
  }
};

// --- the road's surfaces: the stretches of the route's surface placemarks (preview().surfaces) ---
terrain.categoryOf = (name) => {
  const s = state.info && state.info.surfaces.find((x) => x.name === name);
  return s ? s.category : "Gravel";
};
// [{km, to_km, surface}] along the route, from its start
terrain.stretches = function () {
  const p = terrain.preview;
  if (!p) return [];
  const cuts = [
    { km: 0, surface: p.surfaces.start, look: p.surfaces.start_look || null },
    ...p.surfaces.changes.map((c) => ({ km: c.km, surface: c.surface, look: c.look || null })),
  ];
  return cuts.map((c, i) => ({ ...c, to_km: i + 1 < cuts.length ? cuts[i + 1].km : p.route_km }));
};
// the surface kinds of the stretches, longest first: [{kind, km}]
terrain.kinds = function () {
  const by = {};
  for (const s of terrain.stretches()) {
    const k = terrain.categoryOf(s.surface);
    by[k] = (by[k] || 0) + Math.max(0, s.to_km - s.km);
  }
  return Object.entries(by)
    .map(([kind, km]) => ({ kind, km }))
    .sort((a, b) => b.km - a.km);
};
terrain.surfacePick = function (value) {
  const sel = el("select", { title: t("terrain.surf.pick.title") });
  // the road's surfaces first (the stock stages' roads, which take a look); the others apart: kerbs, rock, grass, deep
  // snow, ice, for short stretches, untested or not for a road (docs/stage-format.md)
  const all = (state.info && state.info.surfaces) || [];
  const road = all.filter((s) => s.looks && s.looks.length);
  const other = all.filter((s) => !(s.looks && s.looks.length));
  const about = (s) => t(`terrain.surf.about.${s.name}`, { defaultValue: (s.looks && s.looks.length) || s.category === "Snow" ? s.category : t("terrain.surf.about.other") });
  const group = (label, list) => el("optgroup", { label }, ...list.map((s) => el("option", { value: s.name, textContent: surfaceLabel(s.name), title: about(s) })));
  sel.append(group(t("terrain.surf.group.road"), road), group(t("terrain.surf.group.other"), other));
  sel.value = value;
  const now = all.find((s) => s.name === value);
  if (now) sel.title = `${now.name}: ${about(now)}\n\n${sel.title}`;
  return sel;
};
terrain.lookPick = roadLookSelect; // view.js
terrain.stretchName = (s) => [s.surface, s.look].filter(Boolean).join(" ");
terrain.renderSurfaces = function () {
  const p = terrain.preview;
  const list = $("terrain-surf-list");
  const can = !!p && !p.errors.length;
  // the loose stones' amount, where the road has any (export/pebbles.py: every gravel look, the dirt roads too, Alsace's asphalt)
  const stones = terrain.stretches().some((s) => (terrain.categoryOf(s.surface) === "Gravel" ? ["GravelFine", "GravelHard"].includes(s.surface) : /^alsace/.test(s.look || "")));
  $("terrain-stones").hidden = !can || !stones;
  $("terrain-stones-none").hidden = !can || stones;
  $("terrain-surf-detect").disabled = !can;
  $("terrain-surf-add").disabled = !can;
  if (!p) {
    list.replaceChildren();
    // still being read: say so in the language chosen (an error shown stays)
    if (terrain.previewFor && terrain.previewFor === state.stage) $("terrain-surf-source").textContent = t("terrain.surf.reading");
    return;
  }
  const from = {
    placemarks: t("terrain.surf.from.placemarks"),
    "--surface": t("terrain.surf.from.surface"),
    OSM: t("terrain.surf.from.osm"),
  };
  $("terrain-surf-source").textContent = p.errors.length ? p.errors.map((e) => e.text).join(" · ") : from[p.surfaces.source] || p.surfaces.source;
  const st = terrain.stretches();
  const at = (k) => along.routeText(p, k);
  // the columns' heads: the surface is the physics (how the stretch drives), the look only how it is drawn
  // the × column's place, kept where there is no ×, so every row's menus are as wide
  const gap = () => el("button", { className: "icon", textContent: "×", disabled: true, style: "visibility:hidden" });
  const head = el(
    "li",
    { className: "head" },
    el("span", { className: "swatch", style: "visibility:hidden" }),
    el("span", { className: "km", textContent: "0.00–0.00 km", style: "visibility:hidden" }),
    el("span", { className: "col", textContent: t("terrain.surf.col.drives"), title: t("terrain.surf.col.drives.title") }),
    el("span", { className: "col", textContent: t("terrain.surf.col.looks"), title: t("terrain.surf.col.looks.title") }),
    gap(),
  );
  list.replaceChildren(
    head,
    ...st.map((s, i) => {
      const pick = terrain.surfacePick(s.surface);
      pick.onclick = (e) => e.stopPropagation();
      const lookOf = (surface) => (terrain.lookPick(surface, s.look).value || null); // kept when the new surface takes it
      pick.onchange = () =>
        terrain.setStretches(st.map((x, j) => (j === i ? { ...x, surface: pick.value, look: lookOf(pick.value) } : x)), `${at(s.km)}: ${pick.value}`);
      const lookSel = terrain.lookPick(s.surface, s.look);
      lookSel.onclick = (e) => e.stopPropagation();
      lookSel.onchange = () =>
        terrain.setStretches(st.map((x, j) => (j === i ? { ...x, look: lookSel.value || null } : x)), `${at(s.km)}: ${lookSel.value || t("terrain.surf.ownLook")}`);
      const items = [
        el("span", { className: "swatch", style: `background:${surfaceColor(s.surface)}` }),
        el("span", { className: "km", textContent: `${along.routeEnds(p, s.km, s.to_km, along.num).join("–")} km` }),
        pick,
        lookSel,
      ];
      if (i) {
        const del = el("button", { className: "icon", textContent: "×", title: t("terrain.surf.remove.title") });
        del.onclick = (e) => {
          e.stopPropagation();
          terrain.setStretches(st.filter((_, j) => j !== i), t("terrain.surf.removed", { at: at(s.km) }));
        };
        items.push(del);
      } else {
        // the first stretch is the surface at the line start ([route] surface, look), not a change: it cannot go, only
        // change (a disabled button shows no title, so the span carries it)
        const first = gap();
        first.style.visibility = "";
        const why = t("terrain.surf.first.title");
        items.push(el("span", { title: why, onclick: (e) => e.stopPropagation() }, first));
      }
      const li = el("li", { title: t("terrain.surf.stretch.title", { name: terrain.stretchName(s), m: Math.round((s.to_km - s.km) * 1000) }) }, ...items);
      li.onclick = () => {
        const pts = terrain.routeBetween(s.km, s.to_km);
        if (pts.length > 1) map.fitBounds(L.latLngBounds(pts).pad(0.15));
      };
      return li;
    })
  );
};

// --- along the route (preview().route, its km as the marks') ---
terrain.cum = () => kmAlong(terrain.preview.route);
terrain.routeBetween = (a, b) => lineBetween(terrain.preview.route, a, b);
terrain.pointAtKm = (k) => pointAtKm(terrain.preview.route, k); // [lon, lat]
// km along the route of the nearest point to a map point
terrain.kmAt = function (latlng) {
  const r = terrain.preview.route;
  const cum = terrain.cum();
  const c = Math.cos((latlng.lat * Math.PI) / 180);
  let best = Infinity,
    at = 0;
  for (let i = 1; i < r.length; i++) {
    const ax = r[i - 1][0] * c,
      ay = r[i - 1][1],
      bx = r[i][0] * c,
      by = r[i][1];
    const px = latlng.lng * c,
      py = latlng.lat;
    const dx = bx - ax,
      dy = by - ay;
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)));
    const d = Math.hypot(ax + t * dx - px, ay + t * dy - py);
    if (d < best) {
      best = d;
      at = cum[i - 1] + t * (cum[i] - cum[i - 1]);
    }
  }
  return at;
};

// --- surface edits: the stretches become the stage's surface placemarks (set_marks, as 1 · Route's), Ctrl+Z undoes ---
// stretches: [{km, surface}], the first from the route's start. A placemark with a surface and nothing else is
// replaced; one that is also a timing point (start GravelHard) keeps its timing and loses the surface.
terrain.setStretches = async function (stretches, what) {
  const o = state.stage;
  const p = terrain.preview;
  if (!o || !p) return;
  // no change to the same surface and look
  const st = [...stretches]
    .sort((a, b) => a.km - b.km)
    .filter((s, i, a) => !i || terrain.stretchName(s) !== terrain.stretchName(a[i - 1]));
  const before = o.marks.map((m) => ({ name: m.name, lat: m.lat, lon: m.lon }));
  const ms = [];
  for (const m of o.marks) {
    if (m.surface && !m.timing) continue;
    ms.push({ name: m.surface ? markName(m.timing) : m.name, lat: m.lat, lon: m.lon });
  }
  st.forEach((s, i) => {
    const [lon, lat] = i ? terrain.pointAtKm(s.km) : p.route[0];
    ms.push({ name: markName(terrain.stretchName(s)), lon: +lon.toFixed(7), lat: +lat.toFixed(7) });
  });
  await terrain.commitMarks(o, ms, before, what);
};
terrain.commitMarks = async function (o, ms, before, what) {
  try {
    await api("set_marks", o.label, ms);
    if (before) (terrain.undo[o.label] = terrain.undo[o.label] || []).push({ marks: before });
    await refreshOutline(o);
    state.routeStale = true; // 1 · Route reads them again
    const p = await api("preview", o.label, state.opts);
    state.matched[o.label] = p.route;
    if (state.stage !== o) return;
    state.preview = terrain.preview = p;
    terrain.render();
    setStatus(t("terrain.surf.status", { stage: shown(o), what }));
  } catch (e) {
    reportError(e.message);
    terrain.render(); // a dragged change back where it was
  }
};
terrain.detect = function () {
  const p = terrain.preview;
  if (!p) return;
  const osm = [{ km: 0, surface: p.osm_surfaces.start }, ...p.osm_surfaces.changes.map((c) => ({ km: c.km, surface: c.surface }))];
  if (p.surfaces.source === "placemarks" && !confirm(t("terrain.surf.detect.confirm", { count: osm.length }))) return;
  terrain.setStretches(osm, t("terrain.surf.detected", { count: osm.length }));
};
// Add a change: a click on the road starts a new stretch there, of the other kind (tarmac after gravel, gravel after
// the rest); its surface is then picked in the list
terrain.startCut = function () {
  if (terrain.cutting) return terrain.cancelCut();
  terrain.cancelAdd(true);
  terrain.cutting = true;
  $("terrain-surf-add").classList.add("on");
  map.getContainer().style.cursor = "crosshair";
  map.on("click", terrain.cutClick);
  setStatus(t("terrain.surf.cut.status"));
};
terrain.cutClick = function (e) {
  const p = terrain.preview;
  const k = terrain.kmAt(e.latlng);
  terrain.cancelCut(true);
  if (k < 0.01 || k > p.route_km - 0.01) return setStatus(t("terrain.surf.cut.off"));
  const st = terrain.stretches();
  const here = st.find((s) => k >= s.km && k < s.to_km) || st[st.length - 1];
  const surface = terrain.categoryOf(here.surface) === "Tarmac" ? "GravelHard" : "TarmacSmooth";
  terrain.setStretches([...st, { km: k, surface }], t("terrain.surf.cut.added", { surface, at: along.routeText(p, k) }));
};
terrain.cancelCut = function (quiet = false) {
  if (!terrain.cutting) return;
  terrain.cutting = false;
  $("terrain-surf-add").classList.remove("on");
  map.off("click", terrain.cutClick);
  map.getContainer().style.cursor = "";
  if (!quiet) setStatus(t("terrain.surf.cut.cancel"));
};
// the stretches on the map, under the roadside: the route in each one's colour, each change a handle to drag along
// the road (right-click removes it)
terrain.drawSurfaces = function () {
  const p = terrain.preview;
  if (!p || !boxOn("surfaces")) return; // hidden: the legend's box
  const st = terrain.stretches();
  const at = (k) => along.routeText(p, k);
  for (const s of st) {
    L.polyline(terrain.routeBetween(s.km, s.to_km), { color: surfaceColor(s.surface), weight: 9, opacity: 0.55 })
      .bindTooltip(`${terrain.stretchName(s)} · ${along.routeEnds(p, s.km, s.to_km).join(" – ")} (${Math.round((s.to_km - s.km) * 1000)} m)`, { sticky: true })
      .addTo(terrain.layer);
  }
  st.forEach((s, i) => {
    if (!i || terrain.part() !== "terrain") return; // the changes are moved in Terrain
    const mk = L.marker(ll(terrain.pointAtKm(s.km)), {
      draggable: true,
      icon: L.divIcon({ className: "surface-cut", html: `<span style="background:${surfaceColor(s.surface)}"></span>`, iconSize: [14, 14] }),
      title: t("terrain.surf.handle.title", { from: terrain.stretchName(st[i - 1]), to: terrain.stretchName(s), at: at(s.km) }),
      zIndexOffset: 500,
    }).addTo(terrain.layer);
    mk.on("dragend", () => {
      const k = terrain.kmAt(mk.getLatLng());
      const lo = st[i - 1].km + 0.01,
        hi = (i + 1 < st.length ? st[i + 1].km : p.route_km) - 0.01;
      if (k < lo || k > hi) {
        setStatus(t("terrain.surf.handle.far"));
        return terrain.draw();
      }
      terrain.setStretches(st.map((x, j) => (j === i ? { ...x, km: k } : x)), t("terrain.surf.moved", { surface: s.surface, at: at(k) }));
    });
    mk.on("contextmenu", (e) => {
      L.DomEvent.preventDefault(e.originalEvent);
      terrain.setStretches(st.filter((_, j) => j !== i), t("terrain.surf.removed", { at: at(s.km) }));
    });
  });
};

// the map's Roadside tools (view.js), one per kind, with a picture of it on the mouse over
terrain.addButtons = () => [...document.querySelectorAll(".map-tools a[data-add]")];
// Drawn to one scale, 1 m = 20 px: the road's top at y 58 (its edge at x 72, the ground beyond from y 62), and a
// person 1.75 m tall standing on the road beside it (PERSON). Ditches, walls, parapets, guardrails and rockfaces in
// cross-section (the road on the left); the line props seen from the road, beyond the verge.
const ROAD = '<path class="r" d="M0 58h72v4H0z"/>';
const FLAT = '<path class="g" d="M0 62h160v28H0z"/>';
const PERSON = (x) =>
  `<g class="p"><circle cx="${x}" cy="26.5" r="3.4"/><rect x="${x - 4.5}" y="31" width="9" height="13" rx="3"/>` +
  `<rect x="${x - 6.6}" y="32" width="2.3" height="12" rx="1.1"/><rect x="${x + 4.3}" y="32" width="2.3" height="12" rx="1.1"/>` +
  `<rect x="${x - 4}" y="43" width="3.5" height="15" rx="1.2"/><rect x="${x + 0.5}" y="43" width="3.5" height="15" rx="1.2"/></g>` +
  `<text class="pl" x="${x}" y="20" text-anchor="middle">1.75 m</text>`;
// a picture's person: smaller beside what is drawn smaller to fit (a third entry: its scale, rally_kinds.js RP_CAR)
const personBeside = (kind) => {
  const k = ROADSIDE_PICTURE[kind][2];
  return k ? `<g class="small" transform="translate(28 58) scale(${k}) translate(0 -58)">${PERSON(0)}</g>` : PERSON(40);
};
const posts = (x0, x1, step, top, w, cls) => {
  let d = "";
  for (let x = x0; x <= x1 + 0.1; x += step) d += `M${x - w / 2} ${top}h${w}v${62 - top}h${-w}z`;
  return `<path class="${cls}" d="${d}"/>`;
};
// [text, svg]: the text in the language chosen (pictureText: terrain.picture.<kind>), the rally day's from rally_kinds.js
const ROADSIDE_PICTURE = {
  ...RALLY_PICTURE,
  guardrail: [null,
    '<path class="g" d="M0 62h86l46 26h28v2H0z"/>' + ROAD + '<path class="k" d="M81 47v19"/><path class="m" d="M75 47h5v6h-5z"/>'],
  ditch: [null,
    '<path class="g" d="M0 62h74l8 10h6l8-10 16-3 48-25v56H0z"/>' + ROAD + '<path class="w" d="M76 64.5l6 7.5h6l6-7.5-2 0-5 5.5h-4l-5-5.5z"/>'],
  wall: [null,
    '<path class="g" d="M0 62h160v28H0zM92 22l68-14v54H92z"/>' + ROAD +
    '<path class="s" d="M82 22h10v40H82z"/><path class="k" d="M82 32h10M82 42h10M82 52h10M87 22v10M85 32v10M89 42v10M87 52v10"/>'],
  parapet: [null,
    '<path class="g" d="M0 62h86l16 26H0z"/>' + ROAD + '<path class="s" d="M74 50h10v12H74z"/><path class="k" d="M74 56h10M79 50v6"/>' +
    '<path class="sea" d="M102 80c10-4 20 4 30 0s20 4 28 0v10h-58z"/>'],
  rockface: [null,
    FLAT + '<path class="rock" d="M108 62l8-36 18-12 26-4v52z"/>' + ROAD + '<path class="b" d="M78 62l3-10 9-3 7 5 2 8zM96 62l5-14 10 2 4 12z"/>'],
  wire_fence: [null,
    FLAT + ROAD + '<svg x="86" y="29" width="74" height="33"><path class="n" d="' + // a nested svg clips the mesh
    Array.from({ length: 19 }, (_, i) => `M${(i - 6) * 6} 33l33 -33M${i * 6} 33l-33 -33`).join("") +
    'M0 0h74"/></svg>' + posts(86, 160, 40, 29, 1.6, "fp")],
  wooden_fence: [null,
    FLAT + ROAD + '<path class="wood" d="M86 41.5l74 -1.5v3l-74 1.5zM86 51.5l74 -1v3l-74 1z"/>' + posts(88, 160, 60, 38, 3, "wood")],
  barbed_net: [null, // square netting 0.32-1.1 m, one barbed strand on top at 1.22 m, posts 0.98 m every 4 m
    FLAT + ROAD + '<svg x="88" y="40" width="72" height="16"><path class="n" d="' +
    Array.from({ length: 7 }, (_, i) => `M0 ${0.5 + i * 2.5}h72`).join("") +
    Array.from({ length: 25 }, (_, i) => `M${i * 3} 0v16`).join("") + '"/></svg>' +
    '<path class="n" d="M88 38.3h72' + Array.from({ length: 12 }, (_, i) => `M${90 + i * 6} 37v2.6`).join("") + '"/>' +
    posts(88, 160, 72, 43, 2.4, "wood")],
  sidewalk: [null,
    FLAT + ROAD +
    '<path fill="#cfd8dc" stroke="#455a64" stroke-width=".8" d="M72 58h3l2-4h6v8H72z"/>' +
    '<path fill="#546e7a" stroke="#263238" stroke-width=".8" d="M83 54h46l8 8H83z"/>'],
  hedge: [null,
    FLAT + ROAD + '<path fill="#2e7d32" d="M86 62V30q6-8 14-4q8-8 18-3q9-7 18-2q9-6 18 0q4-2 6 3v38z"/>' +
    '<path fill="#43a047" opacity=".7" d="M90 62V36q8-6 16-2q10-6 18-1q10-5 18 0q8-4 14 2v27z"/>'],
  crowd_barrier_line: [null,
    FLAT + ROAD + '<path class="bar" d="' +
    [86, 128].map((x) => `M${x} 61v-19q0-2 2-2h36q2 0 2 2v19M${x} 59h40` +
      Array.from({ length: 13 }, (_, i) => `M${x + 3 + i * 3} 42v17`).join("") + `M${x - 3} 62h6M${x + 37} 62h6`).join("") + '"/>'],
  tape_line: [null, RALLY_PICTURE.tape[1]],
  // three wires, barbed, tied to the tops of two crooked branches (1.2 m) and sagging a little between
  barbed_wire: [null,
    FLAT + ROAD + '<path class="wood" d="M88 62l1.5-8-1-8 1.2-8h2.2l-.8 8 1 8-1.6 8zM148 62l-1.2-7 1.4-9-1-8h2.2l1 8-1.4 9 1.2 7z"/>' +
    '<path class="bw" d="' + [40.5, 46, 51].map((y) => `M90 ${y}Q120 ${y + 1.5} 150 ${y}` +
      Array.from({ length: 8 }, (_, i) => { const x = 95 + i * 7, u = (x - 90) / 60, z = y + 3 * u * (1 - u); return `M${x - 1} ${z - 1}l2 2M${x + 1} ${z - 1}l-2 2`; }).join("")).join("") + '"/>'],
  // seen from the road: blocks 1.5 m long, 0.55 m high, 0.5 m apart, a corner chipped, the paint gone in places
  concrete_block: [null,
    FLAT + ROAD + '<path class="cb" d="M84 51.5l1.5-.5h26l2.5 2.5v8.5H84zM124 51h27.5l2.5 1v10h-30z"/>' +
    '<path class="cb-bare" d="M111.5 51l2.5 2.5v3l-2-1.5-1.5-2.5zM87 62l1-2.5 4-.5 2 3zM130 51h5l-1.5 2-2.5.5zM150 62v-3l4-1v4z"/>'],
  // orange netting 0.2-1 m high, hanging a little, between two wooden stakes 6 m apart
  safety_net: [null,
    FLAT + ROAD + '<svg x="90" y="40" width="68" height="20"><path class="sn" d="' +
    Array.from({ length: 23 }, (_, i) => `M${(i - 6) * 4} 20l8 -20M${i * 4} 20l-8 -20`).join("") +
    '"/></svg><path class="sn-edge" d="M90 41.5Q124 43.5 158 41.5M90 57.5Q124 59.5 158 57.5"/>' + posts(90, 158, 68, 41, 2, "wood")],
};
const pictureText = (kind) => ROADSIDE_PICTURE[kind][0] ?? t(`terrain.picture.${kind}`);
// the map's Roadside tools' cards, filled as the mouse comes over (in the language chosen then)
for (const b of terrain.addButtons().filter((x) => !x.dataset.set)) {
  const kind = b.dataset.add;
  const card = el("span", { className: "tool-card" });
  b.addEventListener("mouseenter", () => {
    card.innerHTML = `<b>${ROADSIDE[kind].name}</b><svg viewBox="0 0 160 90">${ROADSIDE_PICTURE[kind][1]}${personBeside(kind)}</svg><span>${t("terrain.card.tool", { text: pictureText(kind) })}</span>`;
  });
  b.append(card);
}

// the same picture beside a row's icon in the panel, on the mouse over: fixed, as the panel clips what leaves it
terrain.rowCard = el("div", { className: "tool-card roadside-card", hidden: true });
document.body.append(terrain.rowCard);
terrain.showRowCard = function (kind, at) {
  const art = ROADSIDE_PICTURE[kind][1];
  const card = terrain.rowCard;
  card.innerHTML = `<b>${ROADSIDE[kind].plural}</b><svg viewBox="0 0 160 90">${art}${personBeside(kind)}</svg><span>${t("terrain.card.row", { text: pictureText(kind) })}</span>`;
  terrain.placeRowCard(at);
};
terrain.placeRowCard = function (at) {
  const card = terrain.rowCard;
  card.hidden = false;
  const r = at.getBoundingClientRect();
  card.style.left = `${r.right + 10}px`;
  card.style.top = `${Math.max(6, Math.min(r.top, innerHeight - card.offsetHeight - 6))}px`;
};

// over the fields' options (Trees and buildings): the verge as each choice leaves it, to the scale of the pictures above:
// the road's edge at x 72, the field's grass 0.35 m from it or past the verge's first 2.5 m, the small plants there
const grassTufts = (x0, x1, step, height, cls) => {
  let d = "";
  for (let x = x0, i = 0; x <= x1; x += step, i++) {
    const h = height(x) * (0.88 + 0.12 * Math.sin(i * 2.4)); // not all as tall as each other
    d += `M${x.toFixed(1)} 62.5q-.4 ${(-h * 0.6).toFixed(1)} ${(-h * 0.2).toFixed(1)} ${(-h * 0.92).toFixed(1)}M${x.toFixed(1)} 62.5v${(-h).toFixed(1)}M${x.toFixed(1)} 62.5q.4 ${(-h * 0.6).toFixed(1)} ${(h * 0.22).toFixed(1)} ${(-h * 0.88).toFixed(1)}`;
  }
  return `<path class="${cls}" d="${d}"/>`;
};
const fieldPicture = ({ ripe, toRoad, smaller }) => {
  const FROM = 79, FIELD = 122, TALL = 19;
  const size = (x) => (toRoad && smaller && x < FIELD ? TALL * (0.25 + (0.75 * (x - FROM)) / (FIELD - FROM)) : TALL);
  return FLAT + ROAD + grassTufts(76, FIELD, 5, () => 4.5, "verge") + grassTufts(toRoad ? FROM : FIELD, 158, 3.2, size, ripe ? "ripe" : "green");
};
const FIELD_CARDS = {
  "scenery-green": () => ({ ripe: false }),
  "scenery-ripe": () => ({ ripe: true }),
  "scenery-to-road": () => ({ toRoad: true }),
  "scenery-smaller": () => ({ toRoad: true, smaller: true }),
  "scenery-tall": () => ({ toRoad: true, smaller: false }),
};
for (const [id, choice] of Object.entries(FIELD_CARDS)) {
  const label = $(id).parentElement;
  label.addEventListener("mouseenter", () => {
    const now = { ripe: !$("scenery-green").checked && $("scenery-ripe").checked, toRoad: $("scenery-to-road").checked, smaller: $("scenery-smaller").checked };
    label.dataset.title = label.title;
    label.title = ""; // the card says it
    terrain.rowCard.innerHTML = `<b></b><svg viewBox="0 0 160 90">${fieldPicture({ ...now, ...choice() })}${PERSON(40)}</svg><span></span>`;
    terrain.rowCard.querySelector("b").textContent = label.textContent.trim();
    terrain.rowCard.querySelector("span").textContent = label.dataset.title;
    terrain.placeRowCard(label);
    terrain.rowCard.style.left = `${$("map-wrap").getBoundingClientRect().left + 8}px`; // over the map: the options stay in view
  });
  label.addEventListener("mouseleave", () => {
    terrain.rowCard.hidden = true;
    label.title ||= label.dataset.title; // unless it was set anew meanwhile
  });
}

// --- Props' split buttons (view.js PROP_SETS): the button places the kind used last (kept from session to session),
// ▾ opens the set's picker, by the mouse over it: its kinds (the recent ones at their left, nearest the button), each with its picture on
// the mouse over. It closes as the mouse leaves; a click on ▾ keeps it open ---
const PROP_LAST = "acrmg.props.last.";
const PROP_RECENT = "acrmg.props.recent.";
const PROP_SEARCH_FROM = 9; // a search field once a set has this many kinds
const PROP_ROWS = 10; // the most kinds one under another in its picker
const toolIcon = (kind) => `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${ICONS[kind]}</svg>`;
const stored = (key, fallback) => {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
};
// the button shows (and places) this kind: its icon, its category's colour under it (rally_kinds.js), and caret; no
// text (set at load, before the language is in)
terrain.setKind = function (set, kind) {
  const b = document.getElementById(`tool-set-${set.id}`);
  if (!b) return;
  b.dataset.add = kind;
  const cat = RALLY_CATEGORIES[rallyCategory(kind)];
  b.innerHTML = `${toolIcon(kind)}${cat ? `<span class="strip" style="background:${cat.color}"></span>` : ""}<span class="caret">▾</span>`;
};
// the button's title in the language chosen (the language hook, the mouse over, a kind picked)
terrain.setKindTitle = function (set) {
  const b = document.getElementById(`tool-set-${set.id}`);
  if (!b) return;
  b.title = t("terrain.set.title", { set: set.name, kind: ROADSIDE[b.dataset.add].name });
  const caret = b.querySelector(".caret");
  if (caret) caret.title = ""; // not the button's: its picker says what it is
};
for (const set of PROP_SETS.filter((s) => s.kinds.length)) {
  const last = stored(PROP_LAST + set.id, null);
  terrain.setKind(set, set.kinds.includes(last) ? last : set.kinds[0]);
  const b = document.getElementById(`tool-set-${set.id}`);
  b.addEventListener("mouseenter", () => terrain.setKindTitle(set)); // in the language chosen now
  // the kind it places, or over ▾ its picker where it has several kinds; mouseover: from one to the other too
  b.addEventListener("mouseover", (e) => {
    if (set.kinds.length > 1 && e.target.closest(".caret")) return terrain.hoverPicker(set, b, e);
    if (pick.kept) return;
    terrain.closePicker();
    terrain.showRowCard(b.dataset.add, b);
  });
  b.addEventListener("mouseleave", () => {
    if (terrain.picker.hidden) terrain.rowCard.hidden = true;
    terrain.leavePicker();
  });
}
terrain.picker = el("div", { className: "prop-picker", hidden: true });
document.body.append(terrain.picker);
const PICKER_OPEN_MS = 120; // the mouse passing over ▾ opens none
const PICKER_CLOSE_MS = 300; // the way from ▾ to the picker, or a slip out of it
const pick = { set: null, kept: false, timer: 0 }; // the open picker's set, kept: opened by a click
terrain.hoverPicker = function (set, at, e) {
  clearTimeout(pick.timer);
  if (e.buttons || pick.kept || !state.file || (!terrain.picker.hidden && pick.set === set)) return;
  terrain.rowCard.hidden = true;
  pick.timer = setTimeout(() => terrain.openPicker(set, at), PICKER_OPEN_MS);
};
terrain.leavePicker = function () {
  clearTimeout(pick.timer);
  if (terrain.picker.hidden || pick.kept) return;
  pick.timer = setTimeout(() => terrain.closePicker(), PICKER_CLOSE_MS);
};
terrain.picker.addEventListener("mouseenter", () => clearTimeout(pick.timer));
terrain.picker.addEventListener("mouseleave", () => terrain.leavePicker());
terrain.picker.addEventListener("focusin", () => (pick.kept = true)); // searching in it: it stays
// a click on ▾: the picker stays open until a click elsewhere, or on ▾ again
terrain.clickPicker = function (set, at) {
  if (!state.file) return start.stageFirst();
  if (pick.kept && pick.set === set) return terrain.closePicker();
  if (terrain.picker.hidden || pick.set !== set) terrain.openPicker(set, at);
  clearTimeout(pick.timer);
  pick.kept = true;
  terrain.picker.querySelector("input")?.focus();
};
terrain.closePicker = function () {
  clearTimeout(pick.timer);
  pick.set = null;
  pick.kept = false;
  terrain.picker.hidden = true;
  terrain.rowCard.hidden = true;
  document.removeEventListener("mousedown", terrain.pickerAway, true);
};
terrain.pickerAway = (e) => {
  if (!terrain.picker.contains(e.target) && !e.target.closest(".caret")) terrain.closePicker();
};
// a kind picked: the set's button shows it, it goes to the recent ones, and placing it starts
terrain.pickKind = function (set, kind) {
  terrain.closePicker();
  terrain.setKind(set, kind);
  terrain.setKindTitle(set);
  localStorage.setItem(PROP_LAST + set.id, JSON.stringify(kind));
  localStorage.setItem(PROP_RECENT + set.id, JSON.stringify([kind, ...stored(PROP_RECENT + set.id, []).filter((k) => k !== kind)].slice(0, 6)));
  terrain.startAdd(kind);
};
terrain.openPicker = function (set, at) {
  const p = terrain.picker;
  terrain.closePicker();
  pick.set = set;
  const how = t(`terrain.picker.${set.how}`);
  const item = (kind) => {
    const b = el("button", { className: "prop-item", title: pictureText(kind) });
    b.innerHTML = `${toolIcon(kind)}<span>${ROADSIDE[kind].name}</span>`;
    b.onclick = () => terrain.pickKind(set, kind);
    b.onmouseenter = () => terrain.showRowCard(kind, p);
    b.onmouseleave = () => (terrain.rowCard.hidden = true);
    return b;
  };
  const list = el("div", { className: "prop-list" });
  const put = (box, items) => {
    box.style.gridTemplateRows = `repeat(${Math.min(items.length, PROP_ROWS)}, auto)`;
    box.replaceChildren(...items);
    return box;
  };
  const fill = (q = "") => {
    const hit = set.kinds.filter((k) => ROADSIDE[k].name.toLowerCase().includes(q.toLowerCase()));
    put(list, hit.length ? hit.map(item) : [el("div", { className: "muted small", textContent: t("terrain.picker.none") })]);
  };
  const parts = [el("div", { className: "prop-head" }, el("b", { textContent: set.name }), el("span", { className: "muted small", textContent: how }))];
  if (set.kinds.length >= PROP_SEARCH_FROM) {
    const q = el("input", { type: "search", placeholder: t("terrain.picker.search"), spellcheck: false });
    q.oninput = () => fill(q.value);
    parts.push(q);
  }
  const recent = stored(PROP_RECENT + set.id, []).filter((k) => set.kinds.includes(k));
  const sub = (key) => el("div", { className: "prop-sub", textContent: t(key) });
  fill();
  if (recent.length && set.kinds.length >= PROP_SEARCH_FROM) {
    const last = put(el("div", { className: "prop-list" }), recent.map(item));
    parts.push(el("div", { className: "prop-cols" }, el("div", {}, sub("terrain.picker.recent"), last), el("div", {}, sub("terrain.picker.all"), list)));
  } else parts.push(list);
  p.replaceChildren(...parts);
  p.hidden = false;
  const r = at.getBoundingClientRect();
  p.style.left = `${r.right + 8}px`;
  p.style.top = `${Math.max(6, Math.min(r.top, innerHeight - p.offsetHeight - 6))}px`;
  document.addEventListener("mousedown", terrain.pickerAway, true);
};

// the kinds an older stage file has the build place by the rules (turned on, none placed)
terrain.byRules = () => {
  const v = terrain.view;
  const look = terrain.look || {};
  return v && v.runs === null ? ROADSIDE_ORDER.filter((k) => look[ROADSIDE[k].key]) : [];
};

// one row per kind: its icon (its picture on the mouse over), how many are on the map and how long, Place by terrain, Clear (adding one by hand:
// the map's Roadside tools)
terrain.renderRows = function () {
  const box = $("roadside-rows");
  terrain.rowCard.hidden = true;
  const v = terrain.view;
  const built = v && v.built;
  const runs = v && v.runs ? v.runs.filter((r) => r.from_m !== null) : [];
  box.replaceChildren(
    ...terrain.kindsHere().map((kind) => {
      const d = ROADSIDE[kind];
      const mine = runs.filter((r) => r.kind === kind);
      const m = mine.reduce((a, r) => a + terrain.runLengthM(r), 0);
      const pic = el("span", { className: "roadside-icon" });
      pic.innerHTML = `<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${ICONS[kind]}</svg>`;
      pic.onmouseenter = () => terrain.showRowCard(kind, pic);
      pic.onmouseleave = () => (terrain.rowCard.hidden = true);
      const place = el("button", { textContent: t("terrain.row.place"), disabled: !built, hidden: !byRule(kind), title: t("terrain.row.place.title", { kinds: d.plural }) });
      place.onclick = () => terrain.generate([kind]);
      const clear = el("button", { textContent: t("terrain.row.clear"), title: t("terrain.row.clear.title", { kind: d.name.toLowerCase() }), hidden: !mine.length });
      clear.onclick = () => terrain.clear(kind);
      return el(
        "div",
        { className: "roadside-row" },
        pic,
        el("span", { className: "roadside-name" }, el("b", { textContent: d.plural }), el("span", { className: "muted small", textContent: mine.length ? `${mine.length} · ${Math.round(m)} m` : t("terrain.row.none") })),
        el("span", { className: "roadside-acts" }, place, clear)
      );
    })
  );
};

// the runs listed by kind: count and length; a click shows the run, × removes it
terrain.renderList = function () {
  const list = $("terrain-list");
  list.replaceChildren();
  const v = terrain.view;
  if (!v || !v.runs) return;
  const runs = v.runs.filter((r) => r.from_m !== null && terrain.here(r.kind));
  $("terrain-list-sum").textContent = `· ${runs.length}`;
  for (const r of [...runs].sort((a, b) => a.from_m - b.from_m)) {
    const kind = ROADSIDE[r.kind];
    const del = el("button", { className: "icon", textContent: "×", title: t("terrain.list.remove.title") });
    del.onclick = (e) => {
      e.stopPropagation();
      terrain.remove(r.i);
    };
    const li = el(
      "li",
      {
        title: t(r.kind === "ditch" ? "terrain.list.show.ditch" : "terrain.list.show"),
        className: terrain.picked === r.i || terrain.hl === r.i ? "sel" : "",
      },
      el("span", { className: "swatch", style: `background:${terrain.colour(r)};border-color:${kind.casing}` }),
      el("span", { className: "km", textContent: along.text(v.line, r.from_m) }),
      el("span", { textContent: `${kind.name}${r.closed ? "" : `, ${terrain.sideName(r.side)}`} · ${Math.round(terrain.runLengthM(r))} m${terrain.ditchText(r)}` }),
      del
    );
    li.onclick = () => {
      const pts = terrain.runPoints(r);
      if (pts.length) map.fitBounds(L.latLngBounds(pts).pad(0.6), { maxZoom: 18 });
      terrain.hl = r.i;
      if (r.kind === "ditch") terrain.pick(r.i, pts.length ? pts[Math.floor(pts.length / 2)] : null);
      else {
        terrain.picked = null;
        terrain.renderDitch();
        terrain.renderList();
        terrain.draw();
        if (terrain.gap.of(r)) terrain.gap.open(r.i);
      }
    };
    list.append(li);
  }
};

// --- geometry along the built centre line ---
terrain.index = function (m) {
  const a = terrain.view.line.m;
  let lo = 0,
    hi = a.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (a[mid] < m) lo = mid + 1;
    else hi = mid;
  }
  return lo;
};
// the run's line beside the road: the centre line from a to b moved out to the road edge plus the kind's offset
// (off: the run's own offset_m, when it has one)
terrain.offsetLine = (kind, side, a, b, off) => terrain.offsetLineOf(terrain.view, kind, side, a, b, off);
// the same on another roadside view (v: roadside_view's; the Pacenotes step draws the props from one of its own)
terrain.offsetLineOf = function (v, kind, side, a, b, off = null) {
  const L_ = v.line;
  if (off == null) off = v.offsets[kind];
  const sg = side === "left" ? 1 : -1;
  const at = (m) => {
    let lo = 0,
      hi = L_.m.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (L_.m[mid] < m) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const i0 = at(a),
    i1 = Math.max(at(b), i0 + 1);
  const out = [];
  for (let i = i0; i <= Math.min(i1, L_.m.length - 1); i++) {
    const j0 = Math.max(i - 1, 0),
      j1 = Math.min(i + 1, L_.m.length - 1);
    const c = Math.cos((L_.lat[i] * Math.PI) / 180);
    const dx = (L_.lon[j1] - L_.lon[j0]) * c,
      dy = L_.lat[j1] - L_.lat[j0];
    const len = Math.hypot(dx, dy) || 1;
    const d = (sg * ((sg > 0 ? L_.left_m : L_.right_m)[i] + off)) / 111320; // degrees of latitude
    out.push([L_.lat[i] + (dx / len) * d, L_.lon[i] - ((dy / len) * d) / c]);
  }
  return out;
};
// one road-edge point [lat, lon] at centreline index i
terrain.offsetPoint = function (kind, side, i, off = null) {
  const v = terrain.view;
  const L_ = v.line;
  if (off == null) off = v.offsets[kind];
  const sg = side === "left" ? 1 : -1;
  const j0 = Math.max(i - 1, 0),
    j1 = Math.min(i + 1, L_.m.length - 1);
  const c = Math.cos((L_.lat[i] * Math.PI) / 180);
  const dx = (L_.lon[j1] - L_.lon[j0]) * c,
    dy = L_.lat[j1] - L_.lat[j0];
  const len = Math.hypot(dx, dy) || 1;
  const d = (sg * ((sg > 0 ? L_.left_m : L_.right_m)[i] + off)) / 111320;
  return [L_.lat[i] + (dx / len) * d, L_.lon[i] - ((dy / len) * d) / c];
};
// a run's points on the map as [[lat, lon], ...]: its free/mixed polyline if it has one, else offset from the road
terrain.runPointsOf = function (v, r) {
  if (r.line && r.line.length) return r.line.map(([lon, lat]) => [lat, lon]);
  return terrain.offsetLineOf(v, r.kind, r.side, r.from_m, r.to_m, r.offset_m);
};
terrain.runPoints = (r) => terrain.runPointsOf(terrain.view, r);
terrain.runLengthM = function (r) {
  if (r.line && r.line.length >= 2) {
    let total = 0;
    const n = r.line.length;
    for (let k = 1; k < n; k++) total += map.distance([r.line[k - 1][1], r.line[k - 1][0]], [r.line[k][1], r.line[k][0]]);
    if (r.closed && n >= 3) total += map.distance([r.line[n - 1][1], r.line[n - 1][0]], [r.line[0][1], r.line[0][0]]);
    return total;
  }
  return Math.max(0, (r.to_m ?? 0) - (r.from_m ?? 0));
};
// Ramer-Douglas-Peucker simplification (in metres) for road-expanded sub-segments so free/mixed polylines stay editable
terrain.simplifyLine = function (pts, tolM = 0.12) {
  if (pts.length <= 2) return pts;
  const lat0 = pts[0][0];
  const c = Math.cos((lat0 * Math.PI) / 180) * 111320;
  const toXY = ([la, lo]) => [(lo - pts[0][1]) * c, (la - lat0) * 111320];
  const xy = pts.map(toXY);
  const keep = new Uint8Array(pts.length);
  keep[0] = keep[pts.length - 1] = 1;
  const stack = [[0, pts.length - 1]];
  while (stack.length) {
    const [a, b] = stack.pop();
    const [ax, ay] = xy[a], [bx, by] = xy[b];
    const dx = bx - ax, dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    let maxD = -1, idx = -1;
    for (let k = a + 1; k < b; k++) {
      const [px, py] = xy[k];
      let d;
      if (lenSq < 1e-9) d = Math.hypot(px - ax, py - ay);
      else {
        const u = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq));
        d = Math.hypot(px - (ax + u * dx), py - (ay + u * dy));
      }
      if (d > maxD) [maxD, idx] = [d, k];
    }
    if (maxD > tolM && idx >= 0) {
      keep[idx] = 1;
      stack.push([a, idx], [idx, b]);
    }
  }
  return pts.filter((_, i) => keep[i]);
};
// snap to a nearby vertex (12 px screen radius): priority 1 = 1st node of active polyline (closes loop),
// priority 2 = vertices/endpoints of existing roadside runs
terrain.snapVertex = function (latlng, excludeRunIdx = null) {
  const SNAP_PX = 12;
  const cur = map.latLngToContainerPoint(latlng);
  const a = terrain.adding;
  if (excludeRunIdx === null && a && a.nodes && a.nodes.length >= 3) {
    const p0 = map.latLngToContainerPoint(a.nodes[0].ll);
    if (cur.distanceTo(p0) <= SNAP_PX) return { ll: a.nodes[0].ll, closeLoop: true };
  }
  const v = terrain.view;
  if (!v || !v.runs) return null;
  let best = null, bestD = SNAP_PX;
  const consider = (pt) => {
    const d = cur.distanceTo(map.latLngToContainerPoint(pt));
    if (d < bestD) {
      bestD = d;
      best = pt;
    }
  };
  for (const r of v.runs) {
    if (r.i === excludeRunIdx || r.from_m === null || r.off_road) continue;
    if (r.line && r.line.length) {
      for (const [lon, lat] of r.line) consider([lat, lon]);
    } else {
      const pts = terrain.offsetLine(r.kind, r.side, r.from_m, r.to_m, r.offset_m);
      if (pts.length) {
        consider(pts[0]);
        consider(pts[pts.length - 1]);
      }
    }
  }
  return best ? { ll: best, existing: true } : null;
};
// expand clicked nodes [{ll, road, followRoad}] into a polyline [[lat, lon], ...]:
// consecutive road-snapped nodes on the same side follow the exact road-edge curve (simplified to 12 cm)
terrain.expandNodes = function (kind, nodes, off = null) {
  if (!nodes.length) return [];
  const L_ = terrain.view.line;
  const out = [nodes[0].ll];
  const push = (pt) => {
    const last = out[out.length - 1];
    if (!last || map.distance(last, pt) >= 0.05) out.push(pt);
  };
  for (let k = 1; k < nodes.length; k++) {
    const prev = nodes[k - 1], cur = nodes[k];
    if (cur.followRoad && prev.road && cur.road && prev.road.side === cur.road.side && prev.road.i !== cur.road.i) {
      const lo = Math.min(prev.road.i, cur.road.i), hi = Math.max(prev.road.i, cur.road.i);
      const seg = terrain.offsetLine(kind, prev.road.side, L_.m[lo], L_.m[hi], off);
      if (cur.road.i < prev.road.i) seg.reverse();
      const simp = terrain.simplifyLine(seg, 0.12);
      for (let j = 1; j < simp.length; j++) push(simp[j]);
    } else {
      push(cur.ll);
    }
  }
  return out;
};
// the nearest centre-line point to a map point, which side of the road it is on, and how far (m). Each move of the
// mouse asks (rally.js's ghost), on a line of thousands of points: no list made of them
terrain.at = function (latlng) {
  const L_ = terrain.view.line;
  const across = Math.cos((latlng.lat * Math.PI) / 180);
  let i = 0,
    least = Infinity;
  for (let k = 0; k < L_.lat.length; k++) {
    const y = L_.lat[k] - latlng.lat,
      x = (L_.lon[k] - latlng.lng) * across;
    const d = x * x + y * y;
    if (d < least) [i, least] = [k, d];
  }
  const j = Math.min(i + 1, L_.m.length - 1),
    h = j === i ? Math.max(i - 1, 0) : i;
  const c = Math.cos((L_.lat[i] * Math.PI) / 180);
  const dx = (L_.lon[j] - L_.lon[h]) * c,
    dy = L_.lat[j] - L_.lat[h];
  const px = (latlng.lng - L_.lon[i]) * c,
    py = latlng.lat - L_.lat[i];
  return { i, side: dx * py - dy * px > 0 ? "left" : "right", away: map.distance(latlng, [L_.lat[i], L_.lon[i]]) };
};
terrain.pointAt = (i) => [terrain.view.line.lon[i], terrain.view.line.lat[i]];
// a run's side ("left", "right": the stage file's) as shown
terrain.sideName = (side) => t(`terrain.side.${side}`, { defaultValue: side });

// --- the map ---
// the stage's side roads, to see where the roadside meets them (read only: they are edited in Route); the legend's
// box shows or hides them (boxes.js)
terrain.drawSideRoads = function () {
  const sr = terrain.preview && terrain.preview.side_roads;
  if (!sr || !sr.roads.length) return;
  if (boxOn("side"))
    for (const r of sr.roads) {
      const pts = r.coords.map(ll);
      L.polyline(pts, { color: SIDE_COLOR, weight: 7, opacity: 0.9, interactive: false }).addTo(terrain.layer);
      L.polyline(pts, { color: r.surface ? surfaceColor(r.surface) : SIDE_COLOR, weight: 3.5, opacity: 1 })
        .bindTooltip(t("terrain.sideRoad.tip", { name: r.name || t("terrain.sideRoad.noName"), surface: r.surface || t("terrain.sideRoad.noSurface") }), { sticky: true })
        .addTo(terrain.layer);
    }
};
// the map's legend in Terrain and Props: the map's boxes (boxes.js), when there are any; under the Stage IR's rows
// (drawIr) or the land cover's (landCover) while that view shows
terrain.legend = function () {
  if (!onTerrainStep(state.stepNo)) return;
  if (!map.hasLayer(lidarLayers.ir)) legendRows = landCover.rows();
  fillLegend();
  $("legend").hidden = !$("legend").children.length || terrain.on3d;
};

terrain.draw = function () {
  terrain.layer.clearLayers();
  terrain.gap.check();
  $("legend").hidden = true;
  const o = state.stage;
  const v = terrain.view;
  terrain.drawSideRoads(); // under the road's own lines
  terrain.legend();
  terrain.drawSurfaces();
  boxes.drawTiming(terrain.layer);
  if (!v || !v.built) {
    if (o && o.trace) L.polyline(o.trace.map(ll), { color: stageColor(o), weight: 3, opacity: 0.9, interactive: false }).addTo(terrain.layer);
    return;
  }
  const line = v.line.lat.map((la, i) => [la, v.line.lon[i]]);
  // Props with a variant picked (the list under the stage): its road, the rest faded, and the runs all outside it (#530)
  const span = terrain.part() === "props" ? variants.span(v.line) : null;
  L.polyline(line, { color: stageColor(o), weight: 3, opacity: span ? 0.3 : 0.8, interactive: false }).addTo(terrain.layer);
  if (span) {
    variants.wash(terrain.layer, line, terrain.index(span.a), terrain.index(span.b));
    const part = line.slice(terrain.index(span.a), terrain.index(span.b) + 1);
    L.polyline(part, { color: "#fff", weight: 7, opacity: 0.8, interactive: false }).addTo(terrain.layer);
    L.polyline(part, { color: VARIANT_COLOR, weight: 4, opacity: 0.8, interactive: false }).addTo(terrain.layer);
  }
  for (const r of v.runs || []) {
    if (r.from_m === null || r.off_road) continue;
    if (PART_KINDS.props.includes(r.kind) && !boxOn("props")) continue; // hidden: the legend's box
    const kind = ROADSIDE[r.kind];
    const pts = terrain.runPoints(r);
    if (pts.length < 2) continue;
    const isClosed = !!r.closed && pts.length >= 3;
    const isIsland = isClosed && r.kind === "sidewalk";
    const drawPts = isClosed ? [...pts, pts[0]] : pts;
    const lenM = Math.round(terrain.runLengthM(r));
    // the other step's, or outside the variant's road: drawn faintly, edited there (or with the full stage picked)
    if (!terrain.here(r.kind) || (span && (r.to_m < span.a || r.from_m > span.b))) {
      if (isIsland) {
        L.polygon(pts, { color: kind.casing, weight: 4, opacity: 0.3, fillColor: SIDEWALK_FILL_COLOR[r.fill || "asphalt"] || "#546e7a", fillOpacity: 0.2, interactive: false }).addTo(terrain.layer);
      } else {
        L.polyline(drawPts, { color: kind.casing, weight: 5, opacity: 0.3, interactive: false }).addTo(terrain.layer);
        L.polyline(drawPts, { color: terrain.colour(r), weight: 3, opacity: 0.35, interactive: false }).addTo(terrain.layer);
      }
      continue;
    }
    const style = { opacity: 1 }; // every run on the map is built
    if (terrain.hl === r.i) L.polyline(drawPts, { color: "#ffd400", weight: 16, opacity: 0.6, interactive: false }).addTo(terrain.layer); // picked
    const picked = terrain.picked === r.i;
    const tipTitle = isClosed
      ? `${kind.name} · ${lenM} m${terrain.ditchText(r)}`
      : `${kind.name}, ${terrain.sideName(r.side)} · ${along.ends(v.line, r.from_m, r.to_m).join(" – ")} (${lenM} m)${terrain.ditchText(r)}`;
    const tipHint = t(r.kind === "ditch" ? "terrain.run.tip.ditch" : r.line ? "terrain.run.tip.free" : terrain.gap.of(r) ? "terrain.run.tip.gap" : "terrain.run.tip");
    let pl;
    if (isIsland) {
      const fillCol = SIDEWALK_FILL_COLOR[r.fill || "asphalt"] || "#546e7a";
      L.polygon(pts, { color: kind.casing, weight: 7, fillColor: fillCol, fillOpacity: 0.38, interactive: false }).addTo(terrain.layer);
      pl = L.polygon(pts, { color: terrain.colour(r), weight: 4, fillColor: fillCol, fillOpacity: 0.22 })
        .bindTooltip(`${tipTitle}<br><span class="muted">${tipHint}</span>`, { sticky: true })
        .addTo(terrain.layer);
    } else {
      L.polyline(drawPts, { color: kind.casing, weight: 7, ...style, interactive: false }).addTo(terrain.layer);
      pl = L.polyline(drawPts, { color: terrain.colour(r), weight: picked ? 6 : 4, ...style, ...terrain.dash(r) })
        .bindTooltip(`${tipTitle}<br><span class="muted">${tipHint}</span>`, { sticky: true })
        .addTo(terrain.layer);
    }
    if (r.kind === "ditch")
      pl.on("click", (e) => {
        if (terrain.adding) return;
        L.DomEvent.stop(e); // not on to the map, which would close the popup it opens
        terrain.pick(r.i, e.latlng);
      });
    if (terrain.gap.of(r))
      pl.on("click", (e) => {
        if (terrain.adding || rally.adding || planting.adding || measure.on) return; // a point of theirs, on the map
        L.DomEvent.stop(e);
        terrain.gap.open(r.i);
      });
    pl.on("contextmenu", (e) => {
      L.DomEvent.preventDefault(e.originalEvent);
      terrain.remove(r.i);
    });
    if (r.line) {
      // free/mixed/closed polyline: show vertex & midpoint handles when selected
      if (terrain.hl === r.i) {
        const minPts = isClosed ? 3 : 2;
        pts.forEach((p, k) => {
          const mk = L.marker(p, {
            draggable: true,
            zIndexOffset: 900,
            icon: L.divIcon({ className: "rally-turn", html: "<span></span>", iconSize: [14, 14] }),
            title: t("terrain.run.vertexTip"),
          }).addTo(terrain.layer);
          mk.on("dragend", () => {
            const q = mk.getLatLng();
            const snap = terrain.snapVertex(q, r.i);
            const lonlat = snap ? [+snap.ll[1].toFixed(7), +snap.ll[0].toFixed(7)] : [+q.lng.toFixed(7), +q.lat.toFixed(7)];
            terrain.change((runs) => {
              const ln = runs[r.i].line.map((pt) => [...pt]);
              ln[k] = lonlat;
              runs[r.i].line = ln;
              runs[r.i].start = ln[0];
              runs[r.i].end = ln[ln.length - 1];
            }, t("terrain.run.moved", { kind: kind.name }));
          });
          mk.on("contextmenu", (e) => {
            L.DomEvent.preventDefault(e.originalEvent);
            if (r.line.length <= minPts) return;
            terrain.change((runs) => {
              const ln = runs[r.i].line.filter((_, j) => j !== k);
              runs[r.i].line = ln;
              runs[r.i].start = ln[0];
              runs[r.i].end = ln[ln.length - 1];
            }, t("terrain.run.moved", { kind: kind.name }));
          });
          if (k + 1 < pts.length || isClosed) {
            const next = pts[(k + 1) % pts.length];
            const mid = L.marker([(p[0] + next[0]) / 2, (p[1] + next[1]) / 2], {
              draggable: true,
              zIndexOffset: 880,
              icon: L.divIcon({ className: "rally-turn faint", html: "<span></span>", iconSize: [14, 14] }),
              title: t("terrain.run.midTip"),
            }).addTo(terrain.layer);
            mid.on("dragend", () => {
              const q = mid.getLatLng();
              const lonlat = [+q.lng.toFixed(7), +q.lat.toFixed(7)];
              terrain.change((runs) => {
                const ln = runs[r.i].line.map((pt) => [...pt]);
                ln.splice(k + 1, 0, lonlat);
                runs[r.i].line = ln;
                runs[r.i].start = ln[0];
                runs[r.i].end = ln[ln.length - 1];
              }, t("terrain.run.moved", { kind: kind.name }));
            });
          }
        });
      }
    } else {
      for (const end of ["start", "end"]) {
        const p = end === "start" ? pts[0] : pts[pts.length - 1];
        const mk = L.marker(p, {
          draggable: true,
          icon: L.divIcon({ className: "roadside-end", html: `<span style="border-color:${kind.casing};background:${kind.color}"></span>`, iconSize: [12, 12] }),
          title: t("terrain.run.end.title", { kind: kind.name.toLowerCase() }),
        }).addTo(terrain.layer);
        mk.on("drag", () => {
          const { i } = terrain.at(mk.getLatLng());
          const m = v.line.m[i];
          const [a, b] = end === "start" ? [m, r.to_m] : [r.from_m, m];
          pl.setLatLngs(terrain.offsetLine(r.kind, r.side, Math.min(a, b), Math.max(a, b), r.offset_m));
        });
        mk.on("dragend", () => {
          const { i } = terrain.at(mk.getLatLng());
          terrain.change((runs) => {
            runs[r.i][end] = terrain.pointAt(i);
          }, t("terrain.run.moved", { kind: kind.name }));
        });
      }
    }
  }
  rally.draw();
};

// the stage has Terrain edits not saved yet (its Terrain draft): the one Save (Ctrl+S) puts them into its stage file
terrain.markUnsaved = function (o) {
  if (!o || !state.file) return;
  const ids = new Set(state.file.terrain_unsaved || []);
  ids.add(o.stage_id);
  state.file.terrain_unsaved = [...ids];
  updateSave();
  rally.show3d(); // a rally item, or what they stand along, may have changed
};

// --- edits: each one into the stage's Terrain draft (set_roadside_runs), the runs before kept for Ctrl+Z ---
terrain.runs = () =>
  (terrain.view.runs || []).map((r) => ({
    kind: r.kind,
    side: r.side,
    start: r.start,
    end: r.end,
    ...(r.line ? { line: r.line } : {}), // mixed/free/closed polyline ([lon, lat], ...)
    ...(r.closed ? { closed: true } : {}),
    ...(r.depth_m != null ? { depth_m: r.depth_m } : {}), // a ditch's own depth and lining
    ...(r.finish ? { finish: r.finish } : {}),
    ...(r.offset_m != null ? { offset_m: r.offset_m } : {}), // a fence's or crowd barrier's own distance from the road
    ...(r.color ? { color: r.color } : {}), // a tape's
    ...(r.poles ? { poles: r.poles } : {}), // a barbed wire's
    ...(r.profile ? { profile: r.profile } : {}), // a sidewalk's T2/A2 curb profile
    ...(r.gutter != null ? { gutter: r.gutter } : {}), // a sidewalk's optional CS2 gutter
    ...(r.fill ? { fill: r.fill } : {}), // a closed sidewalk island's fill material
  }));
terrain.save = async function (runs, what, before = terrain.view && terrain.view.runs ? terrain.runs() : null) {
  const o = state.stage;
  try {
    const v = await api("set_roadside_runs", o.label, runs);
    terrain.markUnsaved(o);
    (terrain.undo[o.label] = terrain.undo[o.label] || []).push({ runs: before });
    if (state.stage !== o) return;
    terrain.view = v;
    terrain.render();
    setStatus(t("terrain.status.edit", { stage: shown(o), what }));
  } catch (e) {
    reportError(e.message);
    terrain.draw(); // a dragged end back where it was
  }
};
terrain.change = function (fn, what) {
  const runs = terrain.runs();
  fn(runs);
  return terrain.save(runs, what);
};
terrain.remove = function (i) {
  const r = terrain.view.runs[i];
  if (!confirm(t("terrain.run.remove.confirm", { kind: ROADSIDE[r.kind].name.toLowerCase(), side: r.closed ? t("terrain.run.closed") : terrain.sideName(r.side), m: Math.round(terrain.runLengthM(r)) }))) return;
  terrain.picked = terrain.hl = null; // the indices after it move
  terrain.change((runs) => runs.splice(i, 1), t("terrain.run.removed", { kind: ROADSIDE[r.kind].name }));
};
terrain.undoLast = async function () {
  rally.settle(); // a turn still shown only is undone too
  const o = state.stage;
  const stack = o && terrain.undo[o.label];
  if (!stack || !stack.length) return setStatus(t("terrain.status.nothingToUndo"));
  const last = stack.pop();
  if (last.rally) return rally.undo(last.rally, last.drive);
  if (last.planting) return planting.undo(last.planting);
  if (last.marks) return terrain.commitMarks(o, last.marks, null, t("terrain.surf.undone"));
  try {
    const was = terrain.view.runs;
    terrain.view = await api("set_roadside_runs", o.label, last.runs);
    const now = terrain.view.runs;
    const kinds = (runs) => (runs || []).map((r) => r.kind + r.side).join();
    if (kinds(was) !== kinds(now)) terrain.picked = terrain.hl = null; // one back or gone: the indices move
    terrain.markUnsaved(o);
    terrain.render();
    setStatus(t("terrain.status.undone", { stage: shown(o) }));
  } catch (e) {
    stack.push(last);
    reportError(e.message);
  }
};

// Place by terrain: the kinds given by the rules, replacing theirs on the map; the others stay. In an older stage
// file whose build places kinds by the rules (none on the map), those come onto the map too: left out, the build
// would drop them once anything is placed.
terrain.generate = async function (kinds = ROADSIDE_ORDER) {
  const o = state.stage;
  const v = terrain.view;
  kinds = [...new Set([...kinds, ...terrain.byRules()])];
  const mine = v && v.runs ? v.runs.filter((r) => kinds.includes(r.kind)) : [];
  const names = kinds.map((k) => ROADSIDE[k].plural.toLowerCase()).join(", ");
  if (mine.length && !confirm(t("terrain.generate.confirm", { count: mine.length, names }))) return;
  const before = v && v.runs ? terrain.runs() : null;
  try {
    const nv = await api("roadside_generate", o.label, kinds);
    terrain.markUnsaved(o);
    (terrain.undo[o.label] = terrain.undo[o.label] || []).push({ runs: before });
    if (state.stage !== o) return;
    terrain.view = nv;
    terrain.picked = terrain.hl = null; // the indices move
    terrain.render();
    const n = nv.runs.filter((r) => kinds.includes(r.kind)).length;
    setStatus(t("terrain.generate.done", { stage: shown(o), names, count: n }));
  } catch (e) {
    reportError(e.message);
  }
};

// Clear: every run of a kind off the map, and so out of the build
terrain.clear = function (kind) {
  const n = terrain.view.runs.filter((r) => r.kind === kind).length;
  if (!confirm(t("terrain.clear.confirm", { count: n, kinds: ROADSIDE[kind].plural.toLowerCase() }))) return;
  terrain.picked = terrain.hl = null; // the indices move
  terrain.change((runs) => runs.splice(0, runs.length, ...runs.filter((r) => r.kind !== kind)), t("terrain.clear.done", { kinds: ROADSIDE[kind].plural }));
};

// adding: ditch uses classic 2-click road-edge mode; all other roadside tools support multi-point drawing with
// road-edge magnet (toggleable mid-line with M or button), near-vertex snapping, and loop closing (e.g. sidewalk islands)
terrain.clearAddPreview = function (a) {
  if (!a) return;
  for (const m of [a.marker, a.rubber, a.polyPreview, a.snapRing, ...(a.nodeMarkers || [])]) if (m) terrain.layer.removeLayer(m);
  Object.assign(a, { first: null, marker: null, rubber: null, polyPreview: null, snapRing: null, nodes: [], nodeMarkers: [], usedFree: false });
};
terrain.toggleMagnet = function () {
  terrain.magnet = !terrain.magnet;
  if (terrain.gap.tool) terrain.gap.render();
  const a = terrain.adding;
  if (a && a.kind !== "ditch") {
    if (a.snapRing) {
      terrain.layer.removeLayer(a.snapRing);
      a.snapRing = null;
    }
    setStatus(
      a.nodes.length
        ? t("terrain.add.multiNext", { kind: ROADSIDE[a.kind].name, count: a.nodes.length })
        : t("terrain.add.multi", { kind: ROADSIDE[a.kind].name })
    );
  }
};
terrain.startAdd = function (kind, like) {
  if (!state.file) return start.stageFirst();
  if (rally.has(kind)) return rally.startAdd(kind, like);
  if (planting.has(kind)) return planting.startAdd(kind);
  const btn = terrain.addButtons().find((b) => b.dataset.add === kind);
  if (btn && btn.classList.contains("disabled")) return setStatus(t("terrain.add.fetchFirst"));
  if (terrain.adding && terrain.adding.kind === kind) return terrain.cancelAdd();
  terrain.cancelAdd(true);
  terrain.gap.close();
  terrain.adding = { kind, first: null, marker: null, rubber: null, polyPreview: null, snapRing: null, nodes: [], nodeMarkers: [], usedFree: false };
  if (terrain.gap.of(terrain.adding)) terrain.gap.openTool(kind); // magnet toggle & options before drawing
  terrain.addButtons().forEach((b) => b.classList.toggle("active", b.dataset.add === kind));
  map.getContainer().style.cursor = "crosshair";
  map.on("click", terrain.addClick);
  map.on("mousemove", terrain.addMove);
  setStatus(t(kind === "ditch" ? "terrain.add.status" : "terrain.add.multi", { kind: ROADSIDE[kind].name }));
};
terrain.addClick = function (e) {
  const a = terrain.adding;
  if (!a) return;
  if (a.kind === "ditch") {
    const p = terrain.at(e.latlng);
    if (!a.first) {
      a.first = p;
      const at = terrain.offsetPoint(a.kind, p.side, p.i);
      a.marker = L.circleMarker(at, { radius: 6, color: ROADSIDE[a.kind].casing, fillColor: ROADSIDE[a.kind].color, fillOpacity: 1, interactive: false }).addTo(terrain.layer);
      setStatus(t("terrain.add.second", { kind: ROADSIDE[a.kind].name, side: terrain.sideName(p.side) }));
      return;
    }
    const [i0, i1] = [a.first.i, p.i].sort((x, y) => x - y);
    if (i0 === i1) return;
    const run = { kind: a.kind, side: a.first.side, start: terrain.pointAt(i0), end: terrain.pointAt(i1) };
    terrain.clearAddPreview(a);
    terrain.change((runs) => runs.push(run), t("terrain.add.added", { kind: ROADSIDE[run.kind].name, side: terrain.sideName(run.side) }));
    return;
  }
  const snap = terrain.snapVertex(e.latlng);
  if (snap && snap.closeLoop) return terrain.finishAdd(true);
  if (a.nodes.length >= 2) {
    const lastPt = map.latLngToContainerPoint(a.nodes[a.nodes.length - 1].ll);
    if (lastPt.distanceTo(map.latLngToContainerPoint(e.latlng)) <= 10) return terrain.finishAdd(false);
  }
  const off = terrain.gap.last[a.kind];
  let node;
  if (snap && snap.existing) {
    a.usedFree = true;
    node = { ll: snap.ll, road: null, followRoad: false };
  } else if (terrain.magnet) {
    const p = terrain.at(e.latlng);
    const llPt = terrain.offsetPoint(a.kind, p.side, p.i, off);
    node = { ll: llPt, road: { i: p.i, side: p.side }, followRoad: true };
  } else {
    a.usedFree = true;
    node = { ll: [e.latlng.lat, e.latlng.lng], road: null, followRoad: false };
  }
  if (a.nodes.length && map.distance(a.nodes[a.nodes.length - 1].ll, node.ll) < 0.15) return;
  a.nodes.push(node);
  const isFirst = a.nodes.length === 1;
  const dot = L.circleMarker(node.ll, {
    radius: isFirst ? 6 : 4.5,
    color: isFirst ? "#ffd400" : ROADSIDE[a.kind].casing,
    weight: isFirst ? 2.5 : 1.5,
    fillColor: ROADSIDE[a.kind].color,
    fillOpacity: 1,
    interactive: false,
  }).addTo(terrain.layer);
  a.nodeMarkers.push(dot);
  if (terrain.gap.tool) terrain.gap.render();
  setStatus(t("terrain.add.multiNext", { kind: ROADSIDE[a.kind].name, count: a.nodes.length }));
};
terrain.popAddNode = function () {
  const a = terrain.adding;
  if (!a || a.kind === "ditch" || !a.nodes.length) return;
  a.nodes.pop();
  const mk = a.nodeMarkers.pop();
  if (mk) terrain.layer.removeLayer(mk);
  if (!a.nodes.length) {
    if (a.rubber) {
      terrain.layer.removeLayer(a.rubber);
      a.rubber = null;
    }
    if (a.polyPreview) {
      terrain.layer.removeLayer(a.polyPreview);
      a.polyPreview = null;
    }
  } else {
    const pts = terrain.expandNodes(a.kind, a.nodes, terrain.gap.last[a.kind]);
    if (a.rubber) a.rubber.setLatLngs(pts);
  }
  if (terrain.gap.tool) terrain.gap.render();
  setStatus(
    a.nodes.length
      ? t("terrain.add.multiNext", { kind: ROADSIDE[a.kind].name, count: a.nodes.length })
      : t("terrain.add.multi", { kind: ROADSIDE[a.kind].name })
  );
};
terrain.finishAdd = function (closed = false) {
  const a = terrain.adding;
  if (!a || a.kind === "ditch") return;
  const need = closed ? 3 : 2;
  if (a.nodes.length < need) return;
  const off = terrain.gap.last[a.kind];
  const n0 = a.nodes[0], n1 = a.nodes[1];
  const isClassicRoad =
    !closed &&
    !a.usedFree &&
    a.nodes.length === 2 &&
    n0.road &&
    n1.road &&
    n0.road.side === n1.road.side &&
    n1.followRoad &&
    n0.road.i !== n1.road.i;
  let run, msg;
  if (isClassicRoad) {
    const [i0, i1] = [n0.road.i, n1.road.i].sort((x, y) => x - y);
    run = { kind: a.kind, side: n0.road.side, start: terrain.pointAt(i0), end: terrain.pointAt(i1) };
    msg = t("terrain.add.added", { kind: ROADSIDE[run.kind].name, side: terrain.sideName(run.side) });
  } else {
    const pts = terrain.expandNodes(a.kind, a.nodes, off);
    if (pts.length < need) return;
    const roadNode = a.nodes.find((n) => n.road);
    const side = roadNode ? roadNode.road.side : terrain.at(L.latLng(pts[0])).side;
    const line = pts.map(([lat, lon]) => [+lon.toFixed(7), +lat.toFixed(7)]);
    run = { kind: a.kind, side, start: line[0], end: line[line.length - 1], line };
    if (closed) run.closed = true;
    const lenM = Math.round(terrain.runLengthM(run));
    msg = closed
      ? t("terrain.add.closedAdded", { kind: ROADSIDE[run.kind].name, m: lenM })
      : t("terrain.add.added", { kind: ROADSIDE[run.kind].name, side: terrain.sideName(run.side) });
  }
  if (terrain.gap.hasOffset(a.kind) && off != null) run.offset_m = off;
  if (a.kind === "tape_line" && terrain.gap.color) run.color = terrain.gap.color;
  if (a.kind === "barbed_wire" && terrain.gap.poles) run.poles = terrain.gap.poles;
  if (a.kind === "sidewalk") {
    if (terrain.gap.swProfile && terrain.gap.swProfile !== "t2") run.profile = terrain.gap.swProfile;
    if (terrain.gap.swGutter) run.gutter = true;
    if (closed && terrain.gap.swFill && terrain.gap.swFill !== "asphalt") run.fill = terrain.gap.swFill;
  }
  terrain.clearAddPreview(a);
  if (terrain.gap.tool) terrain.gap.render();
  terrain.change((runs) => runs.push(run), msg);
};
// live preview while drawing: snap ring + dashed polyline (road-following when magnet ON) or closed polygon preview
terrain.addMove = function (e) {
  const a = terrain.adding;
  if (!a) return;
  if (a.kind === "ditch") {
    if (!a.first) return;
    const L_ = terrain.view.line;
    const p = terrain.at(e.latlng);
    const [i0, i1] = [a.first.i, p.i].sort((x, y) => x - y);
    const pts = i0 === i1 ? [] : terrain.offsetLine(a.kind, a.first.side, L_.m[i0], L_.m[i1]);
    if (!a.rubber)
      a.rubber = L.polyline(pts, { color: terrain.colour({ kind: a.kind }), weight: 4, opacity: 0.95, dashArray: "6 6", interactive: false }).addTo(terrain.layer);
    else a.rubber.setLatLngs(pts);
    return;
  }
  const off = terrain.gap.last[a.kind];
  const snap = terrain.snapVertex(e.latlng);
  let hoverNode;
  let ring = null;
  if (snap) {
    hoverNode = { ll: snap.ll, road: null, followRoad: false };
    ring = {
      ll: snap.ll,
      radius: snap.closeLoop ? 10 : 8,
      color: snap.closeLoop ? "#ffd400" : "#00e5ff",
      weight: snap.closeLoop ? 3 : 2.5,
      fillOpacity: snap.closeLoop ? 0.25 : 0.15,
    };
  } else if (terrain.magnet) {
    const p = terrain.at(e.latlng);
    const llPt = terrain.offsetPoint(a.kind, p.side, p.i, off);
    hoverNode = { ll: llPt, road: { i: p.i, side: p.side }, followRoad: true };
    ring = { ll: llPt, radius: 5, color: "#ffffff", weight: 2, fillOpacity: 0.4 };
  } else {
    hoverNode = { ll: [e.latlng.lat, e.latlng.lng], road: null, followRoad: false };
  }
  if (ring) {
    if (!a.snapRing || !terrain.layer.hasLayer(a.snapRing))
      a.snapRing = L.circleMarker(ring.ll, { ...ring, fillColor: ring.color, interactive: false }).addTo(terrain.layer);
    else {
      a.snapRing.setLatLng(ring.ll);
      a.snapRing.setStyle({ radius: ring.radius, color: ring.color, fillColor: ring.color, weight: ring.weight, fillOpacity: ring.fillOpacity });
    }
  } else if (a.snapRing) {
    terrain.layer.removeLayer(a.snapRing);
    a.snapRing = null;
  }
  if (!a.nodes.length) return;
  const col = terrain.colour({ kind: a.kind, color: terrain.gap.color });
  if (snap && snap.closeLoop) {
    const basePts = terrain.expandNodes(a.kind, a.nodes, off);
    const fillCol = a.kind === "sidewalk" ? SIDEWALK_FILL_COLOR[terrain.gap.swFill || "asphalt"] || col : col;
    if (a.rubber) {
      terrain.layer.removeLayer(a.rubber);
      a.rubber = null;
    }
    if (!a.polyPreview || !terrain.layer.hasLayer(a.polyPreview)) {
      a.polyPreview = L.polygon(basePts, { color: "#ffd400", weight: 4, dashArray: "6 5", fillColor: fillCol, fillOpacity: 0.35, interactive: false }).addTo(terrain.layer);
    } else {
      a.polyPreview.setLatLngs(basePts);
      a.polyPreview.setStyle({ fillColor: fillCol });
    }
    return;
  }
  if (a.polyPreview) {
    terrain.layer.removeLayer(a.polyPreview);
    a.polyPreview = null;
  }
  const pts = terrain.expandNodes(a.kind, [...a.nodes, hoverNode], off);
  if (!a.rubber || !terrain.layer.hasLayer(a.rubber))
    a.rubber = L.polyline(pts, { color: col, weight: 4, opacity: 0.95, dashArray: "6 6", interactive: false }).addTo(terrain.layer);
  else a.rubber.setLatLngs(pts);
};
terrain.cancelAdd = function (quiet = false) {
  terrain.cancelCut(quiet);
  if (terrain.sp && terrain.sp.cancel) terrain.sp.cancel(quiet);
  if (terrain.edits && terrain.edits.cancel) terrain.edits.cancel(quiet);
  if (terrain.roadLines && terrain.roadLines.cancel) terrain.roadLines.cancel(quiet);
  rally.cancelAdd(quiet);
  planting.cancelAdd(quiet);
  const a = terrain.adding;
  if (!a) return;
  const hadDraft = !!(a.first || (a.nodes && a.nodes.length));
  terrain.clearAddPreview(a);
  terrain.adding = null;
  if (terrain.gap.tool) terrain.gap.hide();
  map.off("click", terrain.addClick);
  map.off("mousemove", terrain.addMove);
  map.getContainer().style.cursor = "";
  terrain.addButtons().forEach((b) => b.classList.remove("active"));
  if (!quiet) setStatus(t(hadDraft ? "terrain.add.cancelled" : "terrain.add.done", { kind: ROADSIDE[a.kind].name }));
};

// --- the panel's controls: the kinds, painted lines and advanced settings into the Terrain draft (set_look) ---
// one change at a time, in the order made: two quick ticks each get the other's answer
let terrainLookQueue = Promise.resolve();
function terrainSetLook(change) {
  const o = state.stage; // the stage the change is for, whichever is selected when its turn comes
  terrainLookQueue = terrainLookQueue.then(() => terrainSendLook(change, o));
  return terrainLookQueue;
}
async function terrainSendLook(change, o) {
  if (!o) return;
  try {
    const res = await api("set_look", o.label, change);
    if (res.stage.file) terrain.markUnsaved(o);
    if (state.stage !== o) return; // another picked meanwhile: its own show
    terrain.look = res.stage;
    if (terrain.view && terrain.view.built) {
      const v = await api("roadside_view", o.label);
      if (state.stage !== o) return;
      terrain.view = v;
    }
    terrain.render();
    setStatus(t(res.stage.file ? "terrain.status.saveKeeps" : "terrain.status.untilFetched", { stage: shown(o) }));
  } catch (e) {
    reportError(e.message);
    terrain.render(); // the controls back as they are
  }
}
$("terrain-surf-detect").onclick = () => terrain.detect();
$("terrain-surf-add").onclick = () => terrain.startCut();
for (const b of document.querySelectorAll("#terrain-paint input")) b.onchange = () => terrainSetLook({ [b.dataset.kind]: b.checked });

// --- advanced settings: [roadside] and [road_lines] keys beyond the kinds (core.stage.ADVANCED), each into the stage
// file at once (set_look advanced: {table: {key: value}}; Defaults: every one null, taken out of the file) ---
// The loose stones' slider is one of them, up at the road's surfaces: Defaults leaves it.
const ADVANCED_INPUTS = () => document.querySelectorAll("#terrain-advanced [data-key], #terrain-stones [data-key]");
terrain.advancedShown = function (i) {
  const out = i.parentElement.querySelector("output");
  if (!out) return;
  const v = Number(i.value);
  out.textContent = v === 0 && i.dataset.zero ? t("terrain.adv.off") : `${+v.toFixed(2)}${i.dataset.unit || ""}`;
};
terrain.renderAdvanced = function (look) {
  const adv = look.advanced || {};
  const ranges = (state.info && state.info.advanced_ranges) || {}; // core.stage.ADVANCED_RANGES
  for (const i of ADVANCED_INPUTS()) {
    const r = (ranges[i.dataset.table] || {})[i.dataset.key];
    if (r) [i.min, i.max, i.step] = r; // before the value: a range input clamps it to its bounds
    const v = (adv[i.dataset.table] || {})[i.dataset.key];
    if (i.type === "checkbox") i.checked = !!v;
    else if (v !== undefined) i.value = v;
    terrain.advancedShown(i);
  }
};
for (const i of ADVANCED_INPUTS()) {
  const value = () => (i.type === "checkbox" ? i.checked : i.type === "range" ? Number(i.value) : i.value);
  if (i.type === "range") i.oninput = () => terrain.advancedShown(i);
  i.onchange = () => terrainSetLook({ advanced: { [i.dataset.table]: { [i.dataset.key]: value() } } });
}
$("terrain-advanced-defaults").onclick = () => {
  const change = {};
  for (const i of document.querySelectorAll("#terrain-advanced .adv-group:not([hidden]) [data-key]")) (change[i.dataset.table] ||= {})[i.dataset.key] = null; // this step's
  // one after the other, both write the draft; the stage of the click, another may be chosen by then
  const o = state.stage,
    ground = terrain.part() === "terrain" ? nativeGround.defaults() : null;
  terrainSetLook({ advanced: change }).then(() => ground && nativeGround.set(ground, o));
};
$("terrain-generate").onclick = () => terrain.generate(terrain.kindsHere().filter(byRule));

// --- a ditch's depth and lining (the run clicked) ---
terrain.finishOf = (r) => r.finish || (terrain.view && terrain.view.ditch ? terrain.view.ditch.finish : "concrete");
terrain.colour = (r) => (r.kind === "ditch" ? (DITCH_FINISH[terrain.finishOf(r)] || DITCH_FINISH.concrete).color : r.kind === "tape_line" ? TAPE_COLORS[r.color || ""] : ROADSIDE[r.kind].color);
terrain.dash = (r) => (r.kind === "tape_line" && !r.color ? { dashArray: "7 7", lineCap: "butt" } : {}); // red and white: its white edge between
terrain.ditchText = function (r) {
  if (r.kind === "sidewalk") {
    const p = (r.profile || "t2").toUpperCase();
    const isl = r.closed ? ` · ${t("terrain.run.island")} (${t(`terrain.sidewalk.fill.${r.fill || "asphalt"}`)})` : "";
    return ` · ${p}${r.gutter ? " · CS2" : ""}${isl}`;
  }
  if (r.closed) return ` · ${t("terrain.run.closed")}`;
  if (r.kind !== "ditch") return "";
  const f = DITCH_FINISH[terrain.finishOf(r)];
  return ` · ${f ? f.name.toLowerCase() : terrain.finishOf(r)} · ${r.depth_m != null ? `${Math.round(r.depth_m * 100)} cm` : t("terrain.ditch.byTerrain")}`;
};
// a ditch clicked (on the map, or in the list): its depth and lining in a popup there (the #terrain-ditch box, moved
// into the popup while it is open and back under the panel when it closes)
const DITCH_HOME = $("terrain-ditch").parentElement;
terrain.ditchPopup = L.popup({ closeButton: true, autoPan: true, minWidth: 250, className: "ditch-popup" }).setContent($("terrain-ditch"));
terrain.ditchPopup.on("remove", () => {
  DITCH_HOME.append(terrain.ditchPopup.getContent());
  if (terrain.picked === null) return;
  terrain.picked = null; // closed by hand: nothing picked
  terrain.renderList();
  terrain.draw();
});
terrain.pick = function (i, at) {
  terrain.picked = i;
  terrain.hl = i;
  terrain.renderList();
  terrain.renderDitch();
  terrain.draw();
  if (!at || terrain.picked === null) return;
  if (map.hasLayer(terrain.ditchPopup)) terrain.ditchPopup.setLatLng(at); // open already: moved (reopening closes it first)
  else terrain.ditchPopup.setLatLng(at).openOn(map);
};
terrain.renderDitch = function () {
  const v = terrain.view;
  const r = v && v.runs && terrain.picked !== null ? v.runs[terrain.picked] : null;
  const box = $("terrain-ditch");
  if (!r || r.kind !== "ditch") {
    terrain.picked = null;
    box.hidden = true;
    if (map.hasLayer(terrain.ditchPopup)) map.closePopup(terrain.ditchPopup);
    return;
  }
  box.hidden = false;
  const about = v.ditch ? v.ditch.depth_m : 0.12;
  $("terrain-ditch-title").textContent = `${ROADSIDE.ditch.name}, ${terrain.sideName(r.side)} · ${along.text(terrain.view.line, r.from_m)} · ${Math.round(r.to_m - r.from_m)} m`;
  const auto = r.depth_m == null;
  $("terrain-ditch-auto").checked = auto;
  const depth = $("terrain-ditch-depth");
  depth.value = Math.round((auto ? about : r.depth_m) * 100);
  depth.disabled = auto;
  $("terrain-ditch-depth-v").textContent = auto ? t("terrain.ditch.about", { cm: Math.round(about * 100) }) : `${depth.value} cm`;
  const sel = $("terrain-ditch-finish");
  const def = DITCH_FINISH[v.ditch ? v.ditch.finish : "concrete"];
  sel.replaceChildren(
    el("option", { value: "", textContent: t("terrain.ditch.stages", { finish: (def || DITCH_FINISH.concrete).name.toLowerCase() }) }),
    ...Object.entries(DITCH_FINISH).map(([k, f]) => el("option", { value: k, textContent: f.name }))
  );
  sel.value = r.finish || "";
};
terrain.setDitch = function (patch, what) {
  const i = terrain.picked;
  if (i === null) return;
  terrain.change((runs) => {
    const r = runs[i];
    for (const [k, val] of Object.entries(patch)) {
      if (val === null || val === "") delete r[k];
      else r[k] = val;
    }
  }, what);
};
$("terrain-ditch-auto").onchange = (e) => {
  const about = terrain.view && terrain.view.ditch ? terrain.view.ditch.depth_m : 0.12;
  terrain.setDitch({ depth_m: e.target.checked ? null : Math.round(about * 100) / 100 }, t(e.target.checked ? "terrain.ditch.sized" : "terrain.ditch.depthSet"));
};
$("terrain-ditch-depth").oninput = (e) => ($("terrain-ditch-depth-v").textContent = `${e.target.value} cm`);
$("terrain-ditch-depth").onchange = (e) => terrain.setDitch({ depth_m: Number(e.target.value) / 100 }, t("terrain.ditch.deep", { cm: e.target.value }));
$("terrain-ditch-finish").onchange = (e) =>
  terrain.setDitch({ finish: e.target.value || null }, t("terrain.ditch.lined", { finish: e.target.value ? DITCH_FINISH[e.target.value].name.toLowerCase() : t("terrain.ditch.stagesOwn") }));

// --- how far from the road a fence or crowd barrier stands (a run's offset_m): the one clicked has a card on the map's
// right, as a rally item has (rally.js), never over it; × or Esc closes it, and a click beside everything. While one of
// them is being added the card is the tool's: how far the next one drawn stands (openTool) ---
terrain.gap = {
  last: {}, // kind -> m, as last set: the next one put on the map has it too
  color: "", // a tape's, as last chosen ("": red and white)
  poles: "", // a barbed wire's, as last chosen ("": branches)
  swProfile: "t2", // a sidewalk's NF P 98-302 profile ("t2" or "a2")
  swGutter: false, // a sidewalk's optional CS2 concrete gutter
  swFill: "asphalt", // a closed sidewalk island's fill ("asphalt", "concrete", "grass")
  i: null, // the run the card is of
  tool: null, // the kind being added, while the card is the tool's
  dragging: false, // its slider held: not moved from here
  next: null, // the distance to save once the one being saved is in: the slider's keys are faster than that
  saving: false,
  hasOffset: (kind) => OFFSET_KINDS.includes(kind), // export/roadside.py LINE_KINDS but concrete_block
  of: (r) => r.kind !== "ditch", // all non-ditch roadside tools get the magnet / edit card
  reach: (kind) => (kind === "tape_line" ? { min: 0, max: 3 } : { min: 0.5, max: 10 }), // m, core/stage.py RoadsideRun
  openTool(kind) {
    rally.closeCard();
    Object.assign(this, { i: null, tool: kind, stage: state.stage, dragging: false });
    this.render();
  },
  open(i) {
    rally.closeCard(); // one card at a time
    Object.assign(this, { i, tool: null, stage: state.stage, dragging: false });
    terrain.hl = i;
    terrain.renderList();
    this.render();
    terrain.draw();
  },
  close() {
    if (this.tool) return this.hide();
    if (this.i === null) return;
    this.hide();
    terrain.hl = null;
    terrain.renderList();
    terrain.draw();
  },
  hide() {
    this.i = this.tool = null;
    this.box.hidden = true;
  },
  // at each drawing of the map: closed when its run is gone, hidden or not the one picked; else as the run is now
  check() {
    if (this.i === null) return;
    const r = terrain.view && (terrain.view.runs || [])[this.i];
    if (!r || !this.of(r) || terrain.hl !== this.i || this.stage !== state.stage || !terrain.here(r.kind) || (PART_KINDS.props.includes(r.kind) && !boxOn("props"))) return this.hide();
    if (!this.dragging && !this.saving) this.fill(r);
  },
  fill(r) {
    const { range, value, where, all } = this.parts;
    if (this.hasOffset(r.kind)) {
      range.value = r.offset_m ?? terrain.view.offsets[r.kind];
      value.textContent = this.says(range.value);
    }
    if (this.tool) {
      where.textContent = t("terrain.gap.next");
      all.hidden = true;
      return;
    }
    const lenM = Math.round(terrain.runLengthM(r));
    where.textContent = r.closed
      ? `${t(r.kind === "sidewalk" ? "terrain.run.island" : "terrain.run.closed")} · ${lenM} m`
      : `${terrain.sideName(r.side)} · ${along.text(terrain.view.line, r.from_m)} · ${lenM} m`;
    const n = terrain.view.runs.filter((x) => x.kind === r.kind && !x.line).length;
    all.textContent = t("terrain.gap.all", { count: n });
    all.hidden = n < 2 || !this.hasOffset(r.kind) || !!r.line;
  },
  says: (m) => t("terrain.gap.m", { m: (+m).toFixed(1) }),
  async set(all) {
    const kind = this.tool || terrain.view.runs[this.i].kind;
    const m = +this.parts.range.value;
    this.last[kind] = m;
    if (this.tool) return;
    this.next = { i: this.i, stage: this.stage, kind, m, all };
    if (this.saving) return;
    this.saving = true;
    while (this.next) {
      const { i, stage, kind, m, all } = this.next;
      this.next = null;
      if (stage !== state.stage) break;
      const did = t(all ? "terrain.gap.setAll" : "terrain.gap.set", { kind: ROADSIDE[kind].name, kinds: ROADSIDE[kind].plural, m: m.toFixed(1) });
      const change = (runs) =>
        runs.forEach((x, k) => {
          if (k !== i && !(all && x.kind === kind && !x.line)) return;
          x.offset_m = m;
          if (all && kind === "tape_line") x.color = runs[i].color;
          if (all && kind === "barbed_wire") x.poles = runs[i].poles;
        });
      await terrain.change(change, did);
    }
    this.saving = false;
    this.check();
  },
  // a tape's colour: of the one clicked, and of the next ones drawn
  async paint(color) {
    this.color = color;
    const { i, stage } = this;
    if (!this.tool) await terrain.change((runs) => (runs[i].color = color || undefined), t("props.did.coloured", { name: ROADSIDE.tape_line.name }));
    else if (terrain.adding && terrain.adding.rubber) terrain.adding.rubber.setStyle({ color: TAPE_COLORS[color] });
    if (this.tool || (this.i === i && i !== null && stage === state.stage)) this.render();
  },
  // a barbed wire's poles: of the one clicked, and of the next ones drawn
  async stake(poles) {
    this.poles = poles;
    const { i, stage } = this;
    if (!this.tool) await terrain.change((runs) => (runs[i].poles = poles || undefined), t("terrain.poles.did", { name: ROADSIDE.barbed_wire.name, poles: t(`terrain.poles.${poles || "branch"}`).toLowerCase() }));
    if (this.tool || (this.i === i && i !== null && stage === state.stage)) this.render();
  },
  // a sidewalk's curb profile (T2 / A2), optional CS2 gutter, and closed-island fill (asphalt / concrete / grass)
  async setSidewalk(profile, gutter, fill = this.swFill) {
    this.swProfile = profile;
    this.swGutter = !!gutter;
    this.swFill = fill || "asphalt";
    const { i, stage } = this;
    if (!this.tool) {
      await terrain.change((runs) => {
        runs[i].profile = profile === "t2" ? undefined : profile;
        runs[i].gutter = gutter ? true : undefined;
        if (runs[i].closed) runs[i].fill = this.swFill === "asphalt" ? undefined : this.swFill;
      }, `${ROADSIDE.sidewalk.name}: ${profile.toUpperCase()}${gutter ? " + CS2" : ""}`);
    }
    if (this.tool || (this.i === i && i !== null && stage === state.stage)) this.render();
  },
  // flip which side an open free/mixed polyline faces
  async flipSide() {
    const { i, stage } = this;
    if (this.tool || i === null) return;
    const r = terrain.view.runs[i];
    const nextSide = r.side === "left" ? "right" : "left";
    await terrain.change((runs) => (runs[i].side = nextSide), t("terrain.run.flipped", { kind: ROADSIDE[r.kind].name, side: terrain.sideName(nextSide) }));
    if (this.i === i && stage === state.stage) this.render();
  },
  render() {
    const r = this.tool
      ? { kind: this.tool, offset_m: this.last[this.tool], color: this.color, poles: this.poles, profile: this.swProfile, gutter: this.swGutter, fill: this.swFill }
      : terrain.view.runs[this.i];
    const kind = ROADSIDE[r.kind];
    const isSw = r.kind === "sidewalk";
    const showOffset = this.hasOffset(r.kind) && !r.line;
    const range = el("input", { type: "range", ...this.reach(r.kind), step: 0.1 });
    const value = el("span");
    const where = el("div", { className: "muted" });
    const all = el("button", { title: t("terrain.gap.all.title", { kinds: kind.plural.toLowerCase() }) });
    const flip = el("button", {
      textContent: t("terrain.run.flipSide"),
      title: t("terrain.run.flipSide.title"),
      hidden: !!this.tool || !r.line || !!r.closed,
    });
    const del = el("button", { textContent: t("props.card.remove"), hidden: !!this.tool });
    const close = el("button", { className: "close", textContent: "×", title: t("props.card.close") });
    this.parts = { range, value, where, all };
    range.oninput = () => {
      this.dragging = true;
      value.textContent = this.says(range.value);
      if (this.tool) this.last[this.tool] = +range.value; // the line being drawn follows at once
    };
    range.onpointerup = range.onblur = () => (this.dragging = false); // let go where it was: no change event
    range.onchange = () => {
      this.dragging = false;
      this.set(false);
    };
    all.onclick = () => this.set(true);
    flip.onclick = () => this.flipSide();
    del.onclick = () => {
      const idx = this.i;
      this.hide();
      if (idx !== null) terrain.remove(idx);
    };
    close.onclick = () => this.close();
    const magnetRow = el("div", { className: "row tight", hidden: !this.tool || this.tool === "ditch" });
    const magnetHint = el("div", { className: "muted small magnet-hint", hidden: !this.tool || this.tool === "ditch", textContent: t("terrain.add.closeHint") });
    if (this.tool && this.tool !== "ditch") {
      const magBtn = el("button", {
        textContent: t(terrain.magnet ? "terrain.magnet.on" : "terrain.magnet.off"),
        title: t("terrain.magnet.title"),
        className: terrain.magnet ? "on" : "",
      });
      magBtn.onclick = () => terrain.toggleMagnet();
      const finBtn = el("button", {
        textContent: t("terrain.add.finish"),
        disabled: !(terrain.adding && terrain.adding.nodes && terrain.adding.nodes.length >= 2),
      });
      finBtn.onclick = () => terrain.finishAdd(false);
      magnetRow.append(magBtn, finBtn);
    }
    const colours = el("div", { className: "row tight", hidden: r.kind !== "tape_line" }, t("props.card.color"), " ");
    if (r.kind === "tape_line")
      for (const c of Object.keys(TAPE_COLORS)) {
        const b = el("button", { textContent: t(`props.card.color.${c || "red_white"}`), disabled: c === (r.color || "") });
        b.onclick = () => this.paint(c);
        colours.append(b);
      }
    const stakes = el("div", { className: "row tight", hidden: r.kind !== "barbed_wire" }, t("terrain.poles"), " ");
    if (r.kind === "barbed_wire")
      for (const p of ["branch", "post"]) {
        const b = el("button", { textContent: t(`terrain.poles.${p}`), disabled: p === (r.poles || "branch") });
        b.onclick = () => this.stake(p === "branch" ? "" : p);
        stakes.append(b);
      }
    const swProf = el("div", { className: "row tight", hidden: !isSw }, t("terrain.sidewalk.profile"), " ");
    const swGutRow = el("label", { className: "row tight", hidden: !isSw });
    const showSwFill = isSw && (!!this.tool || !!r.closed);
    const swFillRow = el("div", { className: "row tight", hidden: !showSwFill }, t("terrain.sidewalk.fill"), " ");
    if (isSw) {
      const curP = r.profile || "t2";
      const curG = !!r.gutter;
      const curF = r.fill || "asphalt";
      for (const p of ["t2", "a2"]) {
        const b = el("button", { textContent: t(`terrain.sidewalk.${p}`), disabled: p === curP });
        b.onclick = () => this.setSidewalk(p, curG, curF);
        swProf.append(b);
      }
      const cb = el("input", { type: "checkbox", checked: curG });
      cb.onchange = () => this.setSidewalk(curP, cb.checked, curF);
      swGutRow.append(cb, " ", t("terrain.sidewalk.gutter"));
      if (showSwFill) {
        for (const f of ["asphalt", "concrete", "grass"]) {
          const b = el("button", { textContent: t(`terrain.sidewalk.fill.${f}`), disabled: f === curF });
          b.onclick = () => this.setSidewalk(curP, curG, f);
          swFillRow.append(b);
        }
      }
    }
    this.box.replaceChildren(
      el("div", { className: "rally-card-head" }, el("i", { style: `background:${terrain.colour(r)}` }), el("b", { textContent: kind.name }), close),
      where,
      magnetRow,
      magnetHint,
      el("div", { className: "row tight gap-row", hidden: !showOffset, title: t("terrain.gap.title") }, el("span", { textContent: t("terrain.gap") }), " ", range, " ", value),
      swProf,
      swGutRow,
      swFillRow,
      colours,
      stakes,
      el("div", { className: "row tight" }, all, flip, del)
    );
    this.box.hidden = false;
    this.fill(r);
  },
};
const GapCard = L.Control.extend({
  options: { position: "topright" },
  onAdd() {
    terrain.gap.box = el("div", { className: "rally-card", hidden: true });
    L.DomEvent.disableClickPropagation(terrain.gap.box);
    // a button its own click redraws is gone when Leaflet looks where the click was: it would take it for one on the map
    terrain.gap.box.addEventListener("click", (e) => e.stopPropagation());
    L.DomEvent.disableScrollPropagation(terrain.gap.box);
    return terrain.gap.box;
  },
});
new GapCard().addTo(map);
map.on("click", () => !terrain.adding && terrain.gap.close()); // beside everything
addEventListener("keydown", (e) => {
  const field = e.target.closest && e.target.closest("input, textarea, select");
  if (terrain.adding && terrain.adding.kind !== "ditch" && !e.ctrlKey && !e.altKey && !e.metaKey && !field) {
    const k = e.key.toLowerCase();
    if (k === "m" && !e.repeat) {
      e.preventDefault();
      terrain.toggleMagnet();
      return;
    }
    if (k === "enter" && terrain.adding.nodes && terrain.adding.nodes.length >= 2) {
      e.preventDefault();
      terrain.finishAdd(false);
      return;
    }
    if (k === "backspace" && terrain.adding.nodes && terrain.adding.nodes.length > 0) {
      e.preventDefault();
      terrain.popAddNode();
      return;
    }
  }
  if (e.key !== "Escape" || terrain.gap.i === null || terrain.adding || rally.adding || planting.adding) return;
  if (!field || terrain.gap.box.contains(field)) terrain.gap.close();
});

// --- trees and buildings from the LiDAR ([scenery]): the choices into the stage file at once (set_scenery), turned on
// only where the stage's data can place them (scenery().support) ---
const SCENERY_INPUTS = ["scenery-enabled", "scenery-trees", "scenery-buildings", "scenery-cover", "scenery-distance", "scenery-clearance",
  "scenery-palette", "scenery-cover-band", "scenery-grass-density", "scenery-green", "scenery-ripe",
  "scenery-to-road", "scenery-smaller", "scenery-tall", "scenery-conifers"];
// a palette's and a grass density's name in the language chosen (its value when the app has no name for it)
const paletteName = (p) => t(`terrain.palette.${p}`, { defaultValue: p });
const densityName = (d) => t(`terrain.density.${d}`, { defaultValue: d });
const sceneryCanvas = L.canvas({ padding: 0.5 }); // many trees: drawn on one canvas
terrain.loadScenery = async function (o) {
  planting.load(o); // those planted by hand: its own call
  if (terrain.sp) terrain.sp.load(o);
  if (terrain.edits) terrain.edits.load(o);
  if (terrain.sculpt3d) terrain.sculpt3d.load(o);
  if (terrain.roadLines) terrain.roadLines.load(o);
  if (terrain.roadFeel) terrain.roadFeel.load(o);
  terrain.sceneryFor = o;
  terrain.scenery = null;
  terrain.sceneryView = null;
  terrain.renderScenery();
  terrain.drawScenery();
  let s,
    v = null;
  try {
    s = await api("scenery", o.label);
    if (s.file) v = await api("scenery_view", o.label).catch(() => null); // none on the map when it cannot be read
  } catch (e) {
    if (state.stage === o) $("scenery-support").replaceChildren(el("div", { className: "warning", textContent: e.message }));
    return;
  }
  if (state.stage !== o) return;
  terrain.scenery = s;
  terrain.sceneryView = v;
  terrain.renderScenery();
  terrain.drawScenery();
  if (terrain.seekScenery && onTerrainStep()) {
    // asked for in Build: the trees and buildings' box in sight
    terrain.seekScenery = false;
    $("scenery-box").scrollIntoView({ block: "center" });
    $("scenery-enabled").focus();
  }
};
terrain.renderScenery = function () {
  const s = terrain.scenery;
  const box = $("scenery-support");
  const [enabled, trees, buildings, cover, dist, clear, pal, band, dens, green, ripe, toRoad, smaller, tall] = SCENERY_INPUTS.map($);
  if (!s) {
    box.replaceChildren(el("div", { className: "muted", textContent: t("terrain.scenery.reading") }));
    enabled.parentElement.title = t("terrain.scenery.enabled.title");
    for (const i of [enabled, trees, buildings, cover, dist, clear, pal, band, dens, green, ripe, toRoad, smaller, tall]) i.disabled = true;
    $("scenery-data").hidden = true;
    return;
  }
  const c = s.config;
  const sup = s.support;
  const notes = sup.notes || [];
  const noPoints = !!sup.heights; // trees from a map of tree heights: no buildings, no ground cover
  if (sup.heights)
    box.replaceChildren(
      el("div", { className: "ok", textContent: t(sup.estimated ? "terrain.scenery.estimated" : "terrain.scenery.heights", { data: sup.heights_title }) }),
      ...notes.map((n) => el("div", { className: "muted small", textContent: n }))
    );
  else if (sup.ok) {
    const density = sup.density ? ` (${t("terrain.scenery.points", { n: sup.density })})` : "";
    box.replaceChildren(
      el("div", { className: "ok", textContent: t("terrain.scenery.ok", { data: `${sup.pointcloud_title || sup.pointcloud}${density}` }) }),
      ...notes.map((n) => el("div", { className: "muted small", textContent: n }))
    );
  } else
    box.replaceChildren(
      el("div", { className: "warning", textContent: t("terrain.scenery.notAvailable") }),
      ...(notes.length ? notes : [t("terrain.scenery.cannot")]).map((n) => el("div", { className: "warning small", textContent: n }))
    );
  enabled.checked = !!c.enabled;
  enabled.disabled = !sup.ok && !c.enabled; // turned on before: it can still be turned off
  enabled.parentElement.title = sup.ok
    ? t("terrain.scenery.enabled.title")
    : t("terrain.scenery.enabled.off", { why: notes.join("; ") || t("terrain.scenery.noLidar") });
  trees.checked = !!c.trees;
  buildings.checked = !!c.buildings;
  trees.disabled = !c.enabled || (sup.ok && !sup.trees);
  buildings.disabled = !c.enabled || (sup.ok && !sup.buildings);
  $("scenery-cover").checked = c.ground_cover !== false;
  $("scenery-cover").disabled = !c.enabled || noPoints;
  const ds = [...s.distances];
  if (!ds.includes(c.max_distance_m)) ds.push(c.max_distance_m); // one set in the stage file by hand
  dist.replaceChildren(...ds.sort((a, b) => a - b).map((d) => el("option", { value: String(d), textContent: `${d} m` })));
  dist.value = String(c.max_distance_m);
  clear.min = s.clearance_min.toFixed(2);
  clear.value = c.clearance_m.toFixed(2);
  dist.disabled = clear.disabled = !c.enabled;
  const far = $("scenery-far");
  const fr = s.far_trees || { min: 100, max: 240, step: 10 };
  far.min = fr.min;
  far.max = fr.max;
  far.step = fr.step;
  far.value = String(Math.max(c.far_trees_m, fr.min));
  far.disabled = trees.disabled || !c.trees; // as the Trees box: off where the data gives no trees
  terrain.farLabel(c.far_trees_m, c.max_distance_m);
  pal.replaceChildren(...s.palettes.map((p) =>
    el("option", { value: p, textContent: p === "auto" ? terrain.autoPaletteLabel(s) : paletteName(p) })));
  pal.value = c.palette;
  pal.disabled = !c.enabled;
  const bs = [...s.cover_bands];
  if (!bs.includes(c.cover_band_m)) bs.push(c.cover_band_m); // one set in the stage file by hand
  band.replaceChildren(...bs.sort((a, b) => a - b).map((d) => el("option", { value: String(d), textContent: `${d} m` })));
  band.value = String(c.cover_band_m);
  dens.replaceChildren(...s.grass_densities.map((d) => el("option", { value: d, textContent: densityName(d) })));
  dens.value = c.grass_density;
  band.disabled = dens.disabled = !c.enabled || noPoints || c.ground_cover === false;
  for (const [box, kind] of [[green, "green"], [ripe, "ripe"]]) {
    box.checked = !!c[`fill_${kind}_fields`] && s.fields !== false; // on by default, with nothing to fill without a map
    box.disabled = band.disabled || s.fields === false;
    box.parentElement.title = t(s.fields === false ? "terrain.scenery.fields.none" : `terrain.scenery.${kind}.title`);
  }
  toRoad.checked = !!c.fields_to_road && s.fields !== false;
  toRoad.disabled = green.disabled || !(green.checked || ripe.checked); // no field filled: nothing to bring nearer
  toRoad.parentElement.title = t(s.fields === false ? "terrain.scenery.fields.none" : "terrain.scenery.toRoad.title");
  smaller.checked = c.fields_smaller_by_road !== false;
  tall.checked = !smaller.checked;
  smaller.disabled = tall.disabled = toRoad.disabled || !toRoad.checked;
  $("scenery-conifers-row").hidden = !noPoints;
  $("scenery-conifers").value = String(c.conifer_pct);
  $("scenery-conifers-out").textContent = `${c.conifer_pct}%`;
  $("scenery-conifers").disabled = trees.disabled || !c.trees;
  terrain.renderSceneryData();
};
// what the trees and buildings cost in the game: about how much the last Stage IR's trees, houses and ground cover add
// to the installed stage (the LiDAR downloaded for them on this computer: Settings)
const fmtBytes = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
terrain.renderSceneryData = function () {
  const d = terrain.scenery && terrain.scenery.data;
  const box = $("scenery-data");
  box.hidden = !d || !d.mod;
  if (box.hidden) return;
  const m = d.mod;
  $("scenery-data-mod").textContent = m
    ? t("terrain.scenery.cost", { total: fmtBytes(m.total), trees: fmtBytes(m.trees), houses: fmtBytes(m.houses), cover: fmtBytes(m.ground_cover) })
    : "";
};
// one change at a time, in the order made (as the road and roadside choices)
let sceneryQueue = Promise.resolve();
terrain.setScenery = function (change, what) {
  sceneryQueue = sceneryQueue.then(() => terrain.sendScenery(change, what));
  return sceneryQueue;
};
terrain.sendScenery = async function (change, what) {
  const o = state.stage;
  if (!o) return;
  try {
    const s = await api("set_scenery", o.label, change);
    if (s.file) terrain.markUnsaved(o);
    if (state.stage !== o) return;
    terrain.scenery = s;
    terrain.renderScenery();
    setStatus(t(s.file ? "terrain.scenery.status" : "terrain.scenery.status.unfetched", { stage: shown(o), what }));
  } catch (e) {
    reportError(e.message);
    terrain.renderScenery(); // the controls back as they are
  }
};
// a box ticked or not, in the status: "trees on" (terrain.scenery.on.trees)
const sceneryOnOff = (what, on) => t(`terrain.scenery.${on ? "on" : "off"}.${what}`);
$("scenery-enabled").onchange = (e) => terrain.setScenery({ enabled: e.target.checked }, sceneryOnOff("enabled", e.target.checked));
$("scenery-trees").onchange = (e) => terrain.setScenery({ trees: e.target.checked }, sceneryOnOff("trees", e.target.checked));
$("scenery-cover").onchange = (e) => terrain.setScenery({ ground_cover: e.target.checked }, sceneryOnOff("cover", e.target.checked));
$("scenery-buildings").onchange = (e) => terrain.setScenery({ buildings: e.target.checked }, sceneryOnOff("buildings", e.target.checked));
for (const kind of ["green", "ripe"])
  $(`scenery-${kind}`).onchange = (e) => terrain.setScenery({ [`fill_${kind}_fields`]: e.target.checked }, sceneryOnOff(kind, e.target.checked));
$("scenery-to-road").onchange = (e) => terrain.setScenery({ fields_to_road: e.target.checked }, sceneryOnOff("toRoad", e.target.checked));
for (const [id, on] of [["scenery-smaller", true], ["scenery-tall", false]]) // two choices of one setting
  $(id).onchange = () => terrain.setScenery({ fields_smaller_by_road: on }, sceneryOnOff("smaller", on));
$("scenery-palette").onchange = (e) =>
  terrain.setScenery({ palette: e.target.value }, t("terrain.scenery.palette.set", { name: e.target.selectedOptions[0]?.textContent || e.target.value }));
$("scenery-cover-band").onchange = (e) => terrain.setScenery({ cover_band_m: Number(e.target.value) }, t("terrain.scenery.band.set", { m: e.target.value }));
$("scenery-grass-density").onchange = (e) =>
  terrain.setScenery({ grass_density: e.target.value }, t("terrain.scenery.density.set", { name: e.target.selectedOptions[0]?.textContent || e.target.value }));
// the far trees' slider: its value, or why there are none (0 in the stage file; within the near trees' distance)
// The "auto" option: the palette auto draws with here, said to be a guess where the country has none of its own
terrain.autoPaletteLabel = function (s) {
  const name = paletteName(s.auto_palette);
  return t(s.auto_palette_known === false ? "terrain.palette.autoGuess" : "terrain.palette.autoIs", { name });
};
terrain.farLabel = function (m, near) {
  $("scenery-far-out").textContent = !m ? t("terrain.scenery.far.off") : m <= near ? t("terrain.scenery.far.within", { m }) : `${m} m`;
};
$("scenery-conifers").oninput = (e) => ($("scenery-conifers-out").textContent = `${e.target.value}%`);
$("scenery-conifers").onchange = (e) => terrain.setScenery({ conifer_pct: Number(e.target.value) }, t("terrain.scenery.conifers.set", { n: e.target.value }));
$("scenery-far").oninput = (e) => terrain.farLabel(Number(e.target.value), terrain.scenery?.config.max_distance_m ?? 0);
$("scenery-far").onchange = (e) => terrain.setScenery({ far_trees_m: Number(e.target.value) }, t("terrain.scenery.far.set", { m: e.target.value }));
$("scenery-distance").onchange = (e) => terrain.setScenery({ max_distance_m: Number(e.target.value) }, t("terrain.scenery.distance.set", { m: e.target.value }));
$("scenery-clearance").onchange = (e) => {
  const s = terrain.scenery;
  if (!s) return;
  const min = s.clearance_min;
  const max = Number(e.target.max) || 5;
  const v = Math.round(Number(e.target.value) * 100) / 100;
  if (e.target.value === "" || !Number.isFinite(v) || v < min - 1e-9 || v > max) {
    reportText("terrain.scenery.clearance.bad", { min: min.toFixed(2), max: max.toFixed(2) });
    return terrain.renderScenery();
  }
  terrain.setScenery({ clearance_m: v }, t("terrain.scenery.clearance.set", { m: v.toFixed(2) }));
};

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

// what the last build placed (scenery_view), on the map when Show on the map is ticked: trees as dots, buildings as
// their footprints (clickable in 3 · Props to override model, rotate, scale or hide)
// a tree's dot by its kind: [fill, edge]; dark and light, told apart without the hue too. The rest (olive, orchard,
// garden: where a land cover map gives the kind) in one of their own
const TREE_DOTS = { conifer: [TREES.tree_conifer.color, "#04262d"], broadleaf: [TREES.tree_broadleaf.color, "#4b6b12"], shrub: [TREES.tree_shrub.color, "#3c3d08"], other: ["#d9a441", "#7a5210"] };
const treeDot = (kind) => (kind in TREE_DOTS ? kind : "other");
// those the game has; the map shows the others too, as empty rings (left out for the road, a building or the distance:
// builds/scenery_shown.py)
terrain.treesIn = () => ((terrain.sceneryView && terrain.sceneryView.trees) || []).filter((x) => !x[4]);
terrain.drawScenery = function () {
  const g = terrain.sceneryLayer;
  g.clearLayers();
  const v = terrain.sceneryView;
  const nt = terrain.treesIn().length;
  const nb = v && v.buildings ? v.buildings.length : 0;
  const on = !!(terrain.scenery && terrain.scenery.config && terrain.scenery.config.enabled);
  $("scenery-stats").textContent = nt + nb
    ? t("terrain.scenery.stats", { trees: t("terrain.scenery.trees.n", { count: nt }), buildings: t("terrain.scenery.buildings.n", { count: nb }) })
    : on
      ? t("terrain.scenery.notPlaced")
      : "";
  $("scenery-show-row").hidden = !$("scenery-stats").textContent;
  const editableBlds = state.stepNo === STEP.props;
  const detailM = (terrain.scenery && terrain.scenery.config && terrain.scenery.config.building_detail_m) ?? 40;
  if (v && v.trees.length + nb) {
    const metas = (v && v.building_meta) || [];
    for (let i = 0; i < v.buildings.length; i++) {
      const b = v.buildings[i];
      const meta = metas[i];
      const hit = meta ? terrain.findBuildingOverride(meta.at) : null;
      const ov = hit && hit.ov;
      const isNear = !meta || meta.edge_m <= detailM || meta.usage === "religious";
      const style = ov && ov.hide
        ? { renderer: sceneryCanvas, color: "#e53935", weight: 1.5, dashArray: "4 3", fillColor: "#ef9a9a", fillOpacity: 0.25, interactive: editableBlds }
        : ov && ov.model
          ? { renderer: sceneryCanvas, color: "#f9a825", weight: 2, fillColor: "#ffe082", fillOpacity: 0.8, interactive: editableBlds }
          : isNear
            ? { renderer: sceneryCanvas, color: "#5d4037", weight: 1.2, fillColor: "#a1887f", fillOpacity: 0.72, interactive: editableBlds }
            : { renderer: sceneryCanvas, color: "#546e7a", weight: 1, fillColor: "#b0bec5", fillOpacity: 0.55, interactive: editableBlds };
      const poly = L.polygon(b.map(ll), style).addTo(g);
      if (editableBlds && meta) {
        const fl = meta.floors >= 3 ? `RDC+${meta.floors - 1}` : meta.floors === 2 ? "RDC+1" : "RDC";
        const srcTag = (meta.source || "lidar").toUpperCase();
        const lodTag = isNear ? t("terrain.building.detailed") : t("terrain.building.far");
        const tag = ov && ov.hide ? ` · ${t("terrain.building.hide")}` : ov && ov.model ? ` · ${ov.model}` : ` · ${lodTag}`;
        poly.bindTooltip(`${srcTag} · ${meta.usage} · ${fl} · ${meta.height.toFixed(1)} m${tag}`, { sticky: true });
        poly.on("click", (e) => {
          if (rally.adding || planting.adding || terrain.adding) return;
          L.DomEvent.stop(e);
          terrain.buildingCard(i);
        });
      }
    }
    for (const [lon, lat, h, kind, out] of [...v.trees.filter((x) => x[4]), ...terrain.treesIn()]) {
      const [fillColor, color] = TREE_DOTS[treeDot(kind)];
      L.circleMarker([lat, lon], { renderer: sceneryCanvas, radius: 3, color: out ? fillColor : color, weight: out ? 1.5 : 1, fillColor, fillOpacity: out ? 0.05 : 0.9 })
        .bindTooltip(`${TREES[`tree_${kind}`]?.name || kind || t("terrain.scenery.tree")}${h != null ? ` · ${Math.round(h)} m` : ""}${out ? `<br>${t(`terrain.scenery.out.${out}`)}` : ""}`)
        .addTo(g);
    }
  }
  terrain.applyScenery();
  queueMicrotask(() => boxes.legend()); // the legend's box (not inside a draw of its own)
};
// the box in the map's legend (boxes.js), or null when the last build placed none
terrain.sceneryLegend = function () {
  const v = terrain.sceneryView;
  const nt = terrain.treesIn().length + planting.count();
  const nb = v && v.buildings ? v.buildings.length : 0;
  const out = v && v.trees ? v.trees.length - terrain.treesIn().length : 0;
  if (!(nt + nb + out) || terrain.sceneryFor !== state.stage) return null;
  // under the box, how many of each kind, in its dots' colour
  const n = { conifer: 0, broadleaf: 0, shrub: 0, other: 0 };
  for (const x of terrain.treesIn()) n[treeDot(x[3])]++;
  if (planting.count()) for (const x of planting.trees) n[treeDot(x.kind)]++;
  const kinds = Object.keys(n).filter((k) => n[k]);
  const name = (k) => (k === "other" ? t("terrain.scenery.tree.other") : TREES[`tree_${k}`].plural);
  const half = kinds.length > 1 ? 50 : 100;
  const both = kinds.length ? `linear-gradient(90deg,${TREE_DOTS[kinds[0]][0]} ${half}%,${TREE_DOTS[kinds[1] || kinds[0]][0]} ${half}%)` : "#a1887f";
  return el("div", { className: "legend-group" },
    boxRow("scenery", boxSwatch(`background:${both}`), t("map.box.scenery", { trees: nt, buildings: nb }), t("map.box.scenery.title")),
    ...(boxOn("scenery") ? kinds : []).map((k) =>
      el("div", { className: "legend-kind" }, el("span", { className: k === "shrub" ? "dot diamond" : "dot", style: `background:${TREE_DOTS[k][0]};border-color:${TREE_DOTS[k][1]}` }), `${name(k)}: ${n[k]}`)),
    ...(boxOn("scenery") && out ? [el("div", { className: "legend-kind", title: t("terrain.scenery.out.title") }, el("span", { className: "dot out" }), t("terrain.scenery.out", { n: out }))] : []));
};
terrain.applyScenery = function () {
  planting.draw();
  const step = onBoxStep();
  const on = boxOn("scenery") && step && terrain.sceneryFor === state.stage && terrain.sceneryLayer.getLayers().length > 0;
  if (on) terrain.sceneryLayer.addTo(map);
  else map.removeLayer(terrain.sceneryLayer);
};

// the language changed (Settings): what this file drew, drawn again from what it has (no call to the app)
onLanguage(() => {
  terrain.markViews();
  for (const set of PROP_SETS.filter((s) => s.kinds.length)) {
    terrain.setKindTitle(set);
  }
  terrain.rowCard.hidden = true;
  if (!terrain.picker.hidden) terrain.closePicker();
  if (!onTerrainStep()) return;
  terrain.showPart();
  if (!state.stage) return terrain.none();
  // only what was read for the stage selected: while another one is being read, its words (and no half-done add or cut
  // left without its marker: render() draws the map again)
  if (terrain.look && terrain.lookFor === state.stage) {
    terrain.cancelAdd(true);
    terrain.render();
  } else $("terrain-meta").replaceChildren(el("div", { className: "muted", textContent: t("terrain.reading") }));
  terrain.drawScenery();
  if (terrain.sp) terrain.sp.render();
  if (terrain.edits) terrain.edits.render();
  if (terrain.sculpt3d) terrain.sculpt3d.render();
  if (terrain.roadLines) terrain.roadLines.render();
  if (terrain.roadFeel) terrain.roadFeel.render();
  if (terrain.gap.i !== null || terrain.gap.tool) terrain.gap.render();
});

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
