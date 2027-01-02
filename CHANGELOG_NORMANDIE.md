# Changelog — Fork Normandie / Bocage

Historique des modifications propres au fork **ACRMapGenerator-Seb** (adapté de [icq4ever/ACRMapGenerator](https://github.com/icq4ever/ACRMapGenerator)).  
Pour les nouveautés de la version officielle, voir [CHANGELOG.md](CHANGELOG.md).

## [0.15.3-normandie.1] - 2027-01-02

Rebase / portage complet du fork Normandie (incluant toutes les fonctionnalités post-`v0.13.0-normandie.2`) sur **ACRMapGenerator v0.15.3**.

### Nouveautés héritées d'upstream v0.15.3
- **Spectateurs dynamiques animés + audio foule (`living_crowd`)** : option native dans `3 · Décors`, intégrée dans `export/rally_objects.py` et `acr-ref`.
- **Végétation officielle des champs (`place_fields()`)** : 4 réglages UI (*Champs verts*, *Champs mûrs*, *Jusqu'à la route*, *Plus bas au bord*), fusionnée en **Option A** avec les zones annexes `surface_patches`, les fleurs sauvages et les friches/zones humides (`scrub`, `wetland`) du fork.
- **Interface française officielle (`locales/fr/`)** : fusionnée avec les 266 clés EN/FR propres au fork (suppression du doublon `props.model.wales`).
- **Vue 3D enrichie v0.15.3** : textures & modèles natifs du jeu, lumière/ombres, aperçu temps réel des props (`rally.show3d()`), rendu à la demande (`wake()`), `concrete_block`, `tree_shrub`, `forest_broadleaf`, `.acrmgpack` / ACRMG Hub, et correctif HTTPS IGN.

### Nouveautés perso ajoutées (post-`v0.13.0-normandie.2`)
- **Livrée VSAV SDIS 14 (Calvados)** : variante supplémentaire `"vsav"` sur l'ambulance dans `3 · Décors`, avec textures dédiées (`assets/vehicles/vsav_id01.png`, `vsav_id02.png`), clonage `vehicle_livery` dans `acr-ref` (`VisualObjects.cs` / `Visuals.CustomMaterials.cs`) et extraction automatique du matériau dans `build.ps1`.
- **Aimant bord de route + îlots trottoirs lissés** : bouton aimant (actif par défaut, raccourci `M`) activable/désactivable en cours de tracé sur les outils de bord de route, accrochage aux sommets proches, fermeture de boucle automatique pour les **îlots trottoirs** (lissage Chaikin + triangulation Delaunay + choix du remplissage : *Asphalte*, *Béton*, *Herbe*).
- **Micro-relief physique & FFB route (`[road_feel]`)** : presets (*Désactivé*, *Doux*, *Normandie*, *Dégradé*), curseur d'intensité et 4 couches indépendantes (ondulations LiDAR, bombement/ornières, micro-grain, défauts localisés) avec affinement du maillage routier à `0,50 m` et colonnes de traces de roues.
- **Bord de route mouillé corrigé (`GroundMic`)** : suppression durable de la démarcation sombre en conditions piste mouillée (`Visuals.RoadEdges.cs`).

### Adaptations techniques & correctifs v0.15.3
- **Sculpteur 3D natif adapté à `viewer3d.js` v0.15.3** : prise en charge du découpage `inPieces()` (`userData.pieces` + `refreshPieceBounds()`), protection du mode argile contre `applyGround()` asynchrone, et appels `wake()` + `stepSculptFrame()` pour le rendu à la demande.
- **Correctif éditeur de lignes routières** : utilisation de `terrain.view.line` et `terrain.pointAt()` dans `terrain.roadLines`.
- **Correctif vue 3D `ground_look.py`** : couleurs enregistrées pour `GravelCutHard` et `GravelCutFine`.
- **Correctif bug upstream v0.15.3 dans `safe_html.js`** : ajout des balises `<s>`, `<u>` et `<text>` dans `SAFE_ICON` (corrigeait l'affichage en texte brut de `<s style="transform:rotate(...)">` sur les badges de la carte).

---

## [0.13.0-normandie.2] - 2026-12-29

Fork Normandie / bocage (100 % sans Unreal Editor) — bâtiments normands réalistes, végétation verticale dans les champs, sculpture terrain 3D + Blender, marquages routiers français, trottoirs T2/A2/CS2, gravillons physiques et interface en français.

### Added
- **Bâtiments normands réalistes — IGN BD TOPO + LiDAR HD + bibliothèque `.glb`/`.dds`** (`2 · Terrain`, `3 · Décors`, `[scenery]`):
  - Récupération WFS IGN `BDTOPO_V3:batiment` croisée avec la hauteur LiDAR HD classe 6 (`RDC`, `RDC+1`, `RDC+2+`) et orientation face à la route.
  - Chargement de modèles Blender `.glb` avec cuisson automatique des textures PBR en `.dds` BC1/BC5 sans Unreal Editor (`CustomMaterialBank` + `Visuals.CustomMaterials.cs`), mode proche détaillé / loin simplifié, et soubassements enterrés (`-2 m`).
  - Modèles de démarrage normands inclus : **Longère normande pierre & ardoise (RDC)**, **Maison normande crépi & pierre (RDC+1)**, grange, hangar, colombages, maison de bourg et église rurale.
  - Placement libre (`custom_building`) et surcharges manuelles par clic sur la carte (`[scenery] building_overrides`).
- **Végétation verticale dans les champs & prairies (`GroundCover` par parcelle IGN RPG / BD TOPO)** : habillage HISM natif léger par type de parcelle.
- **Sculpture terrain 3D intégrée + aller-retour Blender (`.glb`)** (`2 · Terrain`, vue **3D**): pinceaux *Relever*, *Creuser*, *Lisser*, *Aplanir*, *Niveau route*, protection de la chaussée, relief argile Δz et sauvegarde `.sculpt.npz`.
- **Zones de surface manuelles (`[terrain_edits]`) & Parc d'assistance libre (`[service_park]`)** (`2 · Terrain`).
- **Lignes blanches éditables (`[road_lines].runs`) & marquages transversaux français (`road_marking`)** : STOP, Cédez-le-passage (avec ligne de retour réglable/inversible) et Passage piéton, utilisables aussi sur routes secondaires.
- **Interface traduite en français (`fr`)**.

### Changed
- **Trottoirs (`sidewalk`)** : profils normalisés **T2** / **A2**, option **caniveau CS2**, texture béton à joints tous les `1 m`, plateau asphalte, alignement ras du sol (`+4 mm`).
- **Gravillons de corde (`gravel_cut`)** : 4 densités + impact physique réel (`GravelCutFine` / `GravelCutHard`).
- **Haies bocagères (`bocage_hedge`)** : 3e style *Cépée taillée (`coppice`)*.
- **Lignes électriques (`power_line`)** : placement exact aux poteaux cliqués et hauteur de rattachement ajustée sur la potence `9,5 m`.

---

## [0.13.0-normandie.1] - 2026-12-27

- **Mode végétation `bocage` & essences guidées par IGN BD TOPO**.
- **Polylignes libres** (`bocage_hedge`, `gravel_cut`, `power_line`).
- **Signalisation française & props ruraux** (`curve_marker`, `french_sign`, `power_pole`, `bus_stop`, `wayside_cross`, `farm_gate`, `wood_stack`, `straw_stack`, `trailer`).
- **Trottoirs en bord de route (`sidewalk`)**.
