# Plan d’évolution « Bocage / Normandie » & Bibliothèque personnalisée

Document de passation technique pour reprendre le travail sur **PC Windows** (avec Assetto Corsa Rally + builder `builder/`).

## 0. Objectif utilisateur

- Le résultat de la **route** générée depuis le LiDAR HD IGN est très convaincant : on ne touche pas au pipeline route/physique.
- Frustrations à résoudre :
  1. **Végétation** : présence excessive de résineux en Normandie alors que le paysage réel est composé de **feuillus** et de **haies bocagères**.
  2. **Bâtiments** : rendu trop rigide et incohérent architecturalement (mélange de chalets alpins, maisons provençales, immeubles méditerranéens à volets roulants). Souhait de **bâtiments cohérents avec l’environnement réel**, combinant **reconstruction LOD2 automatique (BD TOPO + LiDAR HD)** et **bibliothèque personnelle `.glb` + `.dds`**.
- **Contrainte d’architecture** : rester **100 % sans Unreal Editor** (aucun cooking `.uasset` externe requis).
- **Convention du dépôt** : séparer strictement les commits touchant `src/` et ceux touchant `builder/` (git subtree), et marquer toute modification C# dans `builder/` du commentaire `fork extension`.

---

## 1. Diagnostic technique déjà vérifié dans le code

### 1.1 Pourquoi la végétation normande produit trop de résineux et pas de haies
1. **Aucun provider `landcover` en France** : seul `src/acr_map_generator/sources/landcover/icgc_mcsc.py` (Catalogne) existe pour alimenter les essences d’arbres dans `process/scenery.py`.
2. **IGN BD TOPO déjà téléchargé mais non exploité pour les arbres** : `src/acr_map_generator/sources/landuse/france_ign.py` récupère déjà `BDTOPO_V3:zone_de_vegetation` (`Forêt fermée de feuillus`, `Forêt fermée de conifères`, `Forêt fermée mixte`, `Bois`, `Haie`), mais ces polygones ne servent qu’aux textures de sol (`process/ground_classes.py`), et `"Haie"` y est explicitement ignoré (`"Haie": ""`).
3. **Heuristique géométrique biaisée** : dans `src/acr_map_generator/process/scenery.py` (ligne ~328), sans `landcover` :
   ```python
   kind = "conifer" if h >= 8 and cr < 0.3 * h else "broadleaf"
   ```
   Dans une haie bocagère ou un bois serré, le watershed (`PEAK_WINDOW = 3.5 m`) découpe la canopée en petits rayons de couronne `cr` → les feuillus ≥ 8 m sont classés `conifer` (`Blackpine`, `Spruce`, `Larch`).
4. **Catalogue tempéré limité et haies exclues** :
   - `src/acr_map_generator/export/game_assets.py` : `MORE_PALETTES["temperate"]["broadleaf"]` ne contient que `Silverbirch` et `Blackmaple`.
   - Commentaire ligne ~672 de `game_assets.py` : `nor the hedges` — les meshes de haies présents dans ACR ont été volontairement exclus du catalogue.
   - `src/acr_map_generator/export/scenery.py` : tous les arbustes (`0,6–3 m`, `SHRUB_STEP = 2.5 m`) utilisent uniquement `SHRUBS = ("Boxthorn01", "Boxthorn02", "Boxthorn03")` (buissons méditerranéens), quelle que soit la palette.

### 1.2 Pourquoi les bâtiments jurent en Normandie
1. **Mélange de régions en palette `temperate`** : `MORE_HOUSE_STYLES["temperate"]` (`export/game_assets.py` ligne ~1522) mélange :
   `("FraSav", "ItaLiv", "WalCom", "MonSis", "MonBol")` (Alsace, chalets de Livigno, Pays de Galles, Monte-Carlo/Sisteron).
2. **Matching aveugle** : `pick_house()` (`export/scenery.py`) ne regarde que `(length, width, height)` sans connaître l’usage (résidentiel, agricole, annexe, église) et tire au sort l’orientation avant/arrière (`flip`).
3. **Fallbacks urbains/méditerranéens** : si aucun mesh du jeu ne correspond (corps de ferme en L/U, hangars), bascule sur `export/facades.py` (immeubles ocre/saumon à volets roulants, balcons fer forgé et boutiques) ou sur un cube béton gris (`acrmg_building`).

### 1.3 Capacités déjà présentes dans le builder C# (`builder/tools/acr-ref/`)
- **Pour la végétation (milliers d’instances, feuillage alpha-masked, vent, LODs)** : utiliser les assets natifs ACR placés **par référence (`HISM`)** via `GameMeshInstances.cs` (`game_mesh_by_reference = true`, ~200 octets/instance). Ne PAS copier la végétation dans le `ProceduralMeshComponent` (pas d’alpha-mask sur `M_Simple` et explosion du budget triangles).
- **Pour les bâtiments (50–250 instances, matériaux opaques)** : l’infrastructure pour des meshes custom texturés PBR est **déjà presque prête** :
  - `VisualObjects.cs` lit déjà des meshes arbitraires dans `render/objects.glb` avec `TEXCOORD_0` et découpe les triangles par matériau (`AddMeshSplit`).
  - `DropIn.cs` (`Dr2Materials`) fabrique déjà des packages UE5 cuits `Texture2D` (depuis `.dds` BC1/BC3/BC5/BC7) et `MaterialInstanceConstant` (`M_Simple` avec BaseColor + ORM + Normal via `Mic(name, baseColor, orm, normal)`).
  - Aujourd’hui, le routage multi-matériaux texturés de `objects.glb` dans `Visuals.cs` (lignes ~383–416) n’est actif que sous `--visuals-dr2` : il faut l’ouvrir proprement au Stage IR (sur le modèle de `Visuals.Facades.cs`).

---

## 2. Feuille de route validée (à exécuter dans l’ordre)

### Étape 1 — Végétation normande & Haies bocagères *(terminée — `v0.13.0-normandie.1`)*

> **Statut (2026-12-27)** : Étape 1 complétée et livrée dans `v0.13.0-normandie.1` (voir `CHANGELOG.md`) : palette `bocage` + BD TOPO `zone_de_vegetation`, haies organiques (automatiques, bord de route et placement libre `dense`/`airy`), gravillons de corde sale roulables (`gravel_cut`, 4 modèles), lignes électriques avec fils en chaînette (`power_line`, 4 modèles), props ruraux & signalisation française J1/J4, et trottoirs roulables bordure béton + plateau asphalte (`sidewalk`). Prochaine étape : **Étape 2** (bâtiments LOD2 & bibliothèque `.glb`/`.dds`).

1. **Inspection des assets ACR sur le PC Windows** :
   - Utiliser `acr-ref` (et/ou `CUE4Parse` via les outils de `builder/`) sur l’installation locale d’ACR pour lister et mesurer :
     - les meshes de **haies** (`/Game/Foliage/...` mentionnés par `nor the hedges` dans `game_assets.py`),
     - tous les feuillus/buissons tempérés (Alsace / Wales / Monte Carlo) utilisables pour le bocage.
2. **Classification des arbres guidée par IGN BD TOPO (`process/scenery.py`)** :
   - Exploiter les polygones `BDTOPO_V3:zone_de_vegetation` déjà cachés par l’étape `landuse` (ou exposer un lookup vectoriel léger) :
     - `Forêt fermée de feuillus`, `Bois`, `Peupleraie`, `Haie` → `broadleaf`
     - `Forêt fermée de conifères` → `conifer`
     - `Forêt fermée mixte` → mix feuillus/conifères
   - Réviser le fallback géométrique (ne plus classer en `conifer` par défaut en mode bocage/feuillus).
3. **Nouvelle palette `bocage` (ou `normandy`) & réglages dans `[scenery]`** :
   - Ajouter la palette dans `core/stage.py`, `export/game_assets.py` et `export/scenery.py` (GUI incluse si nécessaire).
   - Remplacer `SHRUBS` (actuellement codé en dur sur `Boxthorn*`) par un dictionnaire par palette avec des buissons/haies tempérés.
   - Optionnelle : probabilité/proportion max de résineux hors zones explicitement classées conifères.
4. **Modélisation des haies bocagères** :
   - Conserver la nature `"Haie"` de `BDTOPO_V3:zone_de_vegetation` (sans polluer les triangles de sol `ground_classes`, mais exploitable dans `scenery`).
   - Placer des haies denses/continues là où coïncident `Haie` (BD TOPO) et/ou bande végétale LiDAR `1–4 m` en bord de route/parcelle.
   - Option complémentaire : ajouter un type `hedge` dans `[roadside]` (`runs` manuels comme `wire_fence`/`wooden_fence`) pour poser/ajuster une haie bocagère sur la carte à la main.

---

### Étape 2 — Bâtiments réalistes : IGN BD TOPO + LOD2 calculé à la volée + Bibliothèque `.glb`/`.dds`

1. **Source bâtiment IGN BD TOPO (`BDTOPO_V3:batiment`)** :
   - Ajouter la récupération WFS (cachée par tuiles 4 km comme `france_ign.py`) des empreintes exactes et attributs :
     `nature`, `usage_1`, `usage_2`, `hauteur`, `nombre_d_etages`, `altitude_minimale_sol`, `altitude_maximale_toit`, `materiaux_des_murs`, `materiaux_de_la_toiture`.
   - Garder le fallback LiDAR pur hors de France.
2. **Reconstruction LOD2 automatique (BD TOPO + LiDAR HD classe 6)** :
   - Coût négligeable (< 1 s pour 200 bâtiments ; aucun téléchargement LiDAR en plus car les grilles/points classe 6 sont déjà lus dans `process/scenery.py`).
   - Décomposer les empreintes complexes (L/U) en ailes rectangulaires propres (prolongation de l’aile secondaire jusqu’au faîtage principal pour une noue propre sans trou).
   - Ajuster les points de toit classe 6 sur 4 modèles analytiques (moindres carrés / résidu médian robuste) : **plat**, **monopente**, **2 pans (pignon)**, **4 pans (croupe)** → extraire hauteur gouttière, axe et hauteur faîtage, débord de toit (~25–30 cm).
   - Générer les UV par face (façades découpées par travées/étages, pignons triangulaires, pans de toit orientés selon la pente).
3. **Atlas PBR normands & Bibliothèque locale `.glb` + `.dds`** :
   - Créer un dossier de bibliothèque locale (ex. `library/` avec `catalog.toml` + `.glb` + `.dds` BaseColor/Normal/ORM) :
     - **Atlas de matériaux LOD2 régionaux** mappés depuis `usage_1` / `materiaux_*` : maison pierre/silex + ardoise, colombages, brique, enduit clair, hangar agricole bardage bois/tôle + fibrociment, annexe/garage.
     - **Modèles `.glb` complets** (églises/clochers, abribus, fermes ou maisons vedettes) matchés par `usage` + dimensions et orientés **face à la route**.
   - Désactiver `export/facades.py` (immeubles méditerranéens) en mode rural/bocage.
4. **Plomberie glTF + Builder C#** :
   - Étendre `src/acr_map_generator/export/gltf.py` (`write_glb_meshes`) pour exporter `TEXCOORD_0` et plusieurs primitives/matériaux par mesh dans `render/objects.glb`.
   - Étendre `builder/tools/acr-ref/Visuals.cs` + `VisualObjects.cs` (marqué `fork extension`) pour charger un manifeste de matériaux custom IR (`render/custom_materials.json` pointant vers des `.dds` BaseColor + optionnel Normal/ORM) et générer les `Texture2D` + `MIC` via `Dr2Materials.TextureFromFile` / `Dr2Materials.Mic`.
   - Vérifier les budgets (`max_mesh_triangles` dans `builder/config/visuals.toml`, total triangles < 3 M, export cellule < 2 GiB).

---

### Étape 3 — Contrôle manuel ciblé (overrides dans `<stage>.toml`)

- Sur le modèle de `[planting]`, permettre des surcharges légères par coordonnées :
  - remplacer un bâtiment précis par un `.glb` donné de la bibliothèque (`at`, `model`, `heading`, `scale`),
  - supprimer un faux positif de détection bâtiment/arbre.

---

## 3. Première action recommandée à l’ouverture sur PC Windows

1. Vérifier que le projet et les tests tournent (`uv run pytest`).
2. Lancer une inspection des assets foliage/hedges présents dans l’installation ACR locale (via `builder/` / `acr-ref`) pour dresser l’inventaire exact des haies et feuillus disponibles dans le jeu.
3. Implémenter l’**Étape 1** (BD TOPO → essences d’arbres + palette `bocage` + haies), puis valider en jeu sur une courte spéciale normande avant d’enchaîner sur l’**Étape 2**.
