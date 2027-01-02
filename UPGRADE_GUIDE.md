# Guide de montée de version — Fork Normandie (`ACRMapGenerator-Seb`)

Ce guide décrit l'organisation Git du fork et la procédure rapide pour intégrer chaque nouvelle version officielle d'[icq4ever/ACRMapGenerator](https://github.com/icq4ever/ACRMapGenerator) (`upstream`).

---

## 1. Convention des branches et tags

| Référence | Rôle | Règle d'or |
|---|---|---|
| `main` | Miroir **pur** d'`upstream/main` (aucun commit perso) | Toujours synchronisé en fast-forward avec `upstream/main` |
| `normandie` | Branche active unique du fork Normandie (basée sur `main`) | Tous les développements perso se font ici, par commits atomiques |
| `vX.Y.Z-normandie.N` | Tags annotés de release du fork (ex. `v0.15.3-normandie.1`) | Marque chaque jalon stable testé en jeu |
| `archive/normandie-X.Y` | Archive d'une ancienne base avant rebase majeur | Lecture seule (sauvegarde) |

---

## 2. Architecture isolée (anti-conflits)

Pour réduire au maximum les conflits lors des `git rebase`, le code propre au fork est isolé dans des fichiers autonomes qui ne sont jamais modifiés par upstream :

- **Documentation** : `CHANGELOG_NORMANDIE.md`, `PLAN_NORMANDIE.md`, `UPGRADE_GUIDE.md` (`CHANGELOG.md` upstream reste intact).
- **Interface Web & Vue 3D** :
  - `gui/web/normandie.css` (`style.css` upstream reste à **0 ligne de diff**).
  - `gui/web/sculpt3d.js` (sculpteur 3D complet — `viewer3d.js` ne garde que ~25 lignes d'accroches).
  - `gui/web/normandie_terrain.js` (`terrain.sp`, `terrain.edits`, `terrain.sculpt3d`, `terrain.roadLines`, `terrain.roadFeel`, `terrain.buildingCard`).
  - `gui/web/locales/{en,fr}/normandie.json` (`map.json` et `props.json` upstream restent à **0 ligne de diff**).
- **Backend Python** : `core/road_feel.py`, `core/terrain_edits.py`, `export/building_library.py`, `export/normandy_starter.py`, `export/road_surface_feel.py`, `export/sculpt.py`, `export/terrain_edits.py`, `builds/sculpt_tools.py`, `sources/buildings/*`, `assets/buildings/normandie/*`, `assets/vehicles/vsav_*.png`, `tests/test_buildings_normandie.py`.
- **Builder C#** : `builder/tools/acr-ref/Visuals.CustomMaterials.cs`.

> **Bonnes pratiques pour tes futurs développements** :
> - Fais **1 commit atomique par fonctionnalité** sur `normandie` (facile à sauter via `git rebase --skip` si upstream l'intègre plus tard).
> - Garde `git config rerere.enabled true` activé (déjà configuré sur ce dépôt) : Git mémorise automatiquement la résolution des conflits récurrents.

---

## 3. Procédure de mise à jour vers une nouvelle release `vX.Y.Z`

### Étape 1 — Récupérer upstream et mesurer le chevauchement

```powershell
git fetch upstream --tags

# Voir les fichiers modifiés par la nouvelle version officielle
git diff --name-only main..vX.Y.Z

# Voir uniquement les fichiers qui touchent à la fois upstream ET le fork (zones de conflit potentielles)
$up   = git diff --name-only main..vX.Y.Z
$fork = git diff --name-only main..normandie
Compare-Object $up $fork -IncludeEqual -ExcludeDifferent
```

### Étape 2 — Sauvegarder et rebaser `normandie` sur `vX.Y.Z`

```powershell
# Sauvegarde de sécurité avant rebase
git branch -f archive/normandie-prev normandie

# Mettre à jour main sur la nouvelle release officielle
git branch -f main vX.Y.Z

# Rebaser la branche normandie sur main (vX.Y.Z)
git checkout normandie
git rebase main
```

- Si un commit de correctif upstream (ex. `safe_html.js`) a été corrigé dans la nouvelle release, Git le saute automatiquement ou tu peux faire `git rebase --skip`.
- Si une grosse fonctionnalité upstream remplace un commit perso, fais `git rebase --skip` sur ce commit.

### Étape 3 — Mettre à jour les dépendances & recompiler `acr-ref`

```powershell
# Synchroniser les dépendances Python (avec les extras GUI !)
uv sync --all-extras

# Recompiler et publier acr-ref.exe
dotnet publish builder/tools/acr-ref/AcrRef.csproj -c Release -r win-x64 --self-contained false -o "$env:USERPROFILE\Documents\ACR MAP GENERATOR\bin\acr-ref"
```

### Étape 4 — Valider avant de pousser

```powershell
# 1. Lint Python + syntaxe JS
.venv\Scripts\ruff.exe check src tests
foreach ($f in @('i18n.js','terrain.js','normandie_terrain.js','viewer3d.js','sculpt3d.js','safe_html.js','rally.js','rally_kinds.js','view.js','boxes.js')) { node --check "src/acr_map_generator/gui/web/$f" }

# 2. Selftest C#
& "$env:USERPROFILE\Documents\ACR MAP GENERATOR\bin\acr-ref\acr-ref.exe" stage-selftest `
  --legacy "$env:USERPROFILE\Documents\ACR MAP GENERATOR\acr\additive\legacy" `
  --usmap "$env:USERPROFILE\Documents\ACR MAP GENERATOR\mappings\26756580.usmap" `
  --visuals "builder\config\visuals.toml"

# 3. Tests Python essentiels
.venv\Scripts\pytest.exe -q tests/test_buildings_normandie.py tests/test_i18n.py tests/test_page_loads.py tests/test_page_safety.py tests/test_pipeline_code.py tests/test_rally.py tests/test_roadside.py tests/test_scenery.py tests/test_ground_look.py tests/test_stage.py
```

### Étape 5 — Tagger et pousser sur GitHub (`origin`)

```powershell
git tag -a vX.Y.Z-normandie.1 -m "Fork Normandie basé sur ACRMapGenerator vX.Y.Z"
git push origin main
git push --force-with-lease origin normandie
git push origin vX.Y.Z-normandie.1
```
