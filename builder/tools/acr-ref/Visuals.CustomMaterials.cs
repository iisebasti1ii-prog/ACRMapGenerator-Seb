using System.Text.Json.Nodes;

namespace AcrRef;

/// fork extension (IR stages): custom PBR materials for render/objects.glb primitives (e.g. Normandy .glb buildings),
/// listed in render/custom_materials.json: each material name maps to {base_color, orm?, normal?} (paths in the Stage
/// IR folder, or /Game/... paths for orm/normal) or {game_material, material_class?}. Cooked through Dr2Materials.Mic.
internal static partial class Visuals
{
    static string CustomMaterialsPath(StageBuild.Ir ir) => Path.Combine(ir.Dir, "render", "custom_materials.json");

    static bool HasCustomMaterials(StageBuild.Ir ir) => File.Exists(CustomMaterialsPath(ir));

    static Dictionary<string, JsonObject>? LoadCustomMaterials(StageBuild.Ir ir, Options opt)
    {
        if (!opt.Textured || opt.Dr2) return null;
        var path = CustomMaterialsPath(ir);
        if (!File.Exists(path)) return null;
        var node = JsonNode.Parse(File.ReadAllText(path))?.AsObject();
        if (node is null || node.Count == 0) return null;
        var outMap = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        foreach (var (k, v) in node)
            if (v is JsonObject o) outMap[k] = o;
        return outMap.Count > 0 ? outMap : null;
    }

    static string? ResolveCustomTex(StageBuild.Ir ir, Dr2Materials dr2, JsonObject spec, string key, string texName, bool linear)
    {
        if (spec[key] is not JsonValue v) return null;
        var rel = v.GetValue<string>();
        if (string.IsNullOrWhiteSpace(rel)) return null;
        if (rel.StartsWith("/Game/", StringComparison.Ordinal)) return rel;
        var file = Path.Combine(ir.Dir, rel.Replace('/', Path.DirectorySeparatorChar));
        return File.Exists(file) ? dr2.TextureFromFile(file, texName, linear) : null;
    }

    /// Cook any custom vehicle livery entries (`vehicle_livery` in custom_materials.json) into real UE MaterialInstanceConstant
    /// packages cloned from `ambulance_mic_template`, returning ("custom:<name>" -> cookedPath, cookedPath -> vanillaTemplate).
    static (Dictionary<string, string>? slotMap, Dictionary<string, string>? tplMap) CookVehicleLiveries(
        StageBuild.Ir ir, Dictionary<string, JsonObject>? customMats, Dr2Materials? dr2, Toml cfg)
    {
        if (customMats is null || dr2 is null) return (null, null);
        Dictionary<string, string>? slotMap = null;
        Dictionary<string, string>? tplMap = null;
        foreach (var (name, spec) in customMats)
        {
            if (spec["vehicle_livery"] is not JsonValue lv || string.IsNullOrWhiteSpace(lv.GetValue<string>()))
                continue;
            var clean = "veh_" + name;
            var m01 = ResolveCustomTex(ir, dr2, spec, "mask_01", clean + "_id01", linear: true);
            var m02 = ResolveCustomTex(ir, dr2, spec, "mask_02", clean + "_id02", linear: true);
            if (m01 is null || m02 is null) continue;
            var colors = new Dictionary<string, float[]>(StringComparer.Ordinal);
            if (spec["colors"] is JsonObject colObj)
            {
                foreach (var (pk, pv) in colObj)
                {
                    if (pv is JsonArray arr && arr.Count >= 4)
                        colors[pk] = [arr[0]!.GetValue<float>(), arr[1]!.GetValue<float>(), arr[2]!.GetValue<float>(), arr[3]!.GetValue<float>()];
                }
            }
            var cookedPath = dr2.VehicleLiveryMic(clean, m01, m02, colors);
            slotMap ??= new Dictionary<string, string>(StringComparer.Ordinal);
            tplMap ??= new Dictionary<string, string>(StringComparer.Ordinal);
            slotMap["custom:" + name] = cookedPath;
            tplMap[cookedPath] = cfg.Str("dr2_textures", "ambulance_mic_template");
        }
        return (slotMap, tplMap);
    }

    static void AddCustomMaterialSections(
        StageBuild.Ir ir, Dictionary<string, JsonObject>? customMats, Dictionary<string, ProcMesh.Section> objSecs,
        List<ProcMesh.Section> sections, List<int> mats, JsonArray sectionNames, Dr2Materials? dr2,
        Func<string, string, int> matPath, int flat, JsonObject objRep)
    {
        if (customMats is null) return;
        int nDrawn = 0, nTris = 0;
        foreach (var (key, s) in objSecs.Where(kv => kv.Key.StartsWith(VisualObjects.CustomPrefix) && kv.Value.Idx.Count > 0).OrderBy(kv => kv.Key))
        {
            var matName = key[VisualObjects.CustomPrefix.Length..];
            sections.Add(s); sectionNames.Add($"objects:{key}");
            nDrawn++; nTris += s.Idx.Count / 3;
            if (!customMats.TryGetValue(matName, out var spec))
            {
                mats.Add(flat);
                continue;
            }
            if (spec["game_material"] is JsonValue gmv && gmv.GetValue<string>() is { Length: > 0 } gmPath)
            {
                var gmCls = spec["material_class"] is JsonValue cv ? cv.GetValue<string>() : "MaterialInstanceConstant";
                mats.Add(matPath(gmPath, gmCls));
                continue;
            }
            if (dr2 is null)
            {
                mats.Add(flat);
                continue;
            }
            var clean = "custom_" + matName;
            var bc = ResolveCustomTex(ir, dr2, spec, "base_color", clean + "_bc", linear: false);
            if (bc is null)
            {
                mats.Add(flat);
                continue;
            }
            var orm = ResolveCustomTex(ir, dr2, spec, "orm", clean + "_orm", linear: true);
            var nrm = ResolveCustomTex(ir, dr2, spec, "normal", clean + "_nrm", linear: true);
            mats.Add(matPath(dr2.Mic(clean, bc, orm, nrm), "MaterialInstanceConstant"));
        }
        if (nDrawn > 0)
            objRep["custom_materials"] = $"{nDrawn} material section(s), {nTris} triangles";
    }
}
