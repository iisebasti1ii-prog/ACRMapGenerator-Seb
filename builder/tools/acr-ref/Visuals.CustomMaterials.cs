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
