using System.Numerics;
using System.Text.Json.Nodes;
using CUE4Parse.FileProvider;

namespace AcrRef;

internal static partial class Visuals
{
    /// fork extension (RoadEdges): the ground's sections, each with the texture it is drawn in and its repeat (native ground:
    /// the classes' variants and the ground looks; without it only the sections).
    static List<RoadEdges.Ground> EdgeGrounds(Options opt, ProcMesh.Section terrain, Dictionary<string, GroundLooks.Lining> looks,
                                              SortedDictionary<(string cls, int variant), ProcMesh.Section>? parts)
    {
        var linings = GroundLooks.Used(looks);
        if (parts is null) return [new("terrain", terrain, null, 0), .. linings.Select(l => new RoadEdges.Ground(l.Name, l.Section, null, 0))];
        var ng = NativeGround.Load(opt.NativeGround!);
        // the default class first: what a ground without a usable texture falls back to
        return [.. parts.OrderBy(p => p.Key.cls != ng.Default).Select(p => new RoadEdges.Ground($"{p.Key.cls}_{p.Key.variant}", p.Value,
                        ng.Classes[p.Key.cls].Material is null ? ng.Classes[p.Key.cls].Look(p.Key.variant) : null, ng.Repeat(ng.Classes[p.Key.cls]))),
                .. linings.Where(l => !l.Name.StartsWith(NativeGround.LiningPrefix)).Select(l => new RoadEdges.Ground(l.Name, l.Section, l.Texture, l.TileM))];
    }

    /// fork extension (RoadEdges): the material of a look's stones (or its own road's) worn into the ground beside them, by the strip's name.
    /// Null without the native ground, or where either texture lacks the game's _L and _N maps.
    /// When ground_blend is enabled and a non-road verge blends stones/dirt into a mixed ground class, uses GroundMic
    /// (M_ServiceParkTerrain — the exact same shader as terrain:native_mixed_*) instead of EdgeMic (M_AsphaltMaster_Adv)
    /// so dry, wet, rain and snow lighting match the adjacent bank bit-for-bit with zero seam.
    static RoadEdges.Mic EdgeMics(Options opt, Dr2Materials? dr2, Func<DefaultFileProvider>? openGame,
                                  Dictionary<string, double>? groundVergeTiles = null)
    {
        var maps = new Dictionary<string, NativeGround.ReliefMaps?>();
        var ng = opt.NativeGround is not null ? NativeGround.Load(opt.NativeGround) : null;
        return (name, stones, ground) =>
        {
            if (opt.NativeGround is null || dr2 is null || openGame is null || ground.Texture is null) return null;
            var missing = new[] { stones.Road is null ? stones.Texture : ground.Texture, ground.Texture }.Distinct().Where(t => !maps.ContainsKey(t)).ToList();
            if (missing.Count > 0)
            {
                var why = new JsonObject();
                using var game = openGame();
                foreach (var (t, m) in NativeGround.FindReliefMaps(missing, game, why)) maps[t] = m;
                foreach (var (t, w) in why) Console.WriteLine($"visuals: road edges: {name}: {t} not usable: {w}");
            }
            if (stones.Road is not null) return maps[ground.Texture] is { } g ? Graded(opt, dr2, dr2.EdgeRoadMic(name, stones.Road, stones.Blend!, stones.Gain, new(ground.Texture, g, ground.TileM)), stones, ground) : null;   // Graded: Visuals.NativeGroundBlend.cs
            if (maps[stones.Texture] is not { } a || maps[ground.Texture] is not { } b) return null;
            if (groundVergeTiles is not null && ng?.Blend is { } blend
                && ng.Classes.Values.Any(c => c.Mixed is { } m && m[0] == ground.Texture && ground.Name == c.Name + "_0"))
            {
                var gLook = blend.Of(ground.Texture, ground.TileM);
                var gLayer = new Dr2Materials.GroundLayer(ground.Texture, b, gLook.TileM * ng.TileScale, gLook);
                Dr2Materials.GroundLayer? sLayer = null;
                if (stones.Texture != ground.Texture)
                {
                    float[] sTint = stones.Tint is { Length: >= 3 } t ? [t[0] * 2f, t[1] * 2f, t[2] * 2f] : [1f, 1f, 1f];
                    sLayer = new Dr2Materials.GroundLayer(stones.Texture, a, stones.TileM, new(stones.TileM, 1f, sTint, 0.1f, 1f, null));
                }
                // Channel R (Material1) = ground grass; Channel B (Material3, non-grass, WetnessPorosity=0.5) = stones/dirt
                var path = dr2.GroundMic(name, [gLayer, null, sLayer, null]);
                groundVergeTiles[path] = gLayer.TileM;
                return path;
            }
            return Graded(opt, dr2, dr2.EdgeMic(name, new(stones.Texture, a, stones.TileM, stones.Tint), new(ground.Texture, b, ground.TileM)), stones, ground);
        };
    }

    /// Converts verge strips backed by GroundMic (M_ServiceParkTerrain) from EdgeMic's UV0 mask layout to GroundMic's
    /// vertex-colour blend layout (R = 255 ground, B = dirt/stones fading to mix[0] well before the outer border) with
    /// the exact same world-X tangents and box UVs as terrain:native_mixed_*.
    static void ApplyGroundVerge(IEnumerable<RoadEdges.Strip> strips, Dictionary<string, double> groundVergeTiles, Dr2Materials? dr2)
    {
        if (dr2 is null || groundVergeTiles.Count == 0) return;
        var mix = dr2.GroundMix;
        foreach (var strip in strips)
        {
            if (!groundVergeTiles.TryGetValue(strip.Material, out double tileM)) continue;
            var s = strip.Section;
            s.Colors.Clear();
            s.Colors.Capacity = s.Pos.Count;
            for (int v = 0; v < s.Pos.Count; v++)
            {
                // RoadEdges.Draw encodes signed edge distance (+ wander) in Uv[v].X:
                // <= 0.16 at inner edge (+5 cm, all dirt/stones), 0.20 at wandering rim, >= 0.34 well inside (+48..+70 cm, 100% ground)
                float u = v < s.Uv.Count ? s.Uv[v].X : 1f;
                float dirt = Math.Clamp((0.34f - u) / (0.34f - 0.16f), 0f, 1f);
                uint raw = 0x00FF0000u | (uint)MathF.Round(dirt * 255f);   // BGRA: R=255, G=0, B=dirt, A=0
                s.Colors.Add(Range(raw, mix));
            }
            s.Uv1.Clear(); s.Uv2.Clear(); s.Uv3.Clear();
            BoxUv(s, (float)(tileM * 100));
            s.Tan.Clear();
            s.Tan.Capacity = s.Nrm.Count;
            foreach (var n in s.Nrm) s.Tan.Add(Vector3.UnitX - n * n.X is var x && x.LengthSquared() > 1e-6f ? Vector3.Normalize(x) : Vector3.Zero);
        }
    }
}
