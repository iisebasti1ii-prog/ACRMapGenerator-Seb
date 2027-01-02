"""Procedural roadside: ditches, guardrails and retaining walls placed by rules on the terrain beside the road.

Plausible, not surveyed. No open data maps ditches or guardrails (docs/data-sources.md), so the rules read the LiDAR
terrain model across the road at every centreline sample (2 m), on each side, from the road edge outward:

- **ditch** (cuneta) on the cut side: the ground 2-5 m beyond the edge stands CUT_RISE m or more above the edge. The
  verge becomes a shallow rounded trough (export/terrain_mesh.py VergeProfile: cosine curves from the edge down to the
  bottom and up to the terrain), faded in and out over DITCH_TAPER m at the ends of a run (a deeper ditch already in
  the terrain stays). Its size follows the real terrain: about ditch_depth_m deep, more where the cut beside it rises
  higher or the road is steeper (more water to carry: DITCH_SIZE_*), wandering a little, its bottom further out the
  deeper it is (DITCH_OM). A placed run can set its own depth. The ditch is lined (ditch_finish, or the run's own
  finish: concrete, gravel or earth, unlined): its verge triangles get their own ground material (verge_look), which the builder
  draws with that texture (a gravel one beside a dirt road in that road's soil). A concrete lining drives as concrete (hard
  and smooth: ditch_concrete_hard), a gravel one as the verge. Its outer lip is held low in front of a low bank, and of any cut beside tarmac (Plan.lip_hold).
- **guardrail** where the ground falls guardrail_drop_m or more within DROP_REACH m of the edge; on the outside of a
  tight bend (radius under guardrail_bend_radius_m) where it falls guardrail_bend_drop_m; above the sea
  (guardrail_sea: the ground SEA_OFFSETS out at SEA_LEVEL or lower, the road SEA_ROAD_ABOVE higher, falling
  SEA_MIN_DROP within DROP_REACH); and over bridges (both sides). The verge there becomes a level shoulder (fading
  out over SHOULDER_TAPER m beyond the run), and a W-beam on posts stands GUARD_OFFSET m beyond the edge. At both
  ends the beam slopes down into the ground over GUARD_RAMP m (a sloped end, abatimiento).
- **parapet** (pretil): a low stone wall instead of the guardrail above the sea (parapets on), PARAPET_HEIGHT above
  the road, its face PARAPET_FOOT m beyond the edge on the same level shoulder, reaching down to the ground behind.
- **retaining wall** at the foot of a cut steeper than wall_min_slope_deg right next to the road, its face at the
  verge's outer edge (behind the ditch), as high as the slope behind it rises (WALL_*). Its top is one even line
  along the run (wall_top): at least WALL_TOP_MIN above the road, also where the wall stands lower than the road.
- **rockface**: such a cut that is bare rock (the scenery step's rock_lookup at its foot, or steeper than
  rockface_min_slope_deg) gets no masonry but the game's own boulders (ROCKS) side by side along its foot, about as
  high as the wall would be, each turned at random, with a box collider a little inside it.

Runs are cleaned along the road (short gaps closed, short pieces dropped) and nothing is placed where a side road
leaves. Guardrails, parapets, walls and rockfaces go into the Stage IR as `objects` in the builder's object format (templates + instances,
box colliders, render prototypes in render/objects.glb), the same path DR2 objects take; ditches only change the
ground. The guardrail template names the game's own guardrail mesh and material (acr_render), which the builder draws
instead of the home-made mesh when it can read the game. Small variations (the ditches' depth and width) come from a
generator seeded by the stage, so a rebuild gives the same result.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d, median_filter, uniform_filter1d
from scipy.spatial import Delaunay, cKDTree

from ..core.curve import arc_length, left_normals, resample
from . import concrete_blocks
from .building_library import CustomMaterialBank, sidewalk_materials
from .game_assets import GameMesh
from .gltf import TexturedMesh
from .ir_objects import box, collider, game_mesh, quads, quat, template, unique_ids, yaw_quat
from .terrain_mesh import (
    CS2_DROP,
    CS2_WIDTH,
    CURB_BEVEL,
    CURB_BEVEL_A2,
    CURB_WIDTH,
    DITCH_RISE,
    GRADE_REACH,
    GRADE_SLOPE,
    LIP_FULL,
    LIP_NONE,
    SIDEWALK_OUT,
    SIDEWALK_OUT_CS2,
    VERGE,
    VERGE_MID,
    VergeProfile,
)

STEP = 2.0  # m between the samples the rules read (the centreline's spacing)
OFFSETS = np.arange(0.5, 8.01, 0.5)  # m beyond the road edge where the terrain is read
CUT_RISE = 0.5  # m: ground this far above the edge, 2-5 m out (median), is a cut: ditch side
CUT_BAND = (2.0, 5.0)
DROP_REACH = 6.0  # m beyond the edge where a drop counts
DROP_BAND = (1.0, DROP_REACH)
WALL_FOOT = VERGE  # m beyond the edge: the wall's face (the verge's outer row)
WALL_SLOPE_RUN = 1.5  # m beyond the foot over which the cut's slope is measured
WALL_MIN_RISE = 1.2  # m the cut must rise over that run as well
WALL_BACK = 1.0  # m behind the face where the wall's top meets the slope
WALL_TOP_EXTRA = 0.3  # m the wall stands above the slope there
WALL_HEIGHT = (0.8, 3.0)  # m, clipped
WALL_SINK = 0.3  # m the wall reaches below its foot (no gap on uneven ground)
WALL_THICK = 0.6  # m
WALL_SEG = 2.0  # m per wall piece
WALL_TOP_SMOOTH = 12.0  # m along the road over which a wall's top line is evened out
WALL_TOP_MIN = 0.6  # m: a wall's top at least this far above the road's edge (one whose foot is lower too)
WALL_SHOW = 0.3  # m: ... and at least this far above the ground at its face
GUARD_OFFSET = VERGE_MID  # m beyond the edge: the guardrail's post line (on the level shoulder)
SHOULDER_DZ = -0.03  # m: the shoulder under a guardrail, relative to the edge
GUARD_SEG = 4.0  # m per guardrail piece (post spacing); shorter in bends (MAX_SAG)
FINE = 0.5  # m between the points a run's pieces are cut from
MAX_SAG = 0.04  # m a straight piece may stray from the curved line it follows
WALL_FOOT_SMOOTH = 9  # points (FINE apart) of running median on a wall's foot height
GUARD_BRIDGE_EXTEND = 6.0  # m of guardrail beyond each end of a bridge
GUARD_END_EXTEND = 4.0  # m a guardrail run is lengthened at each end (its approach)
JUNCTION_GAP = 8.0  # m: nothing within this of a side road (measured from its points beyond the road edge)
DEPTH_VARIATION = 0.12  # ditch depth +-12 %, wandering over ~20 m and ~7 m
OM_VARIATION = 0.08  # m the ditch bottom wanders around its offset (steeper or gentler sides)
DITCH_OM = 0.75  # m beyond the edge: the bottom of a ditch DITCH_REF_DEPTH deep (gentle sides: about 15 degrees)
DITCH_REF_DEPTH = 0.12  # m; a deeper ditch has its bottom further out (by the square root of the depth ratio) ...
DITCH_OM_RANGE = (0.5, 1.0)  # m ... within this, leaving the outer side at least 0.5 m to climb to the terrain
# (m the ground 2-5 m beyond the edge stands above it, size factor): a higher cut sheds more water into the ditch
DITCH_SIZE_CUT = ((0.5, 1.5, 3.5), (0.8, 1.0, 1.3))
DITCH_SIZE_GRADE = ((0.02, 0.10), (1.0, 1.15))  # (road grade, factor): water runs faster down a steep road
DITCH_SIZE_SMOOTH = 20.0  # m along the road over which the size is evened out
DITCH_FINISHES = (
    "concrete",
    "gravel",
    "earth",
)  # linings; the terrain mesh material of a lined ditch is ditch_<finish>
NOISE_KNOTS = ((20.0, 0.6), (7.0, 0.4))  # (m between random knots, weight): the wandering
DITCH_TAPER = 6.0  # m over which a ditch fades in and out at the ends of its run
SHOULDER_TAPER = 6.0  # m beyond a guardrail run over which its level shoulder fades out
# The start's marshals stand beside the road from where the car starts, about 116 m before the start line, to 4 m past
# the line (the builder's Marshals.cs), at most 0.9 m beyond the edge: level ground there, no ditch
START_AREA = (120.0, 8.0)  # m before and after the start line
START_OM = 1.0  # m beyond the edge the ground is level there (then up or down to the terrain at VERGE)
GUARD_RAMP = 8.0  # m of sloped end at each end of a guardrail run (at most a third of the run)
GUARD_RAMP_DROP = 0.8  # m the beam's base sinks over the ramp: its top (0.75 m) ends in the ground
# (close gaps shorter than, drop runs shorter than) in metres along the road
CLEAN = {
    "ditch": (6.0, 10.0),
    "guardrail": (12.0, 16.0),
    "wall": (6.0, 8.0),
    "parapet": (12.0, 16.0),
    "rockface": (6.0, 8.0),
}
BEND_SMOOTH = 20.0  # m along the road over which its curvature is evened out (the bend rule)
SEA_OFFSETS = np.arange(8.0, 40.01, 4.0)  # m beyond the edge where the sea is looked for (no data there: not sea)
SEA_LEVEL = 1.0  # m above sea level (the terrain model's heights) or lower: the sea, or its shore
SEA_ROAD_ABOVE = 3.0  # m above sea level: the road's edge at least this high
SEA_MIN_DROP = 1.0  # m the ground must also fall within DROP_REACH of the edge
PARAPET_FOOT = 0.5  # m beyond the edge: the parapet's face (on the level shoulder)
PARAPET_HEIGHT = 0.8  # m: its top above the road's edge
PARAPET_THICK = 0.45  # m
PARAPET_SEG = 2.0  # m per parapet piece
PARAPET_SINK = 0.3  # m below the lowest ground under it
PARAPET_TALL = 4.0  # m from its top to its base at most (a cliff below it: the rest is the cliff)
ROCK_PROBE = (0.5, 1.5, 2.5)  # m beyond a wall's foot where bare rock is looked for
ROCK_SCALE = (1.5, 4.0)  # a boulder's scale (its mesh at its own size times this)
ROCK_MAX_PLAN = 5.0  # m: a boulder's plan size at most
ROCK_SINK = 0.25  # of a boulder's height in the ground
ROCK_STEP = 0.7  # the next boulder this much of the last one's length along (they overlap)
ROCK_COLLIDER = 0.85  # the collider's size, of the boulder's bounding box
STRIP_VARIATION = 0.2  # the edge strip's width +-20 %, wandering (NOISE_KNOTS)
STRIP_MAX = 0.48  # m: the strip at most this wide (narrower than the verge's middle row less terrain_mesh.STRIP_ROOM)
SIDES = {"left": 1.0, "right": -1.0}


def _half_widths(hw) -> dict[str, np.ndarray]:
    """Each side's half width per sample (m from the line to that side's edge): hw is (left, right), as the road's
    edges are measured or drawn on each side on its own (process/centreline.stage_edges), or one array for both."""
    if isinstance(hw, tuple):
        return {"left": np.asarray(hw[0], dtype=float), "right": np.asarray(hw[1], dtype=float)}
    a = np.asarray(hw, dtype=float)
    return {"left": a, "right": a}


GUARD_TEMPLATE, WALL_TEMPLATE, PARAPET_TEMPLATE = "acrmg_guardrail", "acrmg_retaining_wall", "acrmg_parapet"
ROCK_TEMPLATE = "acrmg_rockface_"  # + the boulder's name
# The game's big boulders (Props/Nature): name -> (package, extent along the mesh's x and its y, bottom and top, the
# centre of its plan in its frame (x, y); m, from the LOD0 bounds (acr-ref export); LOD0 triangles). Origin at the
# foot, z up, bottoms a little below it.
ROCKS = {
    "ForestBoulderVecsch2qx": ("/Game/Props/Nature/ForestBoulderVecsch2qx/SM_ForestBoulderVecsch2qx",
                               1.217, 0.914, -0.065, 0.685, 0.014, 0.052, 776),
    "ForestBoulderWe2rbgvaw": ("/Game/Props/Nature/ForestBoulderWe2rbgvaw/SM_ForestBoulderWe2rbgvaw",
                               1.349, 1.434, -0.069, 1.068, -0.014, -0.079, 2092),
    "ForestBoulderWfstchwaw": ("/Game/Props/Nature/ForestBoulderWfstchwaw/SM_ForestBoulderWfstchwaw",
                               2.416, 2.148, -0.208, 1.449, 0.063, 0.036, 1342),
    "ForestBoulderWgosajs": ("/Game/Props/Nature/ForestBoulderWgosajs/SM_ForestBoulderWgosajs",
                             1.281, 0.936, -0.065, 0.840, 0.001, 0.042, 1610),
    "ForestBoulderWgprbiq": ("/Game/Props/Nature/ForestBoulderWgprbiq/SM_ForestBoulderWgprbiq",
                             0.999, 0.759, -0.100, 0.530, -0.001, 0.012, 564),
    "ForestBoulderWgprbjf": ("/Game/Props/Nature/ForestBoulderWgprbjf/SM_ForestBoulderWgprbjf",
                             0.816, 0.797, -0.069, 0.583, -0.001, -0.002, 622),
}  # fmt: skip
ROCKS = {n: GameMesh(*v) for n, v in ROCKS.items()}
# The game's own guardrail (builder: acr_render): a 4 m piece, posts at 2 and 4 m, the W-beam (0.43-0.73 m high) on the
# +z side in its frame. Turned half round about y and moved 4 m along: posts at 0 and 2 m on the post line (z = 0) and
# the beam towards the road (-z), as our own mesh; consecutive pieces share no post.
GUARD_GAME = {
    "mesh": "/Game/Props/Guardrails/MetalGuardrailA/SM_MetalGuardrailASimpleCenter",
    "material": "/Game/Props/Guardrails/MetalGuardrailA/MI_MetalGuardrailA",
    "transform": {"position": [4.0, 0.0, -0.25], "rotation": [0.0, 1.0, 0.0, 0.0], "scale": None, "matrix": None},
}
GUARD_WALL, WALL_WALL = "PM_WallMetalGuardrail", "PM_WallRock"  # ACR wall materials (registered)
BLOCK_WALL = "PM_WallConcrete"


@dataclass(frozen=True)
class LineProp:
    """A line of the game's own pieces along the road, placed by hand only (no rule places it): the mesh repeated
    every `seg` m, standing on the ground `offset` m beyond the edge, a box collider `height` x `thick` (template
    frame: x along the line from 0 to seg, y up, z across)."""

    mesh: str  # the game's StaticMesh package (acr-ref mesh-uv: its bounds)
    shift: float  # m added along its x so the piece runs from 0 to seg (the mesh's own x0, negated)
    seg: float  # m per piece
    offset: float  # m beyond the edge: the line it stands on
    height: float  # m: the collider's
    thick: float  # m: the collider's, across
    sink: float  # m into the ground (its foot below the ground there)
    shape_class: str
    wall: str = GUARD_WALL  # the collider's ACR wall material
    feet: float = 0.0  # m to either side of its line: its feet, on the ground both (0: posts in the ground)
    post: str | None = None  # the game's StaticMesh of a post standing at each piece's ends (its own template), or none
    post_height: float = 0.0  # m: the post's collider
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # template-frame turn of the game's mesh
    decor: bool = False  # drawn and driven through (no collider, e.g. a hedge)


# Measured with acr-ref mesh-uv: the Alsace wire fence module is 2.0 m (x 0..2, a dark green post at x 0, hexagonal
# wire netting, 1.7 m high); Livigno's wooden fence a piece every 3.0 m (a post at x 0, two rough log rails to x 3.23
# that run into the next post, 1.2 m high, the post 0.25 m into the ground; pieces are cut FINE apart); the service park's crowd barrier 2.1 m (x -1.1..1.0,
# feet +-0.3 m, 1.1 m high), a piece every 2.0 m so they meet. The barbed wire net (Saverne's field fence, the only
# place the game has it): a 4.03 m panel (x -0.07..3.96, square netting 0.32..1.1 m and one barbed strand on top,
# 1.22 m) with a 0.98 m squared wooden post (base at 0) at each end, the post and the panel's origin on the same
# ground point as there (no shift: the panel reaches 7 cm behind its post), a piece every 4.0 m. Beyond the verge: they stand on the ground, not on the shoulder.
LINE_PROPS = {
    "wire_fence": LineProp(
        "/Game/Props/AlsaceProps/FenceModularA/SM_FenceModularPole2Module2m1", 0.0, 2.0, VERGE + 0.3, 1.7, 0.1, 0.05,
        "sArmco",
    ),
    "wooden_fence": LineProp(
        "/Game/Props/LivignoProps/ItaLivModualarFencingD/SM_ItaLivModualarFencingD1", 0.0, 3.0, VERGE + 0.3, 1.2, 0.3,
        0.0, "sLogWood", "PM_WallWoodTreeTrunks",
    ),
    "crowd_barrier_line": LineProp(
        "/Game/Props/ServicePark/CrowdBarrier1/SM_CrowdBarrier", 1.05, 2.0, VERGE, 1.1, 0.6, 0.0, "sArmco", feet=0.3
    ),
    "barbed_net": LineProp(
        "/Game/Props/Fences/SmallFencesA/SM_SmallFencesSquareNet", 0.0, 4.0, VERGE + 0.3, 1.22, 0.1, 0.0, "sArmco",
        post="/Game/Props/Fences/SmallFencesA/SM_SM_SmallFencesWoodSqPole", post_height=0.98,
    ),
}  # fmt: skip
# Organic bocage hedgerow ([roadside] hedge): overlapping native bushes instead of trimmed SM_Hedge boxes
SIDEWALK_KIND = "sidewalk"
SIDEWALK_TEMPLATE = "acrmg_sidewalk_"
SIDEWALK_HEIGHT = 0.14  # m above road edge / gutter fil d'eau: T2 curb vue (14 cm)
SIDEWALK_HEIGHT_A2 = 0.06  # m above road edge / gutter fil d'eau: A2 mountable curb chamfer (6 cm)
SIDEWALK_CURB_W = CURB_WIDTH  # m: 15 cm NF P 98-302 T2/A2 curb width
SIDEWALK_TAPER = 2.0  # m: short drop-curb ramp ("bateau") at both ends of a sidewalk run
HEDGE_KIND = "hedge"
HEDGE_TEMPLATE = "acrmg_hedge_"
HEDGE_OFFSET = VERGE + 0.5
HEDGE_STEP = 2.2
HEDGE_SINK = 0.25
HEDGE_BUSHES: dict[str, tuple[str, float, float]] = {
    # name -> (UE mesh path, native height m, half-radius m)
    "Silverbirch04": ("/Game/Foliage/Trees/Silverbirch/SM_Silverbirch04", 4.1, 2.8),
    "SilverbirchWales07": ("/Game/Foliage/Trees/SilverbirchWales/SM_SilverbirchWales07", 1.7, 0.8),
    "SilverbirchWales08": ("/Game/Foliage/Trees/SilverbirchWales/SM_SilverbirchWales08", 2.8, 1.1),
    "Boxthorn01": ("/Game/Foliage/Trees/Boxthorn/SM_Boxthorn01", 3.5, 2.0),
}
POST_TEMPLATE = "_post"  # LINE_TEMPLATE + kind + this: a line prop's post
POST_SIZE = 0.12  # m: a post's collider, square
# m: a piece goes lower than the ground at its middle by this much at most, so that its lower foot is on the ground
FEET_DROP = 0.3
LINE_TEMPLATE = "acrmg_line_"  # + the kind
# the rally day's tape along the road, by hand only: its line here, its poles and tape with the rally day's own
# (rally_objects.py stage_objects).
TAPE_LINE = "tape_line"
TAPE_OFFSET = VERGE + 0.3  # m beyond the edge, as the fences, unless the run says
TAPE_STEP = 4.0  # m along the road between the line's points: a pole at each
# the game's barbed wire tape on branches or wooden posts, as the tape (rally_objects.py stage_objects); m between two
# poles at most, by what they are: the game's median span on Munster's branches and on Sisteron's posts
BARBED_WIRE = "barbed_wire"
BARBED_GAP = {"branch": 6.2, "post": 4.3}
# the game's orange safety netting on wooden stakes, as the tape; m between two stakes at most: the game's median span
SAFETY_NET = "safety_net"
NET_GAP = 6.0
CONCRETE_BLOCK = "concrete_block"
BLOCK_TEMPLATE = "acrmg_concrete_block_"
BLOCK_JITTER = (0.05, 0.04, 1.5)
LINE_KINDS = (*LINE_PROPS, HEDGE_KIND, TAPE_LINE, BARBED_WIRE, SAFETY_NET, CONCRETE_BLOCK)  # placed by hand only
# m: a ditch's lip held down (Plan.lip_hold) fades out as the terrain GRADE_REACH m behind it comes within this much of
# the graded slope's top there, so the slope always meets the terrain before its reach ends
LIP_MEET = 0.5
# beside tarmac (Plan.lip_slope): the graded slope is this much steeper (rise per m) than just meets the terrain, which
# the mesh samples a little smoothed along the road (banks.BankGround)
LIP_SLOPE_SPARE = 0.05
OTHER_LEG = 0.5  # m: ground this much nearer to another part of the road than to its own sample is beside that part


@dataclass
class Plan:
    """What goes where along the road, per side ("left" / "right"), at the centreline samples."""

    s: np.ndarray  # m along the centreline
    ditch_depth: dict[str, np.ndarray]  # m below the edge, 0 = no ditch
    ditch_om: dict[str, np.ndarray]  # m beyond the edge: the ditch bottom
    ditch_w: dict[str, np.ndarray]  # 0..1: the ditch faded in and out at the ends of a run
    guardrail: dict[str, np.ndarray]  # bool
    wall_height: dict[str, np.ndarray]  # m above the foot, 0 = no wall
    excluded: dict[str, np.ndarray]  # bool: side road mouths
    runs: list[dict] = field(default_factory=list)  # {kind, side, from_m, to_m}, a ditch's {finish} too
    ditch_finish: dict[str, np.ndarray] = field(default_factory=dict)  # lining per sample (object), None = no ditch
    parapet: dict[str, np.ndarray] = field(default_factory=dict)  # bool
    blocks: dict[str, np.ndarray] = field(default_factory=dict)  # bool: concrete blocks
    rockface: dict[str, np.ndarray] = field(default_factory=dict)  # m above the foot, 0 = none
    concrete_hard: bool = False  # a concrete-lined ditch drives as concrete ([roadside] ditch_concrete_hard)
    edge_strip: dict[str, np.ndarray] = field(default_factory=dict)  # m of gravel strip along the edge (empty: none)
    # m: the terrain above the edge VERGE m out, and VERGE + GRADE_REACH m out (NaN: none), per side and sample
    lip_rise: dict[str, np.ndarray] = field(default_factory=dict)
    lip_far: dict[str, np.ndarray] = field(default_factory=dict)
    tarmac: np.ndarray | None = None  # 0..1 per sample: the road is tarmac, faded over a change (None: none is)
    # rise per m of the slope from a held lip up to the terrain (NaN: none meets it, or no ditch near), per side and sample (_lip_need)
    lip_need: dict[str, np.ndarray] = field(default_factory=dict)
    level: dict[str, np.ndarray] = field(default_factory=dict)  # bool: level ground for the start's marshals
    sidewalk: dict[str, np.ndarray] = field(default_factory=dict)  # bool: raised concrete-curb + asphalt sidewalk
    sidewalk_profile: dict[str, np.ndarray] = field(default_factory=dict)  # "t2" / "a2" per sample
    sidewalk_gutter: dict[str, np.ndarray] = field(default_factory=dict)  # bool: optional CS2 concrete gutter

    def sidewalk_spec(self) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None:
        """((left_profile, left_gutter), (right_profile, right_gutter)) for terrain_mesh.build_tiles, or None."""
        if not any(v.any() for v in self.sidewalk.values()):
            return None
        n = len(self.s)
        return tuple(
            (
                self.sidewalk_profile.get(side, np.full(n, "t2", dtype=object)),
                self.sidewalk_gutter.get(side, np.zeros(n, dtype=bool)),
            )
            for side in ("left", "right")
        )

    def lip_hold(self) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """((left, right) hold, (left, right) grade) per sample for terrain_mesh.HeldGround: along a ditch, how much of
        the way its outer lip is held down (its taper; full where the terrain there is LIP_FULL m or less above the
        edge, none from LIP_NONE m: a cut into a hill as it is; none either where the graded slope would not meet the
        terrain GRADE_REACH m behind the lip, a steep bank behind a low one; full at any height where a wall or
        rockface stands in front of the cut; full at any height beside tarmac too, the slope behind as steep as it
        takes: lip_slope) and whether the ground behind is graded (1) or left as it is (0, behind a wall or rockface).
        Not at side road mouths."""
        n = len(self.s)
        hold, grade = [], []
        for side in ("left", "right"):
            ditch = (self.ditch_depth[side] > 0) & ~self.excluded[side]
            cover = (self.wall_height[side] > 0) | (self.rockface.get(side, np.zeros(n)) > 0)
            rise = self.lip_rise.get(side, np.full(n, np.nan))
            low = np.clip((LIP_NONE - np.nan_to_num(rise, nan=LIP_NONE)) / (LIP_NONE - LIP_FULL), 0.0, 1.0)
            far = self.lip_far.get(side, np.full(n, np.nan))
            top = DITCH_RISE + GRADE_REACH * GRADE_SLOPE  # the graded slope's height at its reach
            low *= np.clip((top - np.nan_to_num(far, nan=np.inf)) / LIP_MEET, 0.0, 1.0)
            if self.tarmac is not None:
                low = np.maximum(low, np.where(np.isnan(self.lip_need[side]), 0.0, self.tarmac))
            hold.append(np.where(ditch, np.clip(self.ditch_w[side], 0.0, 1.0) * np.where(cover, 1.0, low), 0.0))
            grade.append(np.where(cover, 0.0, 1.0))
        return (hold[0], hold[1]), (grade[0], grade[1])

    def lip_slope(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(left, right) the graded slope behind a held lip (rise per m) per sample for terrain_mesh.HeldGround: beside
        tarmac as steep as it takes to meet the terrain, GRADE_SLOPE at least, evened out along the road and never
        below what a sample needs; GRADE_SLOPE elsewhere. None: no tarmac, GRADE_SLOPE everywhere."""
        if self.tarmac is None:
            return None
        out = []
        for side in ("left", "right"):
            need = np.maximum(np.nan_to_num(self.lip_need[side], nan=0.0) + LIP_SLOPE_SPARE, GRADE_SLOPE)
            need = uniform_filter1d(maximum_filter1d(need, 3, mode="nearest"), 3, mode="nearest")
            out.append(np.where(self.tarmac > 0, need, GRADE_SLOPE))
        return out[0], out[1]

    def edge_strip_widths(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(left, right) the edge strip's width per sample for terrain_mesh, or None (no strip)."""
        return (self.edge_strip["left"], self.edge_strip["right"]) if self.edge_strip else None

    def verge_look(self, styles=None) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) terrain mesh material per sample for terrain_mesh's verge: ditch_<finish> along a lined ditch
        (ditch_concrete_hard for concrete that drives as concrete; a gravel one beside a dirt road in that road's soil:
        core/surfaces.py DIRT_DITCHES), None elsewhere (the plain verge). styles: the builder's style of the road per
        sample (export/pebbles.py drawn_styles), None: not known."""
        from ..core.surfaces import DIRT_DITCHES

        n = len(self.s)
        beside = np.full(n, None, dtype=object) if styles is None else np.asarray(styles, dtype=object)
        out = []
        for side in ("left", "right"):
            f = self.ditch_finish.get(side, np.full(n, None, dtype=object))
            sw = self.sidewalk.get(side, np.zeros(n, dtype=bool))
            hard = {"concrete": "ditch_concrete_hard"} if self.concrete_hard else {}
            out.append(np.array([
                "sidewalk" if is_sw and x is None else None if x is None else DIRT_DITCHES[st] if x == "gravel" and st in DIRT_DITCHES
                else hard.get(x, f"ditch_{x}")
                for x, st, is_sw in zip(f, beside, sw)
            ], dtype=object))  # fmt: skip
        return out[0], out[1]

    def verge_mid(self) -> tuple[VergeProfile, VergeProfile]:
        """(left, right) verge profile per sample for terrain_mesh: the ditches (rounded, wandering, faded at the ends
        of a run), the level shoulder under guardrails and in the start area (fading out beyond them), raised sidewalks
        (concrete curb + asphalt deck, with a short drop-curb ramp at the ends), nothing elsewhere."""
        out = []
        n_fade = int(round(SHOULDER_TAPER / STEP))
        for side in ("left", "right"):
            dz, om, w = np.full(len(self.s), np.nan), np.full(len(self.s), VERGE_MID), np.zeros(len(self.s))
            d = self.ditch_depth[side] > 0
            dz[d], om[d], w[d] = -self.ditch_depth[side][d], self.ditch_om[side][d], self.ditch_w[side][d]
            none = np.zeros(len(self.s), dtype=bool)
            g = self.guardrail[side] | self.parapet.get(side, none) | self.blocks.get(side, none)  # shoulder under all three
            sw = self.sidewalk.get(side, np.zeros(len(self.s), dtype=bool)) & ~d & ~g & ~self.excluded[side]
            lev = self.level.get(side, np.zeros(len(self.s), dtype=bool)) & ~d & ~g & ~sw
            dz[lev], om[lev], w[lev] = SHOULDER_DZ, START_OM, 1.0
            if self.excluded[side].any():  # fading out towards a side road's mouth, whose verge is the plain one
                w[lev] = np.minimum(distance_transform_edt(~self.excluded[side]) / (n_fade + 1), 1.0)[lev]
            free = ~d & ~g & ~lev & ~sw & ~self.excluded[side]
            for a, b in _runs(g | lev):
                for k in range(1, n_fade + 1):  # beyond each end, while nothing else is there
                    for i in (a - k, b + k):
                        if 0 <= i < len(g) and free[i] and 1 - k / (n_fade + 1) > w[i]:
                            mid = START_OM if lev[a if i < a else b] else VERGE_MID
                            dz[i], om[i], w[i] = SHOULDER_DZ, mid, 1 - k / (n_fade + 1)
            sw_prof = self.sidewalk_profile.get(side, np.full(len(self.s), "t2", dtype=object))
            sw_gut = self.sidewalk_gutter.get(side, np.zeros(len(self.s), dtype=bool))
            sw_h = np.where(sw_prof == "a2", SIDEWALK_HEIGHT_A2, SIDEWALK_HEIGHT)
            sw_om = np.where(sw_gut, CS2_WIDTH + SIDEWALK_CURB_W, SIDEWALK_CURB_W)
            dz[g], om[g], w[g] = SHOULDER_DZ, VERGE_MID, 1.0
            dz[sw], om[sw] = sw_h[sw], sw_om[sw]
            for a, b in _runs(sw):
                for i in range(a, b + 1):
                    d_end = min(self.s[i] - self.s[a], self.s[b] - self.s[i])
                    w[i] = float(np.clip(d_end / max(SIDEWALK_TAPER, 0.5), 0.0, 1.0))
            out.append(VergeProfile(dz, om, w))
        return out[0], out[1]

    def summary(self) -> dict:
        tot: dict[str, float] = {}
        for r in self.runs:
            tot[r["kind"]] = tot.get(r["kind"], 0.0) + r["to_m"] - r["from_m"]
        return {k: round(v, 1) for k, v in sorted(tot.items())}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index runs [a, b] (inclusive) of True."""
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def clean(mask: np.ndarray, step: float, close_m: float, min_m: float) -> np.ndarray:
    """Close gaps shorter than close_m between runs, then drop runs shorter than min_m."""
    out = mask.copy()
    runs = _runs(out)
    for (_, b0), (a1, _) in zip(runs, runs[1:]):
        if (a1 - b0 - 1) * step < close_m:
            out[b0 + 1 : a1] = True
    for a, b in _runs(out):
        if (b - a + 1) * step < min_m:
            out[a : b + 1] = False
    return out


def _extend(mask: np.ndarray, n: int, stop: np.ndarray) -> np.ndarray:
    """Lengthen each run by n samples at both ends, not into stop."""
    out = mask.copy()
    for a, b in _runs(mask):
        for i in range(a - 1, max(a - n, 0) - 1, -1):
            if stop[i]:
                break
            out[i] = True
        for i in range(b + 1, min(b + n, len(mask) - 1) + 1):
            if stop[i]:
                break
            out[i] = True
    return out


def _band(lo: float, hi: float) -> np.ndarray:
    return (OFFSETS >= lo - 1e-9) & (OFFSETS <= hi + 1e-9)


def _at(o: float) -> int:
    return int(np.argmin(np.abs(OFFSETS - o)))


def _seed(name: str) -> int:
    return zlib.crc32(name.encode("utf-8"))


def _wander(rng, s: np.ndarray) -> np.ndarray:
    """Smooth random values in about -1..1 along s: NOISE_KNOTS octaves of random knots, linearly interpolated."""
    out = np.zeros(len(s))
    for spacing, weight in NOISE_KNOTS:
        knots = np.arange(0, s[-1] + spacing, spacing)
        out += weight * np.interp(s, knots, rng.uniform(-1.0, 1.0, len(knots)))
    return out


def _taper(mask: np.ndarray, n: int) -> np.ndarray:
    """0..1 per sample: 1 inside the runs of mask, rising over n samples from each end (cosine), 0 outside."""
    w = np.zeros(len(mask))
    for a, b in _runs(mask):
        k = np.arange(b - a + 1)
        edge = np.minimum(k, b - a - k) + 1  # samples from the nearer end, 1-based
        w[a : b + 1] = 0.5 - 0.5 * np.cos(np.pi * np.clip(edge / (n + 1), 0.0, 1.0))
    return w


def _lip_need(p: np.ndarray, rise: np.ndarray, hw: np.ndarray, tree: cKDTree) -> np.ndarray:
    """Per sample: the rise per m of a slope from a ditch's held lip (DITCH_RISE at VERGE) that has met the terrain
    GRADE_REACH m behind it, or NaN (no data, no room). p: (n, OFFSETS, 2) the points beside the road on one side, rise
    their height above the edge (NaN: no data), hw m to that edge, tree the centre line's. Between two legs of a
    hairpin the slope must have met it where the ground is nearer the other leg: only the nearer one's lip counts."""
    k = np.where((OFFSETS > VERGE) & (OFFSETS <= VERGE + GRADE_REACH))[0]
    o, z = OFFSETS[k], rise[:, k]
    other = np.zeros(z.shape, dtype=bool)
    # where the furthest point is beside its own sample, so are the nearer ones
    far = np.where(tree.query(p[:, k[-1]])[0] < hw + o[-1] - OTHER_LEG)[0]
    d = tree.query(p[np.ix_(far, k)].reshape(-1, 2))[0].reshape(len(far), len(k))
    other[far] = d < hw[far, None] + o - OTHER_LEG
    first = np.where(other.any(axis=1), other.argmax(axis=1), len(k))  # the first point beside another leg
    row, last = np.arange(len(p)), np.maximum(first - 1, 0)
    top = np.maximum(z[row, last], z[row, np.minimum(first, len(k) - 1)])
    return np.where(first > 0, np.maximum(top - DITCH_RISE, 0.0) / (o[last] - VERGE), np.nan)


def curvature(xy: np.ndarray, s: np.ndarray, smooth_m: float = BEND_SMOOTH, step: float = STEP) -> np.ndarray:
    """A line's curvature per point (1/m, > 0 turning left), evened out over smooth_m m (points about step m apart)."""
    if len(xy) < 3:
        return np.zeros(len(xy))
    d = np.gradient(xy, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    k = np.gradient(heading) / np.maximum(np.gradient(s), 1e-6)
    return uniform_filter1d(k, max(3, int(round(smooth_m / step)) | 1), mode="nearest")


def along(cl: np.ndarray, s: np.ndarray, xy: np.ndarray, tree: cKDTree | None = None):
    """Per point of xy (E, N), against the nearest stretch of the centreline (cl: E, N; s: metres along it): metres along
    it, metres left of it (negative: right), metres from it. By the two stretches at the nearest sample (tree: the
    samples', when at hand), so for a line as densely sampled as the built one."""
    p = np.atleast_2d(np.asarray(xy, float))[:, :2]
    c = cl[:, :2]
    j = (cKDTree(c) if tree is None else tree).query(p)[1]
    best = np.full(len(p), np.inf)
    m, lat = np.zeros(len(p)), np.zeros(len(p))
    for a in (np.maximum(j - 1, 0), np.minimum(j, len(s) - 2)):
        a0, ab = c[a], c[a + 1] - c[a]
        t = np.clip(((p - a0) * ab).sum(1) / np.maximum((ab**2).sum(1), 1e-12), 0, 1)
        q = p - (a0 + ab * t[:, None])
        d = np.hypot(q[:, 0], q[:, 1])
        on = d < best
        best = np.where(on, d, best)
        m = np.where(on, s[a] + t * (s[a + 1] - s[a]), m)
        lat = np.where(on, np.copysign(d, ab[:, 0] * q[:, 1] - ab[:, 1] * q[:, 0]), lat)
    return m, lat, best


def side_road_mouths(cl: np.ndarray, hw, side_roads) -> dict[str, np.ndarray]:
    """Per side ("left" / "right"): the centreline samples (cl: E, N) where a side road leaves, within JUNCTION_GAP of
    a point 2 m beyond the edge (hw: as plan_roadside's), measured from the side roads' points beyond the road's edge
    (not the part on the road itself)."""
    hws = _half_widths(hw)
    out = {side: np.zeros(len(cl), dtype=bool) for side in SIDES}
    if not len(side_roads):
        return out
    pts = []
    for line in side_roads:
        pts.append(resample(line, 1.0)[1])
    pts = np.vstack(pts)
    d_cl, j_cl = cKDTree(cl[:, :2]).query(pts)
    pts = pts[d_cl > np.maximum(hws["left"], hws["right"])[j_cl] + 1.0]
    if not len(pts):
        return out
    tree, left = cKDTree(pts), left_normals(cl)
    for side, sg in SIDES.items():
        probe = cl[:, :2] + left * (sg * (hws[side] + 2.0))[:, None]
        out[side] = tree.query(probe, distance_upper_bound=JUNCTION_GAP)[0] < JUNCTION_GAP
    return out


def no_ditch_span(start_m: float) -> tuple[float, float]:
    """(from, to) m along the line without a ditch round the start line: START_AREA and room for its level ground to
    fade out."""
    return start_m - START_AREA[0] - SHOULDER_TAPER, start_m + START_AREA[1] + SHOULDER_TAPER


def dug_runs(runs: list[dict], start_m: float) -> list[dict]:
    """The placed runs as the build digs them: the ditches cut off at no_ditch_span, the others as they are."""
    lo, hi = no_ditch_span(start_m)
    out = []
    for r in runs:
        if r["kind"] != "ditch":
            out.append(r)
            continue
        a, b = sorted((r["from_m"], r["to_m"]))
        out += [r | {"from_m": x, "to_m": y} for x, y in ((a, min(b, lo)), (max(a, hi), b)) if y > x]
    return out


def plan_roadside(
    dtm,
    cl: np.ndarray,  # (n, 3) E, N, deck height
    hw,  # (left, right) m from the line to each side's edge per sample (or one array for both)
    crossfall: np.ndarray,  # rise per m towards the left
    cfg,  # core.stage.RoadsideConfig
    structures: list[dict] = (),
    side_roads: list[np.ndarray] = (),  # side road lines (E, N)
    seed: str = "",
    runs: list[dict] | None = None,  # placed runs {kind, side, from_m, to_m}: where they go instead of the rules
    # (a ditch's depth_m and finish, when set: its own depth and lining)
    rock_at=None,  # (E, N) -> bool: bare rock (process.scenery.rock_lookup), or None: by the slope alone
    rule_kinds: set[str] | None = None,  # with runs: these kinds by the rules (cfg's toggles), the others as placed
    tarmac: np.ndarray | None = None,  # bool per sample: the road is tarmac (None: none): Plan.lip_hold
    start_m: float | None = None,  # the start line: no ditch in START_AREA round it, placed or not (None: anywhere)
) -> Plan:
    """Where the ditches, guardrails, parapets, walls and rockfaces go along the road and how they are shaped. By the
    rules, or where `runs` puts them (placed once by the rules and edited since: core.stage.RoadsideRun); either way
    the ditches' size (unless a run sets its depth), the walls' and rockfaces' height and the shoulder under
    guardrails and parapets come from the terrain there. The kinds turned on in cfg are the ones the rules place;
    placed runs are built whatever their kind (the toggles choose what Generate places, not what is built). With
    `rule_kinds`, only those kinds come from the rules and the others from `runs` (Place by terrain for some kinds:
    a ditch placed by the rules keeps clear of the guardrails as placed)."""
    n = len(cl)
    s = arc_length(cl)
    hws = _half_widths(hw)

    def placed(kind: str) -> bool:
        """The kind comes from the placed runs, not the rules."""
        return runs is not None and (rule_kinds is None or kind not in rule_kinds)

    def given(kind: str, side: str, key: str | None = None):
        """Where the runs of a kind lie on a side (bool per sample); with key, also that key's value per sample
        (object, None where a run leaves it unset; a later run wins where runs overlap). Runs with a free/mixed
        2D `line_en` are built directly from their polyline rather than carving the main road verge."""
        m, v = np.zeros(n, dtype=bool), np.full(n, None, dtype=object)
        for r in runs or ():
            if r.get("line_en") is not None:
                continue
            if r["kind"] == kind and r["side"] == side:
                a, b = sorted((r["from_m"], r["to_m"]))
                k = (s >= a - 1e-6) & (s <= b + 1e-6)
                m |= k
                if key is not None:
                    v[k] = r.get(key)
        return m if key is None else (m, v)

    # the road's grade, evened out along the road: a ditch beside a steep road carries more water
    win = max(3, int(round(DITCH_SIZE_SMOOTH / STEP)) | 1)
    grade = uniform_filter1d(np.abs(np.gradient(cl[:, 2], s)) if n > 1 else np.zeros(n), win, mode="nearest")

    left = left_normals(cl)
    kappa = curvature(cl[:, :2], s)  # the outside of a tight bend
    bridge = np.zeros(n, dtype=bool)
    for st in structures:
        bridge |= (s >= st["from_m"]) & (s <= st["to_m"])
    bridge_guard = np.zeros(n, dtype=bool)
    for st in structures:
        bridge_guard |= (s >= st["from_m"] - GUARD_BRIDGE_EXTEND) & (s <= st["to_m"] + GUARD_BRIDGE_EXTEND)

    mouths = side_road_mouths(cl, hw, side_roads)
    area = no_ditch = np.zeros(n, dtype=bool)
    if start_m is not None:
        a, b = start_m - START_AREA[0], start_m + START_AREA[1]
        area = (s >= a) & (s <= b)
        lo, hi = no_ditch_span(start_m)
        no_ditch = (s >= lo) & (s <= hi)

    rng = np.random.default_rng(_seed(seed))
    min_slope = np.tan(np.radians(cfg.wall_min_slope_deg))
    rock_slope = np.tan(np.radians(cfg.rockface_min_slope_deg))
    ditch, ditch_om, ditch_w, ditch_fin, guard, wall, excluded = {}, {}, {}, {}, {}, {}, {}
    parapet, blocks, rockface, sidewalk, sidewalk_profile, sidewalk_gutter, lip_rise, lip_far, lip_need = {}, {}, {}, {}, {}, {}, {}, {}, {}
    tree = on_tarmac = None
    if tarmac is not None and np.any(tarmac):  # faded in and out where the surface changes, as a ditch at its ends
        win_t = int(round(DITCH_TAPER / STEP)) | 1
        on_tarmac = uniform_filter1d(np.asarray(tarmac, dtype=float), win_t, mode="nearest").round(6)
        tree = cKDTree(cl[:, :2])
    for side, sg in SIDES.items():
        h = hws[side]
        edge = cl[:, :2] + left * (sg * h)[:, None]
        z_edge = cl[:, 2] + crossfall * sg * h
        p = edge[:, None, :] + (sg * left)[:, None, :] * OFFSETS[None, :, None]
        zs = dtm.sample(p[..., 0].ravel(), p[..., 1].ravel()).reshape(n, len(OFFSETS))
        rise = zs - z_edge[:, None]  # (n, offsets): terrain above the road edge
        lip_rise[side] = rise[:, int(np.argmin(np.abs(OFFSETS - VERGE)))].copy()
        lip_far[side] = rise[:, int(np.argmin(np.abs(OFFSETS - VERGE - GRADE_REACH)))].copy()
        valid = ~np.isnan(rise).any(axis=1)
        near = np.where(np.isnan(rise), np.inf, rise)[:, _band(*DROP_BAND)].min(axis=1)  # lowest with data
        rise = np.where(np.isnan(rise), 0.0, rise)
        drop_min = rise[:, _band(*DROP_BAND)].min(axis=1)

        ex = mouths[side]
        excluded[side] = ex
        stop = ex | ~valid

        # above the sea: the ground well beyond the edge at sea level, the road high above it, falling beside it
        sea = np.zeros(n, dtype=bool)
        if (cfg.guardrails or cfg.parapets) and cfg.guardrail_sea and not (placed("guardrail") and placed("parapet")):
            q = edge[:, None, :] + (sg * left)[:, None, :] * SEA_OFFSETS[None, :, None]
            zq = dtm.sample(q[..., 0].ravel(), q[..., 1].ravel()).reshape(n, len(SEA_OFFSETS))
            low = np.where(np.isnan(zq), np.inf, zq).min(axis=1) <= SEA_LEVEL
            sea = low & (near <= -SEA_MIN_DROP) & (z_edge >= SEA_ROAD_ABOVE) & ~np.isnan(zs[:, 0]) & ~ex & ~bridge
            sea = clean(sea, STEP, *CLEAN["parapet"])

        blk = blocks[side] = given(CONCRETE_BLOCK, side)  # by hand only: the rules keep off them
        par = np.zeros(n, dtype=bool)
        if placed("parapet"):
            par = given("parapet", side)
        elif cfg.parapets:  # (a guardrail as placed keeps its place: one or the other)
            par = _extend(sea, int(round(GUARD_END_EXTEND / STEP)), ex) & ~ex & ~bridge
            if placed("guardrail") or blk.any():
                par = clean(par & ~given("guardrail", side) & ~blk, STEP, *CLEAN["parapet"])
        parapet[side] = par

        g = np.zeros(n, dtype=bool)
        if placed("guardrail"):
            g = given("guardrail", side)
        elif cfg.guardrails:
            drop = drop_min <= -cfg.guardrail_drop_m
            if cfg.guardrail_bend_radius_m > 0:  # the outside of a tight bend: a smaller fall is enough
                outside = sg * kappa <= -1.0 / cfg.guardrail_bend_radius_m
                drop |= outside & (drop_min <= -cfg.guardrail_bend_drop_m)
            g = clean(drop & ~stop & ~bridge, STEP, *CLEAN["guardrail"])
            if not cfg.parapets:
                g |= sea
            g = _extend(g | bridge_guard, int(round(GUARD_END_EXTEND / STEP)), stop) & ~ex
            g = clean(g & ~par & ~blk, STEP, 0.0, CLEAN["guardrail"][1])
        guard[side] = g

        d, om, dw = np.zeros(n), np.full(n, VERGE_MID), np.zeros(n)
        fin = np.full(n, None, dtype=object)
        depth_var, om_var = _wander(rng, s), _wander(rng, s)  # drawn for every side, so turning ditches off on one
        if cfg.ditches or placed("ditch"):  # side does not change the other's
            cut_rise = np.median(rise[:, _band(*CUT_BAND)], axis=1)
            want, fin = np.full(n, None, dtype=object), np.full(n, None, dtype=object)
            if placed("ditch"):
                k, want = given("ditch", side, "depth_m")
                fin = given("ditch", side, "finish")[1]
                k &= ~g & ~par & ~blk & ~no_ditch  # the guardrail's (parapet's, blocks') level shoulder wins
            else:
                k = (
                    clean((cut_rise >= CUT_RISE) & ~stop & ~bridge & ~g & ~par & ~blk & ~no_ditch, STEP, *CLEAN["ditch"])
                    & ~no_ditch
                    & ~blk
                )
            size = np.interp(cut_rise, *DITCH_SIZE_CUT) * np.interp(grade, *DITCH_SIZE_GRADE)
            size = uniform_filter1d(median_filter(size, size=win, mode="nearest"), win, mode="nearest")
            auto = cfg.ditch_depth_m * size * (1.0 + DEPTH_VARIATION * depth_var)
            own = np.array([np.nan if x is None else float(x) for x in want])
            d = np.where(k, np.where(np.isnan(own), auto, own), 0.0)
            reach = DITCH_OM * np.sqrt(np.maximum(d, 1e-6) / DITCH_REF_DEPTH) + OM_VARIATION * om_var
            om = np.where(k, np.clip(reach, *DITCH_OM_RANGE), VERGE_MID)
            dw = _taper(k, int(round(DITCH_TAPER / STEP)))
            fin = np.where(k, np.where(fin == None, cfg.ditch_finish, fin), None)  # noqa: E711 (object array)
        if placed(SIDEWALK_KIND):
            sw, sw_p_raw = given(SIDEWALK_KIND, side, "profile")
            _, sw_g_raw = given(SIDEWALK_KIND, side, "gutter")
            sw &= ~stop
            sw_p = np.array(["a2" if x == "a2" else "t2" for x in sw_p_raw], dtype=object)
            sw_g = np.array([bool(x) for x in sw_g_raw], dtype=bool)
        else:
            sw = np.zeros(n, dtype=bool)
            sw_p = np.full(n, "t2", dtype=object)
            sw_g = np.zeros(n, dtype=bool)
        if sw.any():
            d = np.where(sw, 0.0, d)
            fin = np.where(sw, None, fin)
        sidewalk[side] = sw
        sidewalk_profile[side] = sw_p
        sidewalk_gutter[side] = sw_g
        ditch[side], ditch_om[side], ditch_w[side], ditch_fin[side] = d, om, dw, fin
        if tree is not None:
            # along the ditches and the 3 samples past their ends that lip_slope and HeldGround even out over
            k, lip_need[side] = maximum_filter1d(d > 0, 7, mode="nearest"), np.full(n, np.nan)
            lip_need[side][k] = _lip_need(p[k], zs[k] - z_edge[k, None], h[k], tree)

        h, hr = np.zeros(n), np.zeros(n)
        if cfg.walls or cfg.rockfaces or placed("wall") or placed("rockface"):
            foot = rise[:, _at(WALL_FOOT)]
            up = rise[:, _at(WALL_FOOT + WALL_SLOPE_RUN)] - foot
            steep = (up / WALL_SLOPE_RUN >= min_slope) & (up >= WALL_MIN_RISE)
            none = np.zeros(n, dtype=bool)
            pw, pr_ = placed("wall"), placed("rockface")
            if pw and pr_:
                kw, kr = given("wall", side), given("rockface", side)
            else:  # a steep cut: a rockface where it is bare rock (or steeper still), a wall elsewhere
                gw = given("wall", side) if pw else none  # the one placed: kept, and the other kept off it
                gr = given("rockface", side) if pr_ else none
                k = clean(steep & ~stop & ~bridge & ~g & ~par & ~blk & ~gw & ~gr, STEP, *CLEAN["wall"])
                kr = none
                if pr_:
                    kr = gr
                elif cfg.rockfaces:
                    rocky = up / WALL_SLOPE_RUN >= rock_slope
                    if rock_at is not None:
                        for o in ROCK_PROBE:
                            pr = edge + (sg * left) * (WALL_FOOT + o)
                            rocky |= np.asarray(rock_at(pr[:, 0], pr[:, 1]), dtype=bool)
                    kr = clean(k & rocky, STEP, *CLEAN["rockface"])
                if pw:
                    kw = gw
                else:
                    kw = clean(k & ~kr, STEP, 0.0, CLEAN["wall"][1]) if cfg.walls else none
            top = rise[:, _at(WALL_FOOT + WALL_BACK)] - foot + WALL_TOP_EXTRA
            hh = np.clip(top, *WALL_HEIGHT)
            for a, b in _runs(kw) + _runs(kr):  # one height trend per run: a running median over ~10 m
                seg = hh[a : b + 1].copy()
                hh[a : b + 1] = [np.median(seg[max(0, i - 2) : i + 3]) for i in range(len(seg))]
            h, hr = np.where(kw, hh, 0.0), np.where(kr & ~kw, hh, 0.0)
        wall[side], rockface[side] = h, hr

    strip = {}  # the edge strip, wandering (its own random numbers: the others stay as they were)
    if cfg.edge_strip_m > 0:
        srng = np.random.default_rng(_seed(f"{seed} edge strip"))
        for side in SIDES:
            strip[side] = np.clip(cfg.edge_strip_m * (1.0 + STRIP_VARIATION * _wander(srng, s)), 0.05, STRIP_MAX)
    plan = Plan(
        s, ditch, ditch_om, ditch_w, guard, wall, excluded, ditch_finish=ditch_fin, parapet=parapet, blocks=blocks,
        rockface=rockface, concrete_hard=cfg.ditch_concrete_hard, edge_strip=strip, lip_rise=lip_rise,
        lip_far=lip_far, tarmac=on_tarmac, lip_need=lip_need,
        level={side: area & ~mouths[side] for side in SIDES},
        sidewalk=sidewalk,
        sidewalk_profile=sidewalk_profile,
        sidewalk_gutter=sidewalk_gutter,
    )  # fmt: skip
    for side in SIDES:
        for kind, mask in (
            ("ditch", ditch[side] > 0),
            ("guardrail", guard[side]),
            ("parapet", parapet[side]),
            ("wall", wall[side] > 0),
            ("rockface", rockface[side] > 0),
            (SIDEWALK_KIND, sidewalk[side]),
        ):
            for a, b in _runs(mask):
                r = {"kind": kind, "side": side, "from_m": float(s[a]), "to_m": float(s[b])}
                if kind == "ditch":
                    r["finish"] = ditch_fin[side][a]
                elif kind == SIDEWALK_KIND:
                    r["profile"] = str(sidewalk_profile[side][a] or "t2")
                    r["gutter"] = bool(sidewalk_gutter[side][a])
                plan.runs.append(r)
    for r in runs or ():  # lines of the game's pieces: as placed (no rule places them), and free/mixed polylines
        if r.get("line_en") is not None:
            a, b = sorted((r["from_m"], r["to_m"]))
            entry = {
                "kind": r["kind"],
                "side": r["side"],
                "from_m": float(a),
                "to_m": float(b),
                "line_en": r["line_en"],
            }
            for k in ("closed", "profile", "gutter", "fill", "offset_m", "color", "poles"):
                if r.get(k) is not None:
                    entry[k] = r[k]
            plan.runs.append(entry)
            continue
        if r["kind"] in LINE_KINDS:
            a, b = sorted((r["from_m"], r["to_m"]))
            plan.runs.append({"kind": r["kind"], "side": r["side"], "from_m": float(a), "to_m": float(b)})
            if r.get("offset_m") is not None:
                plan.runs[-1]["offset_m"] = float(r["offset_m"])
            if r.get("color"):
                plan.runs[-1]["color"] = r["color"]
            if r.get("poles"):
                plan.runs[-1]["poles"] = r["poles"]
    plan.runs.sort(key=lambda r: (r["from_m"], r["side"], r["kind"]))
    return plan


# ---- objects (Stage IR) -------------------------------------------------------------------------------------------


def _merge(*parts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos, nrm, tri, off = [], [], [], 0
    for p, n, t in parts:
        pos.append(p)
        nrm.append(n)
        tri.append(t + off)
        off += len(p)
    return np.vstack(pos), np.vstack(nrm), np.vstack(tri)


# W-beam cross-section (y up, z across; the road at -z): bottom edge to top edge, 0.31 m tall, top 0.75 m
W_PROFILE = np.array([(0.44, -0.12), (0.50, -0.20), (0.565, -0.14), (0.625, -0.14), (0.69, -0.20), (0.75, -0.12)])
POST = (0.05, -0.40, 0.70)  # half width, bottom, top (m)


def guardrail_mesh(length: float = GUARD_SEG) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One guardrail piece in template space: x along the rail 0..length, y up from the ground, the road at -z.
    A W-beam (both faces) on a spacer and a post at each end."""
    faces = []
    for (y0, z0), (y1, z1) in zip(W_PROFILE, W_PROFILE[1:]):
        dy, dz = y1 - y0, z1 - z0
        n = np.array([0.0, dz, -dy]) / np.hypot(dy, dz)  # in (x, y, z): faces the road (-z) side
        if n[2] > 0:
            n = -n
        front = [(0, y0, z0), (length, y0, z0), (length, y1, z1), (0, y1, z1)]
        faces.append((tuple(n), front))
        faces.append((tuple(-n), front[::-1]))
    beam = quads(faces)
    w, yb, yt = POST
    parts = [beam]
    for x in (0.0, length):
        parts.append(box(x - w, x + w, yb, yt, -w, w))
        parts.append(box(x - w, x + w, 0.50, 0.69, -0.12, -w))  # spacer
    return _merge(*parts)


def _tube(a, b, r: float, sides: int = 8, r1: float | None = None, caps: bool = True):
    """A round bar from a to b (radius r at a, r1 at b), smooth normals; its ends closed unless caps is off."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r1 = r if r1 is None else r1
    d = b - a
    d /= np.linalg.norm(d)
    u = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v  # (sides, 3) outward
    pos = np.vstack([a + r * ring, b + r1 * ring])
    nrm = np.vstack([ring, ring])
    k = np.arange(sides)
    k1 = (k + 1) % sides
    tri = np.vstack([np.c_[k, k1, k1 + sides], np.c_[k, k1 + sides, k + sides]])
    tri = (
        tri[:, [0, 2, 1]]
        if np.dot(np.cross(pos[tri[0, 1]] - pos[tri[0, 0]], pos[tri[0, 2]] - pos[tri[0, 0]]), nrm[0]) < 0
        else tri
    )
    parts = [(pos, nrm, tri)]
    if caps:
        for c, rr, n in ((a, r, -d), (b, r1, d)):
            cp = np.vstack([c, c + rr * ring])
            ct = np.c_[np.zeros(sides, int), k + 1, k1 + 1]
            if np.dot(np.cross(cp[ct[0, 1]] - cp[0], cp[ct[0, 2]] - cp[0]), n) < 0:
                ct = ct[:, [0, 2, 1]]
            parts.append((cp, np.tile(n, (sides + 1, 1)), ct))
    return _merge(*parts)


def _bent(points, r: float, sides: int = 6):
    """A tube along a polyline (its corners joined by short pieces)."""
    return _merge(*(_tube(p, q, r, sides) for p, q in zip(points, points[1:])))


def line_prop_mesh(kind: str, seg: float) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str]:
    """A line prop's stand-in for the previews (the builder draws the game's mesh): one piece in template space, x
    along the line 0..seg, y up from the ground, its own look in simple round bars, and its preview material."""
    bars = []
    if kind == "wire_fence":  # a round dark green post with a cap, the netting as a coarse grid of wires
        bars.append(_tube((0, -0.1, 0), (0, 1.67, 0), 0.025, 8))
        for y in np.arange(0.05, 1.66, 0.16):
            bars.append(box(0.0, seg, y - 0.006, y + 0.006, -0.006, 0.006))
        for x in np.arange(0.16, seg - 0.01, 0.16):
            bars.append(box(x - 0.006, x + 0.006, 0.05, 1.65, -0.006, 0.006))
        return _merge(*bars), "fence_wire"
    if kind == "wooden_fence":  # a round post leaning a little, two rough logs from it to the next, thinner at the end
        rng = np.random.default_rng(7)
        bars.append(_tube((0, -0.25, 0), (0.02, 1.2, 0.01), 0.075, 9, 0.065))
        for y, dy in ((0.5, -0.05), (1.0, -0.08)):
            z = -0.15
            pts = [(0.0, y, z)]
            for x in (seg / 3, 2 * seg / 3):  # a log is not straight
                pts.append((x, y + dy * x / seg + rng.uniform(-0.02, 0.02), z + rng.uniform(-0.02, 0.02)))
            pts.append((seg + 0.1, y + dy, z))
            for (p, q), (r0, r1) in zip(zip(pts, pts[1:]), ((0.07, 0.065), (0.065, 0.06), (0.06, 0.055))):
                bars.append(_tube(p, q, r0, 9, r1))
        return _merge(*bars), "fence_wood"
    if kind == "crowd_barrier_line":  # a tube frame with rounded top corners, uprights, two splayed feet, hooks
        x0, x1, top, low, rc = 0.05, seg - 0.05, 1.05, 0.15, 0.12
        arc = np.linspace(0, np.pi / 2, 4)
        left = [(x0 + rc - rc * np.cos(t), top - rc + rc * np.sin(t), 0.0) for t in arc]
        right = [(x1 - rc + rc * np.sin(t), top - rc + rc * np.cos(t), 0.0) for t in arc]
        frame = [(x0, 0.02, 0.0), *left, *right, (x1, 0.02, 0.0)]
        bars.append(_bent(frame, 0.02, 8))
        bars.append(_tube((x0, low, 0), (x1, low, 0), 0.016, 6, caps=False))
        n = int((x1 - x0) / 0.12)
        for x in np.linspace(x0, x1, n + 1)[1:-1]:
            bars.append(_tube((x, low, 0), (x, top, 0), 0.009, 5, caps=False))
        for x in (x0, x1):  # feet: a flat bar across, splayed
            bars.append(_bent([(x, 0.02, -0.3), (x, 0.06, 0.0), (x, 0.02, 0.3)], 0.015, 6))
        for y in (0.3, 0.8):  # the hooks that join it to the next
            bars.append(_bent([(x1, y, 0), (x1 + 0.06, y, 0), (x1 + 0.06, y - 0.05, 0)], 0.008, 5))
        return _merge(*bars), "barrier_metal"
    if kind == "barbed_net":  # square netting from 0.32 to 1.1 m, one barbed strand on top (its posts: post_mesh)
        for y in np.arange(0.32, 1.11, 0.13):
            bars.append(box(0.0, seg, y - 0.005, y + 0.005, -0.005, 0.005))
        for x in np.arange(0.0, seg - 0.01, 0.15):
            bars.append(box(x - 0.005, x + 0.005, 0.32, 1.1, -0.005, 0.005))
        bars.append(box(0.0, seg, 1.21, 1.22, -0.006, 0.006))
        for x in np.arange(0.1, seg, 0.12):  # its barbs
            bars.append(box(x - 0.02, x + 0.02, 1.2, 1.23, -0.02, 0.02))
        return _merge(*bars), "fence_wire"
    return box(0, seg, 0, 1.0, -0.05, 0.05), "guardrail_metal"


def post_mesh(height: float) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], str]:
    """A line prop's post for the previews (the builder draws the game's): a squared wooden post, its base at 0."""
    h = POST_SIZE / 2 * 0.8
    return box(-h, h, 0.0, height, -h, h), "fence_wood"


def wall_mesh(length: float = WALL_SEG, thick: float = WALL_THICK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One wall (or parapet) piece in template space: x along the wall 0..length, y 0..1 (scaled to the height), the
    face to the road at z = 0, the wall behind it (+z)."""
    return box(0.0, length, 0.0, 1.0, 0.0, thick)


def rock_mesh(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A boulder's stand-in for the previews (the builder draws the game's): its bounding box in template space."""
    r = ROCKS[name]
    return box(-r.ex / 2, r.ex / 2, r.z0, r.top, -r.ey / 2, r.ey / 2)


def templates() -> dict:
    """Object templates in the builder's format (docs/stage-ir.md "objects"): one static body, one box collider."""

    def tpl(name, dims, centre, shape_class, wall, game=None):
        dims = {"width": dims[0], "height": dims[1], "length": dims[2]}
        return template(
            name, "acr-map-generator roadside", [collider(name, "box", dims, centre, shape_class, wall)], game
        )

    def block(name):
        cb = concrete_blocks
        dims, centre = (cb.LENGTH, cb.HEIGHT + cb.FOOTING, cb.THICK), (0.0, (cb.HEIGHT - cb.FOOTING) / 2, 0.0)
        return {**tpl(name, dims, centre, "sConcrete", BLOCK_WALL), "acr_texture": cb.TEXTURE}

    return {
        **{BLOCK_TEMPLATE + str(i): block(BLOCK_TEMPLATE + str(i)) for i in range(len(concrete_blocks.VARIANTS))},
        # collider: the whole rail height from the ground, thick enough not to tunnel through
        GUARD_TEMPLATE: tpl(
            GUARD_TEMPLATE, (GUARD_SEG, 0.8, 0.32), (GUARD_SEG / 2, 0.35, -0.11), "sArmco", GUARD_WALL, GUARD_GAME
        ),
        WALL_TEMPLATE: tpl(
            WALL_TEMPLATE, (WALL_SEG, 1.0, WALL_THICK), (WALL_SEG / 2, 0.5, WALL_THICK / 2), "sConcrete", WALL_WALL
        ),
        PARAPET_TEMPLATE: tpl(
            PARAPET_TEMPLATE,
            (PARAPET_SEG, 1.0, PARAPET_THICK),
            (PARAPET_SEG / 2, 0.5, PARAPET_THICK / 2),
            "sStone",
            WALL_WALL,
        ),
        # a line of the game's pieces: its mesh moved to run from 0 to seg, a box over the whole piece (or decor)
        **{
            LINE_TEMPLATE + k: (
                template(
                    LINE_TEMPLATE + k,
                    "acr-map-generator roadside",
                    [],
                    game_mesh(lp.mesh, position=(lp.shift, 0.0, 0.0), rotation=lp.rotation),
                    decor=True,
                )
                if lp.decor
                else tpl(
                    LINE_TEMPLATE + k,
                    (lp.seg, lp.height, lp.thick),
                    (lp.seg / 2, lp.height / 2, 0.0),
                    lp.shape_class,
                    lp.wall,
                    game_mesh(lp.mesh, position=(lp.shift, 0.0, 0.0), rotation=lp.rotation),
                )
            )
            for k, lp in LINE_PROPS.items()
        },
        # a line prop's post: the game's mesh, its base at the origin, a square box over it
        **{
            LINE_TEMPLATE + k + POST_TEMPLATE: tpl(
                LINE_TEMPLATE + k + POST_TEMPLATE,
                (POST_SIZE, lp.post_height, POST_SIZE),
                (0.0, lp.post_height / 2, 0.0),
                "sLogWood",
                "PM_WallWoodTreeTrunks",
                game_mesh(lp.post),
            )
            for k, lp in LINE_PROPS.items()
            if lp.post
        },
        # organic bocage hedgerow bushes: drive-through decor, no collider
        **{
            HEDGE_TEMPLATE + n: template(
                HEDGE_TEMPLATE + n, "acr-map-generator roadside", [], game_mesh(path), decor=True
            )
            for n, (path, _, _) in HEDGE_BUSHES.items()
        },
        # a boulder: the game's mesh, its plan centred on the origin; a box a little inside its bounds
        **{
            ROCK_TEMPLATE + n: tpl(
                ROCK_TEMPLATE + n,
                (ex * ROCK_COLLIDER, (top - z0) * ROCK_COLLIDER, ey * ROCK_COLLIDER),
                (0.0, (z0 + top) / 2, 0.0),
                "sStoneRough",
                WALL_WALL,
                game_mesh(path, position=(-cx, 0.0, -cy)),
            )
            for n, (path, ex, ey, z0, top, cx, cy, _tris) in ROCKS.items()
        },
    }


def wall_top(foot_rel: np.ndarray, height: np.ndarray, step: float) -> np.ndarray:
    """A wall's top along its run, in m above the road's edge: one even line (the planned top, foot + height, smoothed
    over WALL_TOP_SMOOTH m) that never comes lower than WALL_TOP_MIN above the road nor WALL_SHOW above the ground at
    the face. foot_rel: the ground at the face above the road's edge; height: the planned height above the foot
    (Plan.wall_height); step: m between the samples."""
    w = max(3, int(round(WALL_TOP_SMOOTH / step)) | 1)
    want = uniform_filter1d(median_filter(foot_rel + height, size=w, mode="nearest"), w, mode="nearest")
    need = np.maximum(foot_rel + WALL_SHOW, WALL_TOP_MIN)
    # a running mean of a running max over the same window is smooth and never below the values themselves
    floor = uniform_filter1d(maximum_filter1d(need, w, mode="nearest"), w, mode="nearest")
    return np.maximum(want, floor)


def _running_median(v: np.ndarray, n: int) -> np.ndarray:
    h = n // 2
    return np.array([np.median(v[max(0, i - h) : i + h + 1]) for i in range(len(v))])


def pieces(xy: np.ndarray, seg: float) -> list[tuple[int, int]]:
    """Split a line (points FINE m apart) into straight pieces (index pairs) at most seg m long, each short enough
    that the line strays at most MAX_SAG m from it: shorter pieces in tight bends, so a guardrail on the outside of
    a hairpin does not cut its chords into the road."""
    out, i, n = [], 0, len(xy)
    while i < n - 1:
        best = i + 1
        for j in range(i + 2, n):
            c = xy[j] - xy[i]
            length = float(np.hypot(*c))
            if length > seg + 1e-6:
                break
            mid = xy[i + 1 : j] - xy[i]
            sag = np.abs(mid[:, 0] * c[1] - mid[:, 1] * c[0]) / max(length, 1e-9)
            if sag.max() > MAX_SAG:
                break
            best = j
        out.append((i, best))
        i = best
    return out


def feet_height(height, en: np.ndarray, across: np.ndarray, half: float) -> np.ndarray:
    """The height a piece stands at, at points en (E, N): height(points) there, down to the lower of its feet `half` m to
    either side along `across` (unit plan directions), so none hangs in the air, at most FEET_DROP m."""
    mid, a, b = np.split(height(np.vstack([en, en + across * half, en - across * half])), 3)
    return np.clip(np.minimum(a, b), mid - FEET_DROP, mid)


def post_transform(at: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict:
    """Transform of an upright post at `at` (IR frame), its x turned along the line from `before` to `after` (E, N)."""
    d = after - before
    yaw = float(np.arctan2(-d[1], d[0]))  # IR x east, z south: the plan direction (E, N) is (x, -z)
    x = np.array([np.cos(yaw), 0.0, np.sin(yaw)])
    rot = np.column_stack([x, [0.0, 1.0, 0.0], np.cross(x, [0.0, 1.0, 0.0])])
    return {
        "position": np.round(at, 3).tolist(),
        "rotation": np.round(quat(rot), 6).tolist(),
        "scale": None,
        "matrix": None,
    }


def piece_transform(a: np.ndarray, b: np.ndarray, away: np.ndarray, template_len: float, height: float = 1.0) -> dict:
    """Transform of one piece from a to b (IR frame: x east, y up, z south), template x along the piece, y up, +z
    away from the road (the plan direction `away`); scaled to the piece's length (and height)."""
    x = b - a
    length = float(np.linalg.norm(x))
    x = x / length
    up = np.array([0.0, 1.0, 0.0])
    y = up - x * (up @ x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    if z @ away < 0:  # +z = cross(x, up) points right of the piece: run it the other way (e.g. on the left side)
        return piece_transform(b, a, away, template_len, height)
    rot = np.column_stack([x, y, z])
    scale = [round(length / template_len, 5), round(height, 4), 1.0]
    return {
        "position": np.round(a, 3).tolist(),
        "rotation": np.round(quat(rot), 6).tolist(),
        "scale": None if scale == [1.0, 1.0, 1.0] else scale,
        "matrix": None,
    }


def _blocks(line: np.ndarray, rng) -> list[tuple[float, np.ndarray, np.ndarray, bool, int]]:
    """Concrete blocks along a run: (m along the line, where its middle stands, its direction along (E, N, unit),
    whether that is turned round, its variant) each."""
    from .concrete_blocks import GAP, LENGTH, pick

    d = arc_length(line)
    n = max(1, int((d[-1] + GAP) / (LENGTH + GAP) + 0.5))
    if n > 1 and (d[-1] - LENGTH) / (n - 1) < LENGTH + 0.6 * GAP:
        n -= 1
    mid = np.linspace(LENGTH / 2, d[-1] - LENGTH / 2, n) if n > 1 else np.array([d[-1] / 2])

    def on(u):
        return np.array([np.interp(u, d, line[:, 0]), np.interp(u, d, line[:, 1])])

    out = []
    for u, v in zip(mid, pick(rng, n)):
        u = float(np.clip(u + rng.uniform(-1, 1) * BLOCK_JITTER[0], 0.0, d[-1]))
        x = on(min(u + LENGTH / 2, d[-1])) - on(max(u - LENGTH / 2, 0.0))
        turned = bool(rng.random() < 0.5)
        yaw = np.radians(rng.uniform(-1, 1) * BLOCK_JITTER[2]) + np.pi * turned
        c, w = np.cos(yaw), np.sin(yaw)
        x = np.array([c * x[0] - w * x[1], w * x[0] + c * x[1]]) / np.linalg.norm(x)
        out.append((u, on(u), x, turned, int(v)))
    return out


def _boulders(a: float, b: float, rng, height) -> list[tuple[float, str, float, float, float]]:
    """Boulders side by side along a rockface run from a to b (m along the road): (m along it, ROCKS name, yaw from
    the road's direction (rad), scale, half its depth across the road). Each about as high as height(m) (m above the
    foot) once ROCK_SINK of it is in the ground, within ROCK_SCALE and ROCK_MAX_PLAN; the next ROCK_STEP of its
    length along."""
    names = list(ROCKS)
    out, t = [], a
    while t <= b:
        name = names[int(rng.integers(len(names)))]
        r = ROCKS[name]
        ex, ey, z0, top = r.ex, r.ey, r.z0, r.top
        yaw = float(rng.uniform(0.0, 2.0 * np.pi))
        want = float(height(t)) / ((1.0 - ROCK_SINK) * (top - z0)) * float(rng.uniform(0.85, 1.15))
        sc = min(float(np.clip(want, *ROCK_SCALE)), ROCK_MAX_PLAN / max(ex, ey))
        cs, sn = abs(np.cos(yaw)), abs(np.sin(yaw))
        half_l, half_d = sc * (ex * cs + ey * sn) / 2, sc * (ex * sn + ey * cs) / 2
        if not out:
            t = min(a + half_l * ROCK_STEP, (a + b) / 2)
        out.append((t, name, yaw, sc, half_d))
        t += 2 * half_l * ROCK_STEP
    return out


def _sidewalk_profile_pts(profile: str, gutter: bool) -> list[tuple[float, float, str]]:
    """Cross-section points `(offset_m, dz_m, mat_tag)` for NF P 98-302 T2/A2 curb + optional CS2 gutter + asphalt deck.
    Each segment `(j -> j+1)` uses the `mat_tag` of point `j`.
    """
    is_a2 = profile == "a2"
    curb_h = SIDEWALK_HEIGHT_A2 if is_a2 else SIDEWALK_HEIGHT
    bevel = CURB_BEVEL_A2 if is_a2 else CURB_BEVEL
    pts: list[tuple[float, float, str]] = []
    if gutter:
        # CS2 concrete gutter: 250 mm wide, 15x15 mm road-side bevel, sloping -25 mm (135 -> 110 mm) toward curb
        g_w, g_dz = CS2_WIDTH, CS2_DROP
        deck_out = SIDEWALK_OUT_CS2
        pts.append((0.00, -0.025, "sidewalk_curb_1m"))  # road-side buried skirt
        pts.append((0.015, 0.00, "sidewalk_curb_1m"))   # CS2 road-side 15 mm bevel top
        pts.append((g_w, g_dz, "sidewalk_curb_1m"))     # CS2 fil d'eau at foot of curb
    else:
        g_w, g_dz = 0.0, 0.0
        deck_out = SIDEWALK_OUT
        pts.append((0.00, -0.03, "sidewalk_curb_1m"))   # road-side buried skirt
        pts.append((0.00, 0.00, "sidewalk_curb_1m"))    # road edge contact
    if is_a2:
        # A2: 8 cm x 6 cm mountable chamfer, then 7 cm flat top
        pts.append((g_w + bevel, g_dz + curb_h, "sidewalk_curb_1m"))
        pts.append((g_w + CURB_WIDTH, g_dz + curb_h, "sidewalk_asphalt"))
    else:
        # T2: 3 cm batter up to 14 cm vue with subtle 1.5 cm top arris chamfer, then 12 cm flat top
        pts.append((g_w + bevel * 0.80, g_dz + curb_h - 0.015, "sidewalk_curb_1m"))
        pts.append((g_w + bevel + 0.012, g_dz + curb_h, "sidewalk_curb_1m"))
        pts.append((g_w + CURB_WIDTH, g_dz + curb_h, "sidewalk_asphalt"))
    # Clean uniform fine-asphalt sidewalk plateau + outer buried skirt into grass verge
    pts.append((deck_out, g_dz + curb_h, "sidewalk_asphalt"))
    pts.append((deck_out + 0.02, g_dz + curb_h - 0.18, "sidewalk_asphalt"))
    return pts


def _clean_poly(en: np.ndarray, closed: bool = False) -> np.ndarray:
    """Remove consecutive near-duplicate vertices (< 5 cm) from a 2D polyline `(n, 2)`."""
    pts = np.asarray(en, dtype=np.float64).reshape(-1, 2)
    out = [pts[0]]
    for p in pts[1:]:
        if float(np.hypot(*(p - out[-1]))) > 0.05:
            out.append(p)
    if closed and len(out) > 2 and float(np.hypot(*(out[-1] - out[0]))) <= 0.05:
        out.pop()
    return np.asarray(out, dtype=np.float64)


def _resample_polyline(en: np.ndarray, step: float = FINE, closed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Resample 2D polyline `en` to max segment length `step` while preserving all corner vertices.
    For `closed=True`, returns the open ring of unique vertices `(m, 2)` plus arc lengths `(m + 1,)` including the
    closing edge back to `pts[0]`."""
    raw = _clean_poly(en, closed=closed)
    need = 3 if closed else 2
    if len(raw) < need:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    segs = list(zip(raw, np.roll(raw, -1, axis=0))) if closed else list(zip(raw[:-1], raw[1:]))
    pts_l: list[np.ndarray] = []
    for a, b in segs:
        dist = float(np.hypot(*(b - a)))
        k = max(1, int(np.ceil(dist / max(step, 0.25))))
        for j in range(k):
            t = j / k
            pts_l.append(a + (b - a) * t)
    if not closed:
        pts_l.append(raw[-1])
    pts = np.asarray(pts_l, dtype=np.float64)
    if closed:
        d = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)
        s_cum = np.concatenate([[0.0], np.cumsum(d)])
    else:
        d = np.hypot(*np.diff(pts, axis=0).T)
        s_cum = np.concatenate([[0.0], np.cumsum(d)])
    return pts, s_cum


def _miter_normals(pts: np.ndarray, sg: float, closed: bool = False, miter_cap: float = 1.8) -> np.ndarray:
    """2D miter offset vectors at each vertex of `pts` (`sg=+1` left `(-ty, tx)`, `sg=-1` right `(ty, -tx)`)."""
    n = len(pts)
    if n < 2:
        return np.zeros((n, 2), dtype=np.float64)
    if closed:
        nxt = np.roll(pts, -1, axis=0) - pts
        prv = pts - np.roll(pts, 1, axis=0)
    else:
        diffs = np.diff(pts, axis=0)
        nxt = np.vstack([diffs, diffs[-1:]])
        prv = np.vstack([diffs[:1], diffs])
    n1 = np.column_stack([-sg * prv[:, 1], sg * prv[:, 0]])
    n2 = np.column_stack([-sg * nxt[:, 1], sg * nxt[:, 0]])
    n1 /= np.maximum(np.hypot(n1[:, 0], n1[:, 1]), 1e-9)[:, None]
    n2 /= np.maximum(np.hypot(n2[:, 0], n2[:, 1]), 1e-9)[:, None]
    bis = n1 + n2
    bl = np.hypot(bis[:, 0], bis[:, 1])
    bis = np.where(bl[:, None] > 1e-6, bis / np.maximum(bl, 1e-6)[:, None], n2)
    denom = np.clip((bis * n2).sum(axis=1), 1.0 / miter_cap, 1.0)
    return bis / denom[:, None]


def _polygon_signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ear_clip_polygon(poly: np.ndarray) -> np.ndarray:
    """Robust 2D ear-clipping triangulation of a simple CCW polygon `(n, 2)` -> `(m, 3)` triangle indices."""
    n = len(poly)
    if n < 3:
        return np.zeros((0, 3), dtype=np.int64)
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int64)
    idx = list(range(n))
    tris: list[list[int]] = []

    def cross2(a, b, c) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def in_tri(p, a, b, c) -> bool:
        c1 = cross2(a, b, p)
        c2 = cross2(b, c, p)
        c3 = cross2(c, a, p)
        return c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9

    guard = n * n + 10
    while len(idx) > 3 and guard > 0:
        guard -= 1
        clipped = False
        m = len(idx)
        for k in range(m):
            ia, ib, ic = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            pa, pb, pc = poly[ia], poly[ib], poly[ic]
            if cross2(pa, pb, pc) <= 1e-9:
                continue
            if any(
                in_tri(poly[j], pa, pb, pc) for j in idx if j not in (ia, ib, ic)
            ):
                continue
            tris.append([ia, ib, ic])
            idx.pop(k)
            clipped = True
            break
        if not clipped:
            # Degenerate/collinear corner fallback: clip smallest positive/non-negative corner
            best = max(range(len(idx)), key=lambda k: cross2(poly[idx[(k - 1) % len(idx)]], poly[idx[k]], poly[idx[(k + 1) % len(idx)]]))
            ia, ib, ic = idx[(best - 1) % len(idx)], idx[best], idx[(best + 1) % len(idx)]
            tris.append([ia, ib, ic])
            idx.pop(best)
    if len(idx) == 3:
        tris.append([idx[0], idx[1], idx[2]])
    return np.asarray(tris, dtype=np.int64)


def _smooth_polyline_corners(
    en: np.ndarray,
    closed: bool = False,
    max_cut_m: float = 1.2,
    passes: int = 3,
) -> np.ndarray:
    """Round sharp clicked vertices using bounded Chaikin corner cutting so straight sides remain straight while
    corners turn into smooth continuous curves (never overshooting the convex hull)."""
    pts = _clean_poly(en, closed=closed)
    need = 3 if closed else 2
    if len(pts) < need or (not closed and len(pts) < 3):
        return pts
    cur = pts
    for p_idx in range(passes):
        n = len(cur)
        if n < 3:
            break
        frac = 0.34 if p_idx == 0 else 0.25
        cap = max_cut_m * (0.5**p_idx)
        out: list[np.ndarray] = []
        if not closed:
            out.append(cur[0])
        start = 0 if closed else 1
        end = n if closed else n - 1
        for i in range(start, end):
            prev_p = cur[(i - 1) % n]
            curr_p = cur[i]
            next_p = cur[(i + 1) % n]
            v1 = curr_p - prev_p
            v2 = next_p - curr_p
            l1 = float(np.hypot(v1[0], v1[1]))
            l2 = float(np.hypot(v2[0], v2[1]))
            if l1 < 1e-4 or l2 < 1e-4:
                out.append(curr_p)
                continue
            u1 = v1 / l1
            u2 = v2 / l2
            # Already nearly straight (< ~3 deg): keep vertex unsplit
            if float(u1[0] * u2[0] + u1[1] * u2[1]) > 0.9985:
                out.append(curr_p)
                continue
            d1 = min(l1 * frac, cap)
            d2 = min(l2 * frac, cap)
            out.append(curr_p - u1 * d1)
            out.append(curr_p + u2 * d2)
        if not closed:
            out.append(cur[-1])
        cur = _clean_poly(np.asarray(out, dtype=np.float64), closed=closed)
    return cur


def _points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon test for `(k, 2)` points against closed ring `(m, 2)`."""
    x = pts[:, 0]
    y = pts[:, 1]
    px = poly[:, 0]
    py = poly[:, 1]
    qx = np.roll(px, -1)
    qy = np.roll(py, -1)
    inside = np.zeros(len(pts), dtype=bool)
    for i in range(len(poly)):
        yi, yj = py[i], qy[i]
        xi, xj = px[i], qx[i]
        cond = (yi > y) != (yj > y)
        if not np.any(cond):
            continue
        x_int = xi + (y[cond] - yi) * (xj - xi) / (yj - yi)
        inside[cond] ^= x[cond] < x_int
    return inside


def _min_dist_to_poly_edges(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each point in `(k, 2)` to any edge of closed polygon `(m, 2)`."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-12)
    min_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    for i in range(len(poly)):
        ap = pts - a[i]
        t = np.clip((ap[:, 0] * ab[i, 0] + ap[:, 1] * ab[i, 1]) / ab2[i], 0.0, 1.0)
        dx = ap[:, 0] - t * ab[i, 0]
        dy = ap[:, 1] - t * ab[i, 1]
        min_d2 = np.minimum(min_d2, dx * dx + dy * dy)
    return np.sqrt(min_d2)


def _triangulate_island_fill(inner_en: np.ndarray, spacing: float = 0.70) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate closed CCW polygon `inner_en` `(m, 2)` with interior Steiner grid vertices so the top deck follows
    the underlying terrain/road height everywhere instead of bridging straight across bumps."""
    n = len(inner_en)
    if n < 3:
        return inner_en, np.zeros((0, 3), dtype=np.int64)
    min_xy = inner_en.min(axis=0)
    max_xy = inner_en.max(axis=0)
    xs = np.arange(min_xy[0] + spacing * 0.5, max_xy[0], spacing)
    ys = np.arange(min_xy[1] + spacing * 0.5, max_xy[1], spacing)
    interior = np.zeros((0, 2), dtype=np.float64)
    if len(xs) > 0 and len(ys) > 0:
        gx, gy = np.meshgrid(xs, ys)
        cand = np.column_stack([gx.ravel(), gy.ravel()])
        # Cap candidate count for huge polygons by coarsening spacing if needed
        if len(cand) > 25000:
            scale = float(np.sqrt(len(cand) / 10000.0))
            xs = np.arange(min_xy[0] + spacing * scale * 0.5, max_xy[0], spacing * scale)
            ys = np.arange(min_xy[1] + spacing * scale * 0.5, max_xy[1], spacing * scale)
            gx, gy = np.meshgrid(xs, ys)
            cand = np.column_stack([gx.ravel(), gy.ravel()])
        inside = _points_in_polygon(cand, inner_en)
        if np.any(inside):
            c_in = cand[inside]
            d_edge = _min_dist_to_poly_edges(c_in, inner_en)
            interior = c_in[d_edge >= 0.22]
    if len(interior) == 0:
        return inner_en, _ear_clip_polygon(inner_en)
    all_pts = np.vstack([inner_en, interior])
    try:
        simplices = Delaunay(all_pts, qhull_options="Qbb Qc Qz Q12").simplices
    except Exception:
        return inner_en, _ear_clip_polygon(inner_en)
    # Keep triangles strictly inside `inner_en`: test centroid and 3 edge midpoints shrunk slightly inward
    p0, p1, p2 = all_pts[simplices[:, 0]], all_pts[simplices[:, 1]], all_pts[simplices[:, 2]]
    cen = (p0 + p1 + p2) / 3.0
    m01 = 0.45 * p0 + 0.45 * p1 + 0.10 * p2
    m12 = 0.45 * p1 + 0.45 * p2 + 0.10 * p0
    m20 = 0.45 * p2 + 0.45 * p0 + 0.10 * p1
    keep = (
        _points_in_polygon(cen, inner_en)
        & _points_in_polygon(m01, inner_en)
        & _points_in_polygon(m12, inner_en)
        & _points_in_polygon(m20, inner_en)
    )
    tris = simplices[keep]
    if len(tris) == 0:
        return inner_en, _ear_clip_polygon(inner_en)
    return all_pts, tris.astype(np.int64)


def _sidewalk_island_profile(profile: str, gutter: bool) -> list[tuple[float, float, str]]:
    """Cross-section `(offset_inward_m, dz_m, material)` around a closed sidewalk island perimeter (offset 0 = curb face;
    negative = outside gutter on road; positive = inward across the 15 cm curb top)."""
    if profile == "a2":
        curb = [(0.0, 0.0, "sidewalk_curb_1m"), (0.08, 0.06, "sidewalk_curb_1m"), (0.15, 0.06, "sidewalk_curb_1m")]
    else:
        curb = [
            (0.0, 0.0, "sidewalk_curb_1m"),
            (0.03, 0.14, "sidewalk_curb_1m"),
            (0.15, 0.14, "sidewalk_curb_1m"),
        ]
    if gutter:
        return [
            (-0.25, 0.0, "sidewalk_curb_1m"),
            (-0.015, -0.025, "sidewalk_curb_1m"),
            *[(o, z - 0.025, m) for o, z, m in curb],
        ]
    return curb


def _build_free_sidewalk_mesh(
    line_en: np.ndarray,
    sg: float,
    ox: float,
    oy: float,
    profile: str,
    gutter: bool,
    closed: bool,
    fill: str,
    ground_fn,
) -> tuple[TexturedMesh | None, list[float] | None, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Build visual `TexturedMesh` AND driveable collision triangles (world IR coords) for a free/mixed open sidewalk
    or a closed traffic island (`closed=True`, interior fill `"asphalt" | "concrete" | "grass"`)."""
    raw = _clean_poly(line_en, closed=closed)
    if len(raw) < (3 if closed else 2):
        return None, None, {}
    if closed and _polygon_signed_area(raw) < 0.0:
        raw = raw[::-1].copy()
    smooth = _smooth_polyline_corners(raw, closed=closed, max_cut_m=1.1 if closed else 0.9, passes=3)
    pts, s_cum = _resample_polyline(smooth, step=0.35, closed=closed)
    if len(pts) < (3 if closed else 2):
        return None, None, {}
    # Closed island: CCW -> sg=+1 points strictly inward; open run: user's side sg
    dir_sg = 1.0 if closed else sg
    away = _miter_normals(pts, dir_sg, closed=closed, miter_cap=1.35)
    z0 = ground_fn(pts)
    origin_ir = np.array([float(pts[0, 0] - ox), float(z0[0]), float(oy - pts[0, 1])], dtype=np.float64)
    lift = 0.008 if closed else 0.006  # proud of driveable collision surface (zero Z-fighting, flush feel)

    sec = _sidewalk_island_profile(profile, gutter) if closed else _sidewalk_profile_pts(profile, gutter)
    if closed:
        taper = np.ones(len(pts), dtype=np.float64)
    else:
        total_len = float(s_cum[-1])
        taper = np.clip(np.minimum(s_cum, total_len - s_cum) / max(SIDEWALK_TAPER, 0.5), 0.0, 1.0)
        # Add clean outer back vertical drop skirt so open free sidewalk never shows an open hollow edge
        top_o, top_z, _ = sec[-1]
        sec = [*sec, (top_o + 0.02, -0.08, "sidewalk_asphalt")]

    v_cum = [0.0]
    for j in range(len(sec) - 1):
        v_cum.append(v_cum[-1] + float(np.hypot(sec[j + 1][0] - sec[j][0], sec[j + 1][1] - sec[j][1])))

    rings_vis = []
    rings_col = []
    for off_m, dz_m, _ in sec:
        en = pts + away * off_m
        z_base = ground_fn(en) if closed else z0
        zz_col = z_base + dz_m * taper
        zz_vis = zz_col + lift
        rings_vis.append(np.column_stack([en[:, 0] - ox, zz_vis, oy - en[:, 1]]) - origin_ir)
        rings_col.append(np.column_stack([en[:, 0] - ox, zz_col, oy - en[:, 1]]))
    rings_vis = np.stack(rings_vis, axis=1)  # (n_pts, n_sec, 3)
    rings_col = np.stack(rings_col, axis=1)

    pos_l: list[list[float]] = []
    nrm_l: list[list[float]] = []
    uv_l: list[list[float]] = []
    prims: dict[str, list[list[int]]] = {}
    col_verts: dict[str, list[np.ndarray]] = {}
    col_tris: dict[str, list[np.ndarray]] = {}

    def add_col_tri(code: str, a3: np.ndarray, b3: np.ndarray, c3: np.ndarray) -> None:
        cr = np.cross(b3 - a3, c3 - a3)
        if cr[1] < 0.0:
            b3, c3 = c3, b3
            cr = -cr
        if cr[1] <= 1e-9:
            return
        vl = col_verts.setdefault(code, [])
        tl = col_tris.setdefault(code, [])
        base = len(vl)
        vl.extend([a3, b3, c3])
        tl.append(np.array([base, base + 1, base + 2], dtype=np.int64))

    n_seg = len(pts) if closed else len(pts) - 1
    for j in range(len(sec) - 1):
        mat = sec[j][2]
        do = sec[j + 1][0] - sec[j][0]
        dz = sec[j + 1][1] - sec[j][1]
        n_out_o, n_out_z = -dz, do
        is_back_skirt = (not closed) and (j == len(sec) - 2)
        for k in range(n_seg):
            k1 = (k + 1) % len(pts)
            p00, p10, p11, p01 = rings_vis[k, j], rings_vis[k1, j], rings_vis[k1, j + 1], rings_vis[k, j + 1]
            aw = 0.5 * (away[k] + away[k1])
            ref = np.array([aw[0] * n_out_o, n_out_z, -aw[1] * n_out_o], dtype=np.float64)
            if is_back_skirt:
                ref = np.array([aw[0], 0.0, -aw[1]], dtype=np.float64)
            cr = np.cross(p10 - p00, p11 - p00)
            u0, u1 = float(s_cum[k]), float(s_cum[k + 1])
            v0, v1 = float(v_cum[j]), float(v_cum[j + 1])
            if float(np.dot(cr, ref)) < 0.0:
                q = (p00, p01, p11, p10)
                if mat == "sidewalk_asphalt":
                    uvs = [[u0 * 0.5, v0 * 0.5], [u0 * 0.5, v1 * 0.5], [u1 * 0.5, v1 * 0.5], [u1 * 0.5, v0 * 0.5]]
                else:
                    uvs = [[u0, v0 * 2.0], [u0, v1 * 2.0], [u1, v1 * 2.0], [u1, v0 * 2.0]]
                n = np.cross(q[1] - q[0], q[2] - q[0])
            else:
                q = (p00, p10, p11, p01)
                if mat == "sidewalk_asphalt":
                    uvs = [[u0 * 0.5, v0 * 0.5], [u1 * 0.5, v0 * 0.5], [u1 * 0.5, v1 * 0.5], [u0 * 0.5, v1 * 0.5]]
                else:
                    uvs = [[u0, v0 * 2.0], [u1, v0 * 2.0], [u1, v1 * 2.0], [u0, v1 * 2.0]]
                n = cr
            ln = float(np.linalg.norm(n)) or 1.0
            nv = (n / ln).astype(np.float32).tolist()
            i0 = len(pos_l)
            pos_l.extend([v.astype(np.float32).tolist() for v in q])
            nrm_l.extend([nv, nv, nv, nv])
            uv_l.extend(uvs)
            tri_list = prims.setdefault(mat, [])
            tri_list.append([i0, i0 + 1, i0 + 2])
            tri_list.append([i0, i0 + 2, i0 + 3])
            if not is_back_skirt:
                c00, c10, c11, c01 = rings_col[k, j], rings_col[k1, j], rings_col[k1, j + 1], rings_col[k, j + 1]
                add_col_tri("DitchConcreteHard", c00, c10, c11)
                add_col_tri("DitchConcreteHard", c00, c11, c01)

    # Closed island interior top deck fill ("asphalt" | "concrete" | "grass")
    if closed:
        top_off, top_dz, _ = sec[-1]
        inner_en = pts + away * top_off
        # Keep interior polygon valid even on very skinny tips (clamp inward shift if area collapses)
        if _polygon_signed_area(inner_en) <= 0.05:
            inner_en = pts.copy()
        fill_mat = {
            "asphalt": "sidewalk_asphalt",
            "concrete": "sidewalk_concrete",
            "grass": "sidewalk_grass",
        }.get(fill or "asphalt", "sidewalk_asphalt")
        fill_col = "GRS+" if fill == "grass" else "DitchConcreteHard"
        uv_scale = 0.5 if fill_mat != "sidewalk_grass" else 0.4
        fill_en, f_tris = _triangulate_island_fill(inner_en, spacing=0.70)
        z_in_col = ground_fn(fill_en) + top_dz
        z_in_vis = z_in_col + lift
        p_in_vis = np.column_stack([fill_en[:, 0] - ox, z_in_vis, oy - fill_en[:, 1]]) - origin_ir
        p_in_col = np.column_stack([fill_en[:, 0] - ox, z_in_col, oy - fill_en[:, 1]])
        for ia, ib, ic in f_tris:
            pa, pb, pc = p_in_vis[ia], p_in_vis[ib], p_in_vis[ic]
            cr = np.cross(pb - pa, pc - pa)
            if cr[1] < 0.0:
                pb, pc = pc, pb
                ib, ic = ic, ib
                cr = -cr
            ln = float(np.linalg.norm(cr)) or 1.0
            nv = (cr / ln).astype(np.float32).tolist()
            base = len(pos_l)
            pos_l.extend([pa.astype(np.float32).tolist(), pb.astype(np.float32).tolist(), pc.astype(np.float32).tolist()])
            nrm_l.extend([nv, nv, nv])
            uv_l.extend([
                [float(pa[0] * uv_scale), float(pa[2] * uv_scale)],
                [float(pb[0] * uv_scale), float(pb[2] * uv_scale)],
                [float(pc[0] * uv_scale), float(pc[2] * uv_scale)],
            ])
            prims.setdefault(fill_mat, []).append([base, base + 1, base + 2])
            add_col_tri(fill_col, p_in_col[ia], p_in_col[ib], p_in_col[ic])

    mesh = TexturedMesh(
        positions=np.asarray(pos_l, dtype=np.float32),
        normals=np.asarray(nrm_l, dtype=np.float32),
        uvs=np.asarray(uv_l, dtype=np.float32),
        primitives={k: np.asarray(v, dtype=np.uint32) for k, v in prims.items()},
    )
    col_out = {
        code: (np.asarray(col_verts[code], dtype=np.float64), np.asarray(col_tris[code], dtype=np.int64))
        for code in col_verts
        if col_tris.get(code)
    }
    return mesh, [round(float(origin_ir[0]), 3), round(float(origin_ir[1]), 3), round(float(origin_ir[2]), 3)], col_out


def append_free_sidewalk_collision(
    pos: np.ndarray,
    prims: dict[str, np.ndarray],
    plan: Plan,
    ground,
    built,
    origin: tuple[float, float],
    surfaces: dict[str, str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Append driveable collision triangles (`DitchConcreteHard` / `GRS+`) for free/mixed open sidewalks and closed
    traffic islands into `(pos, prims)` before `collision.glb` is written."""
    ox, oy = origin

    def on_built(en: np.ndarray) -> np.ndarray:
        z = ground.sample(en[:, 0], en[:, 1])
        z = np.where(np.isnan(z), 0.0, z)
        if built is None:
            return z
        on = built.height(en, z)
        return np.where(np.isnan(on), z, on)

    extra_v: list[np.ndarray] = [pos]
    out_prims = {k: v.copy() for k, v in prims.items()}
    v_off = len(pos)
    terrain_code = surfaces.get("terrain", "GRS+")
    for r in plan.runs:
        if r["kind"] != SIDEWALK_KIND or r.get("line_en") is None:
            continue
        sg = SIDES[r["side"]]
        _, _, col_map = _build_free_sidewalk_mesh(
            np.asarray(r["line_en"], dtype=np.float64),
            sg,
            ox,
            oy,
            r.get("profile") or "t2",
            bool(r.get("gutter")),
            bool(r.get("closed")),
            r.get("fill") or "asphalt",
            on_built,
        )
        for raw_code, (vv, tt) in col_map.items():
            code = terrain_code if raw_code == "GRS+" else raw_code
            extra_v.append(vv.astype(pos.dtype))
            shifted = tt + v_off
            out_prims[code] = np.vstack([out_prims[code], shifted]) if code in out_prims else shifted
            v_off += len(vv)
    return (np.vstack(extra_v) if len(extra_v) > 1 else pos), out_prims


def _build_sidewalk_mesh(
    t: np.ndarray,
    point_fn,
    sg: float,
    ox: float,
    oy: float,
    profile: str,
    gutter: bool,
    a: float,
    b: float,
    edge_z_fn=None,
) -> tuple[TexturedMesh, list[float]]:
    """Extruded 3D visual sidewalk mesh (IR local coords around start point) with exact 1.00 m curb/CS2 joints."""
    sec = _sidewalk_profile_pts(profile, gutter)
    lift = 0.004  # m proud of collision surface (4 mm: avoids Z-fighting in UE without wheels/spectators sinking)
    # Compute smooth end-ramp factor ("bateau") over SIDEWALK_TAPER at ends
    taper = np.minimum(np.minimum(t - a, b - t) / max(SIDEWALK_TAPER, 0.5), 1.0)
    taper = np.clip(taper, 0.0, 1.0)
    # Sample world positions for every cross-section ring along t, anchored to exact built collision edge height
    en0, z0, away0 = point_fn(t, sg, 0.0)
    if edge_z_fn is not None:
        z0 = edge_z_fn(en0, z0)
    origin_ir = np.array([float(en0[0, 0] - ox), float(z0[0]), float(oy - en0[0, 1])], dtype=np.float64)
    # Cumulative arc-length along the curb face for exact 1.00 m repeat
    step_d = np.hypot(np.diff(en0[:, 0]), np.diff(en0[:, 1]))
    s_cum = np.concatenate([[0.0], np.cumsum(step_d)])
    # Cumulative cross-section v distance per segment
    v_cum = [0.0]
    for j in range(len(sec) - 1):
        v_cum.append(v_cum[-1] + float(np.hypot(sec[j + 1][0] - sec[j][0], sec[j + 1][1] - sec[j][1])))

    rings = []  # (n_t, n_sec, 3) in IR local space
    for off_m, dz_m, _ in sec:
        en = en0 + away0 * off_m
        zz = z0 + dz_m * taper + lift
        p_ir = np.column_stack([en[:, 0] - ox, zz, oy - en[:, 1]]) - origin_ir
        rings.append(p_ir)
    rings = np.stack(rings, axis=1)  # (n_t, n_sec, 3)

    pos_l: list[list[float]] = []
    nrm_l: list[list[float]] = []
    uv_l: list[list[float]] = []
    prims: dict[str, list[list[int]]] = {}

    for j in range(len(sec) - 1):
        mat = sec[j][2]
        # Expected outward normal direction in cross-section: upward (+Y) and slightly toward road (-away)
        do = sec[j + 1][0] - sec[j][0]
        dz = sec[j + 1][1] - sec[j][1]
        # 2D perpendicular pointing up (+dz->-o, +do->+z): (-dz, +do) in (outward, up)
        n_out_o, n_out_z = -dz, do
        for k in range(len(t) - 1):
            p00 = rings[k, j]
            p10 = rings[k + 1, j]
            p11 = rings[k + 1, j + 1]
            p01 = rings[k, j + 1]
            # Reference outward vector in IR space (x east, y up, z south)
            aw = 0.5 * (away0[k] + away0[k + 1])
            ref = np.array([aw[0] * n_out_o, n_out_z, -aw[1] * n_out_o], dtype=np.float64)
            cr = np.cross(p10 - p00, p11 - p00)
            if float(np.dot(cr, ref)) < 0.0:
                q = (p00, p01, p11, p10)
                u0, u1 = (s_cum[k], s_cum[k + 1])
                v0, v1 = (v_cum[j], v_cum[j + 1])
                if mat == "sidewalk_asphalt":
                    uvs = [[u0 * 0.5, v0 * 0.5], [u0 * 0.5, v1 * 0.5], [u1 * 0.5, v1 * 0.5], [u1 * 0.5, v0 * 0.5]]
                else:
                    uvs = [[u0, v0 * 2.0], [u0, v1 * 2.0], [u1, v1 * 2.0], [u1, v0 * 2.0]]
                n = np.cross(q[1] - q[0], q[2] - q[0])
            else:
                q = (p00, p10, p11, p01)
                u0, u1 = (s_cum[k], s_cum[k + 1])
                v0, v1 = (v_cum[j], v_cum[j + 1])
                if mat == "sidewalk_asphalt":
                    uvs = [[u0 * 0.5, v0 * 0.5], [u1 * 0.5, v0 * 0.5], [u1 * 0.5, v1 * 0.5], [u0 * 0.5, v1 * 0.5]]
                else:
                    uvs = [[u0, v0 * 2.0], [u1, v0 * 2.0], [u1, v1 * 2.0], [u0, v1 * 2.0]]
                n = cr
            ln = float(np.linalg.norm(n)) or 1.0
            nv = (n / ln).astype(np.float32).tolist()
            i0 = len(pos_l)
            pos_l.extend([v.astype(np.float32).tolist() for v in q])
            nrm_l.extend([nv, nv, nv, nv])
            uv_l.extend(uvs)
            tri_list = prims.setdefault(mat, [])
            tri_list.append([i0, i0 + 1, i0 + 2])
            tri_list.append([i0, i0 + 2, i0 + 3])

    mesh = TexturedMesh(
        positions=np.asarray(pos_l, dtype=np.float32),
        normals=np.asarray(nrm_l, dtype=np.float32),
        uvs=np.asarray(uv_l, dtype=np.float32),
        primitives={k: np.asarray(v, dtype=np.uint32) for k, v in prims.items()},
    )
    return mesh, [round(float(origin_ir[0]), 3), round(float(origin_ir[1]), 3), round(float(origin_ir[2]), 3)]


def build_objects(
    plan: Plan,
    dtm,
    cl: np.ndarray,  # (n, 3) E, N, deck height (the plan's samples)
    hw,  # (left, right) half widths per sample, as plan_roadside's
    crossfall: np.ndarray,
    origin: tuple[float, float],  # IR origin (easting, northing)
    s0: float,
    s1: float,
    ground=None,  # the ground as the terrain mesh has it (terrain_mesh.HeldGround), or None: dtm
    built=None,  # the collision mesh (mesh_ground.MeshGround), which the LINE_PROPS stand on, or None: ground
    mat_bank: CustomMaterialBank | None = None,
) -> tuple[dict | None, dict, list[dict]]:
    """The IR `objects` block for the exported part s0..s1 (None when nothing is placed there): guardrails, walls and
    parapets in pieces, rockfaces as boulders. The render prototypes
    (template -> (positions, normals, triangles, material)) and the runs as lines (E, N) for a preview file. Each
    stands on `ground` (a ditch's lip held down there), its size from the terrain model (dtm); fences and barriers on
    `built`, the ground as it was made (the start's level ground, the verge)."""
    ground = dtm if ground is None else ground
    s = plan.s
    left = left_normals(cl)
    hws = _half_widths(hw)
    ox, oy = origin
    instances, lines = [], []
    used: set[str] = set()
    extra_tpls: dict[str, dict] = {}
    extra_meshes: dict[str, TexturedMesh] = {}

    def at(t, arr):
        return np.interp(t, s, arr)

    def point(t: np.ndarray, sg: float, o: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Plan points o m beyond the edge, the edge height there, and the outward plan direction."""
        lx, ly = at(t, left[:, 0]), at(t, left[:, 1])
        nl = np.hypot(lx, ly)
        lx, ly = lx / nl, ly / nl
        h = at(t, hws["left" if sg > 0 else "right"])
        e = at(t, cl[:, 0]) + sg * lx * (h + o)
        n = at(t, cl[:, 1]) + sg * ly * (h + o)
        z_edge = at(t, cl[:, 2]) + at(t, crossfall) * sg * h
        return np.column_stack([e, n]), z_edge, np.column_stack([sg * lx, sg * ly])

    def sample(g, en: np.ndarray, z_edge: np.ndarray) -> np.ndarray:
        z = g.sample(en[:, 0], en[:, 1])
        return np.where(np.isnan(z), z_edge, z)

    def on_built(en: np.ndarray, near: np.ndarray) -> np.ndarray:
        z = sample(ground, en, near)
        if built is None:
            return z
        on = built.height(en, z)
        return np.where(np.isnan(on), z, on)

    def drop(u: float, sg: float) -> float:
        """m the ground at a wall's foot is held down at u (a ditch's lip in front of a rockface)."""
        en, z_edge, _ = point(np.array([u]), sg, WALL_FOOT)
        return float((sample(dtm, en, z_edge) - sample(ground, en, z_edge))[0])

    def ir(en: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.column_stack([en[:, 0] - ox, z, oy - en[:, 1]])

    for sw_idx, r in enumerate(plan.runs):
        if r["kind"] == "ditch":
            continue
        if r.get("line_en") is not None:
            line_en = np.asarray(r["line_en"], dtype=np.float64)
            closed = bool(r.get("closed"))
            sg = SIDES[r["side"]]
            if r["kind"] == SIDEWALK_KIND:
                sw_mesh, sw_orig, _ = _build_free_sidewalk_mesh(
                    line_en,
                    sg,
                    ox,
                    oy,
                    r.get("profile") or "t2",
                    bool(r.get("gutter")),
                    closed,
                    r.get("fill") or "asphalt",
                    lambda q: on_built(q, np.zeros(len(q), dtype=np.float64)),
                )
                if sw_mesh is None or sw_orig is None:
                    continue
                tpl = f"{SIDEWALK_TEMPLATE}{sw_idx}"
                extra_tpls[tpl] = {"on_road": True, **template(tpl, "acr-map-generator sidewalk", [], None, decor=True)}
                extra_meshes[tpl] = sw_mesh
                if mat_bank is not None:
                    mat_bank.register_many(sidewalk_materials())
                instances.append(
                    {
                        "id": f"sidewalk_{r['side']}_{int(r['from_m'])}_{sw_idx}",
                        "template": tpl,
                        "kind": "basic",
                        "tag": None,
                        "transform": {
                            "position": sw_orig,
                            "rotation": [0.0, 0.0, 0.0, 1.0],
                            "scale": [1.0, 1.0, 1.0],
                            "matrix": None,
                        },
                    }
                )
                en_pts = _clean_poly(line_en, closed=closed)
                if closed and len(en_pts) >= 3:
                    en_pts = np.vstack([en_pts, en_pts[:1]])
                if len(en_pts) > 1:
                    lines.append({**r, "line": en_pts.tolist()})
                continue
            if r["kind"] in (TAPE_LINE, BARBED_WIRE, SAFETY_NET):
                en_pts = _clean_poly(line_en, closed=closed)
                if closed and len(en_pts) >= 3:
                    en_pts = np.vstack([en_pts, en_pts[:1]])
                if len(en_pts) > 1:
                    lines.append({**r, "line": en_pts.tolist()})
                continue
            if r["kind"] == HEDGE_KIND:
                en, _ = _resample_polyline(line_en, step=HEDGE_STEP, closed=closed)
                if len(en) < 2:
                    continue
                rng = np.random.default_rng(_seed(f"hedge_free {sw_idx}"))
                names = list(HEDGE_BUSHES)
                z = on_built(en, np.zeros(len(en), dtype=np.float64)) - HEDGE_SINK
                wave = 2.0 + 0.5 * np.sin(np.arange(len(en)) * 0.4) + rng.uniform(-0.3, 0.3, len(en))
                for i, (p_en, zi, target_h) in enumerate(zip(en, z, wave)):
                    bname = names[int(rng.integers(len(names)))]
                    _, native_h, _ = HEDGE_BUSHES[bname]
                    sc = round(float(np.clip(target_h / native_h, 0.65, 1.15)), 3)
                    tpl = HEDGE_TEMPLATE + bname
                    used.add(tpl)
                    instances.append(
                        {
                            "id": f"hedge_free_{sw_idx}_{i}",
                            "template": tpl,
                            "kind": "basic",
                            "tag": None,
                            "transform": {
                                "position": [round(float(p_en[0] - ox), 3), round(float(zi), 3), round(float(oy - p_en[1]), 3)],
                                "rotation": yaw_quat(float(rng.uniform(0.0, 2.0 * np.pi))),
                                "scale": [sc, sc, sc],
                                "matrix": None,
                            },
                        }
                    )
                lines.append({**r, "line": en.tolist()})
                continue
            if r["kind"] == "rockface":
                en, _ = _resample_polyline(line_en, step=2.0, closed=closed)
                if len(en) < 2:
                    continue
                rng = np.random.default_rng(_seed(f"rock_free {sw_idx}"))
                names = list(ROCKS)
                z = on_built(en, np.zeros(len(en), dtype=np.float64))
                for i, (p_en, zi) in enumerate(zip(en, z)):
                    bname = names[int(rng.integers(len(names)))]
                    rk = ROCKS[bname]
                    sc = round(float(rng.uniform(0.75, 1.15)), 3)
                    y = float(zi) - ROCK_SINK * (rk.top - rk.z0) * sc - rk.z0 * sc
                    tpl = ROCK_TEMPLATE + bname
                    used.add(tpl)
                    instances.append(
                        {
                            "id": f"rockface_free_{sw_idx}_{i}",
                            "template": tpl,
                            "kind": "basic",
                            "tag": None,
                            "transform": {
                                "position": [round(float(p_en[0] - ox), 3), round(y, 3), round(float(oy - p_en[1]), 3)],
                                "rotation": yaw_quat(float(rng.uniform(0.0, 2.0 * np.pi))),
                                "scale": [sc, sc, sc],
                                "matrix": None,
                            },
                        }
                    )
                lines.append({**r, "line": en.tolist()})
                continue
            # LINE_PROPS, guardrail, wall, parapet along free/mixed (open or closed) polyline
            en_open, s_poly = _resample_polyline(line_en, step=FINE, closed=closed)
            if len(en_open) < 2:
                continue
            away_v = _miter_normals(en_open, sg, closed=closed, miter_cap=1.5)
            away_v /= np.maximum(np.hypot(away_v[:, 0], away_v[:, 1]), 1e-9)[:, None]
            en = np.vstack([en_open, en_open[:1]]) if closed else en_open
            away = np.vstack([away_v, away_v[:1]]) if closed else away_v
            away3 = np.column_stack([away[:, 0], np.zeros(len(away)), -away[:, 1]])
            if r["kind"] in LINE_PROPS:
                lp = LINE_PROPS[r["kind"]]
                tpl = LINE_TEMPLATE + r["kind"]
                used.add(tpl)
                z = feet_height(lambda q: on_built(q, np.zeros(len(q), dtype=np.float64)), en, away, lp.feet)
                p = ir(en, z - lp.sink)
                cut = pieces(en, lp.seg)
                for i, (ia, ib) in enumerate(cut):
                    instances.append(
                        {
                            "id": f"{r['kind']}_free_{sw_idx}_{i}",
                            "template": tpl,
                            "kind": "basic",
                            "tag": None,
                            "transform": piece_transform(p[ia], p[ib], away3[ia : ib + 1].mean(axis=0), lp.seg),
                        }
                    )
                if lp.post:
                    used.add(tpl + POST_TEMPLATE)
                    ends = [cut[0][0], *(ib for _, ib in cut)]
                    if closed and len(ends) > 1:
                        ends = ends[:-1]
                    for i, k in enumerate(ends):
                        instances.append(
                            {
                                "id": f"{r['kind']}_free_{sw_idx}_post_{i}",
                                "template": tpl + POST_TEMPLATE,
                                "kind": "basic",
                                "tag": None,
                                "transform": post_transform(p[k], en[max(k - 1, 0)], en[min(k + 1, len(en) - 1)]),
                            }
                        )
                lines.append({**r, "line": en.tolist()})
                continue
            guard = r["kind"] == "guardrail"
            seg, tpl, sink_v = {
                "guardrail": (GUARD_SEG, GUARD_TEMPLATE, 0.0),
                "wall": (WALL_SEG, WALL_TEMPLATE, WALL_SINK),
                "parapet": (PARAPET_SEG, PARAPET_TEMPLATE, PARAPET_SINK),
            }[r["kind"]]
            used.add(tpl)
            z_g = on_built(en, np.zeros(len(en), dtype=np.float64))
            if guard:
                total_p = float(s_poly[-1])
                ramp = min(GUARD_RAMP, total_p / 3) if not closed else 0.0
                if ramp > 0.0:
                    sp = s_poly if not closed else s_poly
                    sd = np.clip((ramp - sp) / ramp, 0, 1) + np.clip((sp - (total_p - ramp)) / ramp, 0, 1)
                    z = z_g + SHOULDER_DZ - GUARD_RAMP_DROP * sd
                else:
                    z = z_g + SHOULDER_DZ
                p = ir(en, z)
                for i, (ia, ib) in enumerate(pieces(en, seg)):
                    instances.append(
                        {
                            "id": f"guardrail_free_{sw_idx}_{i}",
                            "template": tpl,
                            "kind": "basic",
                            "tag": None,
                            "transform": piece_transform(p[ia], p[ib], away3[ia : ib + 1].mean(axis=0), seg, 1.0),
                        }
                    )
            else:
                tall_h = PARAPET_HEIGHT if r["kind"] == "parapet" else 1.8
                p = ir(en, z_g + tall_h)
                for i, (ia, ib) in enumerate(pieces(en, seg)):
                    x_v = p[ib] - p[ia]
                    x_v = x_v / max(float(np.linalg.norm(x_v)), 1e-9)
                    up_v = np.array([0.0, 1.0, 0.0]) - x_v * x_v[1]
                    up_v /= max(float(np.linalg.norm(up_v)), 1e-9)
                    tall_s = round(float((tall_h + sink_v) / max(up_v[1], 0.2)), 3)
                    instances.append(
                        {
                            "id": f"{r['kind']}_free_{sw_idx}_{i}",
                            "template": tpl,
                            "kind": "basic",
                            "tag": None,
                            "transform": piece_transform(
                                p[ia] - tall_s * up_v, p[ib] - tall_s * up_v, away3[ia : ib + 1].mean(axis=0), seg, tall_s
                            ),
                        }
                    )
            lines.append({**r, "line": en.tolist()})
            continue
        if r["kind"] == SIDEWALK_KIND:
            a, b = max(r["from_m"], s0), min(r["to_m"], s1)
            if b - a < 1.0:
                continue
            sg = SIDES[r["side"]]
            t_sw = np.linspace(a, b, max(3, int(np.ceil((b - a) / FINE)) + 1))
            sw_mesh, sw_orig = _build_sidewalk_mesh(
                t_sw, point, sg, ox, oy, r.get("profile") or "t2", bool(r.get("gutter")), a, b, edge_z_fn=on_built
            )
            tpl = f"{SIDEWALK_TEMPLATE}{sw_idx}"
            extra_tpls[tpl] = {"on_road": True, **template(tpl, "acr-map-generator sidewalk", [], None, decor=True)}
            extra_meshes[tpl] = sw_mesh
            if mat_bank is not None:
                mat_bank.register_many(sidewalk_materials())
            instances.append(
                {
                    "id": f"sidewalk_{r['side']}_{int(a)}_{sw_idx}",
                    "template": tpl,
                    "kind": "basic",
                    "tag": None,
                    "transform": {
                        "position": sw_orig,
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "scale": [1.0, 1.0, 1.0],
                        "matrix": None,
                    },
                }
            )
            continue
        a, b = max(r["from_m"], s0), min(r["to_m"], s1)
        if b - a < 1.0:
            continue
        sg = SIDES[r["side"]]
        if r["kind"] == "rockface":  # boulders side by side along the cut's foot
            rng = np.random.default_rng(_seed(f"rockface {r['side']} {r['from_m']:.0f}"))
            height = plan.rockface[r["side"]]
            run_line = []
            # as high above a held-down lip as above the cut's foot, plus the cut between the two
            tall = lambda u, h=height, sg=sg: at(u, h) + drop(u, sg)  # noqa: E731
            for i, (t, name, yaw, sc, half_d) in enumerate(_boulders(a, b, rng, tall)):
                en, z_edge, away = point(np.array([t]), sg, WALL_FOOT)
                foot = float(sample(ground, en, z_edge)[0])
                c = en[0] + away[0] * half_d  # its front at the foot
                z0, top = ROCKS[name].z0, ROCKS[name].top
                y = foot - ROCK_SINK * (top - z0) * sc - z0 * sc
                tx, ty = at(t + 0.5, cl[:, 0]) - at(t - 0.5, cl[:, 0]), at(t + 0.5, cl[:, 1]) - at(t - 0.5, cl[:, 1])
                tpl = ROCK_TEMPLATE + name
                used.add(tpl)
                instances.append(
                    {
                        "id": f"rockface_{r['side']}_{int(a)}_{i}",
                        "template": tpl,
                        "kind": "basic",
                        "tag": None,
                        "transform": {
                            "position": [round(float(c[0] - ox), 3), round(y, 3), round(float(oy - c[1]), 3)],
                            "rotation": yaw_quat(float(np.arctan2(ty, tx)) + yaw),
                            "scale": [round(sc, 3)] * 3,
                            "matrix": None,
                        },
                    }
                )
                run_line.append(en[0].tolist())
            lines.append({**r, "from_m": a, "to_m": b, "line": run_line})
            continue
        if r["kind"] in (TAPE_LINE, BARBED_WIRE, SAFETY_NET):
            en = tape_points(cl, hw, s, r["side"], a, b, r.get("offset_m"))
            if len(en) > 1:
                lines.append({**r, "from_m": a, "to_m": b, "line": en.tolist()})
            continue
        if r["kind"] == HEDGE_KIND:  # organic multi-bush hedgerow, drive-through decor
            rng = np.random.default_rng(_seed(f"hedge {r['side']} {r['from_m']:.0f}"))
            names = list(HEDGE_BUSHES)
            t = np.arange(a, b + 0.1, HEDGE_STEP)
            if len(t) < 2:
                t = np.array([a, b])
            offs = r.get("offset_m", HEDGE_OFFSET) + rng.uniform(-0.25, 0.25, len(t))
            en_pts, z_edges = [], []
            for ti, oi in zip(t, offs):
                en_i, z_i, _ = point(np.array([ti]), sg, float(oi))
                en_pts.append(en_i[0])
                z_edges.append(float(z_i[0]))
            en = np.array(en_pts, float)
            z = on_built(en, np.array(z_edges, float)) - HEDGE_SINK
            wave = 2.0 + 0.5 * np.sin(t * 0.17) + rng.uniform(-0.3, 0.3, len(t))
            for i, (_ti, p_en, zi, target_h) in enumerate(zip(t, en, z, wave)):
                bname = names[int(rng.integers(len(names)))]
                _, native_h, _ = HEDGE_BUSHES[bname]
                sc = round(float(np.clip(target_h / native_h, 0.65, 1.15)), 3)
                tpl = HEDGE_TEMPLATE + bname
                used.add(tpl)
                instances.append(
                    {
                        "id": f"hedge_{r['side']}_{int(a)}_{i}",
                        "template": tpl,
                        "kind": "basic",
                        "tag": None,
                        "transform": {
                            "position": [round(float(p_en[0] - ox), 3), round(float(zi), 3), round(float(oy - p_en[1]), 3)],
                            "rotation": yaw_quat(float(rng.uniform(0.0, 2.0 * np.pi))),
                            "scale": [sc, sc, sc],
                            "matrix": None,
                        },
                    }
                )
            lines.append({**r, "from_m": a, "to_m": b, "line": en.tolist()})
            continue
        if r["kind"] == CONCRETE_BLOCK:
            rng = np.random.default_rng(_seed(f"{CONCRETE_BLOCK} {r['side']} {r['from_m']:.0f}"))
            half = concrete_blocks.LENGTH / 2
            t = np.linspace(a, b, max(2, int(np.ceil((b - a) / FINE)) + 1))
            en, _, away = point(t, sg, PARAPET_FOOT + concrete_blocks.THICK / 2)
            shoulder, z_edge, _ = point(t, sg, PARAPET_FOOT + 0.1)
            z, d = on_built(shoulder, z_edge), arc_length(en)
            for i, (u, c, x, turned, v) in enumerate(_blocks(en, rng)):
                c = c + away[np.argmin(np.abs(d - u))] * rng.uniform(0.0, BLOCK_JITTER[1])
                za, zb = np.interp([max(u - half, 0.0), min(u + half, d[-1])], d, z)
                if turned:
                    za, zb = zb, za
                p = ir(np.array([c - x * half, c + x * half]), np.array([za, zb]))
                ax = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
                up = np.array([0.0, 1.0, 0.0]) - ax * ax[1]
                up /= np.linalg.norm(up)
                tpl = BLOCK_TEMPLATE + str(v)
                used.add(tpl)
                instances.append(
                    {
                        "id": f"{CONCRETE_BLOCK}_{r['side']}_{int(a)}_{i}",
                        "template": tpl,
                        "kind": "basic",
                        "tag": None,
                        "transform": {
                            "position": np.round(p.mean(axis=0), 3).tolist(),
                            "rotation": np.round(quat(np.column_stack([ax, up, np.cross(ax, up)])), 6).tolist(),
                            "scale": None,
                            "matrix": None,
                        },
                    }
                )
            lines.append({**r, "from_m": a, "to_m": b, "line": en.tolist()})
            continue
        if r["kind"] in LINE_PROPS:  # the game's pieces end to end, each standing on the ground under its ends
            lp = LINE_PROPS[r["kind"]]
            tpl = LINE_TEMPLATE + r["kind"]
            used.add(tpl)
            t = np.linspace(a, b, max(2, int(np.ceil((b - a) / FINE)) + 1))
            en, z_edge, away = point(t, sg, r.get("offset_m", lp.offset))
            z = feet_height(lambda q, z_edge=z_edge: on_built(q, np.tile(z_edge, 3)), en, away, lp.feet)
            p = ir(en, z - lp.sink)
            away3 = np.column_stack([away[:, 0], np.zeros(len(away)), -away[:, 1]])
            cut = pieces(en, lp.seg)
            for i, (ia, ib) in enumerate(cut):
                instances.append(
                    {
                        "id": f"{r['kind']}_{r['side']}_{int(a)}_{i}",
                        "template": tpl,
                        "kind": "basic",
                        "tag": None,
                        "transform": piece_transform(p[ia], p[ib], away3[ia : ib + 1].mean(axis=0), lp.seg),
                    }
                )
            if lp.post:  # a post where each two pieces meet and at both ends, upright, turned along the line
                used.add(tpl + POST_TEMPLATE)
                ends = [cut[0][0], *(ib for _, ib in cut)]
                for i, k in enumerate(ends):
                    instances.append(
                        {
                            "id": f"{r['kind']}_{r['side']}_{int(a)}_post_{i}",
                            "template": tpl + POST_TEMPLATE,
                            "kind": "basic",
                            "tag": None,
                            "transform": post_transform(p[k], en[max(k - 1, 0)], en[min(k + 1, len(en) - 1)]),
                        }
                    )
            lines.append({**r, "from_m": a, "to_m": b, "line": en.tolist()})
            continue
        guard = r["kind"] == "guardrail"
        seg, tpl, sink = {
            "guardrail": (GUARD_SEG, GUARD_TEMPLATE, 0.0),
            "wall": (WALL_SEG, WALL_TEMPLATE, WALL_SINK),
            "parapet": (PARAPET_SEG, PARAPET_TEMPLATE, PARAPET_SINK),
        }[r["kind"]]
        used.add(tpl)
        ramp = min(GUARD_RAMP, (b - a) / 3) if guard else 0.0
        cuts = [a, a + ramp, b - ramp, b] if ramp > 0 else [a, b]  # pieces break where the sloped ends begin
        run_line, i = [], 0
        for u0, u1 in zip(cuts, cuts[1:]):
            t = np.linspace(u0, u1, max(2, int(np.ceil((u1 - u0) / FINE)) + 1))
            if guard:
                en, z_edge, away = point(t, sg, GUARD_OFFSET)
                sink = np.clip((a + ramp - t) / ramp, 0, 1) + np.clip((t - (b - ramp)) / ramp, 0, 1) if ramp else 0.0
                z = z_edge + SHOULDER_DZ - GUARD_RAMP_DROP * sink
            elif r["kind"] == "wall":
                en, z_edge, away = point(t, sg, WALL_FOOT)
                foot = _running_median(sample(dtm, en, z_edge), WALL_FOOT_SMOOTH)
                z = z_edge + wall_top(foot - z_edge, at(t, plan.wall_height[r["side"]]), FINE)  # the even top
                # reaching down to the ground in front, a ditch's lip held down there
                foot = np.minimum(foot, _running_median(sample(ground, en, z_edge), WALL_FOOT_SMOOTH))
            else:  # parapet: its top following the road, down to the lowest ground under and just behind it
                en, z_edge, away = point(t, sg, PARAPET_FOOT)
                z = z_edge + PARAPET_HEIGHT
                foot = z_edge + SHOULDER_DZ
                for o in (PARAPET_FOOT + PARAPET_THICK, VERGE):
                    q = point(t, sg, o)[0]
                    zq = ground.sample(q[:, 0], q[:, 1])
                    foot = np.minimum(foot, np.where(np.isnan(zq), foot, zq))
                foot = np.maximum(foot, z - PARAPET_TALL + sink)
            p = ir(en, z)
            away3 = np.column_stack([away[:, 0], np.zeros(len(away)), -away[:, 1]])  # plan (E, N) -> IR (x, -, z)
            for ia, ib in pieces(en, seg):
                if guard:
                    tf = piece_transform(p[ia], p[ib], away3[ia : ib + 1].mean(axis=0), seg, 1.0)
                else:  # hung from the top line, reaching `sink` below the ground at its face
                    x = (p[ib] - p[ia]) / np.linalg.norm(p[ib] - p[ia])
                    up = np.array([0.0, 1.0, 0.0]) - x * x[1]
                    up /= np.linalg.norm(up)
                    tall = round(float(((z - foot + sink)[ia : ib + 1]).max() / up[1]), 3)
                    tf = piece_transform(
                        p[ia] - tall * up, p[ib] - tall * up, away3[ia : ib + 1].mean(axis=0), seg, tall
                    )
                instances.append(
                    {
                        "id": f"{r['kind']}_{r['side']}_{int(a)}_{i}",
                        "template": tpl,
                        "kind": "basic",
                        "tag": None,
                        "transform": tf,
                    }
                )
                i += 1
            run_line += en.tolist() if not run_line else en[1:].tolist()
        lines.append({**r, "from_m": a, "to_m": b, "line": run_line})

    meshes = {}
    if GUARD_TEMPLATE in used:
        meshes[GUARD_TEMPLATE] = (*guardrail_mesh(), "guardrail_metal")
    if WALL_TEMPLATE in used:
        meshes[WALL_TEMPLATE] = (*wall_mesh(), "retaining_wall_stone")
    if PARAPET_TEMPLATE in used:
        meshes[PARAPET_TEMPLATE] = (*wall_mesh(PARAPET_SEG, PARAPET_THICK), "parapet_stone")
    for i, mat in enumerate(concrete_blocks.MATERIALS):
        if BLOCK_TEMPLATE + str(i) in used:
            pos, nrm, tri, uv = concrete_blocks.block_mesh(i)
            meshes[BLOCK_TEMPLATE + str(i)] = (pos, nrm, tri, mat, uv)
    for k, lp in LINE_PROPS.items():  # previews only: the builder draws the game's
        if LINE_TEMPLATE + k in used:
            mesh, mat = line_prop_mesh(k, lp.seg)
            meshes[LINE_TEMPLATE + k] = (*mesh, mat)
        if LINE_TEMPLATE + k + POST_TEMPLATE in used:
            mesh, mat = post_mesh(lp.post_height)
            meshes[LINE_TEMPLATE + k + POST_TEMPLATE] = (*mesh, mat)
    for n, (_path, h, rad) in HEDGE_BUSHES.items():
        if HEDGE_TEMPLATE + n in used:  # previews only: the builder draws the game's bush
            meshes[HEDGE_TEMPLATE + n] = (*box(-rad, rad, 0.0, h, -rad, rad), "tree_proxy")
    for n in ROCKS:
        if ROCK_TEMPLATE + n in used:  # previews only: the builder draws the game's
            meshes[ROCK_TEMPLATE + n] = (*rock_mesh(n), "rockface_rock")
    meshes.update(extra_meshes)
    if not instances:
        return None, {}, lines
    unique_ids(instances)  # two runs of a kind on a side starting in the same metre name their pieces alike
    tpls = {**{k: v for k, v in templates().items() if k in used}, **extra_tpls}
    tri_count = int(
        sum(
            sum(len(t) for t in m.primitives.values()) if isinstance(m, TexturedMesh) else len(m[2])
            for m in meshes.values()
        )
    )
    obj = {
        "sources": {"producer": "acr-map-generator roadside (procedural: rules on the terrain model, not surveyed)"},
        "corridor_m": None,
        "instances_total": len(instances),
        "instances_in_corridor": len(instances),
        "render": {
            "file": "render/objects.glb",
            "materials": None,
            "prototypes": len(meshes),
            "triangles": tri_count,
        },
        "templates": tpls,
        "instances": instances,
        "runs": [
            {k: (round(v - s0, 1) if k in ("from_m", "to_m") else v) for k, v in r.items() if k not in ("line", "line_en")}
            for r in lines
        ],
    }
    return obj, meshes, lines


def write_preview(path: Path, crs: str, plan: Plan, lines: list[dict], cl: np.ndarray, hw) -> None:
    """GeoJSON of what was placed (working CRS): guardrail / wall lines and ditch lines at their bottom, for a GIS
    or the app."""
    feats = [
        {
            "type": "Feature",
            "properties": {k: v for k, v in r.items() if k not in ("line", "line_en")},
            "geometry": {"type": "LineString", "coordinates": np.round(r["line"], 2).tolist()},
        }
        for r in lines
    ]
    left = left_normals(cl)
    hws = _half_widths(hw)
    for r in plan.runs:
        if r["kind"] not in ("ditch", SIDEWALK_KIND) or r.get("line_en") is not None:
            continue
        k = (plan.s >= r["from_m"]) & (plan.s <= r["to_m"])
        sg = SIDES[r["side"]]
        off = VERGE_MID if r["kind"] == "ditch" else SIDEWALK_CURB_W + 0.5
        xy = cl[k, :2] + left[k] * (sg * (hws[r["side"]][k] + off))[:, None]
        if len(xy) > 1:
            base_props = {k2: v2 for k2, v2 in r.items() if k2 not in ("line", "line_en")}
            props = {**base_props, "depth_m": round(float(plan.ditch_depth[r["side"]][k].mean()), 2)} if r["kind"] == "ditch" else base_props
            feats.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": {"type": "LineString", "coordinates": np.round(xy, 2).tolist()},
                }
            )
    path.write_text(
        json.dumps(
            {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": crs}}, "features": feats}
        ),
        encoding="utf-8",
    )


# ---- placed runs: generated once by the rules, edited in the app (core.stage.RoadsideRun) --------------------------


def _metres(stage, cl: np.ndarray, s: np.ndarray) -> list[tuple[float, float, float]]:
    """Per stage-file run: (from_m, to_m) along cl and distance from it (further end for road runs, nearest vertex
    for free/mixed polylines)."""
    from pyproj import Transformer

    runs = stage.config.roadside.runs or []
    if not runs:
        return []
    t = Transformer.from_crs("EPSG:4326", stage.area.crs, always_xy=True)
    ends = np.array([p for r in runs for p in (r.start, r.end)], dtype=float)
    x, y = t.transform(ends[:, 0], ends[:, 1])
    m, _, d = along(cl, s, np.column_stack([x, y]))
    # each end on its nearest sample: an end written with 7 decimals comes back a little off the sample it was placed
    # at, and one just short of it would leave that sample out of the run
    j = np.clip(np.searchsorted(s, m), 1, len(s) - 1)
    m = np.where(m - s[j - 1] < s[j] - m, s[j - 1], s[j])
    out: list[tuple[float, float, float]] = []
    for i, r in enumerate(runs):
        if r.line:
            pts = np.asarray(r.line, dtype=float)
            lx, ly = t.transform(pts[:, 0], pts[:, 1])
            lm, _, ld = along(cl, s, np.column_stack([lx, ly]))
            out.append((float(lm.min()), float(lm.max()), float(ld.min())))
        else:
            out.append((float(min(m[2 * i], m[2 * i + 1])), float(max(m[2 * i], m[2 * i + 1])), float(max(d[2 * i], d[2 * i + 1]))))
    return out


def runs_in_metres(stage, cl: np.ndarray, s: np.ndarray) -> tuple[list[dict], list[str]]:
    """The stage file's placed runs as {kind, side, from_m, to_m, ...} along cl, and a note for each one left out
    (an end further than MAX_OFF_M from the road, or a free polyline further than 200 m)."""
    from pyproj import Transformer

    from ..core.placement import MAX_OFF_M

    runs = stage.config.roadside.runs or []
    t = Transformer.from_crs("EPSG:4326", stage.area.crs, always_xy=True) if any(r.line for r in runs) else None
    out, skipped = [], []
    for r, (a, b, far) in zip(runs, _metres(stage, cl, s)):
        lim = 200.0 if r.line else MAX_OFF_M
        if far > lim:
            skipped.append(f"{r.kind} on the {r.side} ({far:.0f} m from the road)")
        else:
            entry = {
                "kind": r.kind, "side": r.side, "from_m": a, "to_m": b, "depth_m": r.depth_m, "finish": r.finish,
                "offset_m": r.offset_m, "color": r.color, "poles": r.poles, "profile": r.profile, "gutter": r.gutter,
                "fill": r.fill, "closed": r.closed,
            }
            if r.line and t is not None:
                pts = np.asarray(r.line, dtype=float)
                lx, ly = t.transform(pts[:, 0], pts[:, 1])
                entry["line_en"] = np.column_stack([lx, ly])
            out.append(entry)
    return out, skipped


def _lonlat(stage, cl: np.ndarray, s: np.ndarray, m: np.ndarray) -> np.ndarray:
    from pyproj import Transformer

    inv = Transformer.from_crs(stage.area.crs, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(np.interp(m, s, cl[:, 0]), np.interp(m, s, cl[:, 1]))
    return np.column_stack([lon, lat])


def tape_points(
    cl: np.ndarray, hw, s: np.ndarray, side: str, a: float, b: float, offset: float | None, step: float = TAPE_STEP
) -> np.ndarray:
    """Where a tape_line (or barbed_wire, safety_net) from a to b (m along cl) has its poles (n, 2: E, N): `offset` m beyond the
    road's edge on its side (hw: the half widths, as plan_roadside's), `step` m along the road apart at most. Inside a
    tight bend the line would turn back on itself: the points nearer to the road than that are left out."""
    off = TAPE_OFFSET if offset is None else float(offset)
    hws = _half_widths(hw)
    t = np.linspace(a, b, max(2, int(np.ceil((b - a) / step)) + 1))
    left = left_normals(cl)
    n = np.column_stack([np.interp(t, s, left[:, 0]), np.interp(t, s, left[:, 1])])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = np.interp(t, s, hws[side]) + off
    p = np.column_stack([np.interp(t, s, cl[:, 0]), np.interp(t, s, cl[:, 1])])
    p += ((1.0 if side == "left" else -1.0) * out)[:, None] * n
    m, lat, d = along(cl, s, p)
    half = np.where(lat >= 0, np.interp(m, s, hws["left"]), np.interp(m, s, hws["right"]))
    return p[d - half > off - 0.3]


def tape_lines(stage, cl: np.ndarray, hw, s: np.ndarray, s0: float, s1: float) -> list[dict]:
    """The stage's tape_line runs on the part s0..s1 of the road, as the rally day's tapes, its barbed_wire runs, as the
    game's barbed wire on their poles, and its safety_net runs, as the game's safety netting on its stakes
    (rally_objects.build; run: the index among them)."""
    out = []
    for i, r in enumerate(runs_in_metres(stage, cl, s)[0] if stage.config.roadside.runs else []):
        if r.get("line_en") is not None:
            if r["to_m"] < s0 or r["from_m"] > s1:
                continue
            line = _clean_poly(r["line_en"], closed=bool(r.get("closed")))
            if r.get("closed") and len(line) >= 3:
                line = np.vstack([line, line[:1]])
            if len(line) <= 1:
                continue
            if r["kind"] == TAPE_LINE:
                out.append({"kind": "tape", "line": line, "color": r["color"]})
            elif r["kind"] == BARBED_WIRE:
                out.append({"kind": BARBED_WIRE, "line": line, "poles": r["poles"] or "branch", "run": i})
            elif r["kind"] == SAFETY_NET:
                out.append({"kind": SAFETY_NET, "line": line, "run": i})
            continue
        a, b = max(r["from_m"], s0), min(r["to_m"], s1)
        if r["kind"] == TAPE_LINE and b > a:
            line = tape_points(cl, hw, s, r["side"], a, b, r["offset_m"])
            if len(line) > 1:
                out.append({"kind": "tape", "line": line, "color": r["color"]})
        elif r["kind"] == BARBED_WIRE and b > a:
            poles = r["poles"] or "branch"
            line = tape_points(cl, hw, s, r["side"], a, b, r["offset_m"], BARBED_GAP[poles])
            if len(line) > 1:
                out.append({"kind": BARBED_WIRE, "line": line, "poles": poles, "run": i})
        elif r["kind"] == SAFETY_NET and b > a:
            line = tape_points(cl, hw, s, r["side"], a, b, r["offset_m"], NET_GAP)
            if len(line) > 1:
                out.append({"kind": SAFETY_NET, "line": line, "run": i})
    return out


def generate_runs(stage, kinds=None) -> list[dict]:
    """The runs the rules place for the stage now, as stage-file runs {kind, side, start: [lon, lat], end: [lon,
    lat]}: the ends on the centre line. Without `kinds`: the kinds turned on in its [roadside]. With `kinds` (run
    kinds: ditch, guardrail, parapet, wall, rockface): those, whatever is ticked, and only those returned; the other
    kinds as placed in the stage file (none placed: none), so a ditch keeps clear of the guardrails on the map."""
    from ..core.raster import load_terrain
    from ..core.stage import ROADSIDE_KIND_TOGGLE, ROADSIDE_TOGGLES
    from ..process.junctions import side_road_lines

    rs = stage.config.roadside
    if kinds is None:
        cfg = rs.model_copy(update={"runs": None})
        # the kinds as the app shows them: none while [roadside] is missing or off (its kinds' own defaults are on)
        if not cfg.enabled or not any(getattr(cfg, k) for k in ROADSIDE_TOGGLES):
            raise ValueError(f"{stage.name}: no roadside kind is turned on: tick the kinds to place first (Terrain)")
    else:
        kinds = set(kinds)
        if not kinds or not kinds <= ROADSIDE_KIND_TOGGLE.keys():
            raise ValueError(f"{stage.name}: roadside kinds to place: some of {', '.join(ROADSIDE_KIND_TOGGLE)}")
        cfg = rs.model_copy(
            update={"runs": None, "enabled": True} | {t: k in kinds for k, t in ROADSIDE_KIND_TOGGLE.items()}
        )
    from ..process.centreline import centreline_inputs

    c = centreline_inputs(stage)
    if c is None:
        raise ValueError(f"{stage.name}: no centre line yet: Fetch the stage first (Route)")
    from ..process.scenery import rock_at
    from .stage_ir import start_line

    others = None
    if kinds is not None:
        others = [r for r in runs_in_metres(stage, c["cl"], c["s"])[0] if r["kind"] not in kinds]
    plan = plan_roadside(
        load_terrain(stage.area),
        c["cl"],
        c["hw"],
        c["cf"],
        cfg,
        c["structures"],
        side_road_lines(stage),
        stage.name,
        runs=others,
        rock_at=rock_at(stage),
        rule_kinds=kinds,
        start_m=start_line(stage),
    )
    if kinds is not None:
        plan.runs = [r for r in plan.runs if r["kind"] in kinds]
    if not plan.runs:
        return []
    ends = _lonlat(stage, c["cl"], c["s"], np.array([m for r in plan.runs for m in (r["from_m"], r["to_m"])]))
    return [
        {"kind": r["kind"], "side": r["side"], "start": ends[2 * i].tolist(), "end": ends[2 * i + 1].tolist()}
        for i, r in enumerate(plan.runs)
    ]


def roadside_view(stage) -> dict:
    """The stage's roadside for the app's map: the built centre line (lat, lon, m, left_m / right_m to each side's
    edge), and the placed runs
    along it (their index in the stage file, from_m / to_m, length) or None while the build would place them by the
    rules (not generated yet)."""
    from ..process.centreline import centreline_inputs

    c = centreline_inputs(stage)
    rs = stage.config.roadside
    out: dict = {
        "built": c is not None,
        "kinds": {
            "ditch": rs.ditches,
            "guardrail": rs.guardrails,
            "parapet": rs.parapets,
            "wall": rs.walls,
            "rockface": rs.rockfaces,
        },
        "offsets": {
            "ditch": VERGE_MID,
            "guardrail": GUARD_OFFSET,
            "parapet": PARAPET_FOOT,
            "wall": WALL_FOOT,
            "rockface": WALL_FOOT,
            SIDEWALK_KIND: 0.75,
            **{k: lp.offset for k, lp in LINE_PROPS.items()},
            HEDGE_KIND: HEDGE_OFFSET,
            TAPE_LINE: TAPE_OFFSET,
            BARBED_WIRE: TAPE_OFFSET,
            SAFETY_NET: TAPE_OFFSET,
            CONCRETE_BLOCK: PARAPET_FOOT,
        },
        "ditch": {
            "depth_m": rs.ditch_depth_m,
            "finish": rs.ditch_finish,
        },  # a ditch's depth (about) and lining unless set
        "runs": None,
    }
    if c is None:
        return out
    ll = _lonlat(stage, c["cl"], c["s"], c["s"])
    out["line"] = {
        "lat": np.round(ll[:, 1], 7).tolist(),
        "lon": np.round(ll[:, 0], 7).tolist(),
        "m": np.round(c["s"], 1).tolist(),
        "left_m": np.round(c["hw"][0], 2).tolist(),  # to each side's edge
        "right_m": np.round(c["hw"][1], 2).tolist(),
    }
    if rs.runs is not None:
        from ..core.placement import MAX_OFF_M

        out["runs"] = [  # the stage file's order: an edit names a run by its index
            {
                "i": i,
                **r.model_dump(),
                "from_m": round(a, 1),
                "to_m": round(b, 1),
                "off_road": far > (200.0 if r.line else MAX_OFF_M),
            }
            for i, (r, (a, b, far)) in enumerate(zip(rs.runs, _metres(stage, c["cl"], c["s"])))
        ]
    return out
