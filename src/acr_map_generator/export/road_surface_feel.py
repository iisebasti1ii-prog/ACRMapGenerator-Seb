"""Physical road surface micro-relief engine for ACR force feedback & suspension liveliness.

Replaces the mathematically flat planar road deck (`z = road_z + crossfall * lat`) with a high-resolution (0.50 m
longitudinal, multi-column lateral) realistic road surface combining four toggleable physical layers:

1. **Real LiDAR HD bandpass undulations** (`lidar_undulations`): extracts the real elevation residual
   `(Z_lidar - Z_planar)` in the 1.5–12 m wavelength band, median-filtered and soft-clamped so genuine road
   settlements and compressions survive while vegetation/car LiDAR outliers are rejected. Masked out over bridges.
2. **Realistic cross-section profile** (`crown_and_ruts`): parabolic road crown (+1.0..2.0 cm at center, zero at
   edges), subtle wheel ruts modulated slowly along the stage, and slight outer-edge shoulder roll-off where no
   sidewalk/curb is present.
3. **Anisotropic L/R-decorrelated micro-grain** (`micro_grain`): deterministic multi-octave 2D value noise in road
   coordinates `(s, lat)` across 0.85–3.6 m wavelengths so left and right wheels work independently for lively FFB.
4. **Localized credible defects** (`localized_defects`): transverse bridge expansion joints at detected `structures`
   ends, and braking bumps ("tôle ondulée") over the 32 → 4 m braking zone ahead of tight corners from pacenotes.

All layers smoothly taper to zero around the start line (preserving ACR start-grade checks) and suppress edge
displacements next to curbs/sidewalks so 3D gutters and borders remain flush.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from ..core.road_feel import RoadFeelConfig


@dataclass(frozen=True)
class _PresetParams:
    ribbon_step_m: float
    lidar_gain: float
    lidar_cap_m: float
    crown_m: float
    rut_depth_m: float
    edge_rolloff_m: float
    grain_amp_m: float
    bridge_joint_m: float
    braking_bump_m: float


PRESET_PARAMS: dict[str, _PresetParams] = {
    "off": _PresetParams(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "smooth": _PresetParams(
        ribbon_step_m=0.50,
        lidar_gain=0.45,
        lidar_cap_m=0.014,
        crown_m=0.010,
        rut_depth_m=0.0025,
        edge_rolloff_m=0.005,
        grain_amp_m=0.0025,
        bridge_joint_m=0.004,
        braking_bump_m=0.003,
    ),
    "normandy": _PresetParams(
        ribbon_step_m=0.50,
        lidar_gain=1.0,
        lidar_cap_m=0.028,
        crown_m=0.016,
        rut_depth_m=0.0055,
        edge_rolloff_m=0.012,
        grain_amp_m=0.0060,
        bridge_joint_m=0.007,
        braking_bump_m=0.006,
    ),
    "worn": _PresetParams(
        ribbon_step_m=0.50,
        lidar_gain=1.30,
        lidar_cap_m=0.038,
        crown_m=0.020,
        rut_depth_m=0.0090,
        edge_rolloff_m=0.018,
        grain_amp_m=0.0105,
        bridge_joint_m=0.010,
        braking_bump_m=0.009,
    ),
}

# Tight corner severities that realistically develop braking bumps on approach
_BRAKING_SEVERITIES = frozenset({"hairpin", "1", "2", "3", "square", "acute_hairpin"})


@dataclass
class RoadFeelContext:
    """Per-stage geometry & metadata needed to synthesize road micro-relief inside `terrain_mesh.build_tiles`."""

    config: RoadFeelConfig
    seed: str = ""
    raw_ground: object | None = None  # raw DTM `.sample(e, n)` for LiDAR HD bandpass residual
    structures: tuple[tuple[float, float], ...] = ()  # bridged spans `(from_m, to_m)` along stage `s`
    braking_zones_s: tuple[float, ...] = ()  # corner entry distances `s` (m) for braking bumps
    start_s: float | None = None  # start line distance along stage `s` (tapered flat ±12 m)
    ribbon_step_override: float | None = None

    @property
    def active(self) -> bool:
        return self.config.active

    @property
    def params(self) -> _PresetParams:
        return PRESET_PARAMS.get(self.config.preset, PRESET_PARAMS["normandy"])

    @property
    def ribbon_step(self) -> float:
        if not self.active:
            return 1.0
        if self.ribbon_step_override is not None:
            return float(self.ribbon_step_override)
        return self.params.ribbon_step_m


def braking_corners_from_pacenotes(pacenotes: dict | list[dict] | None, s0: float = 0.0) -> tuple[float, ...]:
    """Extract stage-frame `s` (m along exported centreline) of tight corners that receive approach braking bumps."""
    if not pacenotes:
        return ()
    tokens = pacenotes.get("tokens", []) if isinstance(pacenotes, dict) else pacenotes
    out: list[float] = []
    for p in tokens:
        if not isinstance(p, dict):
            continue
        if p.get("kind") is not None and p.get("kind") != "corner":
            continue
        sev = str(p.get("severity") or p.get("grade") or "").lower()
        token = str(p.get("token") or "").lower()
        hit = sev in _BRAKING_SEVERITIES or any(
            token.endswith("_" + k) or token == k for k in _BRAKING_SEVERITIES
        )
        if not hit:
            continue
        if p.get("corner_start_gate") is not None:
            d = float(p["corner_start_gate"]) + float(s0)
        elif p.get("at") is not None:
            d = float(p["at"]) + float(s0)
        elif p.get("distance") is not None:
            d = float(p["distance"]) + float(s0)
        else:
            continue
        out.append(d)
    # Deduplicate corners closer than 25 m so linked hairpins don't double-stack
    out.sort()
    dedup: list[float] = []
    for v in out:
        if not dedup or v - dedup[-1] >= 25.0:
            dedup.append(v)
    return tuple(dedup)


def _hash2d(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Fast deterministic hash of integer 2D lattice coordinates -> float64 in [-1, 1]."""
    seed_mix = np.uint64((int(seed) * 1442695040888963407) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        h = ix.astype(np.uint64) * np.uint64(374761393) + iy.astype(np.uint64) * np.uint64(668265263) + seed_mix
        h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
        h = h ^ (h >> np.uint64(16))
    return ((h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0x7FFFFF)) - 1.0


def _value_noise_2d(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Smooth quintic-interpolated 2D value noise in [-1, 1] (vectorized NumPy, C2 continuous)."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    # Quintic fade: 6t^5 - 15t^4 + 10t^3
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    v00 = _hash2d(ix, iy, seed)
    v10 = _hash2d(ix + 1, iy, seed)
    v01 = _hash2d(ix, iy + 1, seed)
    v11 = _hash2d(ix + 1, iy + 1, seed)
    nx0 = v00 + ux * (v10 - v00)
    nx1 = v01 + ux * (v11 - v01)
    return nx0 + uy * (nx1 - nx0)


def compute_road_relief(
    ctx: RoadFeelContext,
    st: np.ndarray,
    road_offs: np.ndarray,
    hl_st: np.ndarray,
    hr_st: np.ndarray,
    px_road: np.ndarray,
    py_road: np.ndarray,
    z_planar: np.ndarray,
    to_proj,
    sw_left: np.ndarray | None = None,
    sw_right: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute vertical micro-relief `dz` `(n_rows, n_road)` in metres to add on top of `z_planar`.

    Parameters
    ----------
    st : (n_rows,) distance along centreline (m)
    road_offs : (n_rows, n_road) signed lateral offset (m, negative = left, positive = right)
    hl_st, hr_st : (n_rows, 1) left and right road half-widths (m)
    px_road, py_road : (n_rows, n_road) stage-frame X, Y of road ribbon vertices
    z_planar : (n_rows, n_road) smooth planar deck height (m)
    to_proj : callable(x, y) -> (e, n) projected CRS coordinates
    sw_left, sw_right : optional (n_rows,) bool masks where a sidewalk/curb borders the left or right edge
    """
    n_rows, n_cols = road_offs.shape
    dz = np.zeros((n_rows, n_cols), dtype=np.float64)
    stats: dict[str, float] = {
        "lidar_rms_mm": 0.0,
        "profile_rms_mm": 0.0,
        "grain_rms_mm": 0.0,
        "defects_rms_mm": 0.0,
        "total_rms_mm": 0.0,
        "max_abs_mm": 0.0,
    }
    if not ctx.active or n_rows < 2 or n_cols < 2:
        return dz, stats

    p = ctx.params
    cfg = ctx.config
    scale = float(cfg.intensity)
    seed_i = int(zlib.crc32(ctx.seed.encode("utf-8")) & 0x7FFFFFFF)
    step = float(np.median(np.diff(st))) if n_rows > 1 else ctx.ribbon_step
    step = max(step, 0.25)

    # Normalized signed lateral position u in [-1, 1] (-1 = left edge, 0 = centreline, +1 = right edge)
    hw_side = np.where(road_offs < 0.0, hl_st, hr_st)
    u = np.clip(road_offs / np.maximum(hw_side, 0.5), -1.0, 1.0)
    abs_u = np.abs(u)
    width_row = hl_st + hr_st  # (n_rows, 1)

    # Edge-anchoring mask: near a sidewalk/curb on left or right, fade displacement cleanly to 0 at that edge
    # so 3D curb and CS2 gutter vertices stay 100% flush with the tarmac edge.
    edge_mask = np.ones((n_rows, n_cols), dtype=np.float64)
    if sw_left is not None and np.any(sw_left):
        ml = np.asarray(sw_left, dtype=bool)[:, None]
        # Fade over outer 35% of left half-width when sidewalk borders the left edge
        t_l = np.clip((-u - 0.65) / 0.35, 0.0, 1.0)
        edge_mask *= np.where(ml, 1.0 - t_l * t_l * (3.0 - 2.0 * t_l), 1.0)
    if sw_right is not None and np.any(sw_right):
        mr = np.asarray(sw_right, dtype=bool)[:, None]
        t_r = np.clip((u - 0.65) / 0.35, 0.0, 1.0)
        edge_mask *= np.where(mr, 1.0 - t_r * t_r * (3.0 - 2.0 * t_r), 1.0)

    # Bridge mask (true on bridged spans ±4 m where LiDAR DTM sees terrain under the deck, not road)
    on_bridge = np.zeros(n_rows, dtype=bool)
    for a_m, b_m in ctx.structures:
        on_bridge |= (st >= a_m - 4.0) & (st <= b_m + 4.0)

    # Start-line flat window (±12 m smoothly tapered over 8 m so ACR start-grade & countdown stay clean)
    start_mask = np.ones(n_rows, dtype=np.float64)
    if ctx.start_s is not None:
        dist_start = np.abs(st - float(ctx.start_s))
        t_s = np.clip((dist_start - 8.0) / 8.0, 0.0, 1.0)
        start_mask = t_s * t_s * (3.0 - 2.0 * t_s)

    # --- Piste 1: Real LiDAR HD bandpass undulations (1.5 m .. 12 m wavelengths) ---
    dz_lidar = np.zeros_like(dz)
    if cfg.lidar_undulations and ctx.raw_ground is not None and p.lidar_gain > 0.0:
        e_r, n_r = to_proj(px_road, py_road)
        z_raw = np.asarray(ctx.raw_ground.sample(e_r, n_r), dtype=np.float64)
        res = np.where(np.isfinite(z_raw), z_raw - z_planar, 0.0)
        # Reject single-sample LiDAR spikes (trees, parked cars, signs) with median + soft cap
        med_k = max(3, int(round(1.5 / step)) | 1)
        res = median_filter(res, size=(med_k, 1), mode="nearest")
        res = np.clip(res, -0.08, 0.08)
        # Zero out on bridged spans where DTM drops into the valley below
        if np.any(on_bridge):
            res[on_bridge, :] = 0.0
        # Bandpass along road: keep wavelengths ~1.5 m .. 12 m (subtract slow macro drift already in road_z)
        sig_lo = max(0.5, 0.75 / step)
        sig_hi = max(sig_lo * 3.0, 6.0 / step)
        bp = gaussian_filter1d(res, sig_lo, axis=0, mode="nearest") - gaussian_filter1d(
            res, sig_hi, axis=0, mode="nearest"
        )
        # Gentle lateral smoothing (3-column blend) so cross-section stays physically drivable
        if n_cols >= 3:
            bp = gaussian_filter1d(bp, 0.65, axis=1, mode="nearest")
        cap = p.lidar_cap_m * min(scale, 1.5)
        dz_lidar = cap * np.tanh((bp * p.lidar_gain * scale) / max(cap, 1e-6))
        # Taper slightly toward outer tarmac edge (keeps verge stitch clean)
        dz_lidar *= 1.0 - 0.55 * (abs_u**4)
        stats["lidar_rms_mm"] = round(float(np.sqrt(np.mean(dz_lidar**2)) * 1000.0), 2)

    # --- Piste 2: Realistic cross-section (parabolic crown + modulated wheel ruts + edge roll-off) ---
    dz_prof = np.zeros_like(dz)
    if cfg.crown_and_ruts:
        s_col = st[:, None]
        # 2a. Parabolic crown: peaks at center, exactly 0 at both edges (|u|=1)
        crown_env = 0.80 + 0.20 * _value_noise_2d(s_col / 35.0, np.zeros_like(s_col), seed_i + 11)
        crown = (p.crown_m * scale) * crown_env * np.maximum(0.0, 1.0 - u * u)

        # 2b. Wheel ruts: two lanes on normal roads (>= 4.8 m), single centered pair on narrow single-track lanes
        rut_env = 0.50 + 0.50 * (
            0.5 + 0.5 * _value_noise_2d(s_col / 28.0, np.full_like(s_col, 3.7), seed_i + 23)
        )
        two_lane = width_row >= 4.8
        # Two-lane tracks at u = ±0.30 and ±0.66; single-lane tracks at u = ±0.36
        rut_2l = (
            np.exp(-(((u + 0.66) / 0.13) ** 2))
            + np.exp(-(((u + 0.30) / 0.13) ** 2))
            + np.exp(-(((u - 0.30) / 0.13) ** 2))
            + np.exp(-(((u - 0.66) / 0.13) ** 2))
        )
        rut_1l = np.exp(-(((u + 0.36) / 0.16) ** 2)) + np.exp(-(((u - 0.36) / 0.16) ** 2))
        ruts = -(p.rut_depth_m * scale) * rut_env * np.where(two_lane, rut_2l, rut_1l)

        # 2c. Outer-edge shoulder roll-off (outermost 0.45 m dips slightly where no sidewalk borders that edge)
        dist_from_edge = hw_side - np.abs(road_offs)
        t_edge = np.clip((0.45 - dist_from_edge) / 0.45, 0.0, 1.0)
        roll_curve = t_edge * t_edge * (3.0 - 2.0 * t_edge)
        roll_mask = np.ones((n_rows, n_cols), dtype=np.float64)
        if sw_left is not None and np.any(sw_left):
            roll_mask = np.where((road_offs < 0.0) & np.asarray(sw_left, dtype=bool)[:, None], 0.0, roll_mask)
        if sw_right is not None and np.any(sw_right):
            roll_mask = np.where((road_offs > 0.0) & np.asarray(sw_right, dtype=bool)[:, None], 0.0, roll_mask)
        if np.any(on_bridge):
            roll_mask[on_bridge, :] = 0.0
        rolloff = -(p.edge_rolloff_m * scale) * roll_curve * roll_mask

        dz_prof = crown + ruts + rolloff
        stats["profile_rms_mm"] = round(float(np.sqrt(np.mean(dz_prof**2)) * 1000.0), 2)

    # --- Piste 3: Anisotropic L/R-decorrelated multi-frequency micro-grain (0.85 m .. 3.6 m) ---
    dz_grain = np.zeros_like(dz)
    if cfg.micro_grain and p.grain_amp_m > 0.0:
        s_grid = np.broadcast_to(st[:, None], (n_rows, n_cols))
        lat_grid = road_offs
        # Macro road-wear modulation (0.65 .. 1.35 over ~45 m stretches so surface texture breathes naturally)
        wear = 1.0 + 0.35 * _value_noise_2d(s_grid / 45.0, lat_grid / 25.0, seed_i + 37)
        # 3 physical octaves with lateral scale ~0.9..2.8 m (comparable to ~1.55 m car track -> active L/R FFB)
        oct1 = _value_noise_2d(s_grid / 3.6, lat_grid / 2.6, seed_i + 101)
        oct2 = _value_noise_2d(s_grid / 1.65, lat_grid / 1.35, seed_i + 211)
        oct3 = _value_noise_2d(s_grid / 0.85, lat_grid / 0.90, seed_i + 307)
        raw_grain = 0.50 * oct1 + 0.33 * oct2 + 0.17 * oct3
        # Attenuate slightly at outer edge (0.35x at |u|=1) so verge stitching remains super smooth
        grain_edge = 1.0 - 0.65 * (abs_u**3)
        dz_grain = (p.grain_amp_m * scale) * wear * raw_grain * grain_edge
        stats["grain_rms_mm"] = round(float(np.sqrt(np.mean(dz_grain**2)) * 1000.0), 2)

    # --- Piste 4: Localized defects (bridge expansion joints + tight-corner braking bumps) ---
    dz_def = np.zeros_like(dz)
    if cfg.localized_defects:
        # 4a. Bridge expansion joints at both ends of every bridged structure
        if ctx.structures and p.bridge_joint_m > 0.0:
            joint_amp = p.bridge_joint_m * scale
            for a_m, b_m in ctx.structures:
                for js in (a_m, b_m):
                    # Crisp 0.45 m half-width Gaussian ridge + tiny flanking dip ("ba-dum" expansion joint feel)
                    d_j = st - js
                    near = np.abs(d_j) < 2.0
                    if np.any(near):
                        x = d_j[near]
                        pulse = np.exp(-((x / 0.35) ** 2)) - 0.30 * np.exp(-(((np.abs(x) - 0.55) / 0.25) ** 2))
                        dz_def[near, :] += (joint_amp * pulse)[:, None]

        # 4b. Braking bumps ("tôle ondulée") on the 32 m -> 4 m approach before tight corners
        if ctx.braking_zones_s and p.braking_bump_m > 0.0:
            brake_amp = p.braking_bump_m * scale
            # Slightly stronger in wheel tracks than on the painted edges
            track_w = 0.45 + 0.55 * (1.0 - abs_u * abs_u)
            for cs in ctx.braking_zones_s:
                s_lo, s_hi = cs - 32.0, cs - 4.0
                mask_b = (st >= s_lo) & (st <= s_hi)
                if not np.any(mask_b):
                    continue
                t_b = (st[mask_b] - s_lo) / (s_hi - s_lo)  # 0 .. 1
                env = np.sin(np.pi * t_b) ** 1.5  # smooth Hann-like bell peaking mid-braking zone
                # Slightly skewed transverse ripples (lambda ~ 1.45 m) so left/right hit slightly out of phase
                phase = 2.0 * np.pi * (st[mask_b, None] / 1.45 + road_offs[mask_b, :] * 0.06)
                dz_def[mask_b, :] += brake_amp * env[:, None] * np.sin(phase) * track_w[mask_b, :]

        stats["defects_rms_mm"] = round(float(np.sqrt(np.mean(dz_def**2)) * 1000.0), 2)

    dz = (dz_lidar + dz_prof + dz_grain + dz_def) * edge_mask * start_mask[:, None]
    # Soft safety clamp so combined peaks never create an unrealistic kerb-like spike on tarmac
    max_safe = 0.045 * max(1.0, min(scale, 1.5))
    dz = max_safe * np.tanh(dz / max_safe)
    stats["total_rms_mm"] = round(float(np.sqrt(np.mean(dz**2)) * 1000.0), 2)
    stats["max_abs_mm"] = round(float(np.max(np.abs(dz)) * 1000.0), 2)
    return dz, stats
