"""C2-A (v0.7.8 A): Reverse column-corridor joint search for unresolved islands.

Architecture (DEC-001 / v078-c2a-corridor-review Option B):
- CorridorMap: Static 2D first-obstacle height maps derived from stack["solid_3d"]
  using either exact pillar+clearance radii (adaptive) or legacy 0.85 mm blocked_below.
- CorridorSampler: Local XY window extraction, dynamic SupportIndex pillar filtering,
  16-sector x 3-ring angular/radial partitioning, edge-corridor quota, and spatial NMS.
- ReverseElbowSolver: Analytic writer-exact knee-Z interval solver accounting for
  Chitubox +0.08 mm tip extension and -0.05 mm arm pullback, split short/long arm
  elevation policies, 50 deg bend-angle quadratic inequality, and joint exit-axis /
  tip-length / multi-site search.
- CorridorBudget: Deterministic per-island and per-model check caps & telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
from scipy import ndimage

from .structure import Member


ARM_PULLBACK_MM = 0.05
TIP_OVERLAP_MM = 0.08
MAX_AUDIT_ARM_LENGTH_MM = 10.0


@dataclass
class CorridorBudget:
    """Deterministic per-model and per-island operation caps plus telemetry."""
    model_path_budget: int = 384
    model_seat_budget: int = 96
    island_path_budget: int = 16
    island_seat_budget: int = 4

    path_checks_used: int = 0
    seat_checks_used: int = 0
    budget_exhausted_count: int = 0
    islands_attempted: int = 0
    islands_rescued: int = 0
    adaptive_bypass_accepted: int = 0
    corridor_map_ms: float = 0.0
    corridor_solver_ms: float = 0.0
    corridor_geometry_ms: float = 0.0
    corridor_seat_ms: float = 0.0
    rescued_island_ids: list[int] = field(default_factory=list)

    def remaining_path_for_island(self, used: int) -> int:
        return max(0, min(self.island_path_budget - used, self.model_path_budget - self.path_checks_used))

    def remaining_seat_for_island(self, used: int) -> int:
        return max(0, min(self.island_seat_budget - used, self.model_seat_budget - self.seat_checks_used))

    def can_attempt(self) -> bool:
        return (self.path_checks_used < self.model_path_budget
                and self.seat_checks_used < self.model_seat_budget)

    def summary(self) -> dict[str, Any]:
        return {
            "islands_attempted": self.islands_attempted,
            "islands_rescued": self.islands_rescued,
            "rescued_island_ids": list(self.rescued_island_ids),
            "adaptive_bypass_accepted": self.adaptive_bypass_accepted,
            "checked_path_count": self.path_checks_used,
            "seat_proof_count": self.seat_checks_used,
            "budget_exhausted_count": self.budget_exhausted_count,
            "corridor_map_ms": round(self.corridor_map_ms, 2),
            "corridor_solver_ms": round(self.corridor_solver_ms, 2),
            "corridor_geometry_ms": round(self.corridor_geometry_ms, 2),
            "corridor_seat_ms": round(self.corridor_seat_ms, 2),
        }


def _disk_footprint(radius_mm: float, pixel_mm: float) -> np.ndarray:
    """Conservative 2D disk footprint covering pixel centers within radius_mm."""
    # Include conservative pixel half-diagonal slack so narrow obstacles are not skipped.
    rad_px = max(1, int(math.ceil(radius_mm / max(pixel_mm, 1e-9))))
    yy, xx = np.ogrid[-rad_px : rad_px + 1, -rad_px : rad_px + 1]
    thresh = (radius_mm / max(pixel_mm, 1e-9)) + 0.5
    return (xx * xx + yy * yy) <= (thresh * thresh)


class CorridorMap:
    """Lazily constructed 2D first-obstacle column height maps (static model only)."""

    def __init__(self, stack: dict[str, Any], engine: Any, bed: Any, cfg: Any):
        self.stack = stack
        self.engine = engine
        self.bed = bed
        self.cfg = cfg
        self.zs = np.asarray(stack["zs"], dtype=np.float64)
        self.origin_xy = np.asarray(stack["origin_xy"], dtype=np.float64)
        self.pixel_mm = float(stack["pixel_mm"])
        self.dz_mm = float(stack["dz_mm"])
        self.nx = int(stack["nx"])
        self.ny = int(stack["ny"])
        self._h0_cache: dict[float, np.ndarray] = {}
        self._adaptive_cache: dict[tuple, np.ndarray] = {}
        self._legacy_cache: dict[float, np.ndarray] = {}
        self._foundation_cache: dict[tuple, np.ndarray | None] = {}

    def _first_obstacle_h0(self, min_z: float) -> np.ndarray:
        key = round(float(min_z), 4)
        cached = self._h0_cache.get(key)
        if cached is not None:
            return cached
        solid = self.stack["solid_3d"]
        nz = len(self.zs)
        if nz == 0 or solid.size == 0:
            h0 = np.full((self.ny, self.nx), np.inf, dtype=np.float64)
            self._h0_cache[key] = h0
            return h0
        start_iz = int(np.searchsorted(self.zs, min_z - 0.5 * self.dz_mm, side="left"))
        start_iz = max(0, min(start_iz, nz))
        h0 = np.full((self.ny, self.nx), np.inf, dtype=np.float64)
        if start_iz < nz:
            sub = solid[start_iz:]
            any_occ = sub.any(axis=0)
            if any_occ.any():
                first_rel = np.argmax(sub, axis=0)
                h0[any_occ] = self.zs[start_iz + first_rel[any_occ]]
        self._h0_cache[key] = h0
        return h0

    def _foundation_blocked(self, base_bot_radius: float, pillar_radius: float) -> np.ndarray | None:
        if self.bed is None or self.engine.z_min > self.bed.base_top_z + self.bed.clearance:
            return None
        key = (round(float(base_bot_radius), 4), round(float(pillar_radius), 4))
        if key in self._foundation_cache:
            return self._foundation_cache[key]
        solid = self.stack["solid_3d"]
        nz = len(self.zs)
        if nz == 0:
            self._foundation_cache[key] = None
            return None
        z_lo = self.bed.raft_bottom - self.bed.clearance - 0.5 * self.dz_mm
        z_hi = self.bed.base_top_z + self.bed.clearance + 0.5 * self.dz_mm
        i0 = max(0, int(np.searchsorted(self.zs, z_lo, side="left")))
        i1 = min(nz, int(np.searchsorted(self.zs, z_hi, side="right")))
        if i0 >= i1:
            self._foundation_cache[key] = None
            return None
        band = solid[i0:i1].any(axis=0)
        if not band.any():
            self._foundation_cache[key] = None
            return None
        r_base = max(float(base_bot_radius), float(pillar_radius), float(self.bed.raft_radius)) + float(self.bed.clearance)
        fp = _disk_footprint(r_base, self.pixel_mm)
        blocked = ndimage.binary_dilation(band, structure=fp)
        self._foundation_cache[key] = blocked
        return blocked

    def legacy_height_map(self, pillar_radius: float) -> np.ndarray:
        """Exact 2D height equivalent of legacy _column_clear_in_volume(blocked_below)."""
        key = round(float(pillar_radius), 4)
        cached = self._legacy_cache.get(key)
        if cached is not None:
            return cached
        blocked = self.stack["blocked_below"]
        nz = len(self.zs)
        if nz == 0 or blocked.size == 0:
            out = np.full((self.ny, self.nx), np.inf, dtype=np.float64)
            self._legacy_cache[key] = out
            return out
        headroom = 1.25 * float(pillar_radius)
        out = np.full((self.ny, self.nx), np.inf, dtype=np.float64)
        any_blk = blocked[-1]
        if any_blk.any():
            first_j = np.argmax(blocked, axis=0)
            zero_mask = any_blk & (first_j == 0)
            pos_mask = any_blk & (first_j > 0)
            out[zero_mask] = -np.inf
            if pos_mask.any():
                out[pos_mask] = self.zs[first_j[pos_mask] - 1] - headroom
        self._legacy_cache[key] = out
        return out

    def adaptive_height_map(
        self,
        pillar_radius: float,
        arm_clearance: float,
        plate_z: float,
        base_bot_radius: float,
    ) -> np.ndarray:
        """Actual pillar + knee clearance 2D height map via 2D disk minimum filter on H0."""
        min_col_z = (self.bed.base_top_z if self.bed is not None else plate_z + 1.0)
        key = (
            round(float(pillar_radius), 4),
            round(float(arm_clearance), 4),
            round(float(min_col_z), 4),
            round(float(base_bot_radius), 4),
        )
        cached = self._adaptive_cache.get(key)
        if cached is not None:
            return cached
        h0 = self._first_obstacle_h0(min_col_z)
        r_c = float(pillar_radius) + float(arm_clearance)
        r_k = 1.04 * float(pillar_radius) + float(arm_clearance)
        fp_c = _disk_footprint(r_c, self.pixel_mm)
        fp_k = _disk_footprint(r_k, self.pixel_mm)
        h_rc = ndimage.minimum_filter(h0, footprint=fp_c, mode="constant", cval=np.inf)
        h_rk = ndimage.minimum_filter(h0, footprint=fp_k, mode="constant", cval=np.inf)
        z_clear = np.minimum(h_rc, h_rk - r_k) - 0.5 * self.dz_mm
        f_blk = self._foundation_blocked(base_bot_radius, pillar_radius)
        if f_blk is not None:
            z_clear = np.where(f_blk, -np.inf, z_clear)
        self._adaptive_cache[key] = z_clear
        return z_clear

    def height_map(
        self,
        pillar_radius: float,
        plate_z: float,
        *,
        adaptive: bool,
        budget: CorridorBudget | None = None,
    ) -> np.ndarray:
        t0 = time.perf_counter()
        if adaptive:
            hmap = self.adaptive_height_map(
                pillar_radius,
                self.cfg.arm_safe_clearance_mm,
                plate_z,
                self.cfg.base_bot_radius_mm,
            )
        else:
            hmap = self.legacy_height_map(pillar_radius)
        if budget is not None:
            budget.corridor_map_ms += (time.perf_counter() - t0) * 1000.0
        return hmap

    def column_axis_clear_in_solid(self, x: float, y: float, z_top: float, z_bot: float) -> bool:
        """Verify the vertical column centerline itself is outside solid_3d (guards interior-inclusion blind spots)."""
        ix = int(math.floor((x - self.origin_xy[0]) / self.pixel_mm))
        iy = int(math.floor((y - self.origin_xy[1]) / self.pixel_mm))
        if not (0 <= ix < self.nx and 0 <= iy < self.ny):
            return True
        if len(self.zs) == 0:
            return True
        i0 = max(0, int(np.searchsorted(self.zs, z_bot - 0.5 * self.dz_mm, side="left")))
        i1 = min(len(self.zs), int(np.searchsorted(self.zs, z_top + 0.5 * self.dz_mm, side="right")))
        if i0 >= i1:
            return True
        return not bool(self.stack["solid_3d"][i0:i1, iy, ix].any())

    def probe_xy(
        self,
        x: float,
        y: float,
        pillar_radius: float,
        plate_z: float,
        kz_min: float,
        index: Any,
        cfg: Any,
        *,
        adaptive: bool,
    ) -> "CorridorXY | None":
        """O(1) height-map probe at an exact XY coordinate (e.g. directly below/ahead of a clear tip exit)."""
        hmap = self.height_map(pillar_radius, plate_z, adaptive=adaptive)
        legacy_map = self.legacy_height_map(pillar_radius) if adaptive else hmap
        ox, oy = float(self.origin_xy[0]), float(self.origin_xy[1])
        px = self.pixel_mm
        ix = int(math.floor((x - ox) / px))
        iy = int(math.floor((y - oy) / px))
        min_req_z = kz_min + 0.05
        if 0 <= ix < self.nx and 0 <= iy < self.ny:
            zc = float(hmap[iy, ix])
            if zc < min_req_z:
                return None
            leg_ok = bool(legacy_map[iy, ix] >= min_req_z)
        else:
            pad_out = max(pillar_radius + cfg.arm_safe_clearance_mm + 0.15, 0.85)
            x_max_box, y_max_box = ox + self.nx * px, oy + self.ny * px
            if not (x < ox - pad_out or x > x_max_box + pad_out or y < oy - pad_out or y > y_max_box + pad_out):
                return None
            zc = math.inf
            leg_ok = True
        pgap = math.inf
        if index is not None:
            probe = Member((x, y, plate_z), (x, y, min(zc, kz_min + 10.0) if math.isfinite(zc) else kz_min + 10.0), pillar_radius)
            for sid in index.near(probe, max(cfg.preferred_pillar_gap_mm, 0.2)):
                if sid >= 0 and sid in index.parts and index.parts[sid]:
                    col = index.parts[sid][0]
                    if col.a[2] >= kz_min:
                        pgap = min(pgap, math.hypot(x - col.a[0], y - col.a[1]) - pillar_radius - col.r)
        if pgap < 0.01:
            return None
        return CorridorXY(
            x=float(x), y=float(y), z_clear=zc, margin_mm=px,
            pillar_gap=float(pgap), legacy_clear=leg_ok, is_edge=True,
        )

    def arm_envelope_clear_voxel(
        self,
        arm_start: np.ndarray,
        knee: np.ndarray,
        r_start: float,
        r_end: float,
        steps: int = 7,
    ) -> bool:
        """Fast conservative voxel prefilter for the swept arm cone (never rejects strictly clear arms)."""
        solid = self.stack["solid_3d"]
        nz = len(self.zs)
        if nz == 0 or solid.size == 0:
            return True
        ox, oy = float(self.origin_xy[0]), float(self.origin_xy[1])
        px, dz = self.pixel_mm, self.dz_mm
        nx, ny = self.nx, self.ny
        a = np.asarray(arm_start, dtype=np.float64)
        b = np.asarray(knee, dtype=np.float64)
        # Shrink probe radius by ~1 voxel so quantization never causes false rejections,
        # while still catching overhangs/walls well inside the true swept arm envelope.
        pad_xy = 1.0 * px
        pad_z = 1.0 * dz
        for k in range(1, steps + 1):
            t = k / (steps + 1)
            p = a + (b - a) * t
            r = r_start + (r_end - r_start) * t
            rxy = max(0.0, r - pad_xy)
            rz = max(0.0, r - pad_z)
            # Check centerline + 4 XY cardinal points + top (+rz, catches overhang ceilings) + bottom (-0.5*rz).
            probes = (
                (p[0], p[1], p[2]),
                (p[0] + rxy, p[1], p[2]),
                (p[0] - rxy, p[1], p[2]),
                (p[0], p[1] + rxy, p[2]),
                (p[0], p[1] - rxy, p[2]),
                (p[0], p[1], p[2] + rz),
                (p[0], p[1], p[2] - 0.5 * rz),
            )
            for qx, qy, qz in probes:
                ix = int(math.floor((qx - ox) / px))
                iy = int(math.floor((qy - oy) / px))
                if not (0 <= ix < nx and 0 <= iy < ny):
                    continue
                iz = int(np.searchsorted(self.zs, qz))
                if 0 <= iz < nz and solid[iz, iy, ix]:
                    return False
                if 0 < iz <= nz and abs(self.zs[iz - 1] - qz) <= 0.5 * dz and solid[iz - 1, iy, ix]:
                    return False
        return True


@dataclass(frozen=True)
class CorridorXY:
    x: float
    y: float
    z_clear: float
    margin_mm: float
    pillar_gap: float
    legacy_clear: bool
    is_edge: bool


def sample_corridor_xy(
    cmap: CorridorMap,
    center_xy: np.ndarray,
    kz_min: float,
    kz_upper_hint: float,
    search_radius: float,
    pillar_radius: float,
    plate_z: float,
    index: Any,
    cfg: Any,
    *,
    adaptive: bool,
    budget: CorridorBudget | None = None,
) -> list[CorridorXY]:
    """Extract partitioned, spatially diverse feasible XY column positions around center_xy."""
    hmap = cmap.height_map(pillar_radius, plate_z, adaptive=adaptive, budget=budget)
    legacy_map = cmap.legacy_height_map(pillar_radius) if adaptive else hmap

    t0 = time.perf_counter()
    px = cmap.pixel_mm
    ox, oy = float(cmap.origin_xy[0]), float(cmap.origin_xy[1])
    cx, cy = float(center_xy[0]), float(center_xy[1])
    rad = max(1.0, float(search_radius))

    # Clamp window to stack grid, plus allow exterior ring just outside stack bbox if within search_radius.
    ix0 = max(0, int(math.floor((cx - rad - ox) / px)))
    ix1 = min(cmap.nx, int(math.ceil((cx + rad - ox) / px)) + 1)
    iy0 = max(0, int(math.floor((cy - rad - oy) / px)))
    iy1 = min(cmap.ny, int(math.ceil((cy + rad - oy) / px)) + 1)

    candidates: list[CorridorXY] = []
    min_req_z = kz_min + 0.05

    # Gather nearby vertical pillars from SupportIndex once for fast vectorized XY filtering.
    nearby_pillars: list[tuple[float, float, float, float]] = []
    if index is not None:
        probe = Member((cx - rad, cy - rad, plate_z), (cx + rad, cy + rad, kz_upper_hint), pillar_radius)
        for sid in index.near(probe, max(cfg.preferred_pillar_gap_mm, 0.2)):
            if sid >= 0 and sid in index.parts and index.parts[sid]:
                col = index.parts[sid][0]
                nearby_pillars.append((col.a[0], col.a[1], col.a[2], col.r))

    if ix0 < ix1 and iy0 < iy1:
        sub_h = hmap[iy0:iy1, ix0:ix1]
        sub_leg = legacy_map[iy0:iy1, ix0:ix1]
        feasible = sub_h >= min_req_z
        if feasible.any():
            margin_px = ndimage.distance_transform_edt(feasible) * px
            h_win, w_win = feasible.shape
            n_cells = h_win * w_win
            stride = max(1, int(math.ceil(math.sqrt(n_cells / max(1, cfg.corridor_max_grid_points)))))
            ys, xs = np.nonzero(feasible[::stride, ::stride])
            ys = ys * stride
            xs = xs * stride
            wx = ox + (ix0 + xs + 0.5) * px
            wy = oy + (iy0 + ys + 0.5) * px
            dx = wx - cx
            dy = wy - cy
            dist = np.hypot(dx, dy)
            in_rad = dist <= rad
            if in_rad.any():
                ys, xs = ys[in_rad], xs[in_rad]
                wx, wy = wx[in_rad], wy[in_rad]
                dist = dist[in_rad]
                z_vals = sub_h[ys, xs]
                leg_vals = sub_leg[ys, xs]
                m_vals = margin_px[ys, xs]

                # Vectorized pillar XY gap check against existing vertical pillars.
                pgap = np.full(len(wx), np.inf, dtype=np.float64)
                if nearby_pillars:
                    for px_i, py_i, pz_i, pr_i in nearby_pillars:
                        if pz_i >= kz_min:
                            g_i = np.hypot(wx - px_i, wy - py_i) - pillar_radius - pr_i
                            pgap = np.minimum(pgap, g_i)
                # Reject points directly overlapping existing pillars (strict no-overlap for C2-A).
                clear_p = pgap >= 0.01
                for idx in np.flatnonzero(clear_p):
                    candidates.append(CorridorXY(
                        x=float(wx[idx]),
                        y=float(wy[idx]),
                        z_clear=float(z_vals[idx]),
                        margin_mm=float(m_vals[idx]),
                        pillar_gap=float(pgap[idx]),
                        legacy_clear=bool(leg_vals[idx] >= min_req_z),
                        is_edge=bool(m_vals[idx] <= 2.2 * px),
                    ))

    # Also sample clean exterior points just outside the model XY bounding box (always z_clear=+inf).
    x_min_box, y_min_box = ox, oy
    x_max_box, y_max_box = ox + cmap.nx * px, oy + cmap.ny * px
    pad_out = max(pillar_radius + cfg.arm_safe_clearance_mm + 0.15, 0.85)
    for k in range(16):
        ang = k * (math.pi / 8.0)
        ux, uy = math.cos(ang), math.sin(ang)
        for r_try in (2.0, 4.0, min(rad, 6.5)):
            if r_try > rad:
                continue
            ex, ey = cx + r_try * ux, cy + r_try * uy
            if (ex < x_min_box - pad_out or ex > x_max_box + pad_out
                    or ey < y_min_box - pad_out or ey > y_max_box + pad_out):
                pg = min((math.hypot(ex - px_i, ey - py_i) - pillar_radius - pr_i
                          for px_i, py_i, pz_i, pr_i in nearby_pillars if pz_i >= kz_min), default=math.inf)
                if pg >= 0.01:
                    candidates.append(CorridorXY(
                        x=ex, y=ey, z_clear=math.inf, margin_mm=2.0,
                        pillar_gap=pg, legacy_clear=True, is_edge=False,
                    ))
                    break

    if not candidates:
        if budget is not None:
            budget.corridor_solver_ms += (time.perf_counter() - t0) * 1000.0
        return []

    # Partition into 16 angular sectors x 3 radial rings: [0..2], (2..4.5], (4.5..rad].
    def rank_key(pt: CorridorXY) -> tuple:
        r_dist = math.hypot(pt.x - cx, pt.y - cy)
        gap_tier = 2 if pt.pillar_gap >= cfg.preferred_pillar_gap_mm else (1 if pt.pillar_gap >= cfg.minimum_pillar_gap_mm else 0)
        headroom = min(pt.z_clear, kz_upper_hint) - kz_min
        return (
            gap_tier,
            min(headroom, 3.0),
            min(pt.margin_mm, 1.5),
            -r_dist,
            round(pt.x, 4),
            round(pt.y, 4),
        )

    buckets: dict[tuple[int, int], CorridorXY] = {}
    edge_pool: list[CorridorXY] = []
    for pt in candidates:
        r_dist = math.hypot(pt.x - cx, pt.y - cy)
        ring = 0 if r_dist <= 2.0 else (1 if r_dist <= 4.5 else 2)
        ang = math.atan2(pt.y - cy, pt.x - cx)
        sec = int(math.floor(((ang + math.pi) / (2.0 * math.pi)) * 16.0)) % 16
        bkey = (sec, ring)
        prev = buckets.get(bkey)
        if prev is None or rank_key(pt) > rank_key(prev):
            buckets[bkey] = pt
        if pt.is_edge:
            edge_pool.append(pt)

    max_out = int(cfg.corridor_max_xy_candidates)
    edge_quota = max(1, max_out // 5)  # ~20% reserved for narrow-pocket edges
    selected: list[CorridorXY] = []
    nms_gap = 0.45

    def try_add(pt: CorridorXY) -> bool:
        if any(math.hypot(pt.x - q.x, pt.y - q.y) < nms_gap for q in selected):
            return False
        selected.append(pt)
        return True

    # 1. Take diverse sector/ring winners first (round-robin rings 0 -> 1 -> 2 so
    # nearby reachable pockets are never crowded out by far exterior Ring-2 points).
    main_limit = max(1, max_out - edge_quota)
    by_ring = [
        sorted((pt for (_, r), pt in buckets.items() if r == ring), key=rank_key, reverse=True)
        for ring in (0, 1, 2)
    ]
    ring_idx = [0, 0, 0]
    while len(selected) < main_limit:
        progressed = False
        for ring in (0, 1, 2):
            rlist = by_ring[ring]
            while ring_idx[ring] < len(rlist):
                pt = rlist[ring_idx[ring]]
                ring_idx[ring] += 1
                if try_add(pt):
                    progressed = True
                    break
            if len(selected) >= main_limit:
                break
        if not progressed:
            break

    # 2. Reserve ~20% for narrow-pocket edge corridors.
    edge_added = 0
    for pt in sorted(edge_pool, key=rank_key, reverse=True):
        if len(selected) >= max_out or edge_added >= edge_quota:
            break
        if try_add(pt):
            edge_added += 1

    # 3. Fill remaining slots from any sector/ring winners.
    if len(selected) < max_out:
        for pt in sorted(buckets.values(), key=rank_key, reverse=True):
            if len(selected) >= max_out:
                break
            try_add(pt)

    if budget is not None:
        budget.corridor_solver_ms += (time.perf_counter() - t0) * 1000.0
    return selected


def _intersect_intervals(a: list[tuple[float, float]], lo: float, hi: float) -> list[tuple[float, float]]:
    if hi < lo:
        return []
    out = []
    for x, y in a:
        u, v = max(x, lo), min(y, hi)
        if v >= u - 1e-12:
            out.append((u, max(u, v)))
    return out


def _solve_bend_quadratic(a: float, g: float, c: float, q: float) -> list[tuple[float, float]]:
    """Solve (a + g*h) >= 0 and (g^2 - c^2)*h^2 + 2*a*g*h + (a^2 - c^2*q^2) >= 0 for h >= 0."""
    # First enforce linear half-space a + g*h >= 0 with h >= 0.
    if g > 1e-12:
        lin_lo, lin_hi = max(0.0, -a / g), math.inf
    elif g < -1e-12:
        if a < 0.0:
            return []
        lin_lo, lin_hi = 0.0, -a / g
    else:
        if a < -1e-12:
            return []
        lin_lo, lin_hi = 0.0, math.inf

    if q <= 1e-12:
        # Vertical arm: (a + g*h)/h = g >= c (since a ~ 0 when q ~ 0).
        if g >= c - 1e-12:
            return [(lin_lo, lin_hi)]
        return []

    A = g * g - c * c
    B = 2.0 * a * g
    C = a * a - c * c * q * q

    if abs(A) <= 1e-12:
        # Linear: B*h + C >= 0
        if abs(B) <= 1e-12:
            quad = [(0.0, math.inf)] if C >= -1e-12 else []
        elif B > 0.0:
            quad = [(max(0.0, -C / B), math.inf)]
        else:
            hi = -C / B
            quad = [(0.0, hi)] if hi >= 0.0 else []
    else:
        disc = B * B - 4.0 * A * C
        if disc < 0.0:
            if disc > -1e-11:
                disc = 0.0
            else:
                quad = [(0.0, math.inf)] if A > 0.0 else []
        if disc >= 0.0:
            s = math.sqrt(disc)
            r1 = (-B - s) / (2.0 * A)
            r2 = (-B + s) / (2.0 * A)
            if r1 > r2:
                r1, r2 = r2, r1
            if A > 0.0:
                quad = []
                if r1 >= 0.0:
                    quad.append((0.0, r1))
                quad.append((max(0.0, r2), math.inf))
            else:
                quad = [(max(0.0, r1), r2)] if r2 >= 0.0 else []

    return _intersect_intervals(quad, lin_lo, lin_hi)


def feasible_h_intervals(
    delta_xy: np.ndarray,
    exit_axis: np.ndarray,
    h_lo: float,
    h_hi: float,
    cfg: Any,
) -> list[tuple[float, float]]:
    """Analytically compute exact feasible arm Z-drop intervals h = B_z - k_z.

    Accounts for Chitubox writer -0.05 mm arm pullback, max arm XY span,
    split short/long arm elevation policy (30 deg <= 1.60 mm, 45 deg > 1.60 mm),
    max 10 mm arm length audit cap, and max standoff bend angle (50 deg).
    """
    if h_hi < h_lo or h_hi <= 0.0:
        return []
    base_lo = max(1e-6, float(h_lo))
    base_hi = float(h_hi)
    q = float(math.hypot(delta_xy[0], delta_xy[1]))
    u = np.asarray(exit_axis, dtype=np.float64)

    # Constraint B: actual arm XY span q*(1 + 0.05/D) <= arm_max_xy_mm
    if cfg.enable_arm_limits:
        max_xy = float(cfg.arm_max_xy_mm)
        if q >= max_xy - 1e-9:
            return []
        d_min_xy = (ARM_PULLBACK_MM * q) / (max_xy - q)
        if d_min_xy > q:
            base_lo = max(base_lo, math.sqrt(max(0.0, d_min_xy * d_min_xy - q * q)))

    # Hard audit ceiling: actual arm length D + 0.05 <= 10.0 mm
    d_max_audit = MAX_AUDIT_ARM_LENGTH_MM - ARM_PULLBACK_MM - 1e-4
    if q >= d_max_audit:
        return []
    h_max_audit = math.sqrt(max(0.0, d_max_audit * d_max_audit - q * q))
    base_hi = min(base_hi, h_max_audit)
    if base_hi < base_lo:
        return []

    # Constraint C: split short/long arm elevation policy (union of two disjoint regions)
    if cfg.enable_arm_limits:
        d_short_max = float(cfg.arm_short_length_mm) - ARM_PULLBACK_MM
        tan_short = math.tan(math.radians(float(cfg.arm_short_min_elevation_deg)))
        tan_long = math.tan(math.radians(float(cfg.arm_min_elevation_deg)))

        arm_regions: list[tuple[float, float]] = []
        # Short arm: D <= d_short_max AND h >= q * tan(30 deg)
        if q <= d_short_max:
            s_lo = max(base_lo, q * tan_short)
            s_hi = min(base_hi, math.sqrt(max(0.0, d_short_max * d_short_max - q * q)))
            if s_hi >= s_lo:
                arm_regions.append((s_lo, s_hi))
        # Long arm: D > d_short_max AND h >= q * tan(45 deg)
        l_d_lo = math.sqrt(max(0.0, d_short_max * d_short_max - q * q)) if q < d_short_max else 0.0
        l_lo = max(base_lo, q * tan_long, l_d_lo + (1e-6 if l_d_lo > 0.0 else 0.0))
        if base_hi >= l_lo:
            arm_regions.append((l_lo, base_hi))
    else:
        arm_regions = [(base_lo, base_hi)]

    if not arm_regions:
        return []

    # Constraint D: standoff bend angle <= standoff_max_bend_deg
    if cfg.standoff_max_bend_deg < 180.0:
        a = float(u[0] * delta_xy[0] + u[1] * delta_xy[1])
        g = float(-u[2])
        c = math.cos(math.radians(float(cfg.standoff_max_bend_deg)))
        bend_ok = _solve_bend_quadratic(a, g, c, q)
        if not bend_ok:
            return []
        result: list[tuple[float, float]] = []
        for r_lo, r_hi in arm_regions:
            result.extend(_intersect_intervals(bend_ok, r_lo, r_hi))
    else:
        result = arm_regions

    # Merge any touching intervals cleanly and return sorted.
    result.sort()
    merged: list[tuple[float, float]] = []
    for x, y in result:
        if merged and x <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y))
        else:
            merged.append((x, y))
    return merged


def sample_interval_heights(intervals: list[tuple[float, float]], q: float, review_arm_mm: float = 8.0) -> list[float]:
    """Pick up to 4 heights per feasible interval: steepest within review_arm_mm, mid, shallowest, and max."""
    d_rev = max(0.0, float(review_arm_mm) - ARM_PULLBACK_MM)
    h_rev = math.sqrt(max(0.0, d_rev * d_rev - q * q)) if d_rev > q else -1.0
    picks: list[tuple[int, float, float]] = []
    for lo, hi in intervals:
        span = hi - lo
        eps = min(1e-4, 0.05 * span)
        pts = [hi - eps, lo + eps]
        if span > 0.08:
            pts.append(0.5 * (lo + hi))
        if lo < h_rev < hi:
            pts.append(h_rev - eps)
        for h in pts:
            arm_len = math.hypot(q, h) + ARM_PULLBACK_MM
            over_review = 1 if arm_len > review_arm_mm else 0
            # Within review_arm_mm, prefer steeper (larger h) first to clear overhangs, then compact arms.
            picks.append((over_review, -h if over_review == 0 else arm_len, h))
    picks.sort(key=lambda row: (row[0], row[1]))
    out: list[float] = []
    for _, _, h in picks:
        if all(abs(h - prev) > 0.05 for prev in out):
            out.append(h)
    return out[:4]


def effective_departure_rad(radius: float, depth: float, local_cfg: Any) -> float:
    """Compute exact allowable departure angle bound from both policy and cap depth limit."""
    policy_rad = math.radians(float(local_cfg.visible_max_departure_deg))
    cap_limit = local_cfg.visible_max_cap_depth_mm
    if cap_limit is None:
        return policy_rad
    spare = float(cap_limit) - 3e-6 - float(depth)
    if spare <= 0.0 or radius <= 1e-9:
        return -1.0
    return min(policy_rad, math.asin(min(1.0, spare / float(radius))))


def steered_exit_axes(
    normal: np.ndarray,
    corridor_xy: list[CorridorXY],
    contact_xy: np.ndarray,
    radius: float,
    depth: float,
    local_cfg: Any,
    max_axes: int = 8,
    *,
    allowed_axes: list[np.ndarray] | None = None,
    visible: bool = True,
) -> list[np.ndarray]:
    """Generate or rank downward exit axes steered toward available corridor pockets."""
    n = np.asarray(normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    n = n / n_len if n_len > 1e-9 else np.array([0.0, 0.0, -1.0])

    # Determine dominant corridor azimuths (up to 3 distinct directions).
    dirs_xy: list[np.ndarray] = []
    for pt in corridor_xy:
        v = np.array([pt.x - float(contact_xy[0]), pt.y - float(contact_xy[1])], dtype=np.float64)
        vn = float(np.linalg.norm(v))
        if vn > 0.15:
            u = v / vn
            if all(float(u @ prev) < 0.80 for prev in dirs_xy):
                dirs_xy.append(u)
                if len(dirs_xy) >= 3:
                    break

    if allowed_axes is not None:
        # Guarded micro/rescue mode: ONLY rank already-verified legal axes; never synthesize new ones.
        def score_ax(ax: np.ndarray) -> float:
            if not dirs_xy:
                return float(ax @ n)
            best_align = max(float(ax[0] * d[0] + ax[1] * d[1]) for d in dirs_xy)
            return best_align + 0.25 * float(ax @ n)
        ranked = sorted(allowed_axes, key=score_ax, reverse=True)
        return ranked[:max_axes]

    min_dot = float(getattr(local_cfg, "min_normal_departure_dot", 0.45))
    if visible:
        theta_eff = effective_departure_rad(radius, depth, local_cfg)
        if theta_eff < 0.0:
            return []
    else:
        # Non-visible (HIDDEN/SOLE/MATING) contacts are not subject to visible cap depth / 10 deg
        # rules, only normal-departure dot (<= ~62 deg), downward slope, and exact B-Rep cone clearance.
        theta_eff = min(math.radians(62.0), math.acos(max(-1.0, min(1.0, min_dot))))

    axes: list[np.ndarray] = []

    def push(ax: np.ndarray) -> None:
        ax = np.asarray(ax, dtype=np.float64)
        al = float(np.linalg.norm(ax))
        if al <= 1e-9:
            return
        ax = ax / al
        if ax[2] > -0.14:
            return
        if not visible and float(ax @ n) < min_dot - 1e-6:
            return
        if all(float(ax @ prev) < 0.996 for prev in axes):
            axes.append(ax)

    push(n)
    if not visible:
        push(np.array([0.0, 0.0, -1.0]))
    if theta_eff > 1e-4:
        # Build tangent basis around n
        ref = np.eye(3)[int(np.argmin(np.abs(n)))]
        t1 = np.cross(n, ref)
        t1 /= max(float(np.linalg.norm(t1)), 1e-9)
        t2 = np.cross(n, t1)

        # Build prioritized tangents: steepest descent + top corridor directions + 8-sector uniform coverage.
        # Interleave across tilt rings so a single large tilt ring never starves gentler or sideways escapes.
        steered: list[np.ndarray] = []
        down_t = np.array([0.0, 0.0, -1.0]) - (-n[2]) * n
        if float(np.linalg.norm(down_t)) > 1e-6:
            steered.append(down_t / float(np.linalg.norm(down_t)))
        for dxy in dirs_xy:
            w = np.array([dxy[0], dxy[1], 0.0], dtype=np.float64)
            w = w - float(w @ n) * n
            wn = float(np.linalg.norm(w))
            if wn > 1e-6:
                steered.append(w / wn)
        uniform: list[np.ndarray] = [
            math.cos(k * (math.pi / 4.0)) * t1 + math.sin(k * (math.pi / 4.0)) * t2
            for k in range(8)
        ]

        fracs = (0.9, 0.5) if visible else (0.35, 0.65, 0.95)
        # First pass: corridor-steered tangents across ALL tilt rings
        for tang in steered:
            for frac in fracs:
                ang = frac * theta_eff
                push(math.cos(ang) * n + math.sin(ang) * tang)
                if len(axes) >= max_axes:
                    return axes
        # Second pass: 8-sector uniform azimuths across ALL tilt rings (catches narrow cavity exits)
        for frac in fracs:
            ang = frac * theta_eff
            ca, sa = math.cos(ang), math.sin(ang)
            for tang in uniform:
                push(ca * n + sa * tang)
                if len(axes) >= max_axes:
                    return axes
    return axes[:max_axes]


def candidate_tip_lengths(local_cfg: Any, max_lengths: int = 3) -> list[float]:
    """Ordered, deduplicated legal tip lengths respecting [tip_min_length_mm, min(2.2, tip_max_length_mm)]."""
    lo = float(local_cfg.tip_min_length_mm)
    hi = min(2.2, float(local_cfg.tip_max_length_mm)) - 0.001
    if hi < lo - 1e-6:
        return [max(lo, hi)]
    mid = 0.5 * (float(local_cfg.tip_target_length_mm) + lo)
    raw = (
        min(float(local_cfg.tip_target_length_mm), hi),
        lo,
        min(max(mid, lo), hi),
        hi,
    )
    out: list[float] = []
    for val in raw:
        v = min(max(val, lo), hi)
        if all(abs(v - prev) > 0.04 for prev in out):
            out.append(v)
        if len(out) >= max_lengths:
            break
    return out
