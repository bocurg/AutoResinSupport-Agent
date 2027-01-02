"""Calibrated Standard / Thin tier thresholds (v0.6 — tuned from Real Print Test #1)."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SupportTierConfig:
    name: str
    # Tip diameters (mm) — converted to radii (/2) when writing .chitubox!
    heavy_tip_diam: float        # Strictly bottom hidden load-bearing anchors
    body_tip_diam: float         # Normal body / limbs (eff_thick >= 2.0 mm)
    slender_tip_diam: float      # Slender weapons / fingers / tails (0.6..2.0 mm)
    thin_edge_tip_diam: float    # Razor-thin cape hems / sword blades (<= 0.6 mm)
    island_min_tip_diam: float   # Minimum reliable tip for hanging island births (e.g. hammer handles!)

    # Pillar / shaft diameters (mm)
    heavy_pillar_diam: float
    body_pillar_diam: float
    slender_pillar_diam: float
    thin_edge_pillar_diam: float

    # Spacing & overhang rules (mm)
    thin_edge_spacing_mm: float
    overhang_spacing_mm: float
    min_spacing_mm: float
    overhang_nz_threshold: float     # Downward normal Z cutoff
    thin_edge_nz_threshold: float    # Slightly gentler cutoff for razor-thin edges

    # Layer slicing & physical stability thresholds
    tip_mode: str = "selective_dogleg"
    enable_rigid_short_tip: bool = True
    enable_surface_classification: bool = True
    enable_birth_ring: bool = True
    enable_thin_edge_relief_filter: bool = True
    enable_sole_budget: bool = True
    sole_budget: int = 20
    tip_target_length_mm: float = 1.80
    tip_max_length_mm: float = 2.20
    tip_min_length_mm: float = 0.95
    route_search_max_dz_mm: float = 7.50
    route_search_max_xy_mm: float = 14.0
    brace_surface_margin_mm: float = 4.8
    visible_edge_depth: float = 0.020
    visible_body_depth: float = 0.025
    visible_depth_override: float | None = None
    hidden_depth: float = 0.030
    mating_depth: float = 0.040
    sole_depth: float = 0.045
    heavy_depth: float = 0.075
    secondary_depth: float = 0.060
    rod_depth: float = 0.058
    body_depth: float = 0.050
    edge_depth: float = 0.040
    secondary_diam: float = 0.28
    rod_diam: float = 0.24
    print_layer_mm: float = 0.03         # Target SLA print layer height for Morse minima check
    slice_dz_mm: float = 0.06            # Fine bulk slicing step
    slice_pixel_mm: float = 0.08         # Fine bulk XY raster pitch
    area_capacity_k: float = 0.032       # Min active contact area / component slice area
    max_eccentricity_mm: float = 3.2     # Max distance between support centroid & slice centroid
    eccentricity_min_area_mm2: float = 5.0

    # Easy-peel slender needle-cone tip geometry (calibrated from Print Test #1 macro photos!)
    tip_length_mm: float = 3.2           # Legacy search step when short-tip preference is off
    tip_upper_diam_mm: float = 0.64      # Slim upper cone neck -> prevents fat-cone resin fusion
    min_normal_departure_dot: float = 0.45  # Require departure angle <= ~63 deg from surface normal
    base_bot_radius_mm: float = 1.05

    # Planar non-crossing Warren truss bracing with easy-peel break-off zone
    enable_truss_bracing: bool = True
    brace_diam_mm: float = 0.56          # Slim 0.56 mm struts -> snaps/peels cleanly
    brace_min_xy_mm: float = 1.35
    brace_max_xy_mm: float = 5.8
    brace_max_neighbors: int = 2         # Light rigid web (easy removal vs 3-degree brick)
    brace_z_step_mm: float = 5.5
    brace_max_bays_per_wall: int = 4     # Cap vertical bays on tall 50-75 mm models
    brace_bottom_x_bay: bool = True      # X-brace bottom bay near raft; Warren (/ \ / \) above
    brace_target_max_per_pillar: float = 3.6
    brace_breakoff_margin_mm: float = 2.0  # 2.0 mm below knee + 3.2 mm tip = 5.2 mm flex zone below skin!

    visible_max_tip_diam: float = 0.22
    visible_straight_upper_diam_mm: float | None = None
    visible_min_root_clearance_mm: float = 0.28
    enable_shallow_birth_retry: bool = True
    enable_self_carrying_filter: bool = False
    enable_self_carrying_shadow: bool = True
    self_carrying_max_dz_mm: float = 0.18
    self_carrying_max_layers: int = 6
    self_carrying_max_area_mm2: float = 0.18
    self_carrying_max_overhang_xy_mm: float = 0.30
    self_carrying_min_host_area_mm2: float = 4.0
    self_carrying_min_host_ratio: float = 20.0

    # DEC-003. These switches are independent of the DEC-002 contact presets.
    enable_arm_limits: bool = True
    arm_preferred_xy_mm: float = 4.50
    arm_max_xy_mm: float = 5.80
    arm_min_elevation_deg: float = 45.0
    arm_short_length_mm: float = 1.60
    arm_short_min_elevation_deg: float = 30.0
    arm_review_length_mm: float = 8.00
    enable_pillar_avoidance: bool = True
    preferred_pillar_gap_mm: float = .15
    minimum_pillar_gap_mm: float = .08
    enable_structural_clusters: bool = True
    cluster_min_overlap_mm: float = .05
    cluster_min_height_mm: float = 2.0
    enable_orphan_pillar_rescue: bool = True
    brace_rescue_free_height_mm: float = 14.
    brace_rescue_max_xy_mm: float = 8.
    brace_rescue_min_xy_mm: float = 1.10
    brace_rescue_max_neighbors: int = 3
    brace_rescue_min_angle_rad: float = .52
    enable_tall_pillar_thickening: bool = True
    pillar_diameter_steps: tuple = ((15., .95), (25., 1.05), (40., 1.15), (55., 1.25))

    enable_blade_birth_guard: bool = True
    blade_min_independent_dz_mm: float = .60
    blade_sample_margin_mm: float = .12
    blade_min_center_spacing_mm: float = .60
    blade_aux_tip_diam: float = .18
    blade_aux_tip_max_diam: float = .20
    blade_max_aux_per_birth: int = 2
    blade_max_auto_births: int = 12
    blade_max_total_aux: int = 24
    blade_max_birth_area_mm2: float = .35
    blade_min_aspect: float = 1.70
    blade_min_wing_mm: float = .35
    # DEC-004. Existing tiers opt out of all new selection and routing policies.
    generator_version: str = "0.6.2"
    enable_sublinear_load: bool = False
    sublinear_area_knee_mm2: float = 5.
    sublinear_area_exponent: float = .62
    enable_moment_envelope_check: bool = False
    moment_eccentricity_limit_mm: float = 7.5
    enable_proactive_hidden_anchors: bool = False
    hidden_heavy_tip_diam: float = .42
    enable_global_redundancy_pruning: bool = False
    enable_three_class_thin_edge: bool = False
    enable_blade_seam_guard: bool = False
    blade_seam_max_gap_mm: float = 1.80
    visible_overhang_spacing_mm: float = 2.90
    visible_overhang_nz_threshold: float = -.85
    self_carrying_min_overlap_ratio: float = 0.
    enable_fine_minima_self_carrying: bool = False
    adaptive: bool = False
    critical_cap_mm: float = .032
    critical_depth: float = .018
    terminal_depth: float = .020
    enable_tiered_clearance: bool = False
    tip_preferred_clearance_mm: float = .20
    tip_safe_clearance_mm: float = .14
    tip_min_hard_clearance_mm: float = .10
    arm_safe_clearance_mm: float = .15
    standoff_preferred_bend_deg: float = 30.
    standoff_max_bend_deg: float = 180.
    visible_max_cap_depth_mm: float | None = None
    visible_max_departure_deg: float = 10.
    # Posed birth coordinates disambiguate audited wrists from unrelated island IDs.
    wrist_births: tuple = ()
    # Optional inclusive boxes in posed model coordinates (xmin,ymin,zmin,xmax,ymax,zmax).
    protected_regions: tuple = ()

    # v0.7.2 B. Keep the ordinary, birth and terminal policies independent.
    enable_branch_reinforcement: bool = False
    enable_exposed_overhangs: bool = False
    load_tip_diam: float = .24
    load_depth: float = .024
    load_cap_mm: float = .040
    load_neck_diam: float = .76
    load_tip_length: float = 1.60
    load_flank_cover_mm: float = 1.95
    load_spacing_mm: float = 1.60
    load_ordinary_spacing_mm: float = 1.15
    load_window_mm: float = 6.
    load_min_peak_mm2: float = 100.
    load_min_growth_mm2: float = 40.
    load_min_growth_ratio: float = 1.6
    load_hidden_ratio: float = .30
    load_deficit_mm: float = .45
    load_site_nz: float = -.72
    load_site_thickness_mm: float = 1.20
    exposed_overhang_nz: float = -.70
    exposed_overhang_cover_mm: float = 2.
    exposed_end_depth: float = .018

    # DEC-001. All legacy presets keep their classifier, routing and audit.
    precise_surfaces: bool = False
    enable_micro_rescue: bool = False
    enable_sloped_birth_inboard: bool = False
    enable_plate_geometry: bool = False
    on_plate: bool = False
    epic: bool = False
    plate_clearance_mm: float = .20
    # DEC-003. Axial depth is a separate policy for proven convex seats only.
    enable_apex_seated_contact: bool = False
    apex_depths_mm: tuple = (.012, .016, .020, .024, .026)
    apex_fan_angle_deg: float = 6.
    apex_min_contact_mm2: float = .0005
    apex_min_overlap_mm2: float = .0001
    apex_min_width_mm: float = .006


STANDARD_CONFIG = SupportTierConfig(
    name="Standard",
    heavy_tip_diam=0.38,
    body_tip_diam=0.26,
    slender_tip_diam=0.22,
    thin_edge_tip_diam=0.20,
    island_min_tip_diam=0.24,
    heavy_pillar_diam=1.10,
    body_pillar_diam=1.00,
    slender_pillar_diam=0.95,
    thin_edge_pillar_diam=0.95,
    thin_edge_spacing_mm=1.10,
    overhang_spacing_mm=1.60,
    min_spacing_mm=0.80,
    overhang_nz_threshold=-0.76,
    thin_edge_nz_threshold=-0.52,
    area_capacity_k=0.045,
    max_eccentricity_mm=4.5,
    tip_upper_diam_mm=0.90,
    brace_diam_mm=0.62,
    brace_max_neighbors=3,
    brace_z_step_mm=5.2,
    brace_target_max_per_pillar=4.2,
    brace_breakoff_margin_mm=2.0,
)

THIN_CONFIG = SupportTierConfig(
    name="Thin",
    visible_body_depth=0.020,
    visible_edge_depth=0.020,
    heavy_tip_diam=0.36,
    body_tip_diam=0.22,
    slender_tip_diam=0.18,
    thin_edge_tip_diam=0.16,
    island_min_tip_diam=0.22,
    heavy_pillar_diam=1.05,
    body_pillar_diam=0.90,
    slender_pillar_diam=0.86,
    thin_edge_pillar_diam=0.86,
    thin_edge_spacing_mm=1.50,
    overhang_spacing_mm=2.15,
    min_spacing_mm=0.95,
    overhang_nz_threshold=-0.80,
    thin_edge_nz_threshold=-0.56,
    area_capacity_k=0.040,
    max_eccentricity_mm=5.2,
    tip_upper_diam_mm=0.82,
    tip_target_length_mm=1.60,
    tip_min_length_mm=0.85,
    brace_diam_mm=0.56,
    brace_max_neighbors=2,
    brace_z_step_mm=5.6,
    brace_target_max_per_pillar=3.2,
    brace_breakoff_margin_mm=2.0,
)

TIER_CONFIGS = {
    "standard": STANDARD_CONFIG,
    "thin": THIN_CONFIG,
}


def build_v061_config(tier: str = "Thin", mode: str = "A") -> SupportTierConfig:
    """Return an independent DEC-002 preset, preserving the base tier constants."""
    if tier.lower() not in TIER_CONFIGS or mode not in ("A", "B"):
        raise ValueError("Expected Thin/Standard and mode A/B")
    base = TIER_CONFIGS[tier.lower()]
    advanced = mode == "B"
    return replace(
        base, visible_body_depth=.020, visible_edge_depth=.018 if advanced else .020,
        body_tip_diam=.20 if advanced and base.name == "Thin" else base.body_tip_diam,
        visible_straight_upper_diam_mm=.70 if advanced else None,
        enable_self_carrying_filter=advanced, enable_self_carrying_shadow=True,
        self_carrying_max_overhang_xy_mm=.55 if advanced else base.self_carrying_max_overhang_xy_mm,
        self_carrying_max_area_mm2=.22 if advanced else base.self_carrying_max_area_mm2,
    )


def build_v070_config(tier: str = "Thin", variant: str = "B") -> SupportTierConfig:
    """DEC-004 B production candidate or A conservative load/coverage control."""
    base = build_v061_config(tier, variant)
    advanced = variant == "B"
    heavy = .42 if advanced else .40
    return replace(
        base, generator_version="0.7.0", enable_sublinear_load=True,
        sublinear_area_exponent=.62 if advanced else .70,
        enable_moment_envelope_check=True, moment_eccentricity_limit_mm=7.5 if advanced else 6.5,
        enable_proactive_hidden_anchors=True, hidden_heavy_tip_diam=heavy, heavy_tip_diam=heavy,
        enable_global_redundancy_pruning=advanced, enable_three_class_thin_edge=advanced,
        enable_blade_seam_guard=True, visible_overhang_spacing_mm=2.90 if advanced else 2.6,
        visible_overhang_nz_threshold=-.85 if advanced else -.82,
        self_carrying_max_overhang_xy_mm=.61, self_carrying_min_overlap_ratio=.90,
        enable_fine_minima_self_carrying=advanced, enable_tiered_clearance=True,
        standoff_max_bend_deg=50., visible_max_tip_diam=.18, island_min_tip_diam=.18,
        body_tip_diam=.18, slender_tip_diam=.16, thin_edge_tip_diam=.16,
        tip_upper_diam_mm=.56, visible_straight_upper_diam_mm=.56, tip_target_length_mm=1.90,
        visible_body_depth=.012, visible_edge_depth=.010, visible_max_cap_depth_mm=.025,
        wrist_births=((12.2393, -3.5079, 1.1006), (-6.7881, -.2771, 8.1598)),
        brace_rescue_max_neighbors=4, brace_max_bays_per_wall=8,
        brace_target_max_per_pillar=5.5,
    )


def build_v071_config(tier: str = "Thin", variant: str = "B") -> SupportTierConfig:
    if variant != "B":
        raise ValueError("DEC-001 only specifies variant B")
    return replace(build_v070_config(tier, variant), generator_version="0.7.1",
                   adaptive=True, wrist_births=(), visible_body_depth=.016,
                   visible_edge_depth=.012, visible_max_cap_depth_mm=.028)


def build_v072_config(tier: str = "Thin", variant: str = "B") -> SupportTierConfig:
    if variant != "B":
        raise ValueError("v0.7.2 only specifies variant B")
    return replace(build_v071_config(tier), generator_version="0.7.2",
                   enable_branch_reinforcement=True, enable_exposed_overhangs=True)


def build_v073_config(tier: str = "Thin", mode: str = "A", *, on_plate=False,
                      epic=False) -> SupportTierConfig:
    if mode != "A":
        raise ValueError("v0.7.3 only specifies variant A")
    base = build_v072_config(tier)
    return replace(base, generator_version="0.7.3", precise_surfaces=True,
                   enable_micro_rescue=True, enable_sloped_birth_inboard=True, enable_plate_geometry=True,
                   enable_apex_seated_contact=True, on_plate=on_plate, epic=epic,
                   slice_pixel_mm=.04 if epic else base.slice_pixel_mm,
                   slice_dz_mm=.03 if epic else base.slice_dz_mm)


@dataclass(frozen=True)
class V074Config(SupportTierConfig):
    # Subclass keeps dataclasses.asdict() unchanged on every older preset.
    explicit_epic_bridges: bool = True
    repair_birth_pairs: bool = True
    local_coverage: bool = True
    front_span_mm: float = 1.90
    capacity_target: float = 1.15
    supply_drop_fraction: float = .35
    bridge_min_mm: float = .38
    bridge_max_mm: float = 6.10
    epic_bridge_gap_mm: float = .08
    epic_bridge_candidates: int = 64
    epic_aux_candidates: int = 12
    epic_foot_clearance_mm: float = .16
    epic_micro_departure_deg: float = 18.
    rescue_departure_deg: float = 20.


def build_v074_config(tier="Thin", mode="A", *, on_plate=False, epic=False) -> V074Config:
    if mode != "A":
        raise ValueError("v0.7.4 only specifies variant A")
    base = build_v073_config(tier, on_plate=on_plate, epic=epic)
    return replace(V074Config(**vars(base)), generator_version="0.7.4",
                   self_carrying_max_layers=2, self_carrying_max_dz_mm=.06,
                   self_carrying_max_area_mm2=.12, self_carrying_max_overhang_xy_mm=.30,
                   self_carrying_min_overlap_ratio=.95,
                   rod_diam=.16 if epic else base.rod_diam,
                   tip_target_length_mm=1.10 if epic else base.tip_target_length_mm,
                   tip_min_length_mm=.60 if epic else base.tip_min_length_mm,
                   tip_upper_diam_mm=.40 if epic else base.tip_upper_diam_mm,
                   visible_straight_upper_diam_mm=.40 if epic else base.visible_straight_upper_diam_mm,
                   front_span_mm=1.8 if epic else 1.9)


@dataclass(frozen=True)
class V075Config(V074Config):
    """DEC-001. Length thresholds are in posed millimetres, independent of dz."""
    extreme_height_mm: float = .18
    deficit_height_mm: float = .30
    weak_reach_mm: float = .85
    relay_lookback_mm: float = 1.5
    relay_budget: int = 2
    lip_trials: int = 5


def build_v075_config(tier="Thin", mode="A", *, on_plate=False, epic=False) -> V075Config:
    if mode != "A":
        raise ValueError("v0.7.5 only specifies variant A")
    base = build_v074_config(tier, mode, on_plate=on_plate, epic=epic)
    return replace(V075Config(**vars(base)), generator_version="0.7.5")


@dataclass(frozen=True)
class V076Config(V075Config):
    """DEC-001 B. Independent switches for ablation against v0.7.5 A."""
    enable_v076_search_expansion: bool = True
    enable_v076_non_epic_explicit_bridge: bool = True
    enable_v076_single_pin_repair: bool = True
    enable_v076_shallow_measure: bool = True
    experimental_short_rescue_tip: bool = False


def build_v076_config(tier="Thin", mode="A", *, on_plate=False, epic=False) -> V076Config:
    if mode != "A":
        raise ValueError("v0.7.6 only specifies variant A")
    base = build_v075_config(tier, mode, on_plate=on_plate, epic=epic)
    return replace(V076Config(**vars(base)), generator_version="0.7.6")


@dataclass(frozen=True)
class V077Config(V076Config):
    """DEC-002 C1. Independent birth-seat proof and search experiments."""
    enable_positive_bevel_proof: bool = True
    enable_birth_plane_guided_search: bool = True
    enable_top_seat_cache: bool = True
    bevel_min_dot_n: float = .20
    bevel_min_projected_ratio: float = .65
    bevel_max_low_dot_area_ratio: float = .25


def build_v077_config(tier="Thin", mode="A", *, on_plate=False, epic=False) -> V077Config:
    if mode != "A":
        raise ValueError("v0.7.7 only specifies variant A")
    base = build_v076_config(tier, mode, on_plate=on_plate, epic=epic)
    return replace(V077Config(**vars(base)), generator_version="0.7.7")


@dataclass(frozen=True)
class V078Config(V077Config):
    """DEC-001 (v078-c2a-corridor-review) Option B. Reverse column-corridor joint search."""
    enable_v078_corridor_search: bool = True
    enable_v078_corridor_multisite: bool = True
    enable_v078_adaptive_column_map: bool = True
    enable_v078_corridor_birth_ring: bool = False
    enable_v078_corridor_blade_birth: bool = False
    enable_v078_corridor_rod: bool = False
    corridor_max_sites: int = 4
    corridor_max_grid_points: int = 4096
    corridor_max_xy_candidates: int = 24
    corridor_max_axes: int = 8
    corridor_max_lengths: int = 3
    corridor_max_path_checks: int = 16
    corridor_max_seat_checks: int = 4
    corridor_model_path_budget: int = 384
    corridor_model_seat_budget: int = 96


def build_v078_config(tier="Thin", mode="A", *, on_plate=False, epic=False) -> V078Config:
    if mode != "A":
        raise ValueError("v0.7.8 only specifies variant A")
    base = build_v077_config(tier, mode, on_plate=on_plate, epic=epic)
    return replace(V078Config(**vars(base)), generator_version="0.7.8")


@dataclass(frozen=True)
class V079Config(V078Config):
    """Epic small-scale sparse/lightweight rules + auto-on-plate + half-layer self-carrying fix."""
    epic_sparse: bool = False
    enable_v079_auto_on_plate: bool = True
    enable_v079_half_layer_merge: bool = True
    enable_v079_epic_vanishing_speck_filter: bool = True
    epic_bridges_islands_only: bool = True
    epic_sparse_span_mm: float = 18.0


def build_v079_config(
    tier="Thin",
    mode="A",
    *,
    on_plate=False,
    epic=False,
    epic_sparse: bool | None = None,
) -> V079Config:
    if mode != "A":
        raise ValueError("v0.7.9 only specifies variant A")
    base = build_v078_config(tier, mode, on_plate=on_plate, epic=epic)
    sparse = bool(epic if epic_sparse is None else epic_sparse)
    cfg = replace(
        V079Config(**vars(base)),
        generator_version="0.7.9",
        epic_sparse=sparse,
    )
    if sparse:
        # Calibrated for 6-18 mm Epic-scale miniatures (10-30x lower peel force & mass than 32-75 mm statues):
        # keep all true floating islands/limbs anchored while cutting over-dense stability/overhang/bridge clutter
        # and scaling self-carrying host area from 4.0 mm^2 (hero torso) to 0.35 mm^2 (Epic limb/torso).
        cfg = replace(
            cfg,
            area_capacity_k=0.020,
            capacity_target=0.85,
            front_span_mm=2.80,
            visible_overhang_spacing_mm=3.60,
            overhang_spacing_mm=3.20,
            thin_edge_spacing_mm=2.40,
            min_spacing_mm=1.20,
            relay_budget=1,
            self_carrying_min_host_area_mm2=0.15,
            self_carrying_max_layers=3,
            self_carrying_max_dz_mm=0.09,
            self_carrying_max_area_mm2=0.06,
            self_carrying_max_overhang_xy_mm=0.45,
            self_carrying_min_overlap_ratio=0.75,
        )
    return cfg


@dataclass(frozen=True)
class V080Config(V078Config):
    """DEC-001 A. Keep the v078 two-phase host proof even in sparse mode."""
    epic_scale: bool = False
    sparse: bool = False
    sacrificial_strength: str = "medium"
    enable_birth_seat_proof: bool = True
    enable_small_birth_branches: bool = True
    enable_continuous_birth_edges: bool = True
    enable_short_column_braces: bool = True
    enable_rod_z_search: bool = True
    enable_half_layer_footprint: bool = True
    small_birth_spacing_mm: float = .40
    birth_edge_span_mm: float = 1.20
    short_column_height_mm: float = 12.
    birth_depths_mm: tuple = (.026, .024, .020, .016, .012)


def build_v080_config(tier="Thin", mode="A", *, epic_scale=False, on_plate=False,
                      sparse=False, sacrificial_strength="medium") -> V080Config:
    if mode != "A":
        raise ValueError("v0.8.0 only specifies variant A")
    if sacrificial_strength not in ("medium", "strong"):
        raise ValueError("Unknown sacrificial strength")
    base = build_v078_config(tier, mode, on_plate=on_plate, epic=epic_scale)
    cfg = replace(V080Config(**vars(base)), generator_version="0.8.0",
                  epic_scale=epic_scale, sparse=sparse, sacrificial_strength=sacrificial_strength)
    if epic_scale:
        cfg = replace(cfg, area_capacity_k=.036, capacity_target=1.10, front_span_mm=1.70,
                      visible_overhang_spacing_mm=2.10, overhang_spacing_mm=1.95,
                      thin_edge_spacing_mm=1.35, min_spacing_mm=.90, relay_budget=2,
                      self_carrying_min_host_area_mm2=.65, self_carrying_max_area_mm2=.035,
                      self_carrying_max_overhang_xy_mm=.20)
    if sparse:
        # Only optional spacing changes. Never lower the required capacity or host proof.
        cfg = replace(cfg, visible_overhang_spacing_mm=cfg.visible_overhang_spacing_mm*1.2,
                      thin_edge_spacing_mm=cfg.thin_edge_spacing_mm*1.2,
                      min_spacing_mm=cfg.min_spacing_mm*1.1)
    return cfg


@dataclass(frozen=True)
class V081Config(V080Config):
    enable_slender_sampling: bool = True
    enable_shallow_rod_coverage: bool = True
    enable_rapid_birth: bool = True
    enable_epic_shallow_sacrificial: bool = True


def build_v081_config(tier="Thin", mode="A", *, epic_scale=False, on_plate=False,
                      sparse=False, sacrificial_strength="medium") -> V081Config:
    if mode != "A":
        raise ValueError("v0.8.1 only specifies variant A")
    base = build_v080_config(tier, mode, epic_scale=epic_scale, on_plate=on_plate,
                             sparse=sparse, sacrificial_strength=sacrificial_strength)
    return replace(V081Config(**vars(base)), generator_version="0.8.1")
