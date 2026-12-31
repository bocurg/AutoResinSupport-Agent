"""Hard cases for isolated v074 contact permissions."""
from types import SimpleNamespace

from mini_support.generator import bridge_planner as bp
from mini_support.generator.contact_proof import seat_area
from test_generator import _box_tris as box
import numpy as np
from collections import Counter
from mini_support.generator import pipeline as p
from mini_support.generator.apex_contact import ApexSite,safe_apex_cap
from mini_support.generator.config import build_v074_config,build_v073_config
from test_generator_v073 import seated_spec

def dome():
    theta = np.arange(12)*np.pi/6
    xy = np.c_[np.cos(theta),np.sin(theta)]
    a,b = (np.c_[r*xy,np.full(12,z)] for r,z in ((.015,.003),(.32,.60)))
    triangles = []
    for i in range(12):
        triangles.extend([[[0,0,0],a[i],a[i-1]], [a[i-1],a[i],b[i]],
                          [a[i-1],b[i],b[i-1]], [[0,0,.6],b[i-1],b[i]]])
    return np.array(triangles)



def test_smooth_convex_tip_needs_actual_seat():
    t = dome()
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces=True
    stack=e.analyze_layer_stack(.06,.08)
    m=p.classify_surfaces(t,t,engine=e,stack=stack,adjacency=True,precise=True)
    bed=p.BuildPlateContext.from_model(0.,5.009)
    pt=t[0].mean(0)
    pin=p.SupportCandidate(pt,e.tri_normals[0],"island",comp_key=min(stack['components']),birth_origin=tuple(pt))
    args=e,m,stack,bed,pin,0,.03
    assert not ApexSite.sites(*args,build_v073_config(),Counter())
    site, = ApexSite.sites(*args,build_v074_config(),Counter())
    assert site.bisector[2] <= -.65
    assert safe_apex_cap(site,seated_spec(site))
    assert not safe_apex_cap(site,seated_spec(site,.027))


def open_seat(wall):
    t = box(0,0,.5,2,2,1)
    t = t[~(t[:,:,wall]==t[:,:,wall].max()).all(1)]
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.06,.08)
    m = p.classify_surfaces(t,t,engine=e,stack=stack,adjacency=True,precise=True)
    n = np.array([0.,0.,-1.])
    pt = np.array([.05,-.10,0.])
    face = e.ray_hit_face(pt+.01*n,-n,t_min=.0001,max_dist=.02)[1]
    bed = p.BuildPlateContext.from_model(0.,5.009)
    cone = pt-.024*n,pt+n,.12,.14
    assert not m.closed_faces[face]
    return e,m,bed,.03,build_v074_config(epic=True),pt,n,face,cone


def test_open_patch_still_requires_external_verification_solid_and_first_plane():
    def exposed(pt,n):
        return "VISIBLE",0.,""
    def blocked(pt,n):
        return "PROTECTED",0.,"INTERNAL"
    args = open_seat(1)
    assert seat_area(*args,strong=True,verify_contact=exposed)>0
    assert not seat_area(*args,strong=True)
    assert not seat_area(*args,verify_contact=blocked)
    assert not seat_area(*open_seat(2),verify_contact=exposed)
    assert not seat_area(*open_seat(0),verify_contact=exposed)


def test_cap_is_limited_by_penetration_and_diameter():
    from dataclasses import replace
    cfg = build_v074_config(epic=True)
    n = np.array([0.,0.,-1.])
    a = np.zeros(3)
    def exit_at(angle):
        x = np.deg2rad(angle)
        return np.array([np.sin(x),0.,-np.cos(x)])
    assert not p._cap_ok(a,exit_at(15),.08,.006,n,cfg)
    rescue = replace(cfg,visible_max_departure_deg=cfg.rescue_departure_deg)
    assert p._cap_ok(a,exit_at(15),.08,.006,n,rescue)
    assert not p._cap_ok(a,exit_at(16),.08,.006,n,rescue)
    assert bp.cap_fits(a,exit_at(17),.075,.004,n,cfg)
    assert not bp.cap_fits(a,exit_at(19),.075,.002,n,cfg)
    assert not bp.cap_fits(a,exit_at(14),.08,.012,n,cfg)
    assert not bp.cap_fits(a,exit_at(11),.12,.003,n,cfg)
    for d in p._rescue_axes(n,.08,.006,rescue):
        assert p._cap_ok(a,d,.08,.006,n,rescue)


def test_compact_bends_and_scoped_root_spacing():
    cfg = build_v074_config(epic=True)
    up = np.array([0.,0.,1.])
    for length in (.10,.14):
        b = bp.explicit_bridge(.62*up,0.*up,.08,.08,-up,up,bend=length)
        assert len(b.pieces)==3
        assert bp.layer_chain(b,-.005,.03)
    pin = p.SupportCandidate(np.array([.34,0.,.62]),-up,"island",tip_diam=.16)
    other = p.SupportCandidate(.62*up,-up,"island",tip_diam=.16)
    assert not bp.root_pair_clear(pin,other,cfg)
    other.bridge,other.bridge_normal,other.penetration_mm = b,up,.008
    assert bp.root_pair_clear(pin,other,cfg)
    pin.point[0] = .31
    assert not bp.root_pair_clear(pin,other,cfg)
    assert cfg.visible_min_root_clearance_mm==.28


def test_trunk_requires_direct_solid_overlap_and_moment():
    def node(parents):
        return SimpleNamespace(parent_keys=parents,bbox_xy=(0.,0.,1.,1.))
    a,b,c = (0,1),(1,1),(2,2)
    layer = np.ones((10,10),int)
    stack = dict(layer_labels=[layer,layer,2*layer],pixel_mm=.1,origin_xy=(0.,0.),
                 components={a:node(()),b:node((a,)),c:node(())})
    trunk = bp.bed_trunk(stack,{a:(.9,None)})
    assert b in trunk and c not in trunk
    def passes(length,moment,key):
        return bp.host_supports(length,[.02,.02],.8,moment,1.15,trunk.get(key,0.),.1)
    assert passes(2.,1.2,b)
    assert not passes(2.,.99,b)
    assert not passes(3.51,1.2,b)
    assert not passes(2.,1.2,c)


def test_short_bridge_clear_of_own_contact_plane_but_rejects_mid_obstacle():
    cfg = build_v074_config(epic=True)
    # Two horizontal slabs separated by a 0.56 mm vertical gap: z in [0, 0.5] and [1.06, 1.56].
    slabs = np.concatenate([box(0, 0, .25, 3, 3, .5), box(0, 0, 1.31, 3, 3, .5)])
    e = p.TriangleSoupEngine(slabs)
    up, down = np.array([0., 0., 1.]), np.array([0., 0., -1.])
    depth = .016
    a = np.array([0., 0., 1.06]) - depth * down
    b = np.array([0., 0., .50]) - depth * up
    straight = bp.explicit_bridge(a, b, .075, .075, down, up, bend=0.)
    bent = bp.explicit_bridge(a, b, .075, .075, down, up, bend=.14)
    assert straight is not None and bent is not None
    assert bp.clear_bridge(e, straight, (down, up), depth, cfg.epic_bridge_gap_mm, cfg.epic_bridge_gap_mm)
    assert bp.clear_bridge(e, bent, (down, up), depth, cfg.epic_bridge_gap_mm, cfg.epic_bridge_gap_mm)
    # Insert a real mid-gap obstacle at z in [0.74, 0.82]: both bridges must be rejected.
    blocked = np.concatenate([slabs, box(0, 0, .78, .6, .6, .08)])
    e_blk = p.TriangleSoupEngine(blocked)
    assert not bp.clear_bridge(e_blk, straight, (down, up), depth, cfg.epic_bridge_gap_mm, cfg.epic_bridge_gap_mm)
    assert not bp.clear_bridge(e_blk, bent, (down, up), depth, cfg.epic_bridge_gap_mm, cfg.epic_bridge_gap_mm)


def test_clipped_root_allows_connected_bevel_rejects_opposing_backface():
    # Thin 0.012 mm sheet: 0.016 mm penetration pierces the opposing back face (dot = -1.0) -> must reject.
    thin = box(0, 0, .006, 2, 2, .012)
    e_thin = p.TriangleSoupEngine(thin)
    down = np.array([0., 0., -1.])
    pt = np.array([0., 0., 0.])
    assert not bp._clipped_root(e_thin, pt - .016 * down, pt + .20 * down, .08, .12, pt, down)


def test_seat_area_tolerates_occluded_neighbor_not_user_roi():
    t = box(0, 0, .5, 2, 2, 1)
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.06, .08)
    m = p.classify_surfaces(t, t, engine=e, stack=stack, adjacency=True, precise=True)
    n = np.array([0., 0., -1.])
    # Place center near the shared diagonal so the r=0.08 cap crosses both bottom triangles.
    pt = np.array([.01, -.01, 0.])
    face = e.ray_hit_face(pt + .01 * n, -n, t_min=.0001, max_dist=.02)[1]
    bed = p.BuildPlateContext.from_model(0., 5.009)
    cone = pt - .016 * n, pt + n, .08, .12
    cfg_epic = build_v074_config(epic=True)
    other_bot = [i for i in range(len(t)) if i != face and e.tri_normals[i, 2] < -.9]
    assert other_bot
    labels_occ = m.labels.copy()
    reasons_occ = np.full(len(t), "", dtype=object) if m.protection_reason is None else m.protection_reason.copy()
    labels_occ[other_bot[0]] = "PROTECTED"
    reasons_occ[other_bot[0]] = "OCCLUDED"
    m_occ = SimpleNamespace(**{**vars(m), "labels": labels_occ, "protection_reason": reasons_occ})
    assert seat_area(e, m_occ, bed, .03, cfg_epic, pt, n, face, cone) > 0
    reasons_int = reasons_occ.copy()
    reasons_int[other_bot[0]] = "INTERNAL"
    m_int = SimpleNamespace(**{**vars(m), "labels": labels_occ, "protection_reason": reasons_int})
    assert not seat_area(e, m_int, bed, .03, cfg_epic, pt, n, face, cone)


def test_tapered_post_apex_accepts_sturdy_074_spike_rejects_073():
    # Closed 0.185 mm tall sturdy tapered post (below v0.7.3's 0.20 mm solid_len floor, above v0.7.4's 0.16 mm).
    theta = np.arange(12) * np.pi / 6
    xy = np.c_[np.cos(theta), np.sin(theta)]
    a = np.c_[.072 * xy, np.full(12, .006)]
    b = np.c_[.095 * xy, np.full(12, .09)]
    c = np.c_[.125 * xy, np.full(12, .185)]
    tris = []
    for i in range(12):
        tris.extend([
            [[0, 0, 0], a[i], a[i - 1]],
            [a[i - 1], a[i], b[i]], [a[i - 1], b[i], b[i - 1]],
            [b[i - 1], b[i], c[i]], [b[i - 1], c[i], c[i - 1]],
            [[0, 0, .185], c[i - 1], c[i]],
        ])
    t = np.array(tris, float)
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.06, .08)
    m = p.classify_surfaces(t, t, engine=e, stack=stack, adjacency=True, precise=True)
    bed = p.BuildPlateContext.from_model(0., 5.015)
    pt = t[0].mean(0)
    pin = p.SupportCandidate(pt, e.tri_normals[0], "island", comp_key=min(stack["components"]), birth_origin=tuple(pt))
    args = e, m, stack, bed, pin, 0, .03
    assert not ApexSite.sites(*args, build_v073_config(), Counter())
    site, = ApexSite.sites(*args, build_v074_config(), Counter())
    # Verify 0.7.4 solid() accepts solid_len=0.185 (< 0.20) and depth<=0.08*0.185, while rejecting depth=0.020.
    solid = site.solid(site.bisector)
    assert solid is not None and .16 <= solid[0] < .20
    assert safe_apex_cap(site, seated_spec(site, .012)) is not None
    assert safe_apex_cap(site, seated_spec(site, .020)) is None


def test_epic_foot_clearance_applies_to_non_island_bridge_foot():
    cfg = build_v074_config(epic=True)
    up = np.array([0., 0., 1.])
    b = bp.explicit_bridge(.62 * up, 0. * up, .08, .08, -up, up, bend=.14)
    island = p.SupportCandidate(np.array([.32, 0., 0.]), -up, "island", tip_diam=.16)
    stab_bridge = p.SupportCandidate(.62 * up, -up, "stability", tip_diam=.16,
                                     bridge=b, bridge_normal=tuple(up), penetration_mm=.008)
    # Center dist 0.32 - 0.08 - 0.08 = 0.16 >= epic_foot_clearance_mm (0.16) -> clear.
    assert bp.root_pair_clear(island, stab_bridge, cfg)
    island.point[0] = .25
    assert not bp.root_pair_clear(island, stab_bridge, cfg)
