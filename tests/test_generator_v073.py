"""Physical witnesses for DEC-001, DEC-002 and DEC-003."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mini_support.formats.chitubox_writer import NewSupportSpec, SupportPath
from mini_support.formats.stl import read_stl_triangles, write_stl_triangles
from mini_support.generator.config import (build_v071_config, build_v072_config,
                                           build_v073_config, TIER_CONFIGS)
from mini_support.generator.epic import detect_epic, epic_orientation
from mini_support.generator.mesh_ops import TriangleSoupEngine
from mini_support.generator.apex_contact import ApexSite, safe_apex_cap
from mini_support.generator.pipeline import (SupportCandidate, effective_contact_area,
                                             generate_deterministic_supports)
from mini_support.generator.plate import BuildPlateContext
from mini_support.generator.surface_classifier import classify_surfaces
from test_generator import _box_tris as box


def generate(t, on=True, **opts):
    config = replace(build_v073_config(on_plate=on), **opts)
    return generate_deterministic_supports(t, t[:,:,2].min() + (1 if on else -4),
                                           raw_triangles=t, config=config)


def test_presets_isolated():
    old = build_v072_config("Thin", "B")
    assert old == replace(build_v071_config(), generator_version="0.7.2",
                          enable_branch_reinforcement=True, enable_exposed_overhangs=True)
    for cfg in (*TIER_CONFIGS.values(), old, build_v071_config()):
        assert not any((cfg.precise_surfaces, cfg.enable_micro_rescue,
                        cfg.enable_plate_geometry, cfg.on_plate, cfg.epic))
    new = build_v073_config("Standard", epic=True)
    assert (new.slice_pixel_mm, new.slice_dz_mm, new.generator_version) == (.04,.03,"0.7.3")
    assert new.enable_plate_geometry and new.precise_surfaces and new.enable_micro_rescue
    with pytest.raises(ValueError):
        build_v073_config(mode="B")
    t = box(0,0,4,3,3,2)
    def baseline():
        sp, br, rep = generate_deterministic_supports(t, -1., raw_triangles=t, config=old)
        return sp, br, rep["island_audit"], rep["engineering_audit"]
    before = baseline()
    generate(t)
    assert baseline() == before


def test_buried_faces_do_not_poison_exposed_shell():
    # Two lower caps in the same oriented voxel. They are on separate shells.
    t = np.concatenate([box(.3,.3,.45,.18,.18,.3), box(.3,.3,.25,.36,.36,.3)])
    for order in (np.arange(len(t)),np.random.default_rng(47).permutation(len(t))):
        mesh = t[order]
        e = TriangleSoupEngine(mesh)
        stack = e.analyze_layer_stack(.03,.04)
        m = classify_surfaces(mesh, engine=e,stack=stack,precise=True)
        inside, outside = np.argsort(order)[[0,12]]
        assert m.shell_id[inside] != m.shell_id[outside]
        assert m.protection_reason[inside] == "INTERNAL"
        assert m.labels[inside] == "PROTECTED" and m.labels[outside] == "VISIBLE"
        assert m.confidence[inside] == 1 and not m.protection_reason[outside]


def test_winding_keeps_reversed_cavity_and_overlapping_solids():
    outer = box(0,0,0,3,3,3)
    inner = box(0,0,0,2,2,2)
    for sign in (1,-1):
        t = np.concatenate([outer, inner[:,::sign]])
        e = TriangleSoupEngine(t)
        e.precise_surfaces = True
        mask = e.rasterize_slice(.05,np.array([-2.,-2.]),.04,100,100)
        assert mask[50,50] == (sign == 1)
        assert mask[50,17]
        m = classify_surfaces(t,engine=e,precise=True)
        assert set(m.labels[12:]) == {"PROTECTED"}
        assert set(m.protection_reason[12:]) == {"ENCLOSED" if sign < 0 else "INTERNAL"}


def test_roi_blocks_critical_birth_and_bridge():
    t = box(0,0,1,.5,.5,.5)
    region = ((-1,-1,0,1,1,2),)
    m = classify_surfaces(t, precise=True, protected_regions=region)
    assert set(m.protection_reason) == {"USER_ROI"}
    sp, br, r = generate(t, False, protected_regions=region)
    assert not sp and not br
    assert r["island_audit"]["unanchored_islands"][0]["protection_reason"] == "USER_ROI"


@pytest.mark.parametrize("thickness", [.005, .03])
def test_subpixel_opposing_wall(thickness):
    t = box(0,0,thickness/2,.4,.4,thickness)
    e = TriangleSoupEngine(t)
    p,n = e.tri_centroids[0],e.tri_normals[0]
    assert e.micro_thickness(p,n) == pytest.approx(thickness)
    assert not e.safe_micro_cap(p,n,.08,thickness,n,0,None)
    if thickness == .03:
        assert e.safe_micro_cap(p,n,.08,.01,n,0,None)
        assert not e.safe_micro_cap(p,n,.08,.01,n+[.4,0,0],0,None)


def test_separate_tooth_inside_root_cannot_be_exempted():
    first = box(0,0,.015,.4,.4,.03)
    q = first[0].mean(0)
    t = np.concatenate([first,box(q[0]+.06,q[1],-.02,.01,.01,.03)])
    e = TriangleSoupEngine(t)
    m = classify_surfaces(t,engine=e,precise=True)
    n = e.tri_normals[0]
    assert not e.safe_micro_cap(q,n,.08,.01,n,0,m)


@pytest.mark.parametrize("height,expected", [(.016,.010),(.011,.008),(.009,.006),(.005,None)])
def test_micro_wedge_safe_depth_or_explicit_failure(height,expected):
    t = box(0,0,height/2,.18,.18,height)
    t[:,:,2] *= 1+t[:,:,0]*.3
    sp,br,r = generate(t,False,slice_pixel_mm=.04,slice_dz_mm=.004,print_layer_mm=.004)
    audit = r["engineering_audit"]
    if expected is None:
        assert not sp and not br and audit["status"] == "FAIL"
        bad = r["island_audit"]["unanchored_islands"][0]
        assert bad["reason"] == "micro_contact_infeasible" and bad["backface"]
    else:
        assert len(sp)==1 and sp[0].tip_radius == .08
        assert sp[0].penetration_mm == expected
        assert .95 <= SupportPath.resolve(sp[0]).length <= 1.30
        assert audit["min_tip_clearance_mm"] >= .14
        assert audit["micro_rescues"][0]["diameter"] == .16
        assert not audit["errors"]


def test_experimental_diameter_only_in_narrow_slot():
    t = np.concatenate([box(0,0,.008,.12,.23,.016),
                        box(.084,0,.052,.01,.5,.1),box(-.084,0,.052,.01,.5,.1)])
    sp,_,r = generate(t,False,slice_pixel_mm=.01,slice_dz_mm=.004,print_layer_mm=.004)
    assert sp[0].tip_radius == .07 and sp[0].penetration_mm == .010
    assert r["engineering_audit"]["micro_rescues"][0]["diameter"] == .14
    assert abs(sp[0].contact_xyz[0])+sp[0].tip_radius < .079


def test_subpixel_birth_uses_true_span():
    t = box(0,0,.1,.012,.08,.2)
    e = TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.03,.04)
    pt, n = e.birth_pixel_contact(stack,(0,1))
    assert abs(pt[0]) < .006 and pt[2] == pytest.approx(0.) and n[2] == -1.


@pytest.mark.parametrize("side", [-1, 1])
def test_tilt_cannot_hide_root_under_adjacent_wall(side):
    t = np.concatenate([box(0,0,.008,.12,.23,.016),box(side*.084,0,.052,.01,.5,.1)])
    e = TriangleSoupEngine(t)
    surface = classify_surfaces(t,engine=e,precise=True)
    pt = np.array([side*.004,-.005,0.])
    n = np.array([0.,0.,-1.])
    face = e.ray_hit_face(pt+.001*n,-n,t_min=1e-5)[1]
    theta = np.deg2rad(5.)
    tilted = np.array([-side*np.sin(theta),0.,-np.cos(theta)])
    assert not e.safe_micro_cap(pt,n,.08,.006,tilted,face,surface)
    assert not list(e.micro_axes(pt,n,.08,.006,face,surface))
    assert e.safe_micro_cap(pt,n,.07,.010,n,face,surface)


def test_template_and_two_stage_foundation_clearance():
    bed = BuildPlateContext.from_model(-3.,0.)
    assert (bed.bed_z,bed.base_z,bed.base_top_z,bed.knee_min_z) == (-3.,-2.,-1.,-.85)
    lifted = BuildPlateContext.from_model(0.,5.)
    assert (lifted.bed_z,lifted.base_z,lifted.base_top_z,lifted.knee_min_z) == (-5.,-4.,-3.,-2.85)
    assert bed.raft_radius == pytest.approx(1.10,abs=1e-5)
    assert bed.raft_bottom-bed.bed_z == pytest.approx(.002,abs=1e-5)
    e = TriangleSoupEngine(box(0,0,-2.6,2,2,.8))
    assert not bed.clear(e,(2.2,0),1.05,.4)
    assert bed.clear(e,(2.4,0),1.05,.4)
    top = TriangleSoupEngine(box(0,0,-1.3,2,2,.1))
    assert not bed.clear(top,(1.55,0),1.05,.4)
    assert bed.clear(top,(2.1,0),1.05,.4)


def test_direct_plate_does_not_anchor_floating_first_layer():
    slab = box(0,0,.5,4,4,1)
    t = np.concatenate([slab,box(4,0,.51,.6,.6,1)])
    sp,_,r = generate(t)
    a = r["island_audit"]
    assert not sp and a["anchored_direct_to_plate"] == 1
    assert a["plate_contact_mm2"] == pytest.approx(16)
    assert any(b["reason"] == "low_z_unroutable" for b in a["unanchored_islands"])
    assert not a["passed"]


@pytest.mark.parametrize("over_host", [True,False])
def test_low_z_requires_older_verified_host(over_host):
    t = np.concatenate([box(0,0,.5,4,4,1),box(0 if over_host else 4,0,2.2,.4,.4,.6)])
    sp,br,r = generate(t)
    a = r["island_audit"]
    assert not sp and a["anchored_direct_to_plate"] == 1
    assert a["anchored_mini_bridge"] == int(over_host)
    assert bool(br) == over_host
    assert a["passed"] == over_host


def pedestal():
    t = box(0,0,.5,4,4,1)
    t[:,:,:2][t[:,:,2] > .5] *= 1.22
    return np.concatenate([t, box(0,0,5,3,3,8.5)])


def test_epic_alignment_and_negatives():
    t = pedestal() @ Rotation.from_euler("xyz",[31,12,55],degrees=True).as_matrix().T
    base = detect_epic(t)
    assert base and base.fill > .99
    rot = epic_orientation(t,base,True).rotation_matrix()
    assert np.allclose(rot@base.normal,[0,0,-1],atol=1e-7)
    assert np.ptp((t[:2]@rot.T)[:,:,2]) < 1e-6
    assert detect_epic(np.concatenate([box(x,0,1,2,5,2) for x in (-3,3)])) is None
    assert detect_epic(box(0,0,0,3,3,14)) is None
    socket = pedestal()
    socket[0:2] = socket[0:2,::-1]
    assert detect_epic(socket) is None


def test_cli_pure_bed_stl_no_writer(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    monkeypatch.setattr(cli,"write_chitubox_from_triangles",lambda *a,**k: pytest.fail("dummy spec"))
    src = tmp_path/"slab.stl"
    write_stl_triangles(src,box(0,0,3,4,4,2))
    monkeypatch.setattr(sys,"argv",["auto","--in",str(src),"--out-dir",str(tmp_path),
                                      "--on-plate","--epic-mode","auto","--v073-mode","A"])
    cli.main()
    report, = tmp_path.glob("*.report.json")
    res = json.loads(report.read_bytes())
    assert res["exported"] and not res["out"] and not list(tmp_path.glob("*.chitubox"))
    assert res["chitubox_skipped_reason"] == "plate_direct_no_supports"
    assert res["support_report"]["total_supports"] == 0 and res["z_lift_mm"] == 0
    assert read_stl_triangles(Path(res["out_stl"]))[:,:,2].min() == 0
    original = src.read_bytes()
    with pytest.raises(ValueError):
        cli.process_one_stl(src,src.with_suffix(".chitubox"),on_plate=True,overwrite=True)
    assert src.read_bytes() == original


def test_overwrite_is_staged_before_replacing_prior_geometry(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    src = tmp_path/"input.stl"
    write_stl_triangles(src,box(0,0,0,4,4,1))
    target = tmp_path/"project.stl"
    target.write_bytes(b"previous")
    def fail(*args,**kwargs):
        raise OSError("simulated writer error")
    monkeypatch.setattr(cli,"write_stl_triangles",fail)
    with pytest.raises(OSError,match="simulated writer"):
        cli.process_one_stl(src,target.with_suffix(".chitubox"),on_plate=True,overwrite=True)
    assert target.read_bytes() == b"previous"


def sloped_foot(length=.68, width=.34, thickness=.37):
    u = np.array([1.,0.,1.])/np.sqrt(2.)
    n = np.array([1.,0.,-1.])/np.sqrt(2.)
    side = np.array([[0.,0.,0.], length*u, length*u-thickness*n])
    v = np.vstack([side - [0,width/2,0],side + [0,width/2,0]])
    triangles = v[[[0,1,2],[3,4,5],[0,1,4],[0,4,3],[1,2,5],[1,5,4],[2,0,3],[2,3,5]]]
    for t in triangles:
        if np.cross(t[1]-t[0],t[2]-t[0])@(t.mean(0)-v.mean(0)) < 0:
            t[:] = t[::-1]
    return triangles


def bent_foot():
    from scipy.spatial import ConvexHull
    # A 45 degree flat ends after .042 mm, well before the disk fits.
    profile = np.array([[0,0,0],[.03,0,.03],[.24,0,.49],[.12,0,.65]])
    vertices = np.vstack((profile-[0,.17,0],profile+[0,.17,0]))
    triangles = vertices[ConvexHull(vertices).simplices]
    for face in triangles:
        if np.cross(face[1]-face[0],face[2]-face[0])@(face.mean(0)-vertices.mean(0)) < 0:
            face[:] = face[::-1]
    return triangles


def test_inboard_real_contact_at_first_print_plane():
    t = sloped_foot()
    old, _, previous = generate(t, False, enable_sloped_birth_inboard=False)
    assert not old and previous["island_audit"]["unanchored_count"] == 1
    sp, _, report = generate(t, False)
    audit = report["island_audit"]
    anchor, = audit["anchors"]
    tip, = sp
    proof = anchor["footprint_evidence"]
    assert audit["passed"] and anchor["mode"] == "plate"
    assert proof["birth_branch_verified"] and proof["diameter"] == 2*tip.tip_radius
    assert proof["diameter"] in (.16,.18)
    assert proof["penetration_mm"] == tip.penetration_mm
    assert proof["xyz"][2]-anchor["birth_origin"][2] > audit["print_layer_mm"]
    assert proof["geometric_birth_z"] == 0 < anchor["birth_origin"][2]
    assert proof["first_supported_layer"] == 167
    assert proof["first_layer_z"] == pytest.approx(-5+(167+.5)*.03)
    assert 0 < proof["contact_min_z"] < proof["first_layer_z"]
    assert proof["contact_area_mm2"] >= .8*np.pi*tip.tip_radius**2
    assert proof["early_contact_area_mm2"] >= .0001
    assert proof["early_contact_width_mm"] >= .006
    assert proof["backface_margin_mm"] >= .002 and proof["migration_mm"] <= .20
    eng = report["engineering_audit"]
    assert eng["sloped_birth_inboard"] == [proof] and not eng["invalid_birth_footprints"]
    assert not eng["errors"] and eng["min_tip_clearance_mm"] >= .14


def test_inboard_cannot_borrow_a_later_layer():
    # Same foot and layer height. The actual first plane moves from +25 to +1 um.
    t = sloped_foot()
    sp, _, r = generate_deterministic_supports(t,-4.024,raw_triangles=t,config=build_v073_config())
    assert not sp and not r["engineering_audit"]["sloped_birth_inboard"]
    assert r["island_audit"]["unanchored_islands"][0]["reason"] == "micro_contact_infeasible"


@pytest.mark.parametrize("case", ["thin_tooth","hanging_edge","curvature","other_shell","roi"])
def test_inboard_rejects_false_disk_coverage(case):
    t, opts = sloped_foot(), {}
    if case == "thin_tooth":
        t = sloped_foot(thickness=.009)
    elif case == "hanging_edge":
        t = sloped_foot(width=.08,thickness=.2)
    elif case == "curvature":
        t = bent_foot()
    elif case == "other_shell":
        t = np.concatenate((t,box(.08,0,.05,.01,.24,.008)))
    else:
        # Misses both the birth point and the candidate centre.
        opts["protected_regions"] = ((.02,-.165,.02,.03,.165,.03),)
    sp, _, r = generate(t,False,**opts)
    assert not sp and not r["engineering_audit"]["sloped_birth_inboard"]
    assert r["island_audit"]["unanchored_islands"][0]["reason"] == "micro_contact_infeasible"


def test_inboard_presets_and_protected_births(monkeypatch):
    from mini_support.generator.birth_footprint import eligible, BirthPatch
    from mini_support.generator.pipeline import SupportCandidate
    assert build_v073_config().enable_sloped_birth_inboard
    assert not any(c.enable_sloped_birth_inboard for c in
                   (*TIER_CONFIGS.values(),build_v071_config(),build_v072_config("Thin","B")))
    origin = (0.,0.,0.)
    c = SupportCandidate(np.zeros(3),np.array([.6,0.,-.8]),"island",comp_key=(0,1),
                         birth_origin=origin)
    assert eligible(c)
    assert eligible(replace(c, rod=True))
    for flag in ("wrist","terminal_birth","critical_birth","load_critical"):
        assert not eligible(replace(c,**{flag: True}))
    def forbidden(*args):
        pytest.fail("legacy routing must not enter the inboard search")
    monkeypatch.setattr(BirthPatch,"create",forbidden)
    t = sloped_foot()
    _, _, r = generate_deterministic_supports(t,-4.,raw_triangles=t,
                                              config=build_v072_config("Thin","B"))
    assert "sloped_birth_inboard" not in r["engineering_audit"]
    assert all("footprint_evidence" not in a for a in r["island_audit"]["anchors"])


def test_inboard_final_audit_invalidates_mutated_spec(monkeypatch):
    from mini_support.generator import pipeline
    original = pipeline._generate_truss_braces
    def mutate(specs,*args,**kwargs):
        result = original(specs,*args,**kwargs)
        specs[0] = replace(specs[0],tip_radius=.07)
        kwargs["owners"][0].spec = specs[0]
        return result
    monkeypatch.setattr(pipeline,"_generate_truss_braces",mutate)
    _, _, r = generate(sloped_foot(),False)
    eng = r["engineering_audit"]
    assert eng["invalid_birth_footprints"] == [0] and not eng["sloped_birth_inboard"]
    assert "invalid_birth_footprint" in eng["errors"]
    assert r["island_audit"]["unanchored_islands"][0]["reason"] == "invalid_birth_footprint"
    assert "footprint_evidence" not in r["island_audit"]["anchors"][0]


def pointed_tooth(width=.64, height=.60, shift=0., split=False):
    # A closed square pyramid with its base above the birth vertex.
    p = np.zeros(3)
    a,b,c,d = np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*width/2+[shift,0,height]
    faces = [[p,c,b],[p,d,c],[p,a,d],[a,b,c],[a,c,d]]
    if split:
        mid = (a+b)/2
        faces[3:4] = [[a,mid,c],[mid,b,c]]
        faces.extend([[p,mid,a],[p,b,mid]])
    else:
        faces.append([p,b,a])
    return np.array(faces)


def ridge():
    a,b,c = np.array([[0.,0.,0.],[.30,0.,.60],[-.30,0.,.60]])
    v = np.vstack([np.asarray([a,b,c]) + [0,y,0] for y in (-.30,.30)])
    t = v[[[0,1,4],[0,4,3],[0,2,5],[0,5,3],[1,2,5],[1,5,4],[0,1,2],[3,4,5]]]
    for tri in t:
        if np.cross(tri[1]-tri[0],tri[2]-tri[0])@(tri.mean(0)-v.mean(0)) < 0:
            tri[:] = tri[::-1]
    return t


def make_site(t, *, face=0, z=.020, roi=(), point=None):
    cfg = replace(build_v073_config(), protected_regions=roi)
    e = TriangleSoupEngine(t)
    e.precise_surfaces = True
    s = e.analyze_layer_stack(.06,.08)
    m = classify_surfaces(t,t,engine=e,stack=s,adjacency=True,precise=True,protected_regions=roi)
    bed = BuildPlateContext.from_model(0.,5.025-z)
    p = point if point is not None else t[face,0]+.012*(t[face,1]+t[face,2]-2*t[face,0])
    key = min((key for key,info in s['components'].items() if not info.parent_keys),default=None)
    seed = SupportCandidate(p,e.tri_normals[face],"island",comp_key=key,birth_origin=tuple(p))
    return ApexSite.create(e,m,s,bed,seed,face,.03,cfg)


def seated_spec(site,depth=.020):
    u = site.bisector
    a = site.p-u*depth
    return NewSupportSpec(tuple(a),.08,.28,.45,base_z=site.bed.base_z,
                          knee_xyz=tuple(a+1.29*u),penetration_mm=depth,
                          max_sub1_length_mm=1.30)


def test_apex_minimum_cone_and_true_ridge():
    a = make_site(pointed_tooth(.56),z=.018)
    ridge_site = make_site(ridge(),face=1,z=.018,point=np.array([.003,0.,.006]))
    for site in (a,ridge_site):
        assert site is not None
        assert np.allclose(site.bisector,[0.,0.,-1.],atol=1e-9)
        proof = safe_apex_cap(site,seated_spec(site))
        assert proof and proof.birth_branch_verified
        assert proof.min_normal_dot >= .12
        assert proof.solid_length_mm >= .2
        assert np.all(np.diff(proof.section_widths_mm) > 0)
    assert len(ridge_site.fan) == 2


def test_asymmetric_apex_invariant_under_refinement_and_permutation():
    axes, areas = [], []
    for split in (False,True):
        t = pointed_tooth(.56,.6,.08,split)
        for order in (np.arange(len(t)),np.random.default_rng(31).permutation(len(t))):
            site = make_site(t[order],face=list(order).index(0),z=.018)
            assert site.bisector[0] < -.1
            proof = safe_apex_cap(site,seated_spec(site))
            axes.append(proof.axis)
            areas.append(proof.contact_area_mm2)
    assert np.allclose(axes,axes[0],atol=1e-9)
    assert np.allclose(areas,areas[0],rtol=1e-5)


@pytest.mark.parametrize("case",["thin","cavity","concave","buried","seam","tooth","roi"])
def test_unsafe_apex_rejected(case):
    t = pointed_tooth(.56,.6,.08)
    roi = ()
    if case == "thin":
        t[:,:,1] *= .07
    elif case == "cavity":
        t = np.concatenate([t,box(0.,0.,.08,.03,.03,.04)[:,::-1]])
    elif case == "concave":
        t = pointed_tooth(.56,.6,.08,True)
        crease = t[-1,2].copy()
        t[(t==crease).all(2)] += [0.,.055,0.]
    elif case == "buried":
        t = np.concatenate([t,box(0.,0.,.02,.08,.08,.08)])
    elif case == "seam":
        t = np.concatenate([t,t[:1]])  # third face on a welded edge
    elif case == "tooth":
        t = np.concatenate([t,box(.052,.003,.013,.01,.008,.012)])
    elif case == "roi":
        # The ROI misses the axis and the whole-face centroid.
        roi = ((.002,-.012,.009,.012,.012,.018),)
    site = make_site(t,z=.018,roi=roi)
    assert site is None or safe_apex_cap(site,seated_spec(site)) is None


def test_apex_penetration_clamped_by_first_interface():
    site = make_site(pointed_tooth(.22,.22,.025),z=.016)
    length,_ = site.solid(site.bisector)
    assert .20 < length < .020/.08
    assert safe_apex_cap(site,seated_spec(site,.020)) is None
    thick = make_site(pointed_tooth(.56,.6,.08),z=.018)
    assert safe_apex_cap(thick,seated_spec(thick,.026))
    assert safe_apex_cap(thick,seated_spec(thick,.027)) is None


def test_apex_rim_can_link_to_lower_plane_but_never_to_a_future_merge():
    t = pointed_tooth(.56,.6,.08)
    site = make_site(t,z=.020)
    sp = seated_spec(site)
    ev = safe_apex_cap(site,sp)
    assert ev.cap_center_z < ev.first_layer_z
    assert ev.early_contact_area_mm2 >= .0001 and ev.early_contact_width_mm >= .006
    late = make_site(t,z=.022)
    assert safe_apex_cap(late,seated_spec(late)) is None
    assert safe_apex_cap(site,replace(sp,base_z=sp.base_z+.01)) is None
    assert safe_apex_cap(site,replace(sp,contact_xyz=tuple(site.p))) is None


def test_apex_effective_area_and_depth_priority():
    t = pointed_tooth(.56,.6,.02)
    specs,_,report = generate(t,False)
    sp, = specs
    ev, = report["engineering_audit"]["apex_contacts"]
    assert report["island_audit"]["anchors"][0]["apex_evidence"] == ev
    assert not report["engineering_audit"]["errors"]
    assert sp.tip_radius == .08 and sp.penetration_mm == .026
    site = make_site(t,z=.018)
    sp = seated_spec(site)
    proof = safe_apex_cap(site,sp)
    c = SupportCandidate(site.p,site.bisector,"island",tip_diam=.16,spec=sp,apex=proof)
    assert 0 < effective_contact_area(c) <= proof.early_contact_area_mm2
    assert effective_contact_area(c) <= proof.contact_area_mm2
    assert effective_contact_area(replace(c,apex=None)) == pytest.approx(np.pi*.08**2)
    assert effective_contact_area(c)*15 < np.pi*.08**2
    early,_,_ = generate_deterministic_supports(t,-4.010,raw_triangles=t,config=build_v073_config())
    assert early and early[0].penetration_mm == .016


@pytest.mark.parametrize("change",["diameter","bend"])
def test_apex_final_audit_rejects_replaced_spec(monkeypatch,change):
    from mini_support.generator import pipeline
    original = pipeline._generate_truss_braces
    def mutate(specs,*args,**kwargs):
        result = original(specs,*args,**kwargs)
        sp = specs[0]
        if change == "diameter":
            specs[0] = replace(sp,tip_radius=.07)
        else:
            bend = (np.array(sp.contact_xyz)+sp.knee_xyz)*.5+[.04,0.,0.]
            specs[0] = replace(sp,standoff_xyz=tuple(bend))
        kwargs["owners"][0].spec = specs[0]
        return result
    monkeypatch.setattr(pipeline,"_generate_truss_braces",mutate)
    _,_,r = generate(pointed_tooth(.56,.6,.02),False)
    audit = r["engineering_audit"]
    assert audit["invalid_apex_contacts"] == [0] and not audit["apex_contacts"]
    assert "invalid_apex_contact" in audit["errors"]
    assert r["island_audit"]["unanchored_islands"][0]["reason"] == "invalid_apex_contact"
    assert "apex_evidence" not in r["island_audit"]["anchors"][0]


def test_apex_gate_and_v072_unchanged(monkeypatch):
    from mini_support.generator.apex_contact import eligible
    c = SupportCandidate(np.zeros(3),np.array([0.,0.,-1.]),"island",comp_key=(0,1),
                         birth_origin=(0.,0.,0.),rod=True)
    assert eligible(c) and not eligible(replace(c,role="rod"))
    for flag in ("wrist","critical_birth","terminal_birth","load_critical"):
        assert not eligible(replace(c,**{flag:True}))
    assert build_v073_config().enable_apex_seated_contact
    old = build_v072_config("Thin","B")
    assert not any(x.enable_apex_seated_contact for x in (*TIER_CONFIGS.values(),build_v071_config(),old))
    def forbidden(*args):
        pytest.fail("apex search is disabled")
    monkeypatch.setattr(ApexSite,"create",forbidden)
    t = pointed_tooth(.56,.6,.02)
    for cfg in (old,replace(build_v073_config(),enable_apex_seated_contact=False)):
        sp,_,r = generate_deterministic_supports(t,-4.,raw_triangles=t,config=cfg)
        assert "apex_contacts" not in r["engineering_audit"]
        assert not any("apex_evidence" in a for a in r["island_audit"]["anchors"])
