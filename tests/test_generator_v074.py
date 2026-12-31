"""DEC-001 v074 A. Synthetic solids only, no production model fixtures."""
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from mini_support.formats.chitubox_writer import (
    BraceSpec, NewSupportSpec, StandaloneSupportTemplate, _materialize_brace, build_frustum_triangles)
from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import bridge_planner as bp, pipeline as p
from mini_support.generator.apex_contact import ApexSite, safe_apex_cap
from mini_support.generator.config import build_v072_config, build_v073_config, build_v074_config
from mini_support.generator.coverage_audit import FrontAudit, same_front, supply_drop, lineages
from mini_support.generator.local_repair import plan_pair
from mini_support.generator.mesh_ops import ComponentSliceInfo, TriangleSoupEngine
from mini_support.generator.orientation_advisor import recommend_orientations, spherical_candidates
from mini_support.generator.plate import BuildPlateContext
from mini_support.generator.self_carrying import host_veto
from mini_support.generator.structure import SupportIndex, members
from mini_support.generator.surface_classifier import classify_surfaces
from test_generator import _box_tris as box
from test_generator_v073 import pointed_tooth, ridge, seated_spec

DOWN = np.array([0.,0.,-1.])
UP = -DOWN
CFG = build_v074_config()


def generate(t,cfg):
    return p.generate_deterministic_supports(t,t[:,:,2].min()+(1 if cfg.on_plate else -4),
                                             raw_triangles=t,config=cfg)


@pytest.mark.parametrize("length,count",[(.599,1),(.600,2),(.601,2),(2.4,2),(2.401,3)])
def test_native_writer_contract(length,count):
    tpl = StandaloneSupportTemplate.from_bundled()
    b = BraceSpec((0.,0.,length),(0.,0.,0.),.08,.12,"mini_bridge")
    _,chunks = _materialize_brace(tpl,b)
    parts = bp.native_parts(b)
    assert len(parts)==len(chunks)==count
    assert chunks == [build_frustum_triangles(x.p1,x.p2,x.radius,x.radius2) for x in parts]
    cones = p._bridge_cones(b)
    assert len(cones)==min(count,2)
    for actual,expected in zip(cones,bp.end_views(b)):
        for a,e in zip(actual,expected):
            np.testing.assert_allclose(a,e,atol=1e-12)


@pytest.mark.parametrize("length,bend,count",[(.38,0,1),(.599,0,1),(.9,0,1),(1.2,0,2),
                                             (3.,0,3),(1.,.18,3),(6.1,0,3)])
def test_explicit_export_contact_frames(length,bend,count):
    n = np.array([.5,0.,-math.sqrt(.75)]) if bend else DOWN
    bridge = bp.explicit_bridge(UP*length,UP*0.,.08,.14,n,UP,bend=bend)
    assert bridge.kind=="mini_bridge" and len(bridge.pieces)==count
    tpl = StandaloneSupportTemplate.from_bundled()
    assert all(x.kind=="brace" and len(_materialize_brace(tpl,x)[0])==1 for x in bridge.pieces)
    assert len(p._bridge_members(bridge))==count
    top,foot = bp.end_views(bridge)
    assert top[2]==.08 and foot[2]==.14
    assert np.allclose((top[1]-top[0])/math.dist(*top[:2]),n)
    if bend:
        assert np.allclose((foot[1]-foot[0])/math.dist(*foot[:2]),UP)
        assert max(x.radius2 for x in bridge.pieces)<=.2


def test_ordered_fallback_and_slenderness():
    t = np.r_[box(0,0,.5,4,4,1),box(0,0,2.1,1,1,1)]
    rows = bp.plan_bridges(TriangleSoupEngine(t),np.array([0.,0.,1.6]),DOWN,.24,CFG,.03,Counter())
    assert len(rows)>1 and all(a.score<=b.score for a,b in zip(rows,rows[1:]))
    assert bp.first_accepted(rows,lambda x:x is not rows[0]) is rows[1]
    assert bp.explicit_bridge(UP*6.11,UP*0,.15,.15,DOWN,UP) is None
    assert bp.explicit_bridge(UP*5.,UP*0,.15,.08,DOWN,UP) is None


def test_low_birth_short_bridge_actually_exported_once():
    t = np.r_[box(0,0,.5,4,4,1),box(0,0,2.1,1,1,1)]
    pins,parts,report = generate(t,build_v074_config(on_plate=True,epic=True))
    assert not pins and len(parts)==1 and parts[0].kind=="brace"
    assert report["island_audit"]["anchored_mini_bridge"]==1
    audit = report["engineering_audit"]
    assert not audit["errors"] and audit["mini_bridge_count"]==1
    assert audit["epic_certified_contacts"][0]["area_mm2"]>0
    assert audit["min_tip_clearance_mm"]>=.14
    json.dumps(report,allow_nan=False)


def test_epic_size_and_certified_surface():
    c = p.SupportCandidate(UP,DOWN,"island",1.)
    assert bp.epic_diameter(c)==.30
    assert bp.epic_diameter(replace(c,eff_thick=.73))==.24
    assert bp.epic_diameter(replace(c,eff_thick=.66))==.22
    for change in (dict(rod=True),dict(role="blade_birth"),dict(surface="PROTECTED"),
                   dict(eff_thick=.22),dict(micro=True),dict(role="thin_edge")):
        assert bp.epic_diameter(replace(c,**change))<=.16
    pins,_,report = generate(box(0,0,0,2,2,2),build_v074_config(epic=True))
    audit = report["engineering_audit"]
    assert not audit["errors"] and max(pin.tip_radius for pin in pins)==.15
    assert all(pin["area_mm2"]>0 for pin in audit["epic_certified_contacts"])
    assert audit["max_visible_cap_depth_mm"]<=.028
    assert "cap_depth" not in audit["route_rejections"]


def test_cap_reasons_and_ridge_enumeration():
    assert p._cap_reject_key(UP,UP+[1.,0.,0.],DOWN,CFG)=="departure_angle"
    assert p._cap_reject_key(UP,UP*0.,DOWN,CFG)=="cap_penetration"
    t = ridge()
    e = TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.06,.08)
    m = classify_surfaces(t,t,engine=e,stack=stack,adjacency=True,precise=True)
    bed = BuildPlateContext.from_model(0.,5.007)
    pt = np.array([.003,0.,.006])
    key = min(stack["components"])
    c = p.SupportCandidate(pt,e.tri_normals[1],"island",comp_key=key,birth_origin=tuple(pt))
    stats = Counter()
    assert not ApexSite.sites(e,m,stack,bed,c,None,.03,CFG,stats)
    assert stats["missing_context"]==1
    sites = ApexSite.sites(e,m,stack,bed,c,1,.03,CFG,stats)
    assert len(sites)>1 and all(len(x.fan)==2 for x in sites)
    assert safe_apex_cap(sites[0],seated_spec(sites[0])).first_layer_z==pytest.approx(.018)
    _,_,r = generate(pointed_tooth(.56,.6,.02),CFG)
    assert r["engineering_audit"]["apex_contacts"]
    assert not r["engineering_audit"]["invalid_apex_contacts"]


@pytest.mark.parametrize("succeed",[False,True])
def test_atomic_pair_staging(succeed):
    c = p.SupportCandidate(UP*5,DOWN,"island",tip_diam=.16)
    other = replace(c,point=c.point+[.28,0.,0.])
    def solve(pin,idx):
        x,y,z = pin.point
        if idx is not None and x>0 and not succeed:
            return None
        pin.spec = NewSupportSpec(tuple(pin.point),.08,.12,.12,
                                  knee_xyz=(x,y,z-1.2),base_z=0.)
        return pin
    solve(other,None)
    index = SupportIndex()
    index.put(0,members(other.spec))
    saved = index.parts[0],other.spec
    pair = plan_pair(c,other,0,index,[(other.point+[.20,0.,0.],DOWN)],solve,
                     CFG.visible_min_root_clearance_mm)
    assert (pair is not None)==succeed
    assert c.spec is None and (index.parts[0],other.spec)==saved and len(index.parts)==1
    assert CFG.visible_min_root_clearance_mm==.28
    if succeed:
        a,b = pair
        assert p._root_gap(a.point,a.tip_diam,b)>=.28 and a.spec and b.spec


def test_actual_pair_repair_and_rollback():
    t = np.r_[box(0,0,.2,.44,.50,.4),box(-.46,0,.202,.20,.22,.4)]
    def run(cfg):
        return p.generate_deterministic_supports(t,1.-5.015,raw_triangles=t,config=cfg)
    before,_,old = run(replace(CFG,repair_birth_pairs=False))
    assert len(before)==1
    assert old["island_audit"]["unanchored_islands"][0]["reject_clearance"]==4
    after,_,report = run(CFG)
    assert len(after)==2 and report["island_audit"]["passed"]
    assert report["engineering_audit"]["repaired_birth_pairs"]==[[1,0]]
    assert not report["engineering_audit"]["errors"]
    assert math.dist(after[0].contact_xyz,after[1].contact_xyz)-sum(x.tip_radius for x in after)>=.28
    assert .16 <= math.dist(before[0].contact_xyz[:2],after[0].contact_xyz[:2]) <= .35
    assert all(pin.standoff_xyz for pin in after)


def test_sloping_epic_seats_unchanged_after_pruning():
    from scipy.spatial.transform import Rotation
    t = box(0,0,0,4,3,1.5)@Rotation.from_euler("x",25,degrees=True).as_matrix().T
    _,_,report = generate(t,build_v074_config(epic=True))
    audit = report["engineering_audit"]
    assert not audit["errors"] and audit["epic_certified_contacts"]
    assert audit["front_coverage"]["sample_count"]>0
    assert audit["front_coverage"]["uncovered_count"]==0


def test_self_carrying_gate():
    assert (CFG.self_carrying_max_layers,CFG.self_carrying_max_dz_mm,
            CFG.self_carrying_max_area_mm2,CFG.self_carrying_max_overhang_xy_mm,
            CFG.self_carrying_min_overlap_ratio)==(2,.06,.12,.30,.95)
    d = dict(host_key=1,phases=[dict(overhang_xy=.25)])
    assert host_veto(d,set(),{},1.,CFG)=="unverified_host"
    assert host_veto(d,{1},{1:(1.1,2.)},1.,CFG)=="unstable_host"
    assert host_veto(d,{1},{1:(2.,2.)},.2,CFG)=="slender_tip"
    assert host_veto(d,{1},{1:(2.,2.)},.7,CFG) is None


def test_local_front_and_window():
    assert not same_front(UP,DOWN,1,UP*1.2,DOWN,1)
    assert not same_front(UP,DOWN,1,UP,UP,1)
    assert not same_front(UP,DOWN,1,UP,DOWN,2)
    assert same_front(UP,DOWN,1,UP+[.4,0.,0.],DOWN,1)
    assert supply_drop(6,[(1.,.87),(5.5,.45)])["drop"]==pytest.approx(1-.45/.87)
    assert supply_drop(6,[(1.,.87),(5.5,.87)]) is None
    t = box(0,0,0,2,2,2)
    e = TriangleSoupEngine(t)
    stack = e.analyze_layer_stack(.06,.08)
    m = classify_surfaces(t,t,engine=e,stack=stack,adjacency=True,precise=True)
    k = min(stack["components"])
    f = FrontAudit(e,m,stack["components"],lambda pt,n:0,CFG.front_span_mm)
    pin = p.SupportCandidate(-UP,DOWN,"stability",comp_key=k,spec=object())
    opposite = replace(pin,normal=UP,surface="HIDDEN",tip_diam=.42)
    f.samples.append((-UP,DOWN,k))
    assert f.report([opposite])["uncovered_count"]==1
    assert f.report([opposite,pin])["uncovered_count"]==0


def test_branch_margin_target_and_splits():
    info = ComponentSliceInfo(0,1,0.,1.,(0.,0.),(-.5,-.5,.5,.5),(),True)
    k = (0,1)
    child = replace(info,parent_keys=(k,),layer_idx=1,is_island_birth=False)
    ids = lineages({k:info,(1,1):child,(1,2):replace(child,label_id=2)})
    assert ids[(1,1)] != ids[(1,2)] and ids[k] != ids[(1,1)]
    area = 1.10*p._required_capacity(1.,CFG)
    pin = p.SupportCandidate(UP,DOWN,"stability",plate_area=area)
    assert p._load_margins(info,[pin],CFG)[0]==pytest.approx(1.10)
    assert p._load_check(info,[pin],CFG)[0]
    assert not p._load_check(info,[pin],build_v073_config())[0]
    assert not p._prune_redundant([pin],[(info,[pin],{})],CFG)


def test_full_sphere_opt_in():
    tilts = {round(math.degrees(math.acos(np.clip(c.rotation_matrix()[2,2],-1,1))))
             for c in spherical_candidates()}
    assert {80,90,100,110,135,140,180} <= tilts
    t = pointed_tooth(.56,.6,.02)
    auto = recommend_orientations(t)
    manual = recommend_orientations(t,allow_invert=True)
    assert auto["selected"]["tilt_from_z_deg"]<=70
    assert auto["top_recommendations"][0]==auto["selected"]
    assert len(auto["top_recommendations"])==5
    assert len(recommend_orientations(t,top_k=1)["top_recommendations"])==1
    assert "inverted_recommendations" not in recommend_orientations(t,allow_invert=None)
    assert manual["selected"]["inverted"] and manual["selected"]["rank"]==1
    assert auto["inverted_recommendations"] and any(r["inverted"] for r in auto["top_recommendations"])
    assert any(80<=r["tilt_from_z_deg"]<=100 for r in auto["ranked_recommendations"])
    assert all("fragile_islands" in r for r in auto["top_recommendations"])


def test_cli_and_manual_override(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    src = tmp_path/"slab.stl"
    write_stl_triangles(src,box(0,0,3,4,4,2))
    monkeypatch.setattr(sys,"argv",["auto","--in",str(src),"--out-dir",str(tmp_path),
                                     "--v074-mode","A","--on-plate","--epic-mode","on"])
    cli.main()
    report, = tmp_path.glob("*_v074A_plate.report.json")
    result = json.loads(report.read_bytes())
    assert result["epic"] and result["on_plate"] and result["v074_mode"]=="A"
    assert result["inverted_recommendations"] and result["orientation"]["chosen_rx_ry"]==[0.,0.]
    assert "v073_mode" not in result
    with pytest.raises(ValueError):
        cli.process_one_stl(src,tmp_path/"invalid.chitubox",v073_mode="A",allow_invert=True)
    res = cli.process_one_stl(src,tmp_path/"manual.chitubox",v074_mode="A",
                              on_plate=True,rx_deg=180.,ry_deg=0.)
    assert res["orientation"]["manual"] and res["orientation"]["chosen_rx_ry"]==[180.,0.]


def test_frozen_presets_and_legacy_routing(monkeypatch):
    versions = (build_v072_config(),build_v073_config(),build_v073_config(epic=True,on_plate=True))
    assert [hashlib.sha256(json.dumps(asdict(x),sort_keys=True).encode()).hexdigest() for x in versions]==[
        "338a7fa7cd3796dd8d2c44ac4e221b0b6407442e106a538b038ec5e37c5c1224",
        "5b2469909413aa9780adad07dd107bdec301b56b5407b53cdf7ca525ad87a806",
        "6997faafcc24982052e772dd083f58762af0730c85a46875b6b7ec10a59d4731"]
    with pytest.raises(ValueError):
        build_v074_config(mode="B")
    monkeypatch.setattr(bp,"plan_bridges",lambda *a:pytest.fail("legacy planner changed"))
    monkeypatch.setattr(p,"FrontAudit",lambda *a:pytest.fail("legacy coverage changed"))
    for cfg in versions[:2]:
        _,_,r = generate(box(0,0,0,.8,.8,.8),cfg)
        assert "front_coverage" not in r["engineering_audit"]
    t = np.r_[box(0,0,.5,4,4,1),box(0,0,2.2,.4,.4,.6)]
    _,parts,_ = generate(t,versions[-1])
    assert len(parts)==1 and parts[0].kind=="mini_bridge"
