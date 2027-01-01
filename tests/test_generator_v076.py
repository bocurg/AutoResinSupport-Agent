"""DEC-001 B. Synthetic geometry only, exercising both admission and export audits."""
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import bridge_planner as bp, contact_proof as proof, pipeline as p
from mini_support.generator.config import (
    V075Config, V076Config, build_v072_config, build_v073_config, build_v074_config,
    build_v075_config, build_v076_config,
)
from test_generator import _box_tris as box
from test_generator_v074 import generate
from test_v074_hardnuts import open_seat

CFG = build_v076_config()
DOWN = np.array([0., 0., -1.])
UP = -DOWN


def test_presets_frozen_and_switch_defaults():
    assert Path(p.__file__).resolve().parents[3] == Path(__file__).resolve().parents[1]
    for build, digest in (
        (build_v072_config, "338a7fa7cd3796dd8d2c44ac4e221b0b6407442e106a538b038ec5e37c5c1224"),
        (build_v073_config, "5b2469909413aa9780adad07dd107bdec301b56b5407b53cdf7ca525ad87a806"),
        (build_v074_config, "64569ee444188010dacb3aa3119782578aa8667f211095a8c18169f985529900"),
        (build_v075_config, "b77fb6cb93aebe4345d5d146ce66d46004f9e7593d18cf27b0792fc0f6bd15d5"),
    ):
        assert hashlib.sha256(json.dumps(asdict(build()),sort_keys=True).encode()).hexdigest() == digest
    assert isinstance(CFG, V075Config) and isinstance(CFG, V076Config)
    assert CFG.generator_version == "0.7.6"
    assert CFG.enable_v076_search_expansion and CFG.enable_v076_shallow_measure
    assert CFG.enable_v076_non_epic_explicit_bridge and CFG.enable_v076_single_pin_repair
    assert not CFG.experimental_short_rescue_tip
    assert CFG.tip_min_length_mm == .85 and build_v076_config(epic=True).tip_min_length_mm == .60
    with pytest.raises(ValueError):
        build_v076_config(mode="B")


@pytest.mark.parametrize("plate", [True, False])
def test_cli_mode(plate, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    src = tmp_path/"sample.stl"
    write_stl_triangles(src, box(0,0,3,4,4,2))
    args = ["auto","--in",str(src),"--out-dir",str(tmp_path),"--v076-mode","A"]
    if plate:
        args.append("--on-plate")
    monkeypatch.setattr(sys,"argv",args)
    cli.main()
    name = "_v076A_plate" if plate else "_v076A"
    report, = tmp_path.glob(f"*{name}.report.json")
    row = json.loads(report.read_bytes())
    assert row["support_report"]["generator_version"] == "0.7.6"
    assert row["v076_mode"] == "A" and row["on_plate"] == plate
    for mode in ("v075", "v074", "v073", "v072", "v071", "v070", "v061"):
        flag = "B" if mode in ("v072", "v071") else "A"
        monkeypatch.setattr(sys, "argv", args+[f"--{mode}-mode",flag])
        with pytest.raises(SystemExit):
            cli.main()
        with pytest.raises(ValueError):
            cli.process_one_stl(src, tmp_path/"bad.chitubox", v076_mode="A", **{mode+"_mode":flag})


class FlatHost:
    tri_normals = [UP]

    def ray_hit_face(self, *args, **kwargs):
        return 1.6, 0

    def effective_thickness(self, *args):
        return 1.2

    def thin_edge_class(self, *args):
        return "relief"


def plans(cfg):
    return bp.plan_bridges(FlatHost(), UP*2, DOWN, .30, cfg, .03, Counter())


def test_planner_version_gates_and_both_diameters(monkeypatch):
    monkeypatch.setattr(bp,"directions",lambda *_: [DOWN])
    old = [replace(f(epic=True),visible_depth_override=.012)
           for f in (build_v074_config,build_v075_config)]
    new = replace(build_v076_config(epic=True),visible_depth_override=.012)
    frozen = plans(old[0])
    assert frozen == plans(old[1]) == plans(replace(new,enable_v076_search_expansion=False))
    def bends(options):
        return {round(math.dist(b.p1,b.p2),4) for x in options if len(x.bridge.pieces)==3
                for b in x.bridge.pieces[:1]}
    assert frozen and .14 not in bends(frozen) and max(x.depth for x in frozen)==.008
    assert .14 in bends(plans(new)) and max(x.depth for x in plans(new))==.012
    for limit in (.18,.15):
        choices = plans(replace(CFG,visible_max_tip_diam=limit))
        assert choices and max(x.depth for x in choices) == .012
        assert all(max(x.bridge.radius,x.bridge.radius2)*2 <= limit for x in choices)


def test_spatially_distinct_feet_get_first_slots(monkeypatch):
    rays = [np.array([math.sin(t),0.,-math.cos(t)]) for t in (0.,.03,.17)]
    monkeypatch.setattr(bp, "directions",lambda *_: rays)
    def distance(cfg):
        x,y = plans(replace(cfg,epic_bridge_candidates=2))
        return math.dist(x.bridge.p2,y.bridge.p2)
    assert distance(build_v075_config(epic=True)) < .25
    assert distance(build_v076_config(epic=True)) >= .25


def test_surface_point_in_both_root_orders():
    bridge = bp.explicit_bridge(1.5*UP,np.zeros(3),.08,.08,DOWN,UP,bend=.24)
    pin = p.SupportCandidate(1.5*UP,DOWN,"island",tip_diam=.16,bridge=bridge,
                             bridge_normal=tuple(UP),penetration_mm=.012)
    other = p.SupportCandidate(.445*UP,DOWN,"island",tip_diam=.16)
    assert p._root_gap(other.point,.16,pin) > .28
    assert not bp.root_pair_clear(pin,other,CFG)
    assert not bp.root_pair_clear(other,pin,CFG)
    assert bp.root_pair_clear(pin,other,build_v076_config(epic=True))


@pytest.mark.parametrize("bad", ["top","foot","body"])
def test_separate_gap_measurements_and_thresholds(bad):
    bridge = bp.explicit_bridge(1.5*UP,np.zeros(3),.08,.08,DOWN,UP,bend=.24)
    class Obstacle:
        def envelope_clear(self,a,b,ra,rb,**kwargs):
            # A narrow channel in one section only. Solid and Epic halos fit.
            part = "top" if min(a[2],b[2])>1 else "foot" if max(a[2],b[2])<.5 else "body"
            return part != bad or max(ra,rb) <= .14+(.145 if part=="body" else .135)
    args = Obstacle(),bridge,(DOWN,UP),.012
    assert bp.check_clearance(*args, build_v076_config(epic=True))
    assert not bp.check_clearance(*args, CFG)
    row = {}
    assert not bp.check_clearance(*args, CFG, audit=row)
    assert bad in row["violations"] and row["separate_shaft"]
    for part in ("top","foot","body"):
        assert (row[part+"_gap_mm"] < (.15 if part=="body" else .14)) == (part==bad)


def low_bridge(cfg=None, dz=0.):
    # Both faces are within 0.005 mm of a real layer centre. The 0.59 mm
    # cavity is below the legacy route minimum and admits a single frustum.
    t = np.r_[box(0,0,.505,4,4,1.01), box(0,0,2.1+dz,1,1,1)]
    return generate(t, cfg or replace(CFG,on_plate=True,epic_bridge_candidates=1))


def test_explicit_fallback_and_final_audit():
    _,parts,r = low_bridge()
    a = r["engineering_audit"]
    row, = a["explicit_bridges"]
    assert len(parts)==1 and not a["errors"] and row["host_load_ok"]
    assert row["tip_limit_mm"]==.14 and row["body_limit_mm"]==.15
    assert min(row["top_gap_mm"],row["foot_gap_mm"])>=.14
    assert not row["separate_shaft"] and row["body_gap_mm"]>=.15
    assert max(row["top_diameter_mm"],row["foot_diameter_mm"]) <= .18
    assert min(row["seat_areas_mm2"])>0 and not a["explicit_bridge_clearance_violation_count"]
    json.dumps(r,allow_nan=False)
    _,_,disabled = low_bridge(replace(CFG,on_plate=True,enable_v076_non_epic_explicit_bridge=False))
    assert disabled["island_audit"]["unanchored_count"] == 1


def test_audit_rejects_lost_clearance(monkeypatch):
    original = bp.check_clearance
    def change(*args,**kw):
        ok = original(*args,**kw)
        if kw.get("audit") is not None:
            kw["audit"].update(top_gap_mm=.09,violations=["top"])
            return False
        return ok
    monkeypatch.setattr(bp,"check_clearance",change)
    _,_,r = low_bridge()
    a = r["engineering_audit"]
    assert "explicit_bridge_clearance" in a["errors"]
    assert a["explicit_bridge_clearance_violation_count"] == 1
    assert a["tip_clearance_lt_010_count"] and a["tip_clearance_lt_014_count"]


@pytest.mark.parametrize("failure", ["early","final","always"])
def test_host_load_retry_and_recheck(monkeypatch,failure):
    calls = []
    real = bp.host_supports
    search = bp.first_accepted
    attempts = []
    def attempt(proposals,accept):
        attempts.append(len(proposals))
        return search(proposals,accept)
    def host(length,areas,cap,moment,target,trunk,demand):
        assert trunk>0 and demand>0 and min(areas)>0
        calls.append(cap)
        if failure=="always" or (failure=="final" and len(calls)>1) or (failure=="early" and len(attempts)==1):
            moment = .99
        return real(length,areas,cap,moment,target,trunk,demand)
    monkeypatch.setattr(bp,"host_supports",host)
    monkeypatch.setattr(bp,"first_accepted",attempt)
    _,_,r = low_bridge()
    a = r["engineering_audit"]
    assert len(calls)>=2
    if failure=="always":
        assert "unanchored_islands" in a["errors"] and not a["explicit_bridges"]
        assert a["island_diagnostics"][1]["host_retry_rejects"]["host_load"]
    elif failure=="final":
        assert "explicit_bridge_host_load" in a["errors"]
        assert a["explicit_bridge_host_failure_count"]==1
    else:
        assert not a["errors"] and a["explicit_bridges"][0]["host_load_ok"]
        assert len(attempts)==2 and "host_retry_rejects" in a["island_diagnostics"][1]


def test_seat_failures_reach_island_diagnostics():
    _,_,r = low_bridge(dz=.008)
    row = r["engineering_audit"]["island_diagnostics"][1]
    reasons = row["seat_rejects"]["top_seat"]
    assert reasons["no_plane_overlap"] and sum(reasons.values())==row["bridge_rejects"]["top_seat"]
    assert row["mode"]=="unanchored"


def test_shallow_measure_only_with_real_plane_overlap():
    e,m,_,layer,_,pt,n,face,_ = open_seat(2)
    def measure(cfg, lift):
        bed = p.BuildPlateContext.from_model(0.,lift)
        cone = pt-.008*n,pt+n,.08,.14
        sp = p.NewSupportSpec(tuple(cone[0]),.08,.14,.30,knee_xyz=tuple(cone[1]),
                              base_z=bed.base_z,penetration_mm=.008)
        meta, rejects = {}, {}
        assert not proof.seat_area(e,m,bed,layer,cfg,pt,n,face,cone,birth_z=0.,spec=sp,
            measured=meta,verify_contact=lambda *_: ("VISIBLE",0.,""),rejects=rejects)
        return meta, rejects
    meta, reject = measure(CFG,5.018)
    assert meta["plane_area"]>0 and reject=={"open_or_backface":1}
    assert not measure(CFG,5.009)[0].get("plane_area")
    assert not measure(replace(CFG,enable_v076_shallow_measure=False),5.018)[0]
    assert not measure(build_v075_config(),5.018)[0]


def test_strict_normals_protection_and_failure_details(monkeypatch):
    t = box(0,0,.5,2,2,1)
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    m = p.classify_surfaces(t,t,engine=e,stack=e.analyze_layer_stack(.06,.08),adjacency=True,precise=True)
    pt,n = np.array([.01,-.01,0.]), DOWN
    face = e.ray_hit_face(pt+.01*n,-n,t_min=.0001,max_dist=.02)[1]
    other, = [i for i in range(len(t)) if i!=face and e.tri_normals[i,2]<-.9]
    bed = p.BuildPlateContext.from_model(0.,5.018)
    cone = pt-.008*n,pt+n,.08,.12
    sp = p.NewSupportSpec(tuple(cone[0]),.08,.12,.30,knee_xyz=tuple(cone[1]),
                          base_z=bed.base_z,penetration_mm=.008)
    def seat(cfg, surfaces=m, root=face):
        reasons = {}
        a = proof.seat_area(e,surfaces,bed,.03,cfg,pt,n,root,cone,birth_z=0.,
                            measured={},spec=sp,rejects=reasons)
        return a,reasons
    assert seat(CFG)[0]>0 and seat(CFG,root=None)[1]=={"face_miss":1}
    old = e.tri_normals[other].copy()
    e.tri_normals[other] = [1.,0.,0.]
    assert seat(CFG)[1]=={"normal_dot":1}
    e.tri_normals[other] = old
    labels, reasons = m.labels.copy(),m.protection_reason.copy()
    labels[other],reasons[other] = "PROTECTED","OCCLUDED"
    protected = SimpleNamespace(**{**vars(m),"labels":labels,"protection_reason":reasons})
    assert seat(CFG,protected)[1]=={"protected_face":1}
    epic = build_v076_config(epic=True)
    full = seat(epic)[0]
    clipped = seat(epic,protected)[0]
    assert 0 < clipped < full
    reasons[other] = "USER_ROI"
    assert seat(epic,protected)[1]=={"protected_face":1}
    monkeypatch.setattr(proof,"_downward_chain",lambda *_:False)
    assert seat(CFG)[1]=={"downward_chain":1}
    monkeypatch.setattr(proof,"_connected",lambda *_:set())
    assert seat(CFG)[1]=={"disconnected_patch":1}


def route_fixture(monkeypatch, accept, cfg=CFG, **kwargs):
    monkeypatch.setattr(p,"_segment_clear_in_volume",lambda *a,**k:True)
    monkeypatch.setattr(p,"_column_clear_in_volume",lambda *a,**k:True)
    monkeypatch.setattr(p,"cone_clear",lambda *a,**k:True)
    monkeypatch.setattr(p,"_checked_path",lambda engine,sp,*a,**k:accept(sp))
    return p._route_one_elbow(None,{},UP*7,DOWN,0.,1.1,.3,np.zeros(2),
                              cfg=cfg,wide_search=True,tip_mode="selective_dogleg",
                              penetration=.008,tip_upper_radius=.20,**kwargs)


def test_full_path_failure_triggers_fan_and_tight_knee(monkeypatch):
    def tight(sp):
        if not sp.standoff_xyz:
            return False
        arm = np.subtract(sp.standoff_xyz,sp.contact_xyz)
        return (np.linalg.norm(arm[:2])>.01 and
                math.isclose(np.linalg.norm(sp.knee_xyz[:2]),.45))
    for cfg in (build_v075_config(), replace(CFG,enable_v076_search_expansion=False)):
        assert route_fixture(monkeypatch,tight,cfg,tip_radius=.08)[0] is None
    knee,_,bend = route_fixture(monkeypatch,tight,tip_radius=.08)
    assert bend and math.isclose(np.linalg.norm(knee[:2]),.45)
    delta = np.subtract(bend,UP*7.008)
    assert np.linalg.norm(delta)+.08 >= CFG.tip_min_length_mm-1e-6
    assert math.degrees(math.acos(delta@DOWN/np.linalg.norm(delta))) <= 10.0001
    assert len(list(p._rescue_axes(DOWN,.08,.008,CFG))) > len(
        list(p._rescue_axes(DOWN,.08,.008,build_v075_config())))


@pytest.mark.parametrize("block_native", [False, True])
def test_native_heavy_seat_and_controlled_small_relay_fallback(monkeypatch, block_native):
    # Keep the v075 regression fixture unchanged. Control both strong search
    # paths explicitly so improved primary routing cannot mask relay coverage.
    real = p.seat_area
    def controlled(*args, **kw):
        native = kw.get("birth_z") is not None and kw.get("spec") is not None
        if kw.get("strong") and (kw.get("relay_anchor") or (block_native and native)):
            return 0.
        return real(*args, **kw)
    monkeypatch.setattr(p,"seat_area",controlled)
    t = box(0,0,0,4,3,1.5) @ Rotation.from_euler("x",25,degrees=True).as_matrix().T
    _,_,r = generate(t,build_v076_config(epic=True))
    a = r["engineering_audit"]
    assert not a["errors"] and not a["policy_violations"] and not a["short_rescue_tips"]
    branch, = a["branch_diagnostics"]
    if block_native:
        assert branch["attempts_by_grade"]["strong"]>0 and len(branch["relays"])==2
        for pin in branch["relays"]:
            assert pin["certified"] and pin["grade"]=="small" and pin["after"]>pin["before"]
            assert 0<pin["area_mm2"]<math.pi*(pin["diameter"]/2)**2
    else:
        assert not branch.get("relays")
        assert any(x["role"]=="island" and x["diameter"]==.30 and x["area_mm2"]>0
                   for x in a["epic_certified_contacts"])


@pytest.mark.parametrize("enabled,rescue,radius,ok", [
    (False,True,.08,False),(True,False,.08,False),(True,True,.09,False),(True,True,.08,True)])
def test_short_tip_is_opt_in_for_small_rescue_only(monkeypatch,enabled,rescue,radius,ok):
    cfg = replace(CFG,experimental_short_rescue_tip=enabled,enable_v076_search_expansion=False)
    result = route_fixture(monkeypatch,lambda sp:math.isclose(p.SupportPath.resolve(sp).length,.55),
                           cfg,tip_radius=radius,rescue=rescue,exit_axes=[DOWN])
    assert (result[0] is not None)==ok


def test_experimental_writer_length_audited(monkeypatch):
    real = p._checked_path
    def only_short(engine,sp,*args,**kwargs):
        return math.isclose(p.SupportPath.resolve(sp).length,.55) and real(engine,sp,*args,**kwargs)
    monkeypatch.setattr(p,"_checked_path",only_short)
    t = box(0,0,.2,.45,.45,.4)
    cfg = replace(CFG,experimental_short_rescue_tip=True,enable_v076_search_expansion=False)
    pins,_,r = p.generate_deterministic_supports(t,1.-5.018,raw_triangles=t,config=cfg)
    a = r["engineering_audit"]
    row, = a["short_rescue_tips"]
    assert row["permitted"] and row["diameter_mm"]<=.16
    assert row["length_mm"]==pytest.approx(.55)==p.SupportPath.resolve(pins[0]).length
    assert "short_rescue_tip" in a["warnings"] and not a["errors"]


def test_single_after_failed_pair_is_atomic(monkeypatch):
    t = np.r_[box(0,0,.2,.44,.50,.4),box(-.465,0,.202,.24,.27,.4)]
    cfg = replace(CFG,enable_v076_search_expansion=False,visible_depth_override=.008)
    monkeypatch.setattr(p.local_repair,"plan_pair",lambda *a:None)
    def run(config):
        return p.generate_deterministic_supports(t,1.-5.015,raw_triangles=t,config=config)
    baseline,braces,_ = run(replace(cfg,enable_v076_single_pin_repair=False))
    pins,_,r = run(cfg)
    a = r["engineering_audit"]
    assert not a["errors"] and a["repaired_single_pins"]==[1] and not a["repaired_birth_pairs"]
    assert len(pins)==2 and baseline==pins[:1]
    row = a["island_diagnostics"][1]
    assert row["repair"]=="single" and row["mode"]=="plate" and row["route"]!="blocked_skipped"
    assert 0<row["early_bearing_area"]<=row["mature_bearing_area"]
    assert any(x["island_id"]==1 and x["rescue_depth_limit"]==.008 for x in a["shallow_birth_rescues"])
    monkeypatch.setattr(p.local_repair,"connected_birth",lambda *a:False)
    after,parts,r = run(cfg)
    assert (after,parts)==(baseline,braces) and r["island_audit"]["unanchored_count"]==1
    assert not r["engineering_audit"]["repaired_single_pins"]


def test_walk_rejects_foreign_or_protected_faces():
    tris = box(0,0,.5,2,2,1)
    e = p.TriangleSoupEngine(tris)
    faces = np.where(e.tri_normals[:,2]<-.9)[0]
    pt,q = (tris[i].mean(0)*.1 for i in faces)
    pin = p.SupportCandidate(pt,DOWN,"island")
    surface = SimpleNamespace(shell_id=np.zeros(len(tris)),closed_faces=np.ones(len(tris),bool),
                              labels=np.full(len(tris),"VISIBLE",dtype=object))
    def connected():
        return p.local_repair.connected_birth(e,surface,pin,q,DOWN,
                                              lambda x,n:faces[0] if x is pt else faces[1])
    assert connected()
    surface.shell_id[faces[1]] = 1
    assert not connected()
    surface.shell_id[faces[1]] = 0
    surface.labels[faces[1]] = "PROTECTED"
    assert not connected()
