"""DEC-001 regression checks using synthetic solids only."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import pipeline as p, relay
from mini_support.generator.config import V074Config, V075Config, build_v074_config, build_v075_config
from mini_support.generator.coverage_audit import FrontAudit
from mini_support.generator.mesh_ops import ComponentSliceInfo
from test_generator import _box_tris as box
from test_generator_v073 import pointed_tooth
from test_generator_v074 import generate

CFG = build_v075_config()
DOWN = np.array([0.,0.,-1.])
BASE = ComponentSliceInfo(0,1,0.,1.,(0.,0.),(-.5,-.5,.5,.5),(),True)


def test_preset_inheritance_and_freeze():
    old = build_v074_config()
    assert isinstance(CFG, (V075Config,)) and isinstance(CFG,V074Config)
    assert hashlib.sha256(json.dumps(asdict(old),sort_keys=True).encode()).hexdigest() == (
        "64569ee444188010dacb3aa3119782578aa8667f211095a8c18169f985529900")
    for k,v in asdict(old).items():
        assert getattr(CFG,k) == ("0.7.5" if k=="generator_version" else v)
    assert (CFG.epic_bridge_gap_mm, CFG.epic_foot_clearance_mm,
            CFG.visible_min_root_clearance_mm) == (.08,.16,.28)
    with pytest.raises(ValueError):
        build_v075_config(mode="B")
    solid = box(0,0,0,2,2,2)
    pins,braces,r = generate(solid,old)
    new,parts,report = generate(solid,CFG)
    assert (pins,braces)==(new,parts)
    assert "branch_diagnostics" not in r["engineering_audit"]
    assert all(not d["relay_attempts"] for d in report["engineering_audit"]["branch_diagnostics"])


def test_rescue_search_and_area_accounting():
    assert relay.rescue_sizes(.18,True)==(.16,.15)
    assert relay.rescue_sizes(.15,True)==(.15,)
    assert relay.rescue_sizes(.16,False)==(.16,.14)
    assert relay.rescue_depths(None)==(.008,.006)
    assert relay.rescue_depths(.007)==(.006,)
    assert not relay.rescue_depths(.005)
    pin = p.SupportCandidate(np.zeros(3),DOWN,"island",tip_diam=.16,
                             knee_xyz=(0.,0.,-1.),rescue_depth_limit=.006)
    assert p.effective_contact_area(pin)==pytest.approx(math.pi*.08**2)
    relay.set_areas(pin,.000668,.017537,.03)
    assert p.effective_contact_area(pin,.03)==.000668
    assert p.effective_contact_area(pin,.15)==.017537
    assert p._load_margins(BASE,[pin],CFG)[0]==pytest.approx(.000668/.04)
    assert p._load_margins(replace(BASE,z=.2),[pin],CFG)[0]==pytest.approx(.017537/.04)
    assert relay.weak(pin)


@pytest.mark.parametrize("dz,margin,count,expected",[
    (.06,.09,2,False),(.06,.09,3,True),(.03,.09,6,True),
    (.06,.19,4,False),(.06,.19,5,True),(.06,.39,5,False)])
def test_physical_runs(dz,margin,count,expected):
    pin = p.SupportCandidate(np.zeros(3),DOWN,"island")
    rows = [((i,1),BASE,[pin],margin,None) for i in range(count)]
    branch = {r[0]:(0,1) for r in rows}
    targets,stats = relay.risky_runs(rows,branch,dz,CFG)
    assert bool(targets)==expected
    assert len(stats)==1
    if margin==.39:
        pin.rescue_depth_limit=.006
        assert relay.risky_runs(rows,branch,dz,CFG)[0]
        pin.rescue_depth_limit=None
        pin.point[0]=1.5
        assert relay.risky_runs(rows,branch,dz,CFG)[0]
        pin.plate_area=10.
        assert not relay.risky_runs(rows,branch,dz,CFG)[0]


def test_disconnected_runs_do_not_accumulate():
    pin = p.SupportCandidate(np.zeros(3),DOWN,"island",bridge=True)
    seq = [(0,1),(1,1),(3,1),(4,1)]
    rows = [(k,BASE,[pin],.01,None) for k in seq]
    assert not relay.risky_runs(rows,dict.fromkeys(seq,seq[0]),.06,CFG)[0]
    rows = [((i,1),BASE,[pin],.01,None) for i in range(4)]
    assert not relay.risky_runs(rows,{k:(k[0]//2,1) for k,*_ in rows},.06,CFG)[0]


def test_retroactive_split_recomputes_sibling_and_merge():
    root,a,b,end = (0,1),(1,1),(1,2),(2,1)
    child = replace(BASE,parent_keys=(root,),layer_idx=1)
    comps = {root:BASE,a:child,b:replace(child,label_id=2,area_mm2=3.),
             end:replace(child,parent_keys=(a,b),layer_idx=2)}
    updates = {"children":relay.build_children(comps)}
    by_key = {}
    pin = p.SupportCandidate(np.zeros(3),DOWN,"stability",comp_key=root)
    stream = p._load_layers(comps,by_key,CFG,updates=updates)
    next(stream)
    _,_,here,shares = next(stream)
    updates["add"](pin)
    assert shares[id(pin)]==.25 and here[id(pin)] is pin
    _,_,sibling,weights = next(stream)
    assert weights[id(pin)]==.75 and sibling[id(pin)] is pin
    _,_,merged,weights = next(stream)
    assert list(merged.values())==[pin] and weights=={}
    assert by_key=={root:[pin]}
    assert list(p._load_layers(comps,by_key,CFG))[-1][2]==merged


def test_spacing_distinguishes_sibling_and_disconnected_skin(monkeypatch):
    comp = {(0,1):BASE,(0,2):replace(BASE,label_id=2)}
    audit = FrontAudit(None,None,comp,None,1.9)
    pin = p.SupportCandidate(np.array([.6,0.,0.]),DOWN,"island",comp_key=(0,2))
    monkeypatch.setattr(audit,"_continuous",lambda *a:True)
    assert not audit.same_skin_near(np.zeros(3),DOWN,(0,1),[pin],.95)
    pin.comp_key=(0,1)
    assert audit.same_skin_near(np.zeros(3),DOWN,(0,1),[pin],.95)
    monkeypatch.setattr(audit,"_continuous",lambda *a:False)
    assert not audit.same_skin_near(np.zeros(3),DOWN,(0,1),[pin],.95)
    assert CFG.lip_trials>1


def test_epic_relay_proof_and_front_ledger():
    t = box(0,0,0,4,3,1.5) @ Rotation.from_euler("x",25,degrees=True).as_matrix().T
    _,_,r = generate(t,build_v075_config(epic=True))
    e = r["engineering_audit"]
    assert not e["errors"] and not e["policy_violations"]
    contacts = [c for branch in e["branch_diagnostics"] for c in branch.get("relays",[])]
    assert contacts and len(contacts)<=CFG.relay_budget
    for c in contacts:
        assert c["certified"] and .22<=c["diameter"]<=.28
        assert c["component"][0]<=c["target"][0] and c["after"]>c["before"]
        assert any(d["xyz"]==c["xyz"] and d["pieces"]==0 for d in e["epic_certified_contacts"])
    f=e["front_coverage"]
    assert len(f["samples"])==f["sample_count"]>0
    assert sum(not row["covered"] for row in f["samples"])==f["uncovered_count"]
    assert len(e["island_diagnostics"])==r["island_audit"]["total_islands"]
    json.dumps(r,allow_nan=False)


def test_epic_plate_and_bridge():
    t=np.r_[box(0,0,.5,4,4,1),box(0,0,2.1,1,1,1)]
    _,_,r=generate(t,build_v075_config(on_plate=True,epic=True))
    e=r["engineering_audit"]
    assert not e["errors"]
    assert r["island_audit"]["anchored_direct_to_plate"]==1
    assert e["min_epic_bridge_clearance_mm"]>=.08
    assert e["island_diagnostics"][1]["bridge_rejects"]


def test_apex_and_joint_repair_rollback(monkeypatch):
    _,_,r=generate(pointed_tooth(.56,.6,.02),CFG)
    assert r["engineering_audit"]["apex_contacts"]
    t=np.r_[box(0,0,.2,.44,.50,.4),box(-.46,0,.202,.20,.22,.4)]
    def run(cfg):
        return p.generate_deterministic_supports(t,1.-5.015,raw_triangles=t,config=cfg)
    pins,parts,_=run(replace(CFG,repair_birth_pairs=False))
    final,_,r=run(CFG)
    assert len(final)==2 and r["engineering_audit"]["repaired_birth_pairs"]==[[1,0]]
    monkeypatch.setattr(p.local_repair,"plan_pair",lambda *a:None)
    same,braces,r=run(CFG)
    assert (pins,parts)==(same,braces)
    assert r["island_audit"]["unanchored_count"]==1


def test_cli_manual_and_inversion_opt_in(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    src=tmp_path/"plate.stl"
    write_stl_triangles(src,box(0,0,3,4,4,2))
    args=["auto","--in",str(src),"--out-dir",str(tmp_path),"--v075-mode","A","--on-plate"]
    monkeypatch.setattr(sys,"argv",args)
    cli.main()
    report,=tmp_path.glob("*_v075A_plate.report.json")
    result=json.loads(report.read_bytes())
    assert result["support_report"]["generator_version"]=="0.7.5"
    assert result["v075_mode"]=="A" and "v074_mode" not in result
    assert result["inverted_recommendations"] and not result["orientation"]["allow_invert"]
    assert result["orientation"]["chosen_rx_ry"]==[0,0]
    res=cli.process_one_stl(src,tmp_path/"manual.chitubox",v075_mode="A",
                            on_plate=True,rx_deg=180.,ry_deg=0.)
    assert res["orientation"]["chosen_rx_ry"]==[180.,0.]
    res=cli.process_one_stl(src,tmp_path/"invert.chitubox",v075_mode="A",
                            on_plate=True,allow_invert=True)
    assert res["orientation"]["allow_invert"]
    with pytest.raises(ValueError):
        cli.process_one_stl(src,tmp_path/"bad.chitubox",v075_mode="A",v074_mode="A")



@pytest.mark.parametrize("reason", ["extreme", "weak_birth"])
def test_steep_flank_only_reduces_spacing_at_single_weak_pin(reason):
    seed = p.SupportCandidate(np.zeros(3),DOWN,"island",rescue_depth_limit=.006)
    other = replace(seed,rescue_depth_limit=None)
    assert relay.expanded_flank(reason)
    assert relay.relay_spacing(reason,{0:seed})==.45
    assert relay.relay_spacing(reason,{0:other})==.65
    assert relay.relay_spacing(reason,{0:seed,1:other})==.65
    for ordinary in ("deficit","cantilever","epic_growth"):
        assert not relay.expanded_flank(ordinary)
        assert relay.relay_spacing(ordinary,{0:seed})==.65
    # The .45 mm density threshold never exempts the actual disk/root gap.
    seed.tip_diam=.16
    assert p._root_gap(np.array([.45,0.,0.]),.20,seed)<CFG.visible_min_root_clearance_mm


def test_oblique_grade_is_exclusive_to_v075_epic_022_relay():
    from mini_support.generator.contact_proof import strong_min_nz
    epic=build_v075_config(epic=True)
    assert strong_min_nz(epic,.11,True)==.58
    for cfg,radius,flag in ((CFG,.11,True),(epic,.11,False),(epic,.12,True),
                            (build_v074_config(epic=True),.11,True)):
        assert strong_min_nz(cfg,radius,flag)==.70
    assert relay.epic_grades(-.58,.66,.22,True)==((.22,),(.18,.16))
    assert relay.epic_grades(-.56,.88,.22,True)==((),(.18,.16))
    assert relay.epic_grades(-.65,.64,.18,True)==((),(.18,.16))
    assert relay.epic_grades(-.90,.88,.16,False)==((),(.16,))
    assert relay.epic_grades(-.90,.88,.15,False)==((),())


def test_small_certified_combination_survives_failed_strong_search(monkeypatch):
    old=p.seat_area
    def only_small(*args,**kw):
        if kw.get("relay_anchor") and kw["strong"]:
            return 0.
        return old(*args,**kw)
    monkeypatch.setattr(p,"seat_area",only_small)
    t=box(0,0,0,4,3,1.5) @ Rotation.from_euler("x",25,degrees=True).as_matrix().T
    _,_,r=generate(t,build_v075_config(epic=True))
    audit=r["engineering_audit"]
    assert not audit["errors"] and not audit["policy_violations"]
    branch,=audit["branch_diagnostics"]
    assert branch["attempts_by_grade"]["strong"]>0
    assert len(branch["relays"])==2
    for pin in branch["relays"]:
        assert pin["grade"]=="small" and pin["certified"]
        assert pin["diameter"] in (.16,.18) and pin["after"]>pin["before"]
        assert pin["area_mm2"]<math.pi*(pin["diameter"]/2)**2


def test_provisional_birth_credit_never_uses_whole_disk():
    pin=p.SupportCandidate(np.zeros(3),DOWN,"island",tip_diam=.16,rescue_depth_limit=.008)
    missing={"projected":.01}
    tiny=dict(missing,plane_area=.00003)
    relay.credit_weak_seat(pin,missing,.03)
    assert p.effective_contact_area(pin)==0.
    assert p.effective_contact_area(pin,1.)==.00015
    relay.credit_weak_seat(pin,tiny,.03)
    assert p.effective_contact_area(pin)==.00003
    relay.credit_weak_seat(pin,dict(missing,plane_area=.01),.03)
    assert p.effective_contact_area(pin)==.00005 and relay.weak(pin)


def test_unsealed_birth_is_not_a_certificate_and_requires_printed_overlap():
    from mini_support.generator.contact_proof import seat_area
    from test_v074_hardnuts import open_seat
    engine,surfaces,_,layer,old,pt,n,face,_=open_seat(2)
    cfg=build_v075_config(epic=True)
    def measure(config,lift=5.018,protected=False,depth=.008):
        bed=p.BuildPlateContext.from_model(0.,lift)
        cone=pt-depth*n,pt+n,.08,.14
        sp=p.NewSupportSpec(tuple(cone[0]),.08,.14,.30,knee_xyz=tuple(cone[1]),
                            base_z=bed.base_z,penetration_mm=depth)
        meta={}
        label=("PROTECTED",0.,"USER_ROI") if protected else ("VISIBLE",0.,"")
        assert not seat_area(engine,surfaces,bed,layer,config,pt,n,face,cone,
                             birth_z=0.,spec=sp,measured=meta,verify_contact=lambda *a:label)
        return meta
    weak=measure(cfg)
    assert weak["open_patch"] and weak["plane_area"]>0
    assert not measure(cfg,lift=5.009).get("plane_area")
    assert not measure(cfg,protected=True)
    assert not measure(old)
    assert not measure(cfg,depth=.012)
    assert not measure(replace(cfg,protected_regions=((-1.,-1.,-.1,1.,1.,.1),))).get("plane_area")


def test_oblique_epic_relay_never_bypasses_thickness_or_relief(monkeypatch):
    from mini_support.generator.contact_proof import seat_area
    from test_v074_hardnuts import open_seat
    engine,surfaces,bed,layer,_,pt,n,face,_=open_seat(1)
    config=build_v075_config(epic=True)
    cone=pt-.024*n,pt+n,.11,.14
    def proof():
        return seat_area(engine,surfaces,bed,layer,config,pt,n,face,cone,
                         strong=True,relay_anchor=True,verify_contact=lambda *a:("VISIBLE",0.,""))
    assert proof()>0
    monkeypatch.setattr(engine,"effective_thickness",lambda *a:.659)
    assert proof()==0
    monkeypatch.setattr(engine,"effective_thickness",lambda *a:.70)
    monkeypatch.setattr(engine,"thin_edge_class",lambda *a:"sheet")
    assert proof()==0
