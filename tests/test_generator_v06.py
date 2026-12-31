"""DEC-001 regression cases use only small synthetic meshes."""
from dataclasses import replace
import json
import math
import numpy as np
import pytest

from mini_support.formats.chitubox import read_records
from mini_support.formats.chitubox_writer import (
    NewSupportSpec, SupportPath, write_chitubox_from_triangles, export_chitubox_to_stl,
)
from mini_support.generator import pipeline as pipe
from mini_support.generator.config import THIN_CONFIG, STANDARD_CONFIG
from mini_support.generator.mesh_ops import TriangleSoupEngine
from mini_support.generator.surface_classifier import classify_surfaces
from test_generator import _box_tris as box


@pytest.mark.parametrize("cfg,target,minimum,upper", [
    (THIN_CONFIG,1.6,.85,.82), (STANDARD_CONFIG,1.8,.95,.90)])
def test_direct_geometry(cfg,target,minimum,upper):
    specs,_,report = pipe.generate_deterministic_supports(box(0,0,10,3,3,5),0,config=cfg)
    assert cfg.tip_mode == "selective_dogleg"
    assert cfg.tip_min_length_mm == minimum
    assert specs and all(sp.tip_upper_radius == upper/2 for sp in specs)
    assert SupportPath.resolve(specs[0]).length == pytest.approx(target)
    audit = report["engineering_audit"]
    assert audit["overlong_tip_count"] == audit["visible_heavy_anchor_count"] == 0
    assert audit["max_sub1_length_mm"] <= 2.2
    assert audit["status"] == "PASS"


def test_heavy_and_coaxial_binary_and_stl(tmp_path):
    sp = NewSupportSpec((0,0,18),.18,.43,.525,base_z=0,knee_xyz=(3,0,2))
    bend = replace(sp,standoff_xyz=(0,0,16.5),standoff_radius=.38)
    path = tmp_path/"paths.chitubox"
    write_chitubox_from_triangles(path,box(0,0,19,4,4,2),"paths",[sp,bend])
    records = read_records(path)[1]
    assert [r.sub for r in records] == [1,3,9,3,4,6,6]*2
    for i in (0,7):
        a,b = records[i:i+2]
        assert a.geo_bytes == b.geo_bytes == 2160
        assert a.param_a < a.param_b == b.param_a <= b.param_b
        assert math.dist((a.x,a.y,a.top_z),(a.x2,a.y2,a.bot_z)) <= 2.2
    assert export_chitubox_to_stl(path,tmp_path/"paths.stl")["triangles"] > 240
    for invalid in [replace(bend,standoff_radius=.18),replace(bend,standoff_radius=.44),
                    replace(bend,standoff_xyz=(0,0,15.85)),replace(sp,pillar_radius=.4)]:
        with pytest.raises(ValueError):
            SupportPath.resolve(invalid)


def test_pose_and_terminal():
    raw = np.r_[box(-3,0,2,3,3,4),box(3,0,2,3,3,4),box(0,0,9,3,3,5),
                box(8,0,9,7,7,.6)]
    posed = raw @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
    result = classify_surfaces(posed,raw)
    assert set(result.labels[[0,1,12,13]]) == {"SOLE"}
    assert result.labels[24] == "MATING"
    assert result.inset(24,np.array([6.5,0,0])*-1) == pytest.approx(1.5)
    assert result.labels[36] != "MATING"
    assert np.all((result.confidence>=0)&(result.confidence<=1))
    assert classify_surfaces(raw).labels[0] == "SOLE"


@pytest.mark.parametrize("gap,expected",[(.2,"PROTECTED"),(1.6,"HIDDEN")])
def test_occlusion(gap,expected):
    t = np.r_[box(0,0,1,30,30,2),box(0,0,2+gap+.25,1,1,.5)]
    assert classify_surfaces(t).labels[12] == expected


def test_bulk_and_unknown_voxels():
    thick = TriangleSoupEngine(box(0,0,5,4,4,4))
    thin = TriangleSoupEngine(box(0,0,3.2,4,4,.4))
    pt,n = np.array([0.,0.,3.]),np.array([0.,0.,-1.])
    assert thick.backed_relief(pt,n)
    assert not thin.backed_relief(pt,n)
    stack = thick.analyze_layer_stack()
    stack["solid_3d"][:] = False
    assert pipe._voxel_thickness_estimate(np.array([pt]),stack).tolist() == [None]
    assert len(pipe._downsample_downward_candidates(thick,-.7,.35)[0]) > 10


def test_off_axis_obstacles():
    a,b = np.array([0.,0.,10.]),np.array([0.,0.,8.])
    e = TriangleSoupEngine(box(.19,.19,8.5,.025,.025,.025))
    assert e.envelope_clear(a,b,.08,.1)
    assert not e.envelope_clear(a,b,.08,.42)
    assert not e.envelope_clear(b,b,.65,.65,sphere=True)


def test_obstructed_terminal_and_rollback(monkeypatch):
    tris = np.r_[box(0,0,5,5,5,2),box(0,0,12,3,3,5)]
    original = pipe._path_clear
    def check(engine,sp,normal):
        if sp.tip_radius > .15 and sp.contact_xyz[2] < 6:
            return False
        return original(engine,sp,normal)
    monkeypatch.setattr(pipe,"_path_clear",check)
    specs,_,report = pipe.generate_deterministic_supports(tris,0,tier="Thin")
    audit = report["engineering_audit"]
    json.dumps(report)
    assert audit["upgrade_rollbacks"] > 0
    assert all(s.tip_radius <= .15 for s in specs if s.contact_xyz[2]<6)
    wrist = [s for s in specs if 9.5<=s.contact_xyz[2]<10.5]
    assert len(wrist)>=3 and all(s.penetration_mm == .04 for s in wrist)
    assert audit["birth_windows"][-1]["quadrants"]>=3
    assert all(math.hypot(*s.knee_xyz[:2])>2.5 for s in wrist)
    assert audit["status"]=="REVIEW"


@pytest.mark.parametrize("depth",[.020,.030])
def test_visible_override_and_switches(depth):
    cfg = replace(THIN_CONFIG,enable_surface_classification=False,enable_birth_ring=False,
                  enable_thin_edge_relief_filter=False,enable_sole_budget=False,
                  enable_rigid_short_tip=False)
    specs,_,report = pipe.generate_deterministic_supports(
        box(0,0,10,3,3,4),0,config=cfg,visible_depth_override=depth)
    assert specs and all(s.penetration_mm == depth and s.tip_radius<.18 for s in specs)
    audit = report["engineering_audit"]
    assert not audit["birth_windows"] and not audit["sole_support_count"]
    assert audit["max_sub1_length_mm"]<=2.2


def test_soft_budget_and_brace_margin():
    tris = np.r_[box(-4,0,15,5,5,4),box(4,0,15,5,5,4)]
    specs,braces,report = pipe.generate_deterministic_supports(
        tris,0,config=replace(THIN_CONFIG,area_capacity_k=.001),visible_depth_override=.02)
    audit = report["engineering_audit"]
    assert 16<=audit["sole_support_count"]<=22
    assert all(s.penetration_mm == .045 for s in specs)
    assert braces and max(max(b.p1[2],b.p2[2]) for b in braces)<=13-4.8+1e-6
    assert not report["truss_audit"]["xy_edge_crossings"]
    assert not report["truss_audit"]["pillar_interferences"]


def test_weight_and_failed_audit(monkeypatch):
    c = pipe.SupportCandidate(np.array([0.,0.,10.]),np.array([0.,0.,-1.]),"island")
    short = replace(c,knee_xyz=(0,0,8))
    long = replace(c,knee_xyz=(0,0,2))
    sloped = replace(c,knee_xyz=(6,0,2))
    assert 0 == pipe._capacity_weight(c) < pipe._capacity_weight(sloped)
    assert pipe._capacity_weight(sloped)<pipe._capacity_weight(long)<pipe._capacity_weight(short)
    monkeypatch.setattr(pipe,"_route_one_elbow",lambda *a,**kw:(None,"blocked_skipped",None))
    _,_,r = pipe.generate_deterministic_supports(box(0,0,10,3,3,3),0)
    assert r["engineering_audit"]["status"]=="FAIL"


def test_cli_dual_export(tmp_path,monkeypatch):
    import sys
    from pathlib import Path
    from mini_support.formats.stl import write_stl_triangles
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl
    import generate_supports
    src = tmp_path/"rod.stl"
    write_stl_triangles(src,box(0,0,12,1,1,8))
    for depth in ("0.020","0.030"):
        monkeypatch.setattr(sys,"argv",["auto","--in",str(src),"--out-dir",str(tmp_path),
                                       "--rx","0","--ry","0","--visible-depth",depth])
        auto_support_stl.main()
        summary = next(tmp_path.glob(f"batch*_v{depth}_summary.json"))
        job = json.loads(summary.read_text(encoding="utf8"))[0]
        assert job["exported"] and Path(job["out_stl"]).is_file()
        assert job["support_report"]["engineering_audit"]["visible_depth_override"] == float(depth)
    out = tmp_path/"again.chitubox"
    report = tmp_path/"again.json"
    monkeypatch.setattr(sys,"argv",["generate","--in",job["out"],"--out",str(out),
                                   "--raw-stl",str(src),"--visible-depth","0.020",
                                   "--report-json",str(report)])
    generate_supports.main()
    assert out.is_file() and out.with_suffix(".stl").is_file()
    assert json.loads(report.read_text(encoding="utf8"))["report"]["tip_mode"]=="selective_dogleg"
