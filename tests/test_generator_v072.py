"""DEC-001 B. Full project checks live in scripts/replay_v072.py."""
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import json
import math
import sys

import numpy as np
import pytest

from mini_support.generator import adaptive, pipeline as p
from mini_support.generator.config import (build_v061_config, build_v070_config,
                                           build_v071_config, build_v072_config)
from mini_support.formats.chitubox import read_records
from mini_support.formats.chitubox_writer import (NewSupportSpec, SupportPath,
                                                  write_chitubox_from_triangles)
from mini_support.formats.stl import write_stl_triangles
from test_generator import _box_tris as box


B = build_v072_config()
OLD = build_v071_config()


def pin(**kw):
    return replace(p.SupportCandidate(np.zeros(3), np.array([0.,0.,-1.]),
                                      "stability", 1.2, tip_diam=.16), **kw)


def test_independent_config():
    assert B.generator_version == "0.7.2"
    assert B.enable_branch_reinforcement and B.enable_exposed_overhangs
    assert (B.exposed_overhang_cover_mm, B.exposed_overhang_nz, B.load_flank_cover_mm) == (2.,-.70,1.95)
    for cfg in (build_v061_config(), build_v070_config(), OLD):
        assert not cfg.enable_branch_reinforcement and not cfg.enable_exposed_overhangs
    assert replace(B, generator_version=OLD.generator_version, enable_branch_reinforcement=False,
                   enable_exposed_overhangs=False) == OLD
    with pytest.raises(ValueError):
        build_v072_config(variant="A")


def test_critical_and_structural_policies_are_distinct():
    load = pin(load_critical=True)
    assert adaptive.policy(load, B) == (.24,.024,.040)
    assert adaptive.policy(load, OLD) == (.24,.018,.032)
    for role in ("island","birth_ring"):
        c = pin(critical_birth=True,role=role)
        assert adaptive.policy(c, B) == adaptive.policy(c, OLD)
    assert p._limit_tip(load,.42,B) == .24
    assert p._depth(load,B) == .024
    assert p._depth(pin(),B) == .012
    cfg = p._contact_cfg(load,B)
    assert cfg.tip_target_length_mm == cfg.tip_min_length_mm == 1.6
    assert cfg.visible_max_cap_depth_mm == .040
    assert B.visible_max_cap_depth_mm == .028 and B.tip_target_length_mm == 1.9
    assert not p._cap_ok([0,0,0],[.3,0,-1.6],.12,.024,load.normal,cfg)
    assert p._cap_ok([0,0,0],[0,0,-1.6],.12,.024,load.normal,cfg)


@pytest.mark.parametrize("segmented",[False,True])
def test_actual_structural_geometry(tmp_path,segmented):
    from replay_checks import matches_records
    c = pin(load_critical=True,tip_diam=.24)
    upper = p._upper_radius(c,B,segmented)
    bend = (0.,0.,3.48) if segmented else None
    knee = (.5,0.,2.) if segmented else (0.,0.,3.4)
    spec = NewSupportSpec((0.,0.,5.),.12,upper,.45,knee_xyz=knee,base_z=0.,
                          standoff_xyz=bend,standoff_radius=p._neck(.12,upper,True) if bend else None,
                          penetration_mm=p._depth(c,B),max_sub1_length_mm=p._contact_cfg(c,B).tip_max_length_mm)
    assert p._neck(.12,.38) == .32
    assert SupportPath.resolve(spec).neck == .38
    path = tmp_path/"test.chitubox"
    write_chitubox_from_triangles(path, box(0,0,6,5,5,2), "test.stl", [spec])
    _, records = read_records(path)
    assert matches_records(path.read_bytes(), [spec], [], 0.)
    assert not matches_records(path.read_bytes(), [replace(spec,tip_radius=.11)], [], 0.)
    tip, = [r for r in records if r.sub == 1]
    assert 2*tip.param_b == pytest.approx(.76)
    assert 2*tip.param_a == pytest.approx(.24)
    assert math.dist((tip.x,tip.y,tip.top_z),(tip.x2,tip.y2,tip.bot_z)) == pytest.approx(1.60)


class Disk:
    tri_normals = np.array([[0.,0.,-1.]])

    def __init__(self, missed=(), height=.035):
        self.calls = []
        self.missed = missed
        self.height = height

    def ray_hit_face(self, q, direction, **kwargs):
        self.calls.append(np.linalg.norm(q[:2]))
        return None if len(self.calls) in self.missed else (.15+self.height,0)


def test_disk_boundaries():
    disk = Disk([13,15,23])
    assert adaptive.load_site(disk,pin(),B)
    assert np.allclose(disk.calls,[.12]*12+[.18]*12)
    for missed in ([12],[1],[13,14,15,16]):
        assert not adaptive.load_site(Disk(missed),pin(),B)
    assert not adaptive.load_site(Disk(height=.0351),pin(),B)


@pytest.mark.parametrize("fields",[
    dict(eff_thick=1.1999),dict(eff_thick=None),dict(surface="HIDDEN"),dict(surface="PROTECTED"),
    dict(rod=True),dict(role="thin_edge"),dict(role="blade_seam"),dict(critical_birth=True),
    dict(terminal_birth=True),dict(normal=np.array([0.,.71414284,-.70]))])
def test_disk_rejects_unsafe_sites(fields):
    assert not adaptive.load_site(Disk(),pin(**fields),B)


@pytest.mark.parametrize("area,peak,hidden,streak,projected,ok",[
    (60,100,.29,.45,.75,True), (62.5,100,0,0,.749,True),
    (63,100,0,.45,.4,False), (20,99.99,0,.46,0,False),
    (40,120,.30,.6,.30,False), (40,120,.29,.449,.75,False),
    (40,120,.29,.451,1.1,True)])
def test_load_gate(area,peak,hidden,streak,projected,ok):
    assert adaptive.heavy_visible_branch(area,peak,hidden,streak,projected,B) == ok


def test_load_windows_follow_actual_merges_and_stop_at_hidden_anchor():
    comps = {(i,1):SimpleNamespace(parent_keys=[(i-1,1)] if i else [],area_mm2=a)
             for i,a in enumerate([2,24,58,82,100,110,125,135,125])}
    comps[0,2] = SimpleNamespace(parent_keys=[],area_mm2=1)
    comps[1,1].parent_keys.append((0,2))
    caps = {k:(.4,.30 if k[0]>=7 else .1,1.) for k in comps}
    (window, downstream, peak), = adaptive.load_windows(comps,caps,1.,B)
    assert window[0] == (0,1) and peak == (6,1)
    assert (0,2) not in window and downstream[-1] == (6,1)
    assert not list(adaptive.load_windows(comps,{k:(.4,.3,1.) for k in comps},1.,B))


def test_facets_exclude_smooth_or_single_plane():
    a = np.linspace(0,2.2,12)
    q = np.column_stack([a,np.zeros((12,2))])
    n = np.tile([0.,0.,-1.],(12,1))
    assert not adaptive.faceted(q,n)
    n[6:] = [0.,.6,-.8]
    assert adaptive.faceted(q,n)
    assert not adaptive.faceted(q,np.column_stack([np.sin(a),np.zeros(12),-np.cos(a)]))


def test_load_samples_stay_inside_window_and_are_sorted():
    engine = p.TriangleSoupEngine(box(0,0,6,3,3,2))
    samples = list(adaptive.load_samples(engine,4.9,5.1,B))
    assert len(samples) > 10
    assert all(4.9 <= q[2] <= 5.1 and n[2] <= B.load_site_nz for q,n in samples)
    assert all(a[0][2] <= b[0][2] for a,b in zip(samples,samples[1:]))
    assert not list(adaptive.load_samples(engine,7.1,8.,B))


def test_locked_structural_pins_survive_pruning():
    c = pin(load_critical=True)
    assert not p._prune_redundant([c],[],B)
    assert p._prune_redundant([pin()],[],B)


@pytest.mark.parametrize("thick,end,diam,depth",[
    (.60,True,.16,.012),(.601,True,.18,.016),(.999,True,.18,.016),
    (1.,True,.18,.018),(2.,False,.18,.016),(2.1,False,.18,.016)])
def test_exposed_contacts(thick,end,diam,depth):
    c = pin(role="overhang",eff_thick=thick)
    adaptive.exposed_grade(c,B,end=end)
    assert (c.tip_diam,p._depth(c,B)) == (diam,depth)
    assert p._contact_cfg(c,B).visible_max_cap_depth_mm == .028


@pytest.mark.parametrize("fields",[dict(role="thin_edge"),dict(role="blade_seam"),
                                  dict(role="blade_birth"),dict(role="island"),
                                  dict(surface="PROTECTED"),dict(surface="HIDDEN"),dict(rod=True)])
def test_non_overhang_contacts_keep_legacy_grade(fields):
    c = replace(pin(role="overhang"),**fields)
    before = (c.tip_diam, c.penetration_mm, adaptive.policy(c,B))
    adaptive.exposed_grade(c,B,end=True)
    assert not c.exposed_front and not c.front_end
    assert (c.tip_diam, c.penetration_mm, adaptive.policy(c,B)) == before


def test_sole_preserves_all_supports():
    tri = np.concatenate([box(x,0,6,4,4,3) for x in (0,8)])
    def generate(cfg):
        return p.generate_deterministic_supports(tri,0.,raw_triangles=tri,config=cfg)
    old, links, old_report = generate(OLD)
    new, braces, report = generate(B)
    assert report["engineering_audit"]["sole_support_count"] >= 6
    assert old == new and links == braces
    assert old_report["engineering_audit"] == report["engineering_audit"]


def test_cli_mode_and_tag(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    src = tmp_path/"part.stl"
    write_stl_triangles(src,box(0,0,5,2,2,2))
    args = ["auto","--in",str(src),"--out-dir",str(tmp_path),"--rx","0","--ry","0","--v072-mode","B"]
    monkeypatch.setattr(sys,"argv",args)
    cli.main()
    project, = tmp_path.glob("*_v072B.chitubox")
    data = json.loads(project.with_suffix(".report.json").read_text("utf8"))
    assert data["support_report"]["generator_version"] == "0.7.2"
    assert data["v072_mode"] == data["support_report"]["v072_mode"] == "B"
    monkeypatch.setattr(sys,"argv",args+["--v071-mode","B"])
    with pytest.raises(SystemExit):
        cli.main()


def test_replay_checker_rejects_missing_flank_and_shifted_supports():
    from replay_checks import check_replay
    rep = dict(engineering_audit=dict(policy_violations=[],errors=[],support_interference_count=0),
               island_audit=dict(unanchored_count=0))
    rows = {"0-2":dict(load=8), "0-6":dict(load=16,neck=[.76],length=[1.6]*3),
            "18-24":dict(left=9,area=1.15), "24-27":dict(left=1,area=.38)}
    sample = dict(source_sha256="mesh",replay=rows,report=rep,original={"count":196},
                  specs_sha256="a",braces_sha256="b")
    check_replay("heavy_flank",sample,sample)
    rows["24-27"]["left"] = 0
    with pytest.raises(AssertionError):
        check_replay("heavy_flank",sample,sample)
    for field in ("specs_sha256","braces_sha256"):
        with pytest.raises(AssertionError):
            check_replay("protected_baseline",sample,{**sample,field:"changed"})
