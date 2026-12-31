"""DEC-001 adaptive contact and continuity regressions."""
from dataclasses import replace
import sys
import json
from pathlib import Path
import numpy as np
import pytest
from mini_support.generator import adaptive as a, pipeline as p
from mini_support.generator.config import build_v071_config, build_v070_config, build_v061_config
from mini_support.generator.surface_classifier import classify_surfaces
from mini_support.formats.stl import write_stl_triangles
from test_generator import _box_tris as box
from test_generator_v062 import blade

B = build_v071_config()


def pin(role="stability", **kwargs):
    return replace(p.SupportCandidate(np.zeros(3),np.array([0.,0.,-1.]),role,
                                      eff_thick=2.,tip_diam=.18),**kwargs)


def test_presets():
    assert not build_v061_config().adaptive and not build_v070_config().adaptive
    assert B.wrist_births == () and B.tip_upper_diam_mm == .56
    assert B.visible_overhang_spacing_mm == 2.9 and B.visible_overhang_nz_threshold == -.85
    with pytest.raises(ValueError):
        build_v071_config(variant="A")


@pytest.mark.parametrize("c,d,z,cap",[
    (pin(),.18,.016,.028),
    (pin("thin_edge",tip_diam=.16),.18,.012,.028),
    (pin("island",critical_birth=True),.24,.018,.032),
    (pin("island",critical_birth=True,terminal_birth=True),.28,.020,.032),
    (pin("birth_ring",critical_birth=True,terminal_birth=True),.22,.018,.032),
    (pin(load_critical=True),.24,.018,.032)])
def test_contact_limits(c,d,z,cap):
    assert p._limit_tip(c,.42,B)==d
    assert p._depth(c,B)==z
    assert p._contact_cfg(c,B).visible_max_cap_depth_mm==cap
    assert p._limit_tip(c,.42,build_v070_config())==.18


def test_expansion():
    assert a.expanding(4,6,False) and a.expanding(2.5,5,True)
    assert not a.expanding(2.5,5,False) and not a.expanding(4,4,True)
    assert [a.budget(v) for v in (0,.06,.3)]==[2,4,8]


def test_footprint():
    class Plane:
        tri_normals=np.array([[0,0,-1]])
        def ray_hit_face(self,*args,**kw):
            return .15,0
    assert a.flat_site(Plane(),pin())
    for kw in [dict(surface="PROTECTED"),dict(role="thin_edge"),dict(eff_thick=1.79),
               dict(normal=np.array([0.,.6,-.8])),dict(rod=True)]:
        assert not a.flat_site(Plane(),pin(**kw))
    Plane.tri_normals[0]=[1,0,0]
    assert not a.flat_site(Plane(),pin())


@pytest.mark.parametrize("px",[.05,.161])
def test_front(px):
    mask=np.zeros((7,71,71),bool)
    stack=dict(pixel_mm=px,dz_mm=.1,origin_xy=np.zeros(2),zs=np.arange(7)*.1,
               overhang_front_3d=mask)
    pt=np.array([35*px,35*px,.3])
    mask[3,35,34:37]=True
    assert not a.continuous_front(stack,pt)
    mask[3,35,:]=True
    assert a.continuous_front(stack,pt)


def test_neighbor_needs_unbroken_host():
    class Slices:
        def rasterize_slice(self,z,*args):
            m=np.ones((101,101),bool)
            if z>0:
                m[:,48]=False
            return m
    q=np.array([0.,0.,.08])
    assert not a.local_neighbor(Slices(),q,[-.1,0,0])
    assert a.local_neighbor(Slices(),q,[.1,0,0])
    assert not a.local_neighbor(Slices(),q,[.1,0,.09])


def test_sole_connectivity():
    tris=np.concatenate([box(x,0,5,3,3,3) for x in (0,6)])
    m=classify_surfaces(tris,tris,adjacency=True)
    assert len(set(m.sole_group[m.labels=="SOLE"]))==2
    assert len(m.terminal_core)==len(tris)


def test_blade():
    _,_,r=p.generate_deterministic_supports(blade(),0.,config=replace(B,enable_surface_classification=False))
    assert r["engineering_audit"]["blade_bilateral_coverage"]
    assert r["engineering_audit"]["blade_births"][0]["covered"]


def test_cli(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl
    src=tmp_path/"part.stl"
    write_stl_triangles(src,box(0,0,5,2,2,2))
    monkeypatch.setattr(sys,"argv",["auto","--in",str(src),"--out-dir",str(tmp_path),
                                   "--rx","0","--ry","0","--v071-mode","B"])
    auto_support_stl.main()
    job,=tmp_path.glob("*_v071B.chitubox")
    r=json.loads(job.with_suffix(".report.json").read_text("utf8"))["support_report"]
    assert r["generator_version"]=="0.7.1"
    audit=r["engineering_audit"]
    assert not audit["policy_violations"]
    assert "visible_cap_depth_gt_025_count" in audit and "bridge_rejects" in audit


def test_bridge_normal_ends_and_midspan(tmp_path):
    from collections import Counter
    class Cavity:
        tri_normals=np.array([[0.,.5,np.sqrt(.75)]])
        def ray_hit_face(self,pt,d,**kwargs):
            return 1.6,0
        def envelope_clear(self,*args,**kwargs):
            return True
    stats=Counter()
    c=pin("island")
    b=p._route_mini_support_bridge(Cavity(),c.point,c.normal,.09,.016,B,c,stats)
    assert isinstance(b,p.BentBridge) and len(p._bridge_members(b))==3
    assert stats["bent_found"]==1
    for (x,y,r,m),normal in zip(p._bridge_cones(b),(c.normal,c.bridge_normal)):
        assert p._cap_ok(x,y,r,c.penetration_mm,normal,B)
    from mini_support.formats.chitubox_writer import NewSupportSpec, write_chitubox_from_triangles
    from mini_support.formats.chitubox import read_records
    out=tmp_path/"bridge.chitubox"
    sp=NewSupportSpec((0.,0.,4.),.09,.28,.45,base_z=-5.,knee_xyz=(0.,0.,2.))
    write_chitubox_from_triangles(out,box(0,0,0,2,2,2),"fixture.stl",[sp],b.pieces)
    _, records=read_records(out)
    for x in b.pieces:
        assert any(row.sub==3 and np.allclose([row.x,row.y,row.top_z],x.p1)
                   and np.allclose([row.x2,row.y2,row.bot_z],x.p2)
                   and row.param_a==pytest.approx(x.radius)
                   and row.param_b==pytest.approx(x.radius2) for row in records)
    Cavity.envelope_clear=lambda *args,**kw:False
    assert p._route_mini_support_bridge(Cavity(),c.point,c.normal,.09,.016,B,c,stats) is None


def test_fine_host_requires_verified_ancestor():
    class Solid:
        def rasterize_slice(self,z,*args):
            return np.ones((151,151),bool)
    stack=dict(zs=np.array([0.]),dz_mm=.16,nx=40,ny=40,pixel_mm=.1,
               origin_xy=np.array([-2.,-2.]),layer_labels=[np.ones((40,40),int)])
    origin=np.array([0.,0.,.1])
    assert not a.connected_host(Solid(),stack,origin,set(),.03)
    assert a.connected_host(Solid(),stack,origin,{(0,1)},.03)


def test_tiered_features_do_not_depend_on_version_text():
    mesh=box(0,0,5,3,3,2)
    cfg=build_v070_config()
    first,_,old=p.generate_deterministic_supports(mesh,0.,config=cfg)
    second,_,new=p.generate_deterministic_supports(mesh,0.,config=replace(cfg,generator_version="future"))
    assert first==second
    for field in ("role_counts","tip_diameter_hist_mm","engineering_audit"):
        assert old[field]==new[field]


def test_branch_reserve_is_bounded():
    assert a.nominal_floor(50)==pytest.approx(.6)
    assert a.nominal_floor(200)==pytest.approx(4.10)
    assert a.nominal_floor(220)==a.nominal_floor(500)<.019*500


def test_terminal_cannot_leak_to_ordinary_ring():
    ordinary=pin("birth_ring",critical=True)
    assert p._limit_tip(ordinary,.42,B)==.18
    terminal=replace(ordinary,terminal_birth=True,critical_birth=True)
    assert p._limit_tip(terminal,.42,B)==.22
    assert p._depth(replace(terminal,surface="MATING"),B)==B.mating_depth
    assert not p._cap_ok([0.,0.,0.],[.16,0.,-1.],.14,.020,terminal.normal,p._contact_cfg(terminal,B))


def test_terminal_geometry_does_not_jump_between_shells():
    # The top of one part and bottom of another are just 0.05 mm apart.
    lower=box(0,0,0,2,2,5)
    upper=box(0,0,2.6,1,1,.1)
    m=classify_surfaces(np.concatenate([lower,upper]),adjacency=True)
    assert any(m.labels[:len(lower)]=="MATING")
    assert np.all(m.terminal_core[len(lower):]==-1)


def test_connected_growth_only():
    from types import SimpleNamespace as S
    comps={(0,1):S(parent_keys=[],area_mm2=.4),
           (0,2):S(parent_keys=[],area_mm2=30.),
           (1,1):S(parent_keys=[(0,1),(0,2)],area_mm2=32.)}
    stack=dict(components=comps,dz_mm=.1,zs=[0.,.1])
    assert p._build_descendant_area_at_dz(stack,(0,1))==.4


def test_independent_sole_budget():
    tris=np.concatenate([box(x,0,6,4,4,3) for x in (0,8)])
    specs,_,r=p.generate_deterministic_supports(tris,0.,raw_triangles=tris,config=B)
    assert r["engineering_audit"]["sole_support_count"]>=6
    assert all(sum(abs(x.contact_xyz[0]-cx)<=2 for x in specs)>=3 for cx in (0,8))
