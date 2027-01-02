"""0.8.1 opt-in geometry and physical-window regressions."""
import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from mini_support.generator import pipeline as p, v081
from mini_support.generator.config import build_v080_config, build_v081_config
from mini_support.generator.mesh_ops import TriangleSoupEngine, ComponentSliceInfo
from test_generator_v080 import generate, box


def test_frozen_v080():
    cfg = build_v080_config()
    assert hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest() == (
        "b04e4812f91d22798463423146c0e4bfa7e15cce1812fb1b6abc46bac255e709")
    new = build_v081_config()
    assert new.generator_version == "0.8.1"
    assert len(set(vars(new))-set(vars(cfg))) == 4
    assert all(vars(new)[k] for k in set(vars(new))-set(vars(cfg)))
    with pytest.raises(ValueError):
        build_v081_config(mode="B")


def test_slender_third_edge_and_filter():
    t = np.array([[[3,.08,0],[6,0,0],[0,0,0]]],float)
    e = TriangleSoupEngine(np.concatenate((t,t+[0,1,0])))
    assert len(p._downsample_downward_candidates(e,-.5,.1)[0]) == 2
    pts,n,ids = p._downsample_downward_candidates(e,-.5,.1,slender=True,with_faces=True,
                                                  face_filter=np.array([False,True]))
    assert 20 <= len(pts) <= 24 and np.max(np.diff(np.sort(pts[:,0]))) <= .30
    assert (ids==1).all() and (n[:,2] < -.99).all() and (pts[:,1]>1).all()
    assert v081.slender_samples(e) is v081.slender_samples(e)


def branch():
    comps, children = {}, {}
    for i in range(21):
        k = (i,1)
        comps[k] = ComponentSliceInfo(i,1,i*.03,min(2.,.05+i*.16),(0.,0.),
                                      (-1,-1,1,1),((i-1,1),) if i else (),not i)
        if i:
            children[i-1,1] = [k]
    return dict(components=comps,_children=children)


def test_split_and_growth_stop_at_merge():
    st = branch()
    c = st["components"]
    assert v081.rapid_path(st,(0,1))[-1] == (20,1)
    st["_children"][5,1].append((6,2))
    c[6,2] = replace(c[6,1],label_id=2,area_mm2=.05)
    assert v081.successor(st,(5,1)) == (6,1)
    c[6,2].area_mm2 = .07
    assert v081.successor(st,(5,1)) is None
    assert not v081.rapid_path(st,(0,1))
    c[6,2].area_mm2 = .05
    st["_children"][6,2] = [(7,1)]
    c[7,1].parent_keys += ((6,2),)
    assert v081.successor(st,(5,1)) is None
    assert not v081.rapid_path(st,(6,1))


@pytest.mark.parametrize("angle,span,tail",[(25,1.10,.35),(40,1.35,.45),(50,1.8,.60)])
def test_fan_and_budget(angle,span,tail):
    assert v081.limits(angle) == (span,tail)
    u = np.array([np.cos(np.radians(angle)),0,np.sin(np.radians(angle))])
    rays = np.array(list(v081.fan(u)))
    assert np.allclose(rays@u,0) and (rays[:,2]<0).all()
    r = v081.Track(np.zeros(3),5*u,.6,(0,1),{(0,1)})
    goals = list(r.goals([]))
    pins = [p.SupportCandidate(x*u,np.array([0.,0.,-1.]),"rod",comp_key=(0,1),
                               bridge_verified=True) for x in goals]
    assert not r.report(pins)["uncovered_reasons"]
    assert not list(r.goals(pins))
    pins[0].comp_key = (0,2)
    assert "free_end" in r.report(pins)["uncovered_reasons"]


@pytest.mark.parametrize("t,d,depth,cap",[(.16,.20,.016,.024),(.20,.22,.019,.028)])
def test_shallow_paint(t,d,depth,cap):
    m = SimpleNamespace(labels=["VISIBLE"],user_protected=np.array([False]),
                        user_sacrificial=np.array([True]),protected_distance=lambda q: 2.,
                        sacrificial_inset=lambda f,q: 1.)
    cfg = build_v081_config(epic_scale=True)
    def policy(role="birth_ring", config=cfg, nz=-.8):
        return p.contact_policy(0,np.zeros(3),role,m,config,nz=nz,thickness=t)
    for role in ("island","birth_ring","rod_tail"):
        a = policy(role)
        assert (a.diameter,a.depth,a.cap)==(d,depth,cap)
    assert policy("rod").kind != "sacrificial"
    assert policy(nz=-.74).kind != "sacrificial"
    assert policy(config=replace(cfg,enable_epic_shallow_sacrificial=False)).kind != "sacrificial"
    m.user_protected[0] = True
    assert policy().kind == "protected"


def test_rapid_audit_actual_layers():
    _,_,report = generate(box(0,0,0,2,2,1),build_v081_config(epic_scale=True))
    audit = report["engineering_audit"]
    assert not audit["shallow_rod_coverage"]
    rows = audit["rapid_birth_audit"][0]["layers"]
    assert [row["layer"] for row in rows] == [1,2,3,5]
    assert all(row["bearing_area_mm2"] >= 0 for row in rows)


def cylinder(y, radius=.30, height=.30, length=4):
    a = np.arange(20)*np.pi/10
    ring = np.column_stack((np.zeros_like(a),y+radius*np.cos(a),height*np.sin(a)))
    end = np.array([length,0.,0.])
    origin = np.array([0.,y,0.])
    triangles = []
    for p0,p1 in zip(ring,np.roll(ring,-1,axis=0)):
        triangles.extend(((p0,p1,p1+end),(p0,p1+end,p0+end),
                          (origin,p1,p0),(origin+end,p0+end,p1+end)))
    return np.array(triangles)


def detect(triangles):
    engine = TriangleSoupEngine(triangles)
    engine.precise_surfaces = True
    stack = engine.analyze_layer_stack(.03,.04)
    p._build_descendant_area_at_dz(stack,next(iter(stack["components"])))
    return v081.tracks(stack,engine)


def test_external_twin_rods_and_thin_blade():
    host = box(-.55,0,0,1.2,3.,2.)
    tracks = detect(np.concatenate((host,cylinder(-.6),cylinder(.6))))
    assert len(tracks) == 2
    assert all(not t.birth and t.start[0] > 3.9 for t in tracks)
    assert all(t.station(other.start) is None for t,other in zip(tracks,tracks[::-1]))
    assert not detect(np.concatenate((host,cylinder(0.,height=.07))))


def test_switches_off_reproduce_legacy_routes():
    t = box(0,0,0,2,2,1)
    base = build_v080_config(epic_scale=True)
    cfg = replace(build_v081_config(epic_scale=True), enable_slender_sampling=False,
                  enable_shallow_rod_coverage=False, enable_rapid_birth=False,
                  enable_epic_shallow_sacrificial=False)
    old, old_braces, _ = generate(t,base)
    new, new_braces, report = generate(t,cfg)
    assert new == old and new_braces == old_braces
    assert report["engineering_audit"]["rapid_birth_audit"] == []


def test_shallow_independent_stem_routes_and_steep_exclusion():
    rod = cylinder(0.)
    def tilted(angle):
        c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
        return rod @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
    stem = tilted(20)
    assert not detect(tilted(62))
    _,_,report = generate(stem,build_v081_config(epic_scale=True))
    row, = report["engineering_audit"]["shallow_rod_coverage"]
    assert row["birth"] and row["angle_deg"] == pytest.approx(20,abs=2)
    assert row["max_gap_mm"] <= 1.10
    assert row["tail_gap_mm"] <= .35
