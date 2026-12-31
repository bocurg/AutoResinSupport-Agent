"""Regression cases for the second DEC-001 pass. All geometry is synthetic."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from mini_support.generator import bridge_planner as bp, pipeline as p
from mini_support.generator.apex_contact import ApexSite, safe_apex_cap
from mini_support.generator.config import build_v073_config, build_v074_config
from mini_support.generator.contact_proof import first_layer_parent
from mini_support.generator.coverage_audit import FrontAudit, lineages, same_front
from mini_support.generator.surface_classifier import _march_volume
from test_generator import _box_tris as box
from test_generator_v073 import seated_spec


def test_rolled_lip_not_two_steps_or_a_sibling():
    down = np.array([0.,0.,-1.])
    rolled = np.array([.6,0.,-.8])
    origin = np.zeros(3)
    assert same_front(origin,down,1,np.array([1.2,0.,.4]),rolled,1)
    assert not same_front(origin,down,1,np.array([1.2,0.,.4]),rolled,2)
    assert not same_front(origin,down,1,np.array([1.2,0.,.14]),down,1)
    assert not same_front(origin,down,1,origin,-down,1)


def test_dominant_trunk_and_local_retry_ceiling():
    def node(area,*parents):
        return SimpleNamespace(area_mm2=area,parent_keys=parents)
    a,b,c,d = (0,1),(1,1),(1,2),(2,1)
    comps = {a:node(1),b:node(.93,a),c:node(.07,a),d:node(1,b,c)}
    ids = lineages(comps)
    assert ids[a]==ids[b]==ids[d]!=ids[c]
    f = FrontAudit(None,None,comps,None,1.9)
    assert .85*f.span <= f.radius <= f.span
    assert [f.retries.take(np.zeros(3),ids[k]) for k in (a,b,d,c)] == [True,True,False,True]


def test_visibility_first_hit_matches_unblocked_grid():
    rng = np.random.default_rng(13)
    origin = np.array([-.6,.3,-.5])
    scale = np.array([.08,.08,.03])
    solid = rng.random((32,40,20))<.04
    ts = np.arange(.16,6.01,.08)
    xyz = rng.normal(size=(400,3))
    directions = rng.normal(size=xyz.shape)
    ix = np.floor((xyz[:,None,:]+directions[:,None,:]*ts[None,:,None]-origin)/scale).astype(int)
    inside = ((ix>=0)&(ix<solid.shape[::-1])).all(2)
    expect = np.zeros_like(inside)
    expect[inside] = solid[tuple(ix[inside].T[::-1])]
    d = np.where(expect.any(1),ts[expect.argmax(1)],99.)
    np.testing.assert_array_equal(_march_volume(xyz,directions,origin,scale,solid,ts),d)


def test_bridge_work_bound_and_fallback():
    cfg = replace(build_v074_config(epic=True),epic_bridge_candidates=9,epic_aux_candidates=3)
    e = p.TriangleSoupEngine(np.r_[box(0,0,.5,4,4,1),box(0,0,2.1,1,1,1)])
    for essential,bound in ((True,9),(False,3)):
        rows = bp.plan_bridges(e,np.array([0.,0.,1.6]),np.array([0.,0.,-1.]),
                               .24,cfg,.03,Counter(),essential=essential)
        assert 1 < len(rows) <= bound
        assert [r.score for r in rows]==sorted(r.score for r in rows)
        assert bp.first_accepted(rows,lambda x:x is rows[-1]) is rows[-1]


def test_parent_requires_prior_verified_intersection():
    e = p.TriangleSoupEngine(box(0,0,.3,1,1,.6))
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.03,.04)
    bed = p.BuildPlateContext.from_model(0.,0.)
    birth = SimpleNamespace(source="raster",comp_key=(1,1),z=.033,point=np.array([0.,0.,.033]))
    assert first_layer_parent(e,stack,bed,.03,birth,set()) is None
    assert first_layer_parent(e,stack,bed,.03,birth,{(0,1)})["min_overlap_mm2"]>0
    raised = p.TriangleSoupEngine(box(0,0,.33,1,1,.6))
    assert first_layer_parent(raised,stack,bed,.03,birth,{(0,1)}) is None


def peg():
    xy = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    v = np.vstack([np.c_[xy*r,np.full(4,z)] for z,r in [(0.,.05),(.008,.05),(.60,.34)]])
    rows = [[0,2,1],[0,3,2],[8,9,10],[8,10,11]]
    for start in (0,4):
        for j in range(4):
            a,b = j+start,(j+1)%4+start
            rows.extend([[a,b,b+4],[a,b+4,a+4]])
    return v[rows]


def test_peg_sites_are_candidates_only():
    t = peg()
    e = p.TriangleSoupEngine(t)
    e.precise_surfaces = True
    stack = e.analyze_layer_stack(.06,.08)
    m = p.classify_surfaces(t,t,engine=e,stack=stack,adjacency=True,precise=True)
    bed = p.BuildPlateContext.from_model(0.,5.007)
    pt = np.array([0.,-.049,0.])
    pin = p.SupportCandidate(pt,e.tri_normals[0],"island",comp_key=min(stack["components"]),
                             birth_origin=tuple(pt))
    args = e,m,stack,bed,pin,0,.03
    assert not ApexSite.sites(*args,build_v073_config(),Counter())
    sites = ApexSite.sites(*args,build_v074_config(),Counter())
    assert sites and all(x.bisector[2]<=-.65 for x in sites)
    stats = Counter()
    assert not safe_apex_cap(sites[0],seated_spec(sites[0]),stats)
    assert stats["apex_solid"]>0
