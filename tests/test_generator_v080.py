"""DEC-001 A. Synthetic solids exercise the same paths as the print regressions."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mini_support.formats.stl import write_stl_triangles
from mini_support.generator import bridge_planner, config, pipeline as p, relay
from mini_support.generator.config import build_v080_config
from mini_support.generator.coverage_audit import continuous_birth_edges
from mini_support.generator.face_mask import (
    FaceMask, decode_rle, encode_rle, load_face_mask, save_face_mask, validate_face_mask,
)
from mini_support.generator.self_carrying import host_veto
from mini_support.generator.surface_classifier import classify_surfaces
from test_generator import _box_tris as box
from test_generator_v062 import Clear, column


def generate(t, cfg=None, mask=None, raw=None):
    cfg = cfg or build_v080_config()
    sp, braces, report = p.generate_deterministic_supports(
        t, t[:, :, 2].min() + (1. if cfg.on_plate else -4.), config=cfg,
        raw_triangles=t if raw is None else raw, face_mask=mask)
    json.dumps(report, allow_nan=False)
    return sp, braces, report


def test_history_frozen():
    for ver, expected in {
        75: "b77fb6cb93aebe4345d5d146ce66d46004f9e7593d18cf27b0792fc0f6bd15d5",
        76: "3585e7b9cc26136e57e8cd696e6ac03a098a7f389c659333a93335ede64f5fa2",
        77: "d25c87f58f5ea0259ecdc8e30250f2f8e8cb8a8366a9e3ac13c5d60496313fde",
        78: "3c5dd4fb026f6fb3a960fc0721eacffc1fc8a078d38b90cf3fcf0df01093a4fd",
        79: "3d489eb3fc672cf5addddce549318a8474464bbfa01f55636de990637928f4f6",
    }.items():
        cfg = getattr(config, f"build_v0{ver}_config")()
        assert hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest() == expected
    with pytest.raises(ValueError):
        build_v080_config(mode="B")
    with pytest.raises(ValueError):
        build_v080_config(sacrificial_strength="max")


def test_mask_roundtrip_and_binding(tmp_path):
    path = tmp_path / "raw.stl"
    write_stl_triangles(path, box(0,0,0,3,3,3))
    src = path.read_bytes()
    mask = FaceMask(hashlib.sha256(src).hexdigest(), decode_rle([[0, 2], [10, 2]], 12),
                    decode_rle([[2, 5]], 12), "strong")
    out = tmp_path / "mask.json"
    save_face_mask(out, mask)
    assert encode_rle(mask.user_sacrificial) == [[0, 2], [10, 2]]
    assert load_face_mask(out, path).to_dict() == mask.to_dict()
    with pytest.raises(ValueError, match="SHA256"):
        load_face_mask(out, src+b"!")
    for bad in (dict(schema_version=True), dict(schema_version=2), dict(face_count=13),
                dict(protected_rle=[[1, 1]]), dict(sacrificial_strength="invalid")):
        with pytest.raises(ValueError):
            validate_face_mask(dict(mask.to_dict(), **bad), src)


@pytest.mark.parametrize("runs", [[[-1, 1]], [[1, 0]], [[4, 2]], [[1, 2], [2, 3]],
                                  [[1, 1], [0, 1]], [[0., 2]], [[True, 1]], [[1, 2, 3]]])
def test_invalid_mask_runs(runs):
    with pytest.raises(ValueError):
        decode_rle(runs, 5)


@pytest.mark.parametrize("epic,strength,d,depth", [(False,"medium",.38,.05),(True,"strong",.42,.075)])
def test_rotated_paint_heavy_and_protection(epic,strength,d,depth):
    raw = box(0,0,0,4,4,2)
    posed = raw @ np.diag([1., -1., -1.])
    bottom = (raw[:,:,2] > .99).all(1)
    mask = FaceMask("0"*64, bottom, ~bottom, strength)
    cfg = build_v080_config(epic_scale=epic, sacrificial_strength=strength)
    _,_,r = generate(posed,cfg,mask,raw)
    a = r["engineering_audit"]
    assert not a["errors"]
    contacts = a["mask_contacts"]
    assert any(c["role"]=="hidden_anchor" and c["diameter"]==d and c["depth"]==depth
               for c in contacts)
    assert all(bottom[c["face_id"]] and c["valid"] for c in contacts)
    assert all(c["inset"] >= c["diameter"]/2+.05 for c in contacts if c["diameter"]>.18)
    _,_,r = generate(posed,cfg,FaceMask("0"*64,~bottom,bottom),raw)
    a = r["engineering_audit"]
    assert not a["errors"] and r["island_audit"]["passed"]
    assert any(c["role"]=="island" for c in a["mask_contacts"])
    assert all(c["role"]!="hidden_anchor" and c["diameter"]<=.18 and c["depth"]<=.012
               for c in a["mask_contacts"])


def test_painted_rim_and_hard_veto():
    t = box(0,0,0,4,4,2)
    mask = FaceMask("a"*64,decode_rle([[0,1]],12),decode_rle([[1,1]],12))
    m = classify_surfaces(t,t,precise=True,face_mask=mask)
    assert m.labels[0] == m.labels[1] == "SOLE"
    assert m.sacrificial_inset(0, np.array([0.,0.,-1.])) == pytest.approx(0)
    cfg = build_v080_config()
    for face,kind in [(0,"rim"),(1,"protected")]:
        policy = p.contact_policy(face,np.array([0.,0.,-1.]),"island",m,cfg,nz=-1,thickness=2)
        assert policy.kind == kind and not policy.allows(.24,.03)
        assert p.contact_policy(face,t[face].mean(0),"island",m,cfg,reason="INTERNAL").kind=="blocked"
    _,_,r = generate(t,cfg,mask)
    assert all(c["valid"] for c in r["engineering_audit"]["mask_contacts"])
    # Without any protected faces, a sacrificial edge must never downgrade below native,
    # and a tilted small sacrificial face (nz=-0.55, thick=0.50mm) gets the 0.22mm tier.
    mask_only_sac = FaceMask("a"*64, decode_rle([[0,1]],12), np.zeros(12, bool))
    m2 = classify_surfaces(t,t,precise=True,face_mask=mask_only_sac)
    assert p.contact_policy(0, np.array([0.,0.,-1.]), "island", m2, cfg, nz=-1, thickness=2).kind == "native"
    mid = t[0].mean(0)
    pol_small = p.contact_policy(0, mid, "hidden_anchor", m2, cfg, nz=-0.55, thickness=0.50)
    assert pol_small.kind == "sacrificial" and pol_small.diameter == pytest.approx(0.22)


@pytest.mark.parametrize("width,height,flare", [(3.5,.55,1.),(1.5,1.,1.4)], ids=["hatch","head"])
def test_small_birth_multi_seat(width,height,flare):
    t = box(0,0,0,width,height,1.)
    t[t[:,:,2]>0,:2] *= flare
    _,_,r = generate(t)
    a = r["engineering_audit"]
    assert not a["errors"] and r["island_audit"]["passed"]
    w, = a["small_birth_windows"]
    assert w["trigger_area"] < 4 and w["total"] >= 3
    assert all(0 < x["area"] <= np.pi*(x["d"]/2)**2 and x["depth"] <= .026 for x in w["contacts"])
    assert a["island_diagnostics"][0]["early_bearing_area"] == w["contacts"][0]["area"]


def test_early_proof_relocates_rejected_seed(monkeypatch):
    real = p.seat_area
    seen = []

    def witness(*args, **kw):
        if kw.get("birth_z") is not None:
            pt = args[5]
            seen.append(pt.copy())
            if np.linalg.norm(pt-seen[0]) < .01:
                return 0.
        return real(*args, **kw)
    monkeypatch.setattr(p,"seat_area",witness)
    _,_,r = generate(box(0,0,0,3.5,.55,1))
    first = r["engineering_audit"]["island_diagnostics"][0]
    assert np.linalg.norm(first["xyz"]-seen[0]) >= .01
    assert first["early_bearing_area"] > 0


def test_continuous_armor_edge_is_branch_local():
    pins = [p.SupportCandidate(np.array([i*.35,0.,0.]),np.array([0.,0.,-1.]),
                               "thin_edge",comp_key=(0,1)) for i in range(6)]
    edges = lambda: list(continuous_birth_edges(pins,{(0,1):1,(0,2):2},lambda pin:0))
    track, = edges()
    assert track[-1][0]-track[0][0] == pytest.approx(1.75)
    for pin in pins[3:]:
        pin.comp_key = (0,2)
    assert not edges()


def test_epic_fine_analysis_and_strict_micro_host():
    cfg = build_v080_config(epic_scale=True)
    assert cfg.epic and not cfg.on_plate and not cfg.sparse
    assert cfg.capacity_target == 1.10 and cfg.relay_budget == 2
    model = box(0,0,0,1.5,1.5,1.25)
    _,_,r = generate(model,cfg)
    assert r["island_audit"]["slice_dz_mm"] == .03
    assert r["island_audit"]["first_slice_z_mm"] == pytest.approx(model[:,:,2].min() + .025)
    assert r["island_audit"]["slice_pixel_mm"] == .04
    assert "0.15" not in r["tip_diameter_hist_mm"]
    detail = dict(host_key=1,max_pre_merge_area=.01,phases=[dict(merge_dz=.03,overhang_xy=.2)])
    for sparse in (False,True):
        strict = build_v080_config(epic_scale=True,sparse=sparse)
        assert host_veto(detail,{1},{1:(.7,1.2)},.1,strict) == "unstable_host"
        assert host_veto(detail,{1},{1:(1.5,1.2)},.1,strict) == "slender_tip"
    assert relay.rescue_sizes(.2,True,reliable=True) == (.16,)
    pin = p.SupportCandidate(np.zeros(3),np.array([0.,0.,-1.]),"island",.2)
    assert bridge_planner.epic_diameter(pin, reliable=True) == .16
    assert bridge_planner.epic_diameter(pin) == .15


def test_rod_z_search_stops_at_merge():
    keys = [(i,1) for i in range(5)]
    comps = {key:SimpleNamespace(layer_idx=i,label_id=1,parent_keys=(keys[i-1],) if i else ())
             for i,key in enumerate(keys)}
    comps[keys[4]].parent_keys += ((3,2),)
    stack = dict(components=comps,_children={a:[b] for a,b in zip(keys,keys[1:])},dz_mm=.06)
    assert [s.layer_idx for s in p.neighbouring_rod_sections(stack,comps[keys[2]])] == [1,3,0]


def test_short_brace_search_and_model_veto():
    cfg = build_v080_config()

    class Barrier:
        def __init__(self, limit):
            self.limit = limit

        def envelope_clear(self, a, b, *radii):
            return max(a[2],b[2]) < self.limit

    def count(engine, enabled=True):
        specs = [column(i,height=3.6) for i in (0.,1.6)]
        return len(p._generate_truss_braces(specs,engine,{"zs":[]},0.,
                   replace(cfg,enable_short_column_braces=enabled))[0])

    assert count(Clear(),False)==0 and count(Clear())==1
    assert count(Barrier(3.3))==1
    assert count(Barrier(2.))==0


def test_cli_mask_and_upright_alternates(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import auto_support_stl as cli
    inverted = dict(rx_deg=149.,ry_deg=-27.,notes="inverted")
    upright = dict(rx_deg=180.,ry_deg=180.,notes="upright")
    choices = dict(selected=inverted,top_recommendations=[inverted,upright],inverted_recommendations=[inverted])
    assert cli.upright_ranking(choices)["top_recommendations"] == [upright]
    monkeypatch.setattr(cli,"recommend_orientations",lambda *a,**kw:choices)
    path = tmp_path/"model.stl"
    write_stl_triangles(path,box(0,0,0,3,3,2))
    mask = FaceMask(hashlib.sha256(path.read_bytes()).hexdigest(),np.ones(12,bool),np.zeros(12,bool),"strong")
    save_face_mask(tmp_path/"mask.json",mask)
    result = cli.process_one_stl(path,tmp_path/"auto.chitubox",v080_mode="A",
                                 face_mask=tmp_path/"mask.json",export_stl=False,allow_invert=True)
    assert result["orientation"]["chosen_rx_ry"] == [180.,180.]
    assert result["mask_stl_sha256"] == mask.stl_sha256 and result["sacrificial_strength"]=="strong"
    assert result["support_report"]["generator_version"]=="0.8.0"
    manual = cli.process_one_stl(path,tmp_path/"manual.chitubox",v080_mode="A",rx_deg=180.,export_stl=False)
    assert manual["orientation"]["chosen_rx_ry"] == [180.,0.]


def test_long_relief_keeps_early_lip_and_counts_real_anchors(monkeypatch):
    t = box(0,0,0,3.5,.55,1.)
    monkeypatch.setattr(p.TriangleSoupEngine, "thin_edge_class", lambda *a, **kw: "relief")
    _,_,report = generate(t)
    audit = report["engineering_audit"]
    rails = audit["birth_edges"]
    assert rails["tracks"][0]["span_mm"] > 3
    assert rails["reinforced"] >= 1
    assert audit["small_birth_windows"][0]["total"] >= 3
    off = replace(build_v080_config(),enable_continuous_birth_edges=False)
    assert not generate(t,off)[2]["engineering_audit"]["birth_edges"]["tracks"]


def test_half_layer_uses_real_added_pixels_and_rejects_ambiguity():
    from mini_support.generator.self_carrying import _new_footprint
    older = np.zeros((20,20), int)
    older[:10,:] = 1
    patch = older > 0
    assert _new_footprint(patch,older) is None
    patch[10:12,9] = True
    np.testing.assert_array_equal(np.argwhere(_new_footprint(patch,older)), [[10,9],[11,9]])
    patch[10:12,12] = True
    assert _new_footprint(patch,older) is None


def test_epic_growth_without_plate_or_sparse_and_weak_credit():
    cfg = build_v080_config(epic_scale=True)
    pin = p.SupportCandidate(np.zeros(3),np.array([0.,0.,-1.]),"island",tip_diam=.16,
                             penetration_mm=.006,limit_weak_credit=True)
    assert p.effective_contact_area(pin) < .5*np.pi*.08**2
    info = SimpleNamespace(centroid_xy=[0.,0.],bbox_xy=(0.,0.,1.,1.),area_mm2=.6)
    targets,_ = relay.risky_runs([((1,1),info,[pin],.6,True)],{(1,1):(0,1)},.03,cfg)
    assert targets[(1,1)] == "epic_growth"


def test_protected_contact_is_not_promoted_even_as_rod():
    t = box(0,0,0,3.5,.5,2.2)
    mask = FaceMask("a"*64,np.zeros(12,bool),np.ones(12,bool))
    _,_,report = generate(t,mask=mask)
    audit = report["engineering_audit"]
    assert audit["mask_contacts"]
    assert all(c["diameter"] <= .18 and c["valid"] for c in audit["mask_contacts"])
    assert not audit["policy_violations"]
