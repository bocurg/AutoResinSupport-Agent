"""v0.7.9 A tests: Epic small-scale sparse/lightweight rules, auto-on-plate, and half-layer merge."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from mini_support.formats.stl import write_stl_triangles
from mini_support.generator.config import (
    V078Config,
    V079Config,
    build_v072_config,
    build_v073_config,
    build_v074_config,
    build_v075_config,
    build_v076_config,
    build_v077_config,
    build_v078_config,
    build_v079_config,
)
from test_generator import _box_tris as box
from test_generator_v073 import pedestal
from test_generator_v074 import generate


def test_presets_frozen_and_v079_sparse_defaults():
    for build, digest in (
        (build_v072_config, "338a7fa7cd3796dd8d2c44ac4e221b0b6407442e106a538b038ec5e37c5c1224"),
        (build_v073_config, "5b2469909413aa9780adad07dd107bdec301b56b5407b53cdf7ca525ad87a806"),
        (build_v074_config, "64569ee444188010dacb3aa3119782578aa8667f211095a8c18169f985529900"),
        (build_v075_config, "b77fb6cb93aebe4345d5d146ce66d46004f9e7593d18cf27b0792fc0f6bd15d5"),
        (build_v076_config, "3585e7b9cc26136e57e8cd696e6ac03a098a7f389c659333a93335ede64f5fa2"),
    ):
        assert hashlib.sha256(json.dumps(asdict(build()), sort_keys=True).encode()).hexdigest() == digest

    cfg_std = build_v079_config(epic=False, epic_sparse=False)
    v078 = build_v078_config(epic=False)
    for k, v in asdict(v078).items():
        assert getattr(cfg_std, k) == ("0.7.9" if k == "generator_version" else v)
    assert isinstance(cfg_std, V078Config) and isinstance(cfg_std, V079Config)
    assert not cfg_std.epic_sparse

    cfg_sparse = build_v079_config(epic=True, on_plate=True)
    assert cfg_sparse.epic_sparse
    assert cfg_sparse.area_capacity_k < v078.area_capacity_k
    assert cfg_sparse.front_span_mm > v078.front_span_mm
    assert cfg_sparse.self_carrying_min_host_area_mm2 == pytest.approx(0.15)
    assert cfg_sparse.self_carrying_max_layers == 3
    assert cfg_sparse.epic_bridges_islands_only
    with pytest.raises(ValueError):
        build_v079_config(mode="B")


def test_v079_auto_on_plate_for_flush_epic_pedestal(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import auto_support_stl as cli

    src = tmp_path / "epic_pedestal.stl"
    write_stl_triangles(src, pedestal())
    res = cli.process_one_stl(
        src, tmp_path / "epic_pedestal_v079A.chitubox",
        v079_mode="A", export_stl=False, overwrite=True,
    )
    assert res["epic"] is True
    assert res["epic_sparse"] is True
    assert res["on_plate"] is True
    assert res["auto_on_plate"] is True
    assert res["z_lift_mm"] == 0.0
    assert res["support_report"]["island_audit"]["unanchored_count"] == 0
    assert res["support_report"]["island_audit"]["anchored_direct_to_plate"] >= 1
    assert res["exported"] is True

    # Opting out of auto-on-plate keeps it lifted.
    res_lifted = cli.process_one_stl(
        src, tmp_path / "epic_pedestal_lifted.chitubox",
        v079_mode="A", auto_on_plate=False, export_stl=False, overwrite=True,
    )
    assert res_lifted["on_plate"] is False
    assert res_lifted["auto_on_plate"] is False


def test_v079_sparse_auto_for_baseless_small_model_and_off_for_large(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import auto_support_stl as cli

    small = tmp_path / "small.stl"
    write_stl_triangles(small, box(0, 0, 5, 4, 4, 10))
    res_small = cli.process_one_stl(
        small, tmp_path / "small_v079A.chitubox",
        v079_mode="A", export_stl=False, overwrite=True,
    )
    assert res_small["epic"] is False
    assert res_small["epic_sparse"] is True
    assert res_small["on_plate"] is False

    large = tmp_path / "large.stl"
    write_stl_triangles(large, box(0, 0, 12, 8, 8, 24))
    res_large = cli.process_one_stl(
        large, tmp_path / "large_v079A.chitubox",
        v079_mode="A", export_stl=False, overwrite=True,
    )
    assert res_large["epic_sparse"] is False


def test_v079_epic_sparse_self_carrying_small_host_micro_bump():
    # A 1.6 x 1.6 mm plate-anchored Epic column (area 2.56 mm^2 < 4.0 mm^2 hero threshold)
    # with a tiny 0.12 x 0.12 mm bump hanging 0.03 mm (1 layer) below a stepped shelf.
    # In v0.7.9 epic_sparse, this 1-layer micro-bump self-carries on the verified 2.56 mm^2 host.
    body = box(0.0, 0.0, 1.25, 1.6, 1.6, 2.5)
    shelf = box(0.88, 0.0, 1.83, 0.24, 0.24, 0.9)
    bump = box(0.92, 0.0, 1.37, 0.12, 0.12, 0.06)
    tris = np.r_[body, shelf, bump]
    cfg = build_v079_config(on_plate=True, epic=True, epic_sparse=True)
    _, _, rep = generate(tris, cfg)
    assert rep["island_audit"]["unanchored_count"] == 0
    assert not rep["engineering_audit"]["errors"]
    assert "v079_features" in rep["engineering_audit"]
