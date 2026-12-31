"""Public test helpers for verifying serialized CHITUBOX support records and replay invariants."""
from __future__ import annotations

from mini_support.formats.chitubox import RECORD_SIZE, iter_records, locate
from mini_support.formats.chitubox_writer import (
    StandaloneSupportTemplate,
    _materialize_brace,
    _materialize_standalone,
)


def matches_records(blob: bytes, specs, braces, plate: float) -> bool:
    """Check exact writer records and baked frustum geometry against an exported .chitubox buffer."""
    layout = locate(blob)
    template = StandaloneSupportTemplate.from_bundled()
    chains = [_materialize_standalone(template, sp, plate) for sp in specs]
    chains.extend(_materialize_brace(template, br) for br in braces)
    rows = iter_records(blob, layout)
    for records, chunks in chains:
        for record, chunk in zip(records, chunks, strict=True):
            row = next(rows, None)
            if row is None:
                return False
            actual = blob[row.offset : row.offset + RECORD_SIZE]
            # Geometry pointer & byte count are patched during final packing.
            if (
                actual[:40] != record[:40]
                or actual[48:] != record[48:]
                or blob[row.geo_ptr : row.geo_ptr + row.geo_bytes] != chunk
            ):
                return False
    return next(rows, None) is None


def check_replay(profile: str, old: dict, new: dict) -> None:
    """Verify deterministic replay invariants for protected baselines and branch-reinforced profiles."""
    assert old["source_sha256"] == new["source_sha256"]
    metrics, report = new["replay"], new["report"]
    audit = report["engineering_audit"]
    assert not audit["policy_violations"]
    if profile == "protected_baseline":
        assert new["specs_sha256"] == old["specs_sha256"]
        assert new["braces_sha256"] == old["braces_sha256"]
        assert report["island_audit"] == old["report"]["island_audit"]
        assert audit["errors"] == old["report"]["engineering_audit"]["errors"]
        return
    assert report["island_audit"]["unanchored_count"] == 0
    assert audit["errors"] == []
    assert audit["support_interference_count"] == 0
    if profile == "heavy_flank":
        assert metrics["0-2"]["load"] >= 8
        assert 14 <= metrics["0-6"]["load"] <= 18
        assert metrics["0-6"]["neck"] == [0.76]
        assert metrics["0-6"]["length"] == [1.6] * 3
        assert metrics["18-24"]["area"] >= 1.15 and metrics["18-24"]["left"] >= 9
        assert metrics["24-27"]["area"] >= 0.38 and metrics["24-27"]["left"] > 0
    if profile == "thin_blade":
        assert metrics["gap"] <= 2.10
        assert audit["blade_seam_count"] == 12
        assert any(d == 0.18 and h == 0.018 for _, d, h in new["upper_contacts"])
