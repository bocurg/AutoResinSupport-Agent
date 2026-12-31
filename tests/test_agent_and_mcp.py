"""Unit tests for portable bundled template, conversational AI tools, and MCP stdio server."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from mini_support.agent_tools import OPENAI_TOOL_SCHEMAS, SupportAgentSession
from mini_support.formats.chitubox import read_records
from mini_support.formats.chitubox_writer import (
    StandaloneSupportTemplate,
    read_model_triangles,
)


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    header = b"mini-support test stl".ljust(80, b"\x00")
    out = bytearray(header)
    out.extend(struct.pack("<I", len(tris)))
    for tri in tris:
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        nl = float(np.linalg.norm(n))
        n = n / nl if nl > 1e-12 else np.array([0.0, 0.0, 1.0])
        out.extend(struct.pack("<12fH", *n, *tri[0], *tri[1], *tri[2], 0))
    path.write_bytes(bytes(out))


def _make_slab_stl(path: Path) -> Path:
    hx, hy, hz = 8.0, 5.0, 1.5
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    _write_binary_stl(path, v[f])
    return path


def test_bundled_template_and_conversational_session(tmp_path: Path) -> None:
    # Verify bundled 112 KB template loads with zero external fixture references!
    tpl = StandaloneSupportTemplate.from_bundled()
    assert len(tpl.records) == 6
    assert len(tpl.geometry_chunks) == 6

    stl = _make_slab_stl(tmp_path / "armor_plate.stl")
    session = SupportAgentSession(default_out_dir=tmp_path / "outs")

    info = session.dispatch("inspect_model", {"stl_path": str(stl)})
    assert info["triangles"] == 12

    ori = session.dispatch("recommend_orientation", {"stl_path": str(stl), "top_k": 3})
    assert len(ori["top_recommendations"]) == 3

    gen1 = session.dispatch("generate_supports", {"stl_path": str(stl), "tier": "Thin", "rx_deg": 30.0, "ry_deg": 0.0})
    p1 = Path(gen1["output_chitubox"])
    assert p1.exists()
    lay1, recs1 = read_records(p1)
    assert lay1.record_count >= 6
    tris1, _ = read_model_triangles(p1)
    assert tris1.shape == (12, 3, 3)

    # Conversational adjustment: flip side + make tips 15% thinner + disable braces -> writes new _v2 file!
    gen2 = session.dispatch(
        "adjust_last_supports",
        {"flip_rx": True, "tip_scale": 0.85, "enable_truss_bracing": False},
    )
    p2 = Path(gen2["output_chitubox"])
    assert p2.exists() and p2 != p1
    assert gen2["rotation_deg"]["rx"] == -30.0
    assert gen2["metrics"]["total_braces"] == 0

    listed = session.dispatch("list_outputs", {})
    assert listed["count"] == 2
    assert gen1["generator_version"] == "0.7.5"
    assert gen1["exported"] is True


def test_agent_blocks_export_on_audit_fail(tmp_path: Path, monkeypatch) -> None:
    import mini_support.agent_tools as at

    stl = _make_slab_stl(tmp_path / "fail_case.stl")
    session = SupportAgentSession(default_out_dir=tmp_path / "outs")

    def fake_gen(*args, **kwargs):
        return (
            [],
            [],
            {
                "generator_version": "0.7.5",
                "total_supports": 0,
                "total_braces": 0,
                "total_contact_area_mm2": 0.0,
                "island_births_detected": 1,
                "island_audit": {"passed": False, "unanchored_count": 1, "total_islands": 1},
                "engineering_audit": {"status": "FAIL", "errors": ["unanchored_islands"]},
            },
        )

    monkeypatch.setattr(at, "generate_deterministic_supports", fake_gen)
    res = session.dispatch("generate_supports", {"stl_path": str(stl), "rx_deg": 0.0, "ry_deg": 0.0})
    assert res["exported"] is False
    assert res["output_chitubox"] is None
    assert res["audit_status"] == "FAIL"
    assert Path(res["report_json"]).exists()
    assert not list((tmp_path / "outs").glob("*.chitubox"))


def test_cli_chat_api_key_provider_isolation(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import cli_chat

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert cli_chat._resolve_api_key("", "deepseek", "") == ""
    assert cli_chat._resolve_api_key("", "openai", "") == "sk-openai-secret"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-secret")
    assert cli_chat._resolve_api_key("", "deepseek", "") == "sk-ds-secret"


def test_mcp_stdio_server_roundtrip(tmp_path: Path) -> None:
    stl = _make_slab_stl(tmp_path / "mcp_test.stl")
    server_script = Path(__file__).resolve().parent.parent / "scripts" / "mcp_server.py"
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect_model", "arguments": {"stl_path": str(stl)}}},
    ]
    stdin_payload = "\n".join(json.dumps(m) for m in msgs) + "\n"
    proc = subprocess.run(
        [sys.executable, str(server_script)],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["result"]["serverInfo"]["name"] == "mini-support"
    tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
    assert set(tool_names) == {t["function"]["name"] for t in OPENAI_TOOL_SCHEMAS}
    inspect_res = json.loads(lines[2]["result"]["content"][0]["text"])
    assert inspect_res["triangles"] == 12
