"""Exercise the real loopback HTTP server, file formats and versioned generation."""
import hashlib
import http.client
import json
from pathlib import Path
import re
import sys
from threading import Thread
from urllib.parse import quote, unquote

import numpy as np
import pytest

from mini_support.agent_tools import OPENAI_TOOL_SCHEMAS, SupportAgentSession, build_config_with_overrides
from mini_support.formats.stl import read_stl_triangles, write_stl_triangles
from mini_support.generator.face_mask import FaceMask, save_face_mask
from mini_support.llm_client import ConversationalSupportAgent
from test_generator import _box_tris


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import web_app
    session = SupportAgentSession(tmp_path / "output")
    agent = ConversationalSupportAgent(session)
    httpd = web_app.ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(agent))
    thread = Thread(target=httpd.serve_forever, args=(.02,), daemon=True)
    thread.start()
    host, port = httpd.server_address

    def call(route, body=None, origin=True, *, headers=None, expect=200):
        conn = http.client.HTTPConnection(host, port, timeout=90)
        h = {"Content-Type": "application/json"}
        if origin:
            h["Origin"] = f"http://{host}:{port}" if origin is True else origin
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        conn.request("GET" if body is None else "POST", route, None if body is None else raw,
                     {**h, **(headers or {})})
        response = conn.getresponse()
        data = response.read()
        conn.close()
        assert response.status == expect, data[:500]
        if response.headers.get_content_type() == "application/json":
            return json.loads(data)
        return response.headers, data

    try:
        yield call, session
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "小件.stl"
    tri = _box_tris(0, 0, 0, 3, 3, 2)
    write_stl_triangles(path, tri)
    bottom = (tri[:, :, 2] < -.99).all(1)
    mask = FaceMask(hashlib.sha256(path.read_bytes()).hexdigest(), bottom, ~bottom, "strong")
    return path, mask


def test_offline_page_and_assets(studio):
    call, _ = studio
    assert b"/face-painter" in call("/")[1]
    h, page = call("/face-painter", origin=False)
    assert h.get_content_type() == "text/html"
    assert "default-src 'self'" in h["Content-Security-Policy"]
    assert b"webgl" in page.lower()
    for name in ["painter.css", "viewport.js", "painter.js", "mesh-worker.js", "geometry.js"]:
        _, data = call("/face-painter/" + name)
        assert not re.search(rb"https?://|(?:href|src)=['\"]//", data + page)


def test_mesh_exact_order_upload_and_origin(studio, model, tmp_path):
    call, _ = studio
    path, _ = model
    # An additional degenerate triangle must retain its raw id.
    t = read_stl_triangles(path)
    source = tmp_path / "duplicate.STL"
    write_stl_triangles(source, np.concatenate([t[3:], t[:3], np.zeros((1, 3, 3))]))
    body = dict(stl_path=str(source))
    headers, data = call("/api/mesh", body)
    assert headers["X-STL-SHA256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert int(headers["X-Face-Count"]) == 13
    assert json.loads(headers["X-BBox"]) == [[-1.5,-1.5,-1], [1.5,1.5,1]]
    assert data == read_stl_triangles(source).astype("<f4").tobytes()
    upload, same = call("/api/mesh", source.read_bytes(), headers={
        "Content-Type":"application/octet-stream", "X-STL-Name":quote("样本.stl")})
    assert same == data
    assert Path(unquote(upload["X-STL-Path"])).read_bytes() == source.read_bytes()
    call("/api/mesh", dict(stl_path=str(tmp_path / "bad.txt")), expect=400)
    for bad in [False, "null", "http://localhost:1", "http://127.0.0.1:8080@other.test"]:
        call("/api/mesh", body, origin=bad, expect=403)
    call("/api/mesh", body, headers={"Host":"untrusted.test"}, origin="http://untrusted.test", expect=403)
    call("/api/mesh", body, headers={"Content-Length":str(151*1024**2)}, expect=400)


def test_mask_roundtrip_workbench_and_direct(studio, model):
    call, session = studio
    path, mask = model
    source = dict(stl_path=str(path))
    painted = dict(**source, face_mask=mask.to_dict())
    saved = call("/api/face-mask/save", painted)
    target = Path(saved["face_mask_path"])
    assert json.loads(target.read_text()) == mask.to_dict()
    loaded = call("/api/face-mask/load", dict(**source, face_mask_path=str(target)))
    assert loaded["face_mask"] == mask.to_dict()
    assert call("/api/face-mask/status", source)["sacrificial"] == 2
    call("/api/face-mask/save", dict(**painted, face_mask_path=str(path)), expect=400)
    invalid = dict(mask.to_dict(), protected_rle=mask.to_dict()["sacrificial_rle"])
    call("/api/face-mask/apply", dict(**source, face_mask=invalid), expect=400)
    res = call("/api/direct", dict(**painted, action="thin", rx_deg=0, ry_deg=0, epic_scale=False,
                                  export_stl=True))["result"]
    assert res["generator_version"] == "0.8.1"
    assert res["rotation_deg"]["rx"] == 0 and not res["epic_scale"]
    assert res["exported"] and res["sacrificial_strength"] == "strong"
    for key in ("report_json", "output_chitubox", "output_stl"):
        assert Path(res[key]).is_file()
    assert json.loads(Path(res["report_json"]).read_text(encoding="utf-8"))["mask_stl_sha256"] == mask.stl_sha256
    assert any(c["diameter"] == .42 for c in res["metrics"]["engineering_audit"]["mask_contacts"])
    next_result = call("/api/direct", dict(**source, action="standard", rx_deg=0))["result"]
    assert next_result["mask_stl_sha256"] == mask.stl_sha256 and next_result["tier"] == "Standard"
    assert session.last_params["face_mask"] == mask.to_dict()
    path.write_bytes(b"!" + path.read_bytes()[1:])
    call("/api/direct", dict(**source, action="thin", rx_deg=0), expect=400)
    call("/api/face-mask/load", dict(**source, face_mask_path=str(target)), expect=400)


def test_agent_preserves_annotations_across_adjustments(model, tmp_path):
    path, mask = model
    session = SupportAgentSession(tmp_path / "out")
    target = tmp_path / "test.face_mask.json"
    save_face_mask(target, mask)
    initial = session.generate_supports(stl_path=path, face_mask_path=target, rx_deg=0, epic_scale=True)
    assert initial["epic_scale"] and initial["generator_version"] == "0.8.1"
    save_face_mask(target, FaceMask(mask.stl_sha256, mask.user_protected, mask.user_sacrificial))
    updated = session.adjust_last_supports(rx_deg=180, sparse=True)
    assert updated["mask_stl_sha256"] == mask.stl_sha256
    assert updated["sacrificial_strength"] == "strong" and updated["sparse"]
    assert session.last_params["face_mask"] == mask.to_dict()
    altered = tmp_path / "other.stl"
    altered.write_bytes(b"!" + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="SHA256"):
        session.adjust_last_supports(stl_path=altered)
    assert session.last_params["stl_path"] == str(path)


def test_agent_options_and_plate_export(model, tmp_path):
    cfg = build_config_with_overrides("Thin", dict(epic_scale=True, sparse=True, on_plate=True))
    assert cfg.epic_scale and cfg.on_plate and cfg.sparse
    for entry in OPENAI_TOOL_SCHEMAS:
        tool = entry["function"]
        if tool["name"] in ("generate_supports", "adjust_last_supports"):
            assert {"epic_scale","face_mask_path","sacrificial_strength","sparse"} <= tool["parameters"]["properties"].keys()
    session = SupportAgentSession(tmp_path / "output")
    r = session.generate_supports(stl_path=model[0], rx_deg=0, on_plate=True, export_stl=True)
    assert r["on_plate"] and r["z_lift_mm"] == 0 and Path(r["output_stl"]).is_file()


def test_sidecar_save_folder_list_and_batch(studio, tmp_path):
    import time
    from mini_support.generator.face_mask import sidecar_mask_path

    call, session = studio
    folder = tmp_path / "batch_models"
    folder.mkdir()
    tri = _box_tris(0, 0, 0, 3, 3, 2)
    stl_a = folder / "part_a.stl"
    stl_b = folder / "part_b.stl"
    write_stl_triangles(stl_a, tri)
    write_stl_triangles(stl_b, tri)

    bottom = (tri[:, :, 2] < -0.99).all(1)
    mask_a = FaceMask(hashlib.sha256(stl_a.read_bytes()).hexdigest(), bottom, ~bottom, "strong")

    # 1. Save writes sidecar <stem>.face_mask.json directly beside STL and supports overwrite update.
    saved = call("/api/face-mask/save", dict(stl_path=str(stl_a), face_mask=mask_a.to_dict()))
    expected_sidecar = sidecar_mask_path(stl_a)
    assert saved["saved_beside"] is True
    assert Path(saved["face_mask_path"]) == expected_sidecar
    assert expected_sidecar.is_file()

    # Re-save updated strength (medium) overwrites cleanly.
    mask_a2 = FaceMask(mask_a.stl_sha256, bottom, ~bottom, "medium")
    saved2 = call("/api/face-mask/save", dict(stl_path=str(stl_a), face_mask=mask_a2.to_dict()))
    assert Path(saved2["face_mask_path"]) == expected_sidecar
    assert json.loads(expected_sidecar.read_text(encoding="utf-8"))["sacrificial_strength"] == "medium"

    # 2. Fresh session status auto-discovers sidecar beside STL.
    session.bound_masks.clear()
    st = call("/api/face-mask/status", dict(stl_path=str(stl_a), include_mask=True))
    assert st["bound"] is True and st["source"] == "sidecar" and st["strength"] == "medium"

    # 3. Folder listing shows both STLs with sidecar status.
    fl = call("/api/folder/list", dict(path=str(folder)))
    assert Path(fl["folder"]) == folder.resolve()
    by_name = {f["name"]: f for f in fl["files"]}
    assert by_name["part_a.stl"]["sidecar_valid"] is True and by_name["part_a.stl"]["sacrificial"] == 2
    assert by_name["part_b.stl"]["has_sidecar"] is False

    # 4. Batch run (only_masked=True) processes only part_a.stl with its sidecar mask.
    out_masked = tmp_path / "batch_out_masked"
    start1 = call("/api/batch/start", dict(
        folder_path=str(folder), only_masked=True, out_dir=str(out_masked),
        tier="Thin", rx_deg=0, ry_deg=0, epic_scale=False, export_stl=True,
    ))
    assert start1["total"] == 1
    for _ in range(120):
        poll = call(f"/api/batch/status?job_id={start1['job_id']}", origin=False)
        if poll["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert poll["status"] == "done" and poll["done"] == 1 and poll["masked_count"] == 1
    assert poll["items"][0]["name"] == "part_a.stl" and poll["items"][0]["mask_used"] is True
    assert poll["items"][0]["exported"] is True
    assert Path(poll["summary_json"]).is_file()

    # 5. Batch run (only_masked=False) processes both models (part_a with sidecar, part_b without).
    out_all = tmp_path / "batch_out_all"
    start2 = call("/api/batch/start", dict(
        folder_path=str(folder), only_masked=False, out_dir=str(out_all),
        tier="Thin", rx_deg=0, ry_deg=0, epic_scale=False, export_stl=False,
    ))
    assert start2["total"] == 2
    for _ in range(120):
        poll2 = call(f"/api/batch/status?job_id={start2['job_id']}", origin=False)
        if poll2["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert poll2["status"] == "done" and poll2["done"] == 2 and poll2["masked_count"] == 1
    assert poll2["exported_count"] == 2


@pytest.mark.parametrize("version", ["v080", "v081"])
def test_cli_batch_autodiscovers_sidecar_mask(tmp_path, version):
    import subprocess
    from mini_support.generator.face_mask import sidecar_mask_path

    folder = tmp_path / "cli_batch"
    out_dir = tmp_path / "cli_out"
    folder.mkdir()
    tri = _box_tris(0, 0, 0, 3, 3, 2)
    stl_a = folder / "alpha.stl"
    stl_b = folder / "beta.stl"
    write_stl_triangles(stl_a, tri)
    write_stl_triangles(stl_b, tri)
    bottom = (tri[:, :, 2] < -0.99).all(1)
    mask_a = FaceMask(hashlib.sha256(stl_a.read_bytes()).hexdigest(), bottom, ~bottom, "strong")
    save_face_mask(sidecar_mask_path(stl_a), mask_a)

    wt = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(wt / "scripts" / "auto_support_stl.py"),
         "--in", str(folder), "--out-dir", str(out_dir),
         f"--{version}-mode", "A", "--rx", "0", "--ry", "0", "--no-epic-scale", "--no-export-stl"],
        capture_output=True, text=True, check=True,
    )
    assert "mask=alpha.face_mask.json" in proc.stdout
    rep_a = json.loads((out_dir / f"alpha_thin_selective_dogleg_truss_{version}A.report.json").read_text(encoding="utf-8"))
    rep_b = json.loads((out_dir / f"beta_thin_selective_dogleg_truss_{version}A.report.json").read_text(encoding="utf-8"))
    assert rep_a["mask_stl_sha256"] == mask_a.stl_sha256
    assert rep_a["sacrificial_strength"] == "strong"
    assert rep_b["mask_stl_sha256"] is None
