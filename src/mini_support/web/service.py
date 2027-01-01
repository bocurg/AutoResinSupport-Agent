"""File boundary shared by both local studio entry points."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import quote, unquote

import numpy as np

from ..formats.stl import parse_stl_triangles
from ..generator.face_mask import sidecar_mask_path, validate_face_mask

MAX_STL = 150 * 1024 * 1024
MAX_JSON = 48 * 1024 * 1024
ASSETS = Path(__file__).parent
STATIC = {
    "/face-painter": ("index.html", "text/html"),
    "/face-painter/": ("index.html", "text/html"),
    "/face-painter/painter.css": ("painter.css", "text/css"),
    **{f"/face-painter/{name}.js": (f"{name}.js", "text/javascript")
       for name in ("painter", "viewport", "geometry", "mesh-worker")},
}


def local_file(value, suffix, limit, *, new=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("需要本地文件路径")
    path = Path(value.strip().strip('"')).expanduser()
    if (str(path).startswith(("//", "\\\\")) or ":" in str(path)[len(path.drive):]
            or not path.name.lower().endswith(suffix)):
        raise ValueError(f"请选择本机 {suffix} 文件")
    path = path.resolve()
    if not path.name.lower().endswith(suffix) or str(path).startswith(("//", "\\\\")):
        raise ValueError("无效的本地文件路径")
    if not new:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size > limit:
            raise ValueError(f"文件超过 {limit // 1024**2} MB")
    return path


def local_dir(value, *, create=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("需要本地文件夹或 STL 路径")
    path = Path(value.strip().strip('"')).expanduser()
    if str(path).startswith(("//", "\\\\")) or ":" in str(path)[len(path.drive):]:
        raise ValueError("请选择本机路径")
    path = path.resolve()
    if str(path).startswith(("//", "\\\\")):
        raise ValueError("无效的本机路径")
    if path.is_file() and path.name.lower().endswith(".stl"):
        path = path.parent
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def folder_list(path_str):
    folder = local_dir(path_str)
    stls = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(".stl")),
        key=lambda p: p.name.lower(),
    )
    items = []
    for p in stls:
        sidecar = sidecar_mask_path(p)
        entry = {
            "name": p.name,
            "path": str(p),
            "sidecar_path": str(sidecar),
            "has_sidecar": sidecar.is_file(),
            "sidecar_valid": False,
            "sacrificial": 0,
            "protected": 0,
            "strength": "medium",
        }
        if sidecar.is_file():
            try:
                raw_json = json.loads(read_limited(sidecar, MAX_JSON).decode("utf-8-sig"))
                digest = hashlib.sha256(read_limited(p, MAX_STL)).hexdigest()
                if raw_json.get("schema_version") == 1 and raw_json.get("stl_sha256") == digest:
                    entry["sidecar_valid"] = True
                    entry["sacrificial"] = sum(int(r[1]) for r in raw_json.get("sacrificial_rle", []))
                    entry["protected"] = sum(int(r[1]) for r in raw_json.get("protected_rle", []))
                    entry["strength"] = str(raw_json.get("sacrificial_strength") or "medium")
            except (OSError, ValueError, KeyError, TypeError):
                entry["sidecar_valid"] = False
        items.append(entry)
    return {"folder": str(folder), "files": items}


def native_pick_path(kind: str, initial_dir: str = "") -> str | None:
    """Open a native OS file/folder picker and return the real local filesystem path."""
    if sys.platform != "win32":
        raise RuntimeError("Native picker is only available on Windows")
    if kind not in ("stl", "folder", "mask"):
        raise ValueError(f"Unsupported picker kind: {kind}")
    init = ""
    if isinstance(initial_dir, str) and initial_dir.strip():
        try:
            p = Path(initial_dir.strip().strip('"')).expanduser().resolve()
            if p.is_file():
                p = p.parent
            if p.is_dir():
                init = str(p)
        except OSError:
            init = ""
    if kind == "folder":
        body = (
            "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog;"
            "$dlg.Description = '选择模型所在文件夹 / Select STL Model Folder';"
            "$dlg.ShowNewFolderButton = $true;"
            "if ($env:MINI_INIT_DIR -and (Test-Path $env:MINI_INIT_DIR)) { $dlg.SelectedPath = $env:MINI_INIT_DIR };"
            "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.SelectedPath }"
        )
    elif kind == "mask":
        body = (
            "$dlg = New-Object System.Windows.Forms.OpenFileDialog;"
            "$dlg.Title = '选择选面文件 / Select Face Mask JSON';"
            "$dlg.Filter = 'Face Mask (*.face_mask.json)|*.face_mask.json|JSON (*.json)|*.json';"
            "$dlg.CheckFileExists = $true;"
            "if ($env:MINI_INIT_DIR -and (Test-Path $env:MINI_INIT_DIR)) { $dlg.InitialDirectory = $env:MINI_INIT_DIR };"
            "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.FileName }"
        )
    else:
        body = (
            "$dlg = New-Object System.Windows.Forms.OpenFileDialog;"
            "$dlg.Title = '选择 STL 模型 / Select STL Model';"
            "$dlg.Filter = 'STL Models (*.stl)|*.stl|All Files (*.*)|*.*';"
            "$dlg.CheckFileExists = $true;"
            "if ($env:MINI_INIT_DIR -and (Test-Path $env:MINI_INIT_DIR)) { $dlg.InitialDirectory = $env:MINI_INIT_DIR };"
            "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.FileName }"
        )
    ps_script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;"
        "Add-Type -AssemblyName System.Windows.Forms;"
        "[System.Windows.Forms.Application]::EnableVisualStyles();"
        "$owner = New-Object System.Windows.Forms.Form;"
        "$owner.TopMost = $true; $owner.StartPosition = 'CenterScreen';"
        "$owner.Width = 1; $owner.Height = 1; $owner.ShowInTaskbar = $false;"
        "$owner.Opacity = 0; $owner.Show(); $owner.Activate();"
        f"try {{ {body} }} finally {{ $owner.Close(); $owner.Dispose() }}"
    )
    env = dict(os.environ)
    env["MINI_INIT_DIR"] = init
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or "Windows 文件选择对话框启动失败").strip())
    chosen = proc.stdout.strip()
    return chosen or None


def read_limited(path, limit):
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("文件过大")
    return data


def mesh_response(session, path=None, *, upload=None, filename=""):
    if upload is None:
        path = local_file(path, ".stl", MAX_STL)
        data = read_limited(path, MAX_STL)
    else:
        name = unquote(filename)
        if (not name.lower().endswith(".stl") or any(c in name for c in '\\/:*?"<>|')
                or any(ord(c) < 32 for c in name)):
            raise ValueError("请拖入 STL 文件")
        data = upload
    digest = hashlib.sha256(data).hexdigest()
    triangles = parse_stl_triangles(data).astype("<f4")
    if not np.isfinite(triangles).all():
        raise ValueError("STL 包含无效坐标")
    if upload is not None:
        # Preserve the exact bytes, including facets with zero area and the STL header.
        folder = session.default_out_dir / "uploads" / digest
        folder.mkdir(parents=True, exist_ok=True)
        path = local_file(str(folder / name), ".stl", MAX_STL, new=True)
        is_res = getattr(os.path, "isreserved", None)
        if path.parent != folder.resolve() or (is_res(path) if is_res else path.is_reserved()):
            raise ValueError("无效的文件名")
        try:
            with path.open("xb") as f:
                f.write(data)
        except FileExistsError:
            if hashlib.sha256(read_limited(path, MAX_STL)).hexdigest() != digest:
                raise ValueError("本地同名副本已改变，请检查 uploads")
    points = triangles.reshape(-1, 3)
    headers = {
        "X-STL-SHA256": digest,
        "X-Face-Count": str(len(triangles)),
        "X-BBox": json.dumps([points.min(0).tolist(), points.max(0).tolist()]),
        "X-STL-Path": quote(str(path), safe=""),
        "X-STL-Uploaded": "1" if upload is not None else "0",
    }
    return memoryview(triangles).cast("B"), headers


def mask_request(session, action, body):
    path = local_file(body.get("stl_path"), ".stl", MAX_STL)
    data = body.get("face_mask")
    dest = body.get("face_mask_path") or body.get("mask_path")
    source_kind = "session"
    loaded_path = None
    if action == "status":
        data = session.bound_masks.get(path)
        if data is None:
            sidecar = sidecar_mask_path(path)
            if sidecar.is_file():
                try:
                    cand = json.loads(read_limited(sidecar, MAX_JSON).decode("utf-8-sig"))
                    validate_face_mask(cand, read_limited(path, MAX_STL))
                    data = cand
                    source_kind = "sidecar"
                    loaded_path = str(sidecar)
                except (OSError, ValueError):
                    return {"bound": False, "sidecar_stale": True, "face_mask_path": str(sidecar)}
            else:
                return {"bound": False}
    elif action == "load" and data is None:
        src = local_file(dest, ".face_mask.json", MAX_JSON)
        data = json.loads(read_limited(src, MAX_JSON).decode("utf-8-sig"))
        loaded_path = str(src)
    elif action not in ("load", "save", "apply"):
        raise ValueError("未知选面操作")
    mask = validate_face_mask(data, read_limited(path, MAX_STL))
    result = dict(bound=True, stl_path=str(path), strength=mask.sacrificial_strength,
                  sacrificial=int(mask.user_sacrificial.sum()), protected=int(mask.user_protected.sum()),
                  source=source_kind)
    if loaded_path:
        result["face_mask_path"] = loaded_path
    if action == "save":
        encoded = (json.dumps(mask.to_dict(), separators=(",", ":")) + "\n").encode("utf-8")
        if dest:
            target = local_file(dest, ".face_mask.json", MAX_JSON, new=True)
        else:
            target = local_file(str(sidecar_mask_path(path)), ".face_mask.json", MAX_JSON, new=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{hashlib.sha256(encoded).hexdigest()[:8]}.tmp")
        try:
            tmp.write_bytes(encoded)
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        result["face_mask_path"] = str(target)
        result["saved_beside"] = target == sidecar_mask_path(path).resolve()
    if action != "status":
        session.bind_mask(path, mask)
    if action != "status" or body.get("include_mask"):
        result["face_mask"] = mask.to_dict()
    return result
