"""LYS project reader/writer (read-only baseline).

Adds ``read_lys_bytes`` so archive members can be parsed read-only without
writing temporary copies into source folders.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import copy
import hashlib
import json
import logging
import math
import struct

import msgpack

LOGGER = logging.getLogger(__name__)

APP_ID = b"a8ee1146-8d03-4b69-8a67-59009a3f9ee7"


@dataclass
class LysProject:
    source_path: Path
    prefix_before_manifest: bytes
    manifest_padding: bytes
    manifest: dict[str, Any]
    files: dict[str, bytes]
    scene: dict[str, Any]
    payload: bytes = b""
    source_hash: str = ""


def _find_json_header(data: bytes) -> tuple[int, int]:
    marker = data.find(b'"mangoFiles"')
    candidates: list[int] = []
    if marker >= 0:
        start = data.rfind(b"{", 0, marker + 1)
        if start >= 0:
            candidates.append(start)

    candidates.extend(i for i, b in enumerate(data) if b == 123)

    seen: set[int] = set()
    for start in candidates:
        if start in seen:
            continue
        seen.add(start)

        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(data)):
            c = data[i]
            if in_string:
                if escaped:
                    escaped = False
                elif c == 92:
                    escaped = True
                elif c == 34:
                    in_string = False
                continue
            if c == 34:
                in_string = True
            elif c == 123:
                depth += 1
            elif c == 125:
                depth -= 1
                if depth == 0:
                    raw = data[start:i + 1]
                    try:
                        obj = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        break
                    if (
                        isinstance(obj, dict)
                        and isinstance(obj.get("mangoFiles"), dict)
                        and "scene.bin" in obj["mangoFiles"]
                    ):
                        return start, i + 1
                    break
    raise ValueError("LYS manifest JSON header not found")


def _decode_scene(blob: bytes) -> bytes:
    import numpy as np
    arr = np.frombuffer(blob, dtype=np.uint8)
    k = np.frombuffer(APP_ID, dtype=np.uint8)
    idx = np.arange(len(arr)) % len(k)
    return ((arr.astype(np.int16) - k[idx].astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()


def _encode_scene(raw: bytes) -> bytes:
    import numpy as np
    arr = np.frombuffer(raw, dtype=np.uint8)
    k = np.frombuffer(APP_ID, dtype=np.uint8)
    idx = np.arange(len(arr)) % len(k)
    return ((arr.astype(np.int16) + k[idx].astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()


def _span_number(value: Any) -> int:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    raise ValueError(f"Invalid payload span value: {value!r}")


def _framed_header(prefix: bytes, manifest_length: int) -> bool:
    if len(prefix) != 16:
        return False
    marker, total, body, length = struct.unpack("<4I", prefix)
    return (
        marker == 4
        and length == manifest_length
        and body == 4 + ((length + 3) // 4) * 4
        and total == body + 4
    )


def read_lys_bytes(
    data: bytes,
    source_path: str | Path = "<memory>",
    *,
    verify_integrity: bool = True,
    keep_mesh_files: bool = True,
) -> LysProject:
    js, je = _find_json_header(data)
    manifest = json.loads(data[js:je].decode("utf-8"))
    if js == 16 and data[:4] == struct.pack("<I", 4):
        if not _framed_header(data[:js], je - js):
            raise ValueError("Invalid framed header lengths")

    entries = manifest.get("mangoFiles")
    if not isinstance(entries, dict) or "scene.bin" not in entries:
        raise ValueError("scene.bin not found")
    spans = []
    for name, info in entries.items():
        if not isinstance(info, dict):
            raise ValueError(f"Invalid payload metadata: {name}")
        offset, size = _span_number(info.get("offset")), _span_number(info.get("size"))
        spans.append((offset, offset + size, name))
    spans.sort()
    end = 0
    for start, stop, name in spans:
        if start < end:
            raise ValueError(f"Overlapping payload: {name}")
        end = stop

    boundary = je
    while boundary < len(data) and data[boundary] == 0:
        boundary += 1
    candidates = []
    boundaries: list[int] | range = range(je, boundary + 1)
    if _framed_header(data[:js], je - js):
        framed_start = 16 + ((je - js + 3) // 4) * 4
        if data[je:framed_start] != b"\0" * (framed_start - je):
            raise ValueError("Invalid framed header padding")
        boundaries = [framed_start]

    for data_start in boundaries:
        if data_start + end > len(data):
            continue
        files: dict[str, bytes] = {}
        for name, info in entries.items():
            if not keep_mesh_files and not verify_integrity and name != "scene.bin":
                continue
            off = data_start + _span_number(info["offset"])
            sz = _span_number(info["size"])
            files[name] = data[off:off + sz]
        try:
            scene = msgpack.unpackb(
                _decode_scene(files["scene.bin"]),
                raw=False,
                strict_map_key=False,
            )
            if not isinstance(scene, dict):
                continue
            if verify_integrity:
                for name, info in entries.items():
                    integrity = info.get("integrity", {})
                    if not isinstance(integrity, dict):
                        raise ValueError("Invalid integrity metadata")
                    expected = integrity.get("hash")
                    if expected and hashlib.sha256(files[name]).hexdigest() != expected:
                        raise ValueError("Payload integrity mismatch")
        except (ValueError, TypeError, msgpack.UnpackException):
            continue
        if not keep_mesh_files:
            files = {"scene.bin": files["scene.bin"]}
        candidates.append((data_start, files, scene))
    if len(candidates) != 1:
        raise ValueError("Invalid or ambiguous LYS payload boundary/integrity")
    data_start, files, scene = candidates[0]

    return LysProject(
        source_path=Path(source_path),
        prefix_before_manifest=data[:js],
        manifest_padding=data[je:data_start],
        manifest=manifest,
        files=files,
        scene=scene,
        payload=data[data_start:] if keep_mesh_files else b"",
        source_hash=hashlib.sha256(data).hexdigest(),
    )


def read_lys(
    path: str | Path,
    *,
    verify_integrity: bool = True,
    keep_mesh_files: bool = True,
) -> LysProject:
    resolved = Path(path).resolve()
    data = resolved.read_bytes()
    return read_lys_bytes(
        data,
        resolved,
        verify_integrity=verify_integrity,
        keep_mesh_files=keep_mesh_files,
    )


def support_map(project: LysProject) -> dict[str, dict[str, Any]]:
    return (
        project.scene
        .get("supports", {})
        .get("present", {})
        .get("byId", {})
    )


def clone_project(project: LysProject) -> LysProject:
    return copy.deepcopy(project)


def set_support(
    project: LysProject,
    support_id: str,
    value: dict[str, Any],
    *,
    lock_contact: bool = True,
) -> None:
    previous = support_map(project)[support_id]
    replacement = copy.deepcopy(value)
    if replacement.get("id", support_id) != support_id:
        raise ValueError("Support ID mismatch")
    if lock_contact:
        old, new = previous.get("tip"), replacement.get("tip")
        if old != new:
            if not (
                isinstance(old, dict)
                and isinstance(new, dict)
                and all(
                    math.isclose(old[k], new[k], rel_tol=0, abs_tol=1e-9)
                    for k in ("x", "y", "z")
                )
            ):
                raise ValueError("Contact point is locked")
        replacement["tip"] = copy.deepcopy(old)
    support_map(project)[support_id] = replacement


def _update_integrity(info: dict[str, Any], blob: bytes) -> None:
    digest = hashlib.sha256(blob).hexdigest()
    integrity = info.get("integrity")
    if isinstance(integrity, dict):
        integrity["hash"] = digest
        if "blocks" in integrity:
            block_size = integrity.get("blockSize")
            if block_size is None and len(integrity["blocks"]) <= 1:
                integrity["blocks"] = [digest]
            elif type(block_size) is int and block_size > 0:
                integrity["blocks"] = [
                    hashlib.sha256(blob[i:i + block_size]).hexdigest()
                    for i in range(0, len(blob), block_size)
                ]
            else:
                raise ValueError("Unsupported integrity block layout")


def write_lys(project: LysProject, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    if out_path.resolve() == project.source_path.resolve() or out_path.exists():
        raise FileExistsError("Copy-on-write requires a new output path")
    source_bytes = project.source_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    if project.source_hash and source_hash != project.source_hash:
        raise ValueError("Source changed since read")
    files = dict(project.files)
    raw_scene = msgpack.packb(project.scene, use_bin_type=True)
    files["scene.bin"] = _encode_scene(raw_scene)

    manifest = copy.deepcopy(project.manifest)
    ordered = sorted(
        manifest["mangoFiles"].items(),
        key=lambda kv: int(kv[1].get("offset", 0)),
    )

    old_end = 0
    payload = bytearray()
    for name, info in ordered:
        old_offset, old_size = _span_number(info["offset"]), _span_number(info["size"])
        payload += project.payload[old_end:old_offset]
        blob = files[name]
        info["offset"] = str(len(payload)) if isinstance(info["offset"], str) else len(payload)
        info["size"] = str(len(blob)) if isinstance(info["size"], str) else len(blob)
        if blob != project.payload[old_offset:old_offset + old_size]:
            _update_integrity(info, blob)
        payload += blob
        old_end = old_offset + old_size
    payload += project.payload[old_end:]

    manifest_bytes = json.dumps(
        manifest,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    prefix, padding = project.prefix_before_manifest, project.manifest_padding
    if len(prefix) == 16 and _framed_header(prefix, struct.unpack("<4I", prefix)[3]):
        size = len(manifest_bytes)
        aligned = ((size + 3) // 4) * 4
        prefix = struct.pack("<4I", 4, aligned + 8, aligned + 4, size)
        padding = b"\0" * (aligned - size)
    out = prefix + manifest_bytes + padding + bytes(payload)
    with out_path.open("xb") as stream:
        stream.write(out)
    return out_path
