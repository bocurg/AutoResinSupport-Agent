"""Read-only batch scanner for loose .lys files and .zip/.7z/.rar archives."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile
from typing import Any, Iterator

import numpy as np

from ..formats.lys import LysProject, read_lys_bytes, support_map
from ..formats.lys_mesh import decode_mesh_arrays
from ..geometry.transforms import extract_resin_shrink_scale, object_to_scene, scene_vectors
from ..geometry.mesh_analysis import MeshQueryEngine, nearest_neighbor_distances

SEVEN_ZIP = Path(r"C:\Program Files\7-Zip\7z.exe")
UNRAR = Path(r"C:\Program Files\WinRAR\UnRAR.exe")


@dataclass(frozen=True)
class LysSourceEntry:
    source_kind: str       # "file" | "zip" | "7z" | "rar"
    container_path: str    # file path or archive path
    member_path: str       # empty for loose file, internal path for archive
    file_size: int
    studio: str
    tier: str              # "Standard" | "Thin" | "Atlas_Alt" | "Default_Studio" | "Unknown"
    domain: str            # "miniature" | "weapon_part" | "shield_bit" | "war_machine" | "ship_scifi" | "hollow_test" | "autosave" | "other"
    pair_key: str | None   # canonical path key linking Standard <-> Thin / Atlas pairs


def _norm_slashes(p: str) -> str:
    return p.replace("\\", "/").strip("/")


def _canon_pair_path(path_low: str) -> str:
    p = PurePosixPath(path_low)
    # Normalize artist filename typos like "1 _supported.lys" vs "1_supported.lys".
    stem = re.sub(r"[\s_]+", "_", p.stem).strip("_")
    parent = str(p.parent)
    return f"{parent}/{stem}{p.suffix}" if parent != "." else f"{stem}{p.suffix}"


def classify_entry(container_path: str, member_path: str = "") -> tuple[str, str, str, str | None]:
    c_low = _norm_slashes(container_path).lower()
    m_norm = _norm_slashes(member_path) if member_path else _norm_slashes(container_path)
    m_low = m_norm.lower()
    name_low = PurePosixPath(m_low).name

    # Studio classification
    if "wtb.rar" in c_low:
        studio = "highlands_wtb"
    elif "高地斯卡文" in c_low:
        studio = "highlands_skaven"
    elif "tombsworn_skeletons_of_denmora_weapons" in c_low:
        studio = "artisan_guild_weapons"
    elif "tombsworn_skeletons_of_denmora_tombsworn_skeletons" in c_low:
        studio = "artisan_guild_tombsworn"
    elif "sewers stalkers" in c_low:
        studio = "vae_victis_sewers"
    elif any(k in c_low for k in ("battleship", "kroozer", "space bugs")):
        studio = "ships_scifi"
    elif "高地202410" in c_low or "/test/" in c_low or "/11/" in c_low or c_low.endswith(".lys"):
        if "skeletal" in name_low or "vampire" in name_low:
            studio = "loose_highlands"
        elif "vvm_" in name_low or "rat" in name_low:
            studio = "loose_vae_victis"
        elif "tombsw" in name_low or "sepulchral" in name_low or "guul_" in name_low or "denmora" in name_low:
            studio = "loose_artisan_guild"
        elif "egyptian" in name_low or "cruiser" in name_low:
            studio = "ships_scifi"
        else:
            studio = "loose_other"
    else:
        studio = "other"

    # Tier & pair key
    tier = "Default_Studio"
    pair_key: str | None = None
    if "/thin ps/" in m_low:
        tier = "Thin"
        base = re.sub(r"/thin ps/", "/", m_low, flags=re.IGNORECASE)
        pair_key = f"{c_low}::{_canon_pair_path(base)}"
    elif "/thin supports/" in m_low:
        tier = "Thin"
        base = re.sub(r"/thin supports/", "/", m_low, flags=re.IGNORECASE)
        pair_key = f"{c_low}::{_canon_pair_path(base)}"
    elif "alternative supports - atlas 3dss" in m_low:
        tier = "Atlas_Alt"
        base = re.sub(r"/alternative supports - atlas 3dss/", "/", m_low, flags=re.IGNORECASE)
        pair_key = f"{c_low}::{_canon_pair_path(base)}"
    elif studio in ("highlands_wtb", "highlands_skaven", "artisan_guild_tombsworn", "artisan_guild_weapons", "vae_victis_sewers"):
        tier = "Default_Studio"
        pair_key = f"{c_low}::{_canon_pair_path(m_low)}"
    else:
        tier = "Unknown"

    # Domain classification
    if "_autosave/" in m_low or "_autosave/" in c_low:
        domain = "autosave"
    elif studio == "ships_scifi" or any(k in name_low for k in ("hull", "cruiser", "kroozer", "battleship")):
        domain = "ship_scifi"
    elif "镂空" in name_low or "chest t2" in name_low or "pose 2" in name_low:
        domain = "hollow_test"
    elif any(k in name_low for k in ("wheel", "cannon_base", "cannon_close", "stele", "brazer", "arrow")):
        domain = "prop_bit"
    elif "shield" in name_low:
        domain = "shield_bit"
    elif any(k in name_low for k in ("sword", "spear", "weapon", "knife", "axe", "halberd", "warbanner", "banner", "head", "arm_")):
        domain = "weapon_part"
    elif "cannon" in name_low and not any(k in name_low for k in ("crew", "engineer")):
        domain = "war_machine"
    else:
        domain = "miniature"

    return studio, tier, domain, pair_key


def _list_7z_lys(archive_path: Path) -> list[tuple[str, int]]:
    proc = subprocess.run(
        [str(SEVEN_ZIP), "l", "-slt", "-ba", str(archive_path)],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    text = proc.stdout.decode("utf-8", errors="replace")
    items: list[tuple[str, int]] = []
    cur_path: str | None = None
    cur_size = 0
    is_dir = False
    for line in text.splitlines():
        if not line.strip():
            if cur_path and not is_dir and cur_path.lower().endswith(".lys"):
                items.append((cur_path, cur_size))
            cur_path = None
            cur_size = 0
            is_dir = False
            continue
        if line.startswith("Path = "):
            cur_path = line[7:].strip()
        elif line.startswith("Size = "):
            try:
                cur_size = int(line[7:].strip())
            except ValueError:
                cur_size = 0
        elif line.startswith("Folder = +"):
            is_dir = True
    if cur_path and not is_dir and cur_path.lower().endswith(".lys"):
        items.append((cur_path, cur_size))
    return items


def discover_lys_entries(roots: list[Path]) -> list[LysSourceEntry]:
    entries: list[LysSourceEntry] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext == ".lys":
                studio, tier, domain, pair_key = classify_entry(str(path), "")
                entries.append(LysSourceEntry(
                    source_kind="file",
                    container_path=str(path),
                    member_path="",
                    file_size=path.stat().st_size,
                    studio=studio,
                    tier=tier,
                    domain=domain,
                    pair_key=pair_key,
                ))
            elif ext == ".zip":
                try:
                    with zipfile.ZipFile(path, "r") as zf:
                        for info in zf.infolist():
                            if info.is_dir() or not info.filename.lower().endswith(".lys"):
                                continue
                            studio, tier, domain, pair_key = classify_entry(str(path), info.filename)
                            entries.append(LysSourceEntry(
                                source_kind="zip",
                                container_path=str(path),
                                member_path=info.filename,
                                file_size=info.file_size,
                                studio=studio,
                                tier=tier,
                                domain=domain,
                                pair_key=pair_key,
                            ))
                except zipfile.BadZipFile:
                    continue
            elif ext in (".7z", ".rar") and SEVEN_ZIP.exists():
                for member, size in _list_7z_lys(path):
                    studio, tier, domain, pair_key = classify_entry(str(path), member)
                    entries.append(LysSourceEntry(
                        source_kind=ext[1:],
                        container_path=str(path),
                        member_path=member,
                        file_size=size,
                        studio=studio,
                        tier=tier,
                        domain=domain,
                        pair_key=pair_key,
                    ))

    # Promote Default_Studio -> Standard ONLY when a matching Thin sibling exists!
    thin_keys = {e.pair_key for e in entries if e.tier == "Thin" and e.pair_key}
    promoted: list[LysSourceEntry] = []
    for e in entries:
        if e.tier == "Default_Studio" and e.pair_key in thin_keys:
            d = asdict(e)
            d["tier"] = "Standard"
            promoted.append(LysSourceEntry(**d))
        else:
            promoted.append(e)
    return promoted


def read_entry_bytes(entry: LysSourceEntry) -> bytes:
    if entry.source_kind == "file":
        return Path(entry.container_path).read_bytes()
    if entry.source_kind == "zip":
        with zipfile.ZipFile(entry.container_path, "r") as zf:
            return zf.read(entry.member_path)
    if entry.source_kind in ("7z", "rar"):
        proc = subprocess.run(
            [str(SEVEN_ZIP), "e", "-so", entry.container_path, entry.member_path],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        if entry.source_kind == "rar" and UNRAR.exists():
            proc2 = subprocess.run(
                [str(UNRAR), "p", "-inul", entry.container_path, entry.member_path],
                capture_output=True,
                check=False,
            )
            if proc2.returncode == 0 and proc2.stdout:
                return proc2.stdout
        raise RuntimeError(
            f"Archive extraction failed ({entry.source_kind}): {entry.container_path} :: {entry.member_path} "
            f"(rc={proc.returncode}, err={proc.stderr.decode('utf-8', errors='replace')[:200]})"
        )
    raise ValueError(f"Unsupported source kind: {entry.source_kind}")


def batch_extract_7z_rar(entries: list[LysSourceEntry], dest_dir: Path) -> dict[tuple[str, str], Path]:
    """Extract all requested entries from each .7z/.rar archive in a SINGLE call per archive.

    Much faster than calling ``7z e -so`` once per solid-compressed .7z member!
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    by_archive: dict[str, list[LysSourceEntry]] = {}
    for e in entries:
        if e.source_kind in ("7z", "rar"):
            by_archive.setdefault(e.container_path, []).append(e)

    mapping: dict[tuple[str, str], Path] = {}
    for arch, arch_entries in by_archive.items():
        arch_hash = hashlib.sha1(arch.encode("utf-8")).hexdigest()[:12]
        out_root = dest_dir / arch_hash
        out_root.mkdir(parents=True, exist_ok=True)
        members = [e.member_path for e in arch_entries]
        list_file = out_root / "_members.txt"
        list_file.write_text("\n".join(members), encoding="utf-8")
        proc = subprocess.run(
            [str(SEVEN_ZIP), "x", "-y", "-scsUTF-8", f"-o{out_root}", arch, f"@{list_file}"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 and arch.lower().endswith(".rar") and UNRAR.exists():
            subprocess.run(
                [str(UNRAR), "x", "-o+", arch, f"@{list_file}", str(out_root) + "\\"],
                capture_output=True,
                check=False,
            )
        for e in arch_entries:
            candidate = out_root / _norm_slashes(e.member_path)
            if candidate.exists():
                mapping[(e.container_path, e.member_path)] = candidate
    return mapping


def _is_brace_record(rec: dict[str, Any]) -> bool:
    """LYS cross-links/braces have type==0 or a non-null parentTipId."""
    return rec.get("type") == 0 or rec.get("parentTipId") is not None


def _safe_float(d: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(d, dict):
        return None
    val = d.get(key)
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def analyze_lys_project(
    project: LysProject,
    entry: LysSourceEntry,
    *,
    compute_geometry: bool = False,
    max_geom_supports: int = 400,
) -> dict[str, Any]:
    scene = project.scene
    objs = (scene.get("objects", {}).get("present", {}).get("byId", {})) or {}
    # Filter to real file objects on scene.
    on_scene = {
        str(oid): o for oid, o in objs.items()
        if isinstance(o, dict) and o.get("isOnScene", True) and o.get("type") == "file"
    }
    shrink = extract_resin_shrink_scale(scene)
    resins = scene.get("resins") or {}
    sel_resin = (resins.get("byId") or {}).get(resins.get("selectedId")) or {}
    layer_h_entry = sel_resin.get("normalLayerHeight") or {}
    layer_h_um = float(layer_h_entry.get("value", 0.0)) if isinstance(layer_h_entry, dict) else None
    if isinstance(layer_h_entry, dict) and layer_h_entry.get("unit") == "mm":
        layer_h_um = (layer_h_um or 0.0) * 1000.0

    smap = support_map(project)
    contact_records: list[dict[str, Any]] = []
    brace_count = 0
    mini_count = 0
    branch_count = 0
    model_to_model_count = 0
    direct_to_plate_count = 0

    tip_point_diams: list[float] = []
    tip_upper_diams: list[float] = []
    pillar_diams: list[float] = []  # prefer base.joinDiameter, fallback tip.diameter
    base_diams: list[float] = []
    tip_lengths: list[float] = []
    penetrations: list[float] = []
    break_points: list[float] = []
    brace_diams: list[float] = []

    raw_tips_by_obj: dict[str, list[dict[str, Any]]] = {}

    for sid, rec in smap.items():
        if not isinstance(rec, dict):
            continue
        settings = rec.get("settings") or {}
        st_tip = settings.get("tip") or {}
        st_base = settings.get("base") or {}
        if _is_brace_record(rec):
            brace_count += 1
            pd = _safe_float(st_tip, "pointDiameter")
            if pd is not None:
                brace_diams.append(pd)
            continue

        pd = _safe_float(st_tip, "pointDiameter")
        td = _safe_float(st_tip, "diameter")
        jd = _safe_float(st_base, "joinDiameter")
        bd = _safe_float(st_base, "diameter")
        tl = _safe_float(st_tip, "length")
        pen = _safe_float(st_tip, "penetration")
        bp = _safe_float(st_tip, "breakPoint")

        if pd is not None:
            tip_point_diams.append(pd)
        if td is not None:
            tip_upper_diams.append(td)
        p_diam = jd if jd is not None else td
        if p_diam is not None:
            pillar_diams.append(p_diam)
        if bd is not None:
            base_diams.append(bd)
        if tl is not None:
            tip_lengths.append(tl)
        if pen is not None:
            penetrations.append(pen)
        if bp is not None:
            break_points.append(bp)

        is_mini = bool(rec.get("mini"))
        is_base_tip = bool(rec.get("isBaseTip"))
        parent_base = rec.get("parentBaseId")
        if is_mini:
            mini_count += 1
        if parent_base is not None:
            branch_count += 1
        elif is_base_tip:
            model_to_model_count += 1
        else:
            direct_to_plate_count += 1

        oid = str(rec.get("objectIdTip") or "")
        tip = rec.get("tip")
        tnorm = rec.get("tipNormal")
        if isinstance(tip, dict) and all(k in tip for k in ("x", "y", "z")):
            item = {
                "id": sid,
                "tip": (float(tip["x"]), float(tip["y"]), float(tip["z"])),
                "tipNormal": (
                    float(tnorm["x"]), float(tnorm["y"]), float(tnorm["z"])
                ) if isinstance(tnorm, dict) and all(k in tnorm for k in ("x", "y", "z")) else None,
                "pointDiameter": pd,
                "tipDiameter": td,
                "pillarDiameter": p_diam,
                "tipLength": tl,
                "penetration": pen,
                "isMini": is_mini,
                "isBranched": parent_base is not None,
                "isModelToModel": is_base_tip and parent_base is None,
            }
            contact_records.append(item)
            raw_tips_by_obj.setdefault(oid, []).append(item)

    # Primary object info (single-object miniature is the dominant case).
    obj_info: list[dict[str, Any]] = []
    primary_oid: str | None = None
    for oid, o in on_scene.items():
        dim = o.get("dimension") or {}
        rot = o.get("rotation") or {}
        pos = o.get("position") or {}
        sc = o.get("scale") or {"x": 1, "y": 1, "z": 1}
        props = o.get("properties") or {}
        stats = o.get("stats") or {}
        obj_info.append({
            "id": oid,
            "name": o.get("name"),
            "mesh_hash": props.get("hash"),
            "raw_dim": {k: _safe_float(dim, k) for k in ("x", "y", "z")},
            "rotation": {k: _safe_float(rot, k) for k in ("x", "y", "z")},
            "position": {k: _safe_float(pos, k) for k in ("x", "y", "z")},
            "scale": {k: _safe_float(sc, k) for k in ("x", "y", "z")},
            "polyCount": stats.get("polyCount"),
            "vertexCount": stats.get("vertexCount"),
            "hollow": bool((o.get("hollowing") or {}).get("enabled", False)),
        })
        if primary_oid is None:
            primary_oid = oid

    scene_tips_for_pairing: list[dict[str, Any]] = []
    geom_samples: list[dict[str, Any]] = []
    geom_status = "skipped"
    scene_dim: dict[str, float | None] | None = None
    nn_all: list[float] = []
    nn_thin_08: list[float] = []
    nn_thin_12: list[float] = []
    nn_thin_15: list[float] = []

    if len(on_scene) == 1 and primary_oid is not None:
        o = on_scene[primary_oid]
        rot = o.get("rotation") or {"x": 0, "y": 0, "z": 0}
        pos = o.get("position") or {"x": 0, "y": 0, "z": 0}
        sc = o.get("scale") or {"x": 1, "y": 1, "z": 1}
        tips = raw_tips_by_obj.get(primary_oid) or contact_records

        if tips:
            raw_pts = np.array([t["tip"] for t in tips], dtype=np.float64)
            # Load mesh if we need exact z_shift or geometry metrics.
            mesh_hash = (o.get("properties") or {}).get("hash")
            mesh_blob = project.files.get(f"{mesh_hash}.bin") if mesh_hash else None
            if mesh_blob is not None and (compute_geometry or True):
                try:
                    raw_verts, raw_faces = decode_mesh_arrays(mesh_blob)
                    scene_verts, dz = object_to_scene(raw_verts, rot, pos, sc, raw_verts)
                    s_min = scene_verts.min(axis=0)
                    s_max = scene_verts.max(axis=0)
                    scene_dim = {
                        "x": round(float(s_max[0] - s_min[0]), 3),
                        "y": round(float(s_max[1] - s_min[1]), 3),
                        "z": round(float(s_max[2] - s_min[2]), 3),
                    }
                    scene_pts, _ = object_to_scene(raw_pts, rot, pos, sc, raw_verts)
                    raw_norms = np.array(
                        [t["tipNormal"] if t["tipNormal"] is not None else (0.0, 0.0, -1.0) for t in tips],
                        dtype=np.float64,
                    )
                    s_norms = scene_vectors(raw_norms, rot)
                    nn_dists = nearest_neighbor_distances(scene_pts)
                    nn_all = [round(float(d), 4) for d in nn_dists]

                    for idx, t in enumerate(tips):
                        sp = scene_pts[idx]
                        sn = s_norms[idx]
                        scene_tips_for_pairing.append({
                            "id": t["id"],
                            "xyz": [round(float(sp[0]), 4), round(float(sp[1]), 4), round(float(sp[2]), 4)],
                            "nz": round(float(sn[2]), 4),
                            "pd": t["pointDiameter"],
                            "td": t["tipDiameter"],
                            "pillar_d": t["pillarDiameter"],
                            "isMini": t["isMini"],
                            "isBranched": t["isBranched"],
                            "isModelToModel": t["isModelToModel"],
                        })

                    if compute_geometry and len(tips) <= max_geom_supports:
                        engine = MeshQueryEngine(scene_verts, raw_faces, grid_res=28)
                        thin_08_pts = []
                        thin_12_pts = []
                        thin_15_pts = []
                        # Cache slice checks for lowest/island-like supports.
                        # Select candidate anchor supports: bottom-most 30% or downward-pointing local minima.
                        z_vals = scene_pts[:, 2]
                        for idx, t in enumerate(tips):
                            sp = scene_pts[idx]
                            sn = s_norms[idx]
                            inward = -sn
                            # Ray from slightly inside tip normal; also guard against penetration.
                            pen = t["penetration"] or 0.0
                            origin = sp - inward * max(0.02, 0.0)
                            thick = engine.ray_thickness(origin, inward, t_min=0.05, max_dist=25.0)
                            # Fallback vertical thickness if normal ray misses (grazing/edge hit).
                            thick_z = engine.ray_thickness(sp, np.array([0.0, 0.0, 1.0]), t_min=0.05, max_dist=25.0)

                            # Use min(normal_thickness, vertical_thickness) when both exist to catch thin ledges.
                            eff_vals = [v for v in (thick, thick_z) if v is not None]
                            eff_thick = min(eff_vals) if eff_vals else None
                            if eff_thick is not None:
                                if eff_thick <= 0.8:
                                    thin_08_pts.append(sp)
                                if eff_thick <= 1.2:
                                    thin_12_pts.append(sp)
                                if eff_thick <= 1.5:
                                    thin_15_pts.append(sp)

                            # Check if this contact sits near an island birth: local area just below ~ 0.
                            is_island_anchor = False
                            a_below = None
                            a_05 = None
                            a_15 = None
                            a_30 = None
                            if sn[2] <= -0.35:
                                _, a_b = engine.slice_area_and_local_component(
                                    float(sp[2]) - 0.12, (float(sp[0]), float(sp[1])), search_radius=0.8
                                )
                                a_below = round(a_b, 4)
                                if a_b <= 0.05:
                                    is_island_anchor = True
                                    _, a05 = engine.slice_area_and_local_component(
                                        float(sp[2]) + 0.5, (float(sp[0]), float(sp[1])), search_radius=1.5
                                    )
                                    _, a15 = engine.slice_area_and_local_component(
                                        float(sp[2]) + 1.5, (float(sp[0]), float(sp[1])), search_radius=2.5
                                    )
                                    _, a30 = engine.slice_area_and_local_component(
                                        float(sp[2]) + 3.0, (float(sp[0]), float(sp[1])), search_radius=4.0
                                    )
                                    a_05 = round(a05, 4)
                                    a_15 = round(a15, 4)
                                    a_30 = round(a30, 4)

                            geom_samples.append({
                                "id": t["id"],
                                "pd": t["pointDiameter"],
                                "td": t["tipDiameter"],
                                "pillar_d": t["pillarDiameter"],
                                "nz": round(float(sn[2]), 4),
                                "z_rel": round(float(sp[2] - engine.z_min), 4),
                                "nn_dist": round(float(nn_dists[idx]), 4) if len(nn_dists) else None,
                                "ray_thick": round(thick, 4) if thick is not None else None,
                                "ray_thick_z": round(thick_z, 4) if thick_z is not None else None,
                                "eff_thick": round(eff_thick, 4) if eff_thick is not None else None,
                                "is_mini": t["isMini"],
                                "is_branched": t["isBranched"],
                                "is_island_anchor": is_island_anchor,
                                "area_below": a_below,
                                "area_p05": a_05,
                                "area_p15": a_15,
                                "area_p30": a_30,
                            })
                        if len(thin_08_pts) >= 2:
                            nn_thin_08 = [round(float(d), 4) for d in nearest_neighbor_distances(np.array(thin_08_pts))]
                        if len(thin_12_pts) >= 2:
                            nn_thin_12 = [round(float(d), 4) for d in nearest_neighbor_distances(np.array(thin_12_pts))]
                        if len(thin_15_pts) >= 2:
                            nn_thin_15 = [round(float(d), 4) for d in nearest_neighbor_distances(np.array(thin_15_pts))]
                        geom_status = "ok"
                except Exception as exc:
                    geom_status = f"error:{type(exc).__name__}:{exc}"

    return {
        "entry": asdict(entry),
        "source_sha256": project.source_hash,
        "appVersion": scene.get("appVersion"),
        "sceneVersion": scene.get("version"),
        "object_count": len(on_scene),
        "objects": obj_info,
        "scene_dim": scene_dim,
        "shrink_scale": [round(x, 6) for x in shrink],
        "normal_layer_height_um": layer_h_um,
        "total_records": len(smap),
        "contact_count": len(contact_records),
        "brace_count": brace_count,
        "mini_count": mini_count,
        "branch_count": branch_count,
        "model_to_model_count": model_to_model_count,
        "direct_to_plate_count": direct_to_plate_count,
        "tip_point_diams": [round(x, 4) for x in tip_point_diams],
        "tip_upper_diams": [round(x, 4) for x in tip_upper_diams],
        "pillar_diams": [round(x, 4) for x in pillar_diams],
        "base_diams": [round(x, 4) for x in base_diams],
        "tip_lengths": [round(x, 4) for x in tip_lengths],
        "penetrations": [round(x, 4) for x in penetrations],
        "break_points": [round(x, 4) for x in break_points],
        "brace_diams": [round(x, 4) for x in brace_diams],
        "nn_all": nn_all,
        "nn_thin_08": nn_thin_08,
        "nn_thin_12": nn_thin_12,
        "nn_thin_15": nn_thin_15,
        "geom_status": geom_status,
        "geom_samples": geom_samples,
        "scene_tips": scene_tips_for_pairing,
    }
