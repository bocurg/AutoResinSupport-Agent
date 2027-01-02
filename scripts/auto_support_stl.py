"""End-to-end CLI: Raw STL (or folder of STLs) -> Optimal Orientation -> Thin/Standard Truss Supports -> native .chitubox."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys
import tempfile
from pathlib import Path
import time

import numpy as np

# Embedded Python distributions can ignore PYTHONPATH and point at another
# checkout. When invoked as a script, use the engine adjacent to this CLI.
if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "src"
    if (source / "mini_support").is_dir():
        sys.path.insert(0, str(source))

from mini_support.formats.chitubox_writer import (
    export_chitubox_to_stl,
    write_chitubox_from_triangles,
)
from mini_support.formats.stl import parse_stl_triangles, read_stl_triangles, write_stl_triangles
from mini_support.generator.face_mask import load_face_mask, sidecar_mask_path
from mini_support.generator.epic import detect_epic, epic_orientation
from mini_support.generator.orientation_advisor import OrientationCandidate, recommend_orientations
from mini_support.generator.pipeline import generate_deterministic_supports
from mini_support.generator.config import (build_v061_config, build_v070_config,
                                           build_v071_config, build_v072_config, build_v073_config, build_v074_config,
                                           build_v075_config, build_v076_config, build_v077_config, build_v078_config,
                                           build_v079_config, build_v080_config, build_v081_config)


def upright_ranking(ranking):
    """Filter executable choices, including externally cached alternates."""
    def upright(row):
        return OrientationCandidate(float(row["rx_deg"]), float(row["ry_deg"]),
                                    float(row.get("rz_deg", 0))).rotation_matrix()[2, 2] >= 0
    result = dict(ranking)
    for key in ("top_recommendations", "ranked_recommendations"):
        if key in result:
            result[key] = [row for row in result[key] if upright(row)]
    if not (result.get("selected") and upright(result["selected"])):
        choices = result.get("top_recommendations") or result.get("ranked_recommendations")
        result["selected"] = choices[0] if choices else dict(rx_deg=0., ry_deg=0., notes="upright fallback")
    return result


def _check_targets(src, paths, overwrite):
    for target in paths:
        if target.resolve() == src.resolve() or (target.exists() and target.samefile(src)):
            raise ValueError("Refusing to overwrite the input mesh")
        if target.exists() and not overwrite:
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if (target.is_symlink() or not os.access(target.parent, os.W_OK)
                or (target.exists() and (not target.is_file() or not os.access(target,os.W_OK)))):
            raise PermissionError(target)


@contextmanager
def _stage_outputs(src, paths, overwrite):
    """Materialize all replacement geometries before replacing an existing file."""
    _check_targets(src,paths,overwrite)
    if not overwrite:
        yield paths
        return
    parent = paths[0].resolve().parent
    directory = Path(tempfile.mkdtemp(dir=parent,prefix=".mini-support-"))
    staged = [directory/path.name for path in paths]
    try:
        yield staged
        for output, target in zip(staged,paths):
            output.replace(target)
    finally:
        if directory.parent == parent:
            for output in staged:
                if output.parent == directory and output.is_file():
                    output.unlink()
            directory.rmdir()


def process_one_stl(
    stl_path: Path,
    out_path: Path,
    *,
    tier: str = "Thin",
    tip_mode: str = "selective_dogleg",
    visible_depth: float | None = None,
    v061_mode: str = "default",
    v070_mode: str | None = None,
    v071_mode: str | None = None,
    v072_mode: str | None = None,
    v073_mode: str | None = None,
    on_plate: bool = False,
    epic_mode: str | None = None,
    z_lift_mm: float = 5.0,
    rx_deg: float | None = None,
    ry_deg: float | None = None,
    front_axis: str = "none",
    print_layer_mm: float = 0.03,
    export_stl: bool = True,
    allow_unanchored_islands: bool = False,
    overwrite: bool = False,
    v074_mode: str | None = None,
    v075_mode: str | None = None,
    allow_invert: bool = False,
    v076_mode: str | None = None,
    v077_mode: str | None = None,
    v078_mode: str | None = None,
    v079_mode: str | None = None,
    epic_sparse: bool | None = None,
    auto_on_plate: bool = True,
    v080_mode: str | None = None,
    epic_scale: bool | None = None,
    sparse: bool = False,
    face_mask: str | Path | None = None,
    sacrificial_strength: str | None = None,
    v081_mode: str | None = None,
) -> dict:
    t0 = time.time()
    if v075_mode and v074_mode:
        raise ValueError("v075 and v074 are mutually exclusive")
    if v076_mode and (v075_mode or v074_mode):
        raise ValueError("v076, v075 and v074 are mutually exclusive")
    if v077_mode and (v076_mode or v075_mode or v074_mode):
        raise ValueError("v077 cannot be combined with other generator modes")
    if v078_mode and (v077_mode or v076_mode or v075_mode or v074_mode):
        raise ValueError("v078 cannot be combined with other generator modes")
    if v079_mode and (v078_mode or v077_mode or v076_mode or v075_mode or v074_mode):
        raise ValueError("v079 cannot be combined with other generator modes")
    modern = v079_mode or v078_mode or v077_mode or v076_mode or v075_mode or v074_mode
    if v081_mode and v080_mode:
        raise ValueError("v081 and v080 are mutually exclusive")
    current_mode = v081_mode or v080_mode
    if current_mode and (modern or epic_sparse is not None):
        raise ValueError("v080/v081 cannot be combined with earlier modes or --epic-sparse")
    if not current_mode and (face_mask is not None or sacrificial_strength or epic_scale is not None or sparse):
        raise ValueError("face mask, strength, epic scale and sparse require --v080-mode A or --v081-mode A")
    if current_mode:
        allow_invert = False
        modern = current_mode
    mode_field = ("v081_mode" if v081_mode else "v080_mode" if v080_mode else "v079_mode" if v079_mode else "v078_mode" if v078_mode else "v077_mode" if v077_mode else
                  "v076_mode" if v076_mode else "v075_mode" if v075_mode else "v074_mode")
    if allow_invert and not modern:
        raise ValueError("--allow-invert requires --v079-mode A, --v078-mode A, --v077-mode A, --v076-mode A, --v075-mode A or --v074-mode A")
    if modern and (v073_mode or v072_mode or v071_mode or v070_mode or v061_mode != "default"):
        raise ValueError(f"{mode_field} options cannot be combined with legacy modes")
    if not modern and (on_plate or epic_mode is not None):
        v073_mode = v073_mode or "A"
    if v073_mode and (v072_mode or v071_mode or v070_mode or v061_mode != "default"):
        raise ValueError("v073 options cannot be combined with legacy modes")
    if epic_mode not in (None, "auto", "on", "off"):
        raise ValueError("Invalid Epic mode")
    if v073_mode or modern:
        on_plate = on_plate or z_lift_mm == 0.
        if on_plate:
            z_lift_mm = 0.
        if not np.isfinite(z_lift_mm) or z_lift_mm < 0:
            raise ValueError("Invalid Z lift")
    mask = None
    if face_mask is not None:
        raw = Path(stl_path).read_bytes()
        raw_tris = parse_stl_triangles(raw, stl_path)
        mask = load_face_mask(face_mask, raw, len(raw_tris))
    else:
        raw_tris = read_stl_triangles(stl_path)
    base = detect_epic(raw_tris) if (v073_mode or modern) and epic_mode != "off" else None
    epic = base is not None or epic_mode == "on"
    auto_plated = False
    if ((v079_mode or current_mode) and auto_on_plate and not on_plate and rx_deg is None and ry_deg is None
            and base is not None and base.beyond <= 1e-5):
        # Flush bevelled Epic pedestals sit directly on the build plate without lift supports.
        on_plate = True
        z_lift_mm = 0.0
        auto_plated = True
    cfg = build_v073_config(tier, v073_mode, on_plate=on_plate, epic=epic) if v073_mode else None

    if modern:
        if current_mode:
            span = float(np.ptp(raw_tris.reshape(-1, 3), axis=0).max())
            if epic_scale is None:
                epic_scale = epic or (epic_mode != "off" and 6. <= span <= 18.)
            epic = epic_scale
            builder = build_v081_config if v081_mode else build_v080_config
            cfg = builder(tier, current_mode, on_plate=on_plate, epic_scale=epic_scale,
                                    sparse=sparse, sacrificial_strength=sacrificial_strength or
                                    (mask.sacrificial_strength if mask else "medium"))
        elif v079_mode:
            model_span_mm = float(np.ptp(raw_tris.reshape(-1, 3), axis=0).max())
            use_sparse = bool(epic or model_span_mm <= 18.0) if epic_sparse is None else bool(epic_sparse)
            cfg = build_v079_config(tier, v079_mode, on_plate=on_plate, epic=epic, epic_sparse=use_sparse)
        else:
            builder = (build_v078_config if v078_mode else build_v077_config if v077_mode else
                       build_v076_config if v076_mode else build_v075_config if v075_mode else build_v074_config)
            cfg = builder(tier, modern, on_plate=on_plate, epic=epic)
        ranking = recommend_orientations(raw_tris, top_k=5, front_axis=front_axis,
                                         allow_invert=allow_invert)
        if current_mode:
            ranking = upright_ranking(ranking)
        manual = rx_deg is not None or ry_deg is not None
        if manual:
            rx_deg, ry_deg = rx_deg or 0., ry_deg or 0.
        elif not on_plate or base is None:
            best = ranking["selected"]
            rx_deg, ry_deg = (0.,0.) if on_plate else (best["rx_deg"],best["ry_deg"])
    if cfg and (rx_deg is None or ry_deg is None) and (on_plate or base is not None):
        if base is not None:
            extra = []
            if not on_plate:
                recommendation = recommend_orientations(raw_tris, top_k=1, front_axis=front_axis, allow_invert=None)
                best = recommendation["top_recommendations"][0]
                extra.append(OrientationCandidate(best["rx_deg"],best["ry_deg"],best["rz_deg"]))
            pose = epic_orientation(raw_tris,base,on_plate,front_axis,extra)
        else:
            pose = OrientationCandidate(0.,0.)
        rx,ry,rz = pose.rx_deg,pose.ry_deg,pose.rz_deg
        ori_summary = {"chosen_rx_ry":[rx,ry], "notes":"Epic base" if base else "Original bed pose"}
    elif rx_deg is None or ry_deg is None:
        ori = recommend_orientations(raw_tris, top_k=3, front_axis=front_axis, allow_invert=None)
        best = ori["top_recommendations"][0]
        rx, ry, rz = float(best["rx_deg"]), float(best["ry_deg"]), float(best["rz_deg"])
        ori_summary = {
            "chosen_rx_ry": [rx, ry],
            "tilt_deg": best["tilt_from_z_deg"],
            "notes": best["notes"],
            "peak_area_mm2": best["peak_area_mm2"],
            "max_area_jump_mm2": best["max_area_jump_mm2"],
            "orig_peak_area_mm2": ori["baseline_original"]["peak_area_mm2"],
            "orig_max_jump_mm2": ori["baseline_original"]["max_area_jump_mm2"],
        }
    else:
        rx, ry, rz = float(rx_deg), float(ry_deg), 0.0
        ori_summary = {"chosen_rx_ry": [rx, ry], "notes": "manual"}

    R = OrientationCandidate(rx, ry, rz).rotation_matrix()
    if modern:
        if not manual and not allow_invert and R[2,2] < -1e-8:
            rx,ry,rz = 0.,0.,0.
            R = np.eye(3)
        ori_summary.update(ranking)
        ori_summary.update(chosen_rx_ry=[rx,ry], manual=manual,
                           notes="manual" if manual else "bed pose" if on_plate else ranking["selected"]["notes"])
    if cfg:
        ori_summary.update(rz_deg=rz, epic=cfg.epic, base=vars(base) if base else None)
    rot_tris = raw_tris @ R.T
    v_flat = rot_tris.reshape(-1, 3)
    center = 0.5 * (v_flat.min(axis=0) + v_flat.max(axis=0))
    centered_tris = rot_tris - center

    min_z = float(centered_tris[:, :, 2].min())
    base_bot_z = min_z - (z_lift_mm - 1.0)

    specs, braces, gen_report = generate_deterministic_supports(
        centered_tris, base_bot_z, raw_triangles=raw_tris, visible_depth_override=visible_depth,
        tier=tier, tip_mode=tip_mode, print_layer_mm=print_layer_mm,
        **({"face_mask": mask} if mask is not None else {}),
        config=(cfg if cfg else build_v072_config(tier, v072_mode) if v072_mode else
                build_v071_config(tier, v071_mode) if v071_mode else
                build_v070_config(tier, v070_mode) if v070_mode else
                None if v061_mode == "default" else build_v061_config(tier, v061_mode)),
    )
    gen_report["v061_mode"] = v061_mode
    if modern:
        gen_report[mode_field] = modern
    elif cfg:
        gen_report["v073_mode"] = v073_mode
    if v072_mode:
        gen_report["v072_mode"] = v072_mode
    if v071_mode:
        gen_report["v071_mode"] = v071_mode
    if v070_mode:
        gen_report["v070_mode"] = v070_mode
    audit = gen_report["island_audit"]
    exported = False
    write_meta: dict = {}
    stl_out_meta: dict | None = None
    failed = not audit["passed"] or gen_report["engineering_audit"]["status"] == "FAIL"
    report_path = out_path.with_suffix(".report.json")
    out_stl = out_path.with_suffix(".stl")
    skip = None
    if cfg:
        _check_targets(stl_path, [report_path], overwrite)
    if cfg and not specs:
        skip = "no_standalone_supports"
        if not failed and on_plate and audit.get("anchored_direct_to_plate"):
            parts = [centered_tris]
            if braces:
                from mini_support.formats.chitubox_writer import StandaloneSupportTemplate, _materialize_brace
                tpl = StandaloneSupportTemplate.from_bundled()
                for brace in braces:
                    _, chunks = _materialize_brace(tpl,brace)
                    parts.extend(np.frombuffer(b,"<f4").reshape(-1,3,3) for b in chunks if b)
            else:
                skip = "plate_direct_no_supports"
            combined = np.concatenate(parts)
            combined[:,:,2] -= min_z
            with _stage_outputs(stl_path,[out_stl],overwrite) as files:
                stl_out_meta = write_stl_triangles(files[0],combined)
                stl_out_meta["stl_output"] = str(out_stl.resolve())
            exported = True
        write_meta = {"blocked":not exported, "chitubox_skipped_reason":skip}
    elif not failed or allow_unanchored_islands:
        targets = [out_path] + ([out_stl] if export_stl else [])
        with _stage_outputs(stl_path,targets,overwrite) as files:
            write_meta = write_chitubox_from_triangles(
                files[0], centered_tris, stl_path.name, specs, braces=braces, z_lift_mm=z_lift_mm
            )
            if overwrite:
                write_meta["output"] = str(out_path.resolve())
            if export_stl:
                stl_out_meta = export_chitubox_to_stl(files[0], files[1], z_zero_plate=True)
                if overwrite:
                    stl_out_meta["stl_output"] = str(out_stl.resolve())
        exported = True
    else:
        write_meta = {
            "blocked": True,
            "reason": gen_report["engineering_audit"]["errors"],
        }
    result = {
        "diagnostic_only": failed and exported,
        "print_warning": "Diagnostic only. Do not print." if failed else None,
        "stl": str(stl_path),
        "out": str(out_path) if exported and not skip else None,
        **({"chitubox_skipped_reason":skip} if skip else {}),
        "out_stl": stl_out_meta["stl_output"] if stl_out_meta else None,
        "exported": exported,
        "tier": tier,
        "v061_mode": v061_mode,
        **({"v072_mode": v072_mode} if v072_mode else {}),
        **({"v073_mode":v073_mode, "on_plate":on_plate, "epic":epic} if v073_mode else {}),
        **({mode_field:modern, "on_plate":on_plate, "epic":epic,
            **({"epic_sparse": cfg.epic_sparse, "auto_on_plate": auto_plated} if v079_mode else {}),
            **({"epic_scale":cfg.epic_scale, "sparse":cfg.sparse, "auto_on_plate":auto_plated,
                "sacrificial_strength":cfg.sacrificial_strength,
                "mask_stl_sha256":mask.stl_sha256 if mask else None} if current_mode else {}),
            "inverted_recommendations":ranking["inverted_recommendations"],
            "top_recommendations":ranking["top_recommendations"]} if modern else {}),
        "tip_mode": tip_mode,
        "z_lift_mm": z_lift_mm,
        "orientation": ori_summary,
        "support_report": gen_report,
        "write_meta": write_meta,
        "stl_meta": stl_out_meta,
        "total_wall_sec": round(time.time() - t0, 2),
    }
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct STL -> Oriented + Truss-Supported .chitubox builder")
    ap.add_argument("--in", dest="inp", required=True, help="Input .stl file or folder of .stl files")
    ap.add_argument("--out-dir", required=True, help="Output folder for generated .chitubox files")
    ap.add_argument("--visible-depth", type=float, default=None)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--v081-mode", choices=("A",), help="Shallow rods and rapid birth coverage")
    modes.add_argument("--v080-mode", choices=("A",), help="Reliability-first contact and birth proof")
    ap.add_argument("--face-mask", type=Path, help="Raw STL face mask JSON v1")
    ap.add_argument("--no-sidecar-masks", action="store_true",
                    help="Ignore <stem>.face_mask.json sidecar files next to input STLs in batch mode")
    ap.add_argument("--sacrificial-strength", choices=("medium", "strong"))
    ap.add_argument("--epic-scale", action=argparse.BooleanOptionalAction, default=None,
                    help="Fine analysis for Epic miniatures (auto for pedestals or 6-18 mm)")
    ap.add_argument("--sparse", action="store_true", help="Reduce optional v080/v081 contacts")
    modes.add_argument("--v079-mode", choices=("A",), help="Epic sparse/lightweight rules + auto-on-plate for flush pedestals")
    modes.add_argument("--v078-mode", choices=("A",), help="Reverse column-corridor joint search for unresolved islands")
    modes.add_argument("--v077-mode", choices=("A",), help="Birth-plane search and positive bevel proof")
    modes.add_argument("--v076-mode", choices=("A",), help="Expanded birth search and audited explicit bridges")
    modes.add_argument("--v075-mode", choices=("A",), help="Weak birth relays and certified Epic anchors")
    modes.add_argument("--v074-mode", choices=("A",), help="Local coverage and explicit Epic bridges")
    ap.add_argument("--allow-invert",action="store_true",help="Allow automatic inverted poses in v074–v079")
    modes.add_argument("--v073-mode", choices=("A",), help="Precise contacts and template clearance")
    ap.add_argument("--on-plate",action="store_true",help="v073–v079 A, zero lift and verified bed anchors")
    ap.add_argument("--epic-mode",choices=("auto","on","off"),help="v073–v079 pedestal recognition (default auto)")
    ap.add_argument("--epic-sparse",action=argparse.BooleanOptionalAction,default=None,help="v079 A sparse Epic-scale support preset (default auto for <=18mm or Epic)")
    ap.add_argument("--no-auto-on-plate",action="store_true",help="Disable automatic on-plate placement for flush Epic pedestals in v079 A")
    modes.add_argument("--v072-mode", choices=("B",), help="Branch loads and exposed overhangs")
    modes.add_argument("--v071-mode", choices=("B",))
    modes.add_argument("--v070-mode", choices=("A", "B"), help="DEC-004 support preset")
    modes.add_argument("--v061-mode", choices=("default", "A", "B"), default="default")
    ap.add_argument("--tip-mode", choices=("single", "selective_dogleg"), default="selective_dogleg")
    ap.add_argument("--tier", choices=["Standard", "Thin"], default="Thin")
    ap.add_argument("--z-lift", type=float, default=5.0)
    ap.add_argument("--print-layer-mm", type=float, default=0.03, help="Target print layer height for fine island detection")
    ap.add_argument("--front-axis", default="none")
    ap.add_argument("--rx", type=float, default=None, help="Optional manual Rx override (deg)")
    ap.add_argument("--ry", type=float, default=None, help="Optional manual Ry override (deg)")
    ap.add_argument("--orientations-json", default="", help="Optional precomputed orientation JSON to reuse")
    ap.add_argument("--export-stl", action=argparse.BooleanOptionalAction, default=True, help="Also export combined supported binary .stl (Z_min=0)")
    ap.add_argument("--allow-unanchored-islands", action="store_true", help="Diagnostic export even on engineering or island failure. Do not print.")
    ap.add_argument("--overwrite", action="store_true", help="Remove existing output .chitubox/.stl before writing")
    args = ap.parse_args()
    current_mode = args.v081_mode or args.v080_mode
    modern = current_mode or args.v074_mode or args.v075_mode or args.v076_mode or args.v077_mode or args.v078_mode or args.v079_mode
    if args.allow_invert and not modern:
        ap.error("--allow-invert requires --v079-mode A, --v078-mode A, --v077-mode A, --v076-mode A, --v075-mode A or --v074-mode A")
    if not modern and (args.on_plate or args.epic_mode):
        if args.v072_mode or args.v071_mode or args.v070_mode or args.v061_mode != "default":
            ap.error("Plate and Epic options require --v079-mode A, --v078-mode A, --v077-mode A, --v076-mode A, --v075-mode A, --v074-mode A, or --v073-mode A")
        args.v073_mode = "A"
    if args.on_plate:
        args.z_lift = 0.

    inp = Path(args.inp)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(inp.glob("*.stl")) if inp.is_dir() else [inp]

    pre_ori = {}
    if args.orientations_json:
        ori_path = Path(args.orientations_json)
        if not ori_path.exists():
            raise FileNotFoundError(f"Orientations JSON not found: {ori_path}")
        pre_ori = json.loads(ori_path.read_text(encoding="utf-8"))

    tag = "" if args.visible_depth is None else f"_v{args.visible_depth:.3f}"
    mode_tag = "" if args.v061_mode == "default" else f"_v061{args.v061_mode}"
    if args.v081_mode:
        mode_tag = f"_v081{args.v081_mode}" + ("_plate" if args.z_lift == 0 else "")
    elif args.v080_mode:
        mode_tag = f"_v080{args.v080_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v079_mode:
        mode_tag = f"_v079{args.v079_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v078_mode:
        mode_tag = f"_v078{args.v078_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v077_mode:
        mode_tag = f"_v077{args.v077_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v076_mode:
        mode_tag = f"_v076{args.v076_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v075_mode:
        mode_tag = f"_v075{args.v075_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v074_mode:
        mode_tag = f"_v074{args.v074_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v073_mode:
        mode_tag = f"_v073{args.v073_mode}" + ("_plate" if args.z_lift == 0 else "")
    if args.v071_mode:
        mode_tag = f"_v071{args.v071_mode}"
    if args.v072_mode:
        mode_tag = f"_v072{args.v072_mode}"
    if args.v070_mode:
        mode_tag = f"_v070{args.v070_mode}"
    results = []
    for i, fp in enumerate(files, start=1):
        out_file = out_dir / f"{fp.stem}_{args.tier.lower()}_{args.tip_mode}{tag}_truss{mode_tag}.chitubox"
        rx, ry = args.rx, args.ry
        if rx is None and ry is None and fp.name in pre_ori and pre_ori[fp.name].get("top_recommendations"):
            b = (upright_ranking(pre_ori[fp.name])["selected"] if current_mode
                 else pre_ori[fp.name]["top_recommendations"][0])
            pose = OrientationCandidate(float(b["rx_deg"]),float(b["ry_deg"]))
            if not modern or (args.allow_invert and not current_mode) or pose.rotation_matrix()[2,2] >= 0:
                rx, ry = pose.rx_deg, pose.ry_deg
        elif rx is not None and ry is None:
            ry = 0.0
        elif ry is not None and rx is None:
            rx = 0.0
        eff_mask = args.face_mask
        if eff_mask is None and current_mode and not args.no_sidecar_masks:
            cand_mask = sidecar_mask_path(fp)
            if cand_mask.is_file():
                eff_mask = cand_mask
        mask_note = f", mask={eff_mask.name}" if eff_mask else ""
        print(f"[{i}/{len(files)}] Processing {fp.name} (tier={args.tier}, mode={args.tip_mode}, layer={args.print_layer_mm}mm, rot=({rx},{ry}){mask_note})...", flush=True)
        res = process_one_stl(
            fp,
            out_file,
            tier=args.tier, tip_mode=args.tip_mode, visible_depth=args.visible_depth,
            v061_mode=args.v061_mode, v070_mode=args.v070_mode, v071_mode=args.v071_mode,
            v072_mode=args.v072_mode,
            v074_mode=args.v074_mode, v075_mode=args.v075_mode, v076_mode=args.v076_mode,
            v077_mode=args.v077_mode, v078_mode=args.v078_mode, v079_mode=args.v079_mode,
            v080_mode=args.v080_mode, v081_mode=args.v081_mode, face_mask=eff_mask, epic_scale=args.epic_scale,
            sparse=args.sparse, sacrificial_strength=args.sacrificial_strength,
            epic_sparse=args.epic_sparse, auto_on_plate=not args.no_auto_on_plate,
            allow_invert=args.allow_invert,
            v073_mode=args.v073_mode, on_plate=args.on_plate, epic_mode=args.epic_mode,
            z_lift_mm=args.z_lift,
            rx_deg=rx,
            ry_deg=ry,
            front_axis=args.front_axis,
            print_layer_mm=args.print_layer_mm,
            export_stl=args.export_stl,
            allow_unanchored_islands=args.allow_unanchored_islands, overwrite=args.overwrite,
        )
        rep = res["support_report"]
        audit = rep["engineering_audit"]
        print("Engineering", audit["status"], audit["errors"], audit["warnings"],
              "report", out_file.with_suffix(".report.json"))
        if res["diagnostic_only"]:
            print(res["print_warning"])
        ia = rep["island_audit"]
        ta = rep["truss_audit"]
        status_tag = "OK" if res["exported"] else "BLOCKED(audit)"
        display_name = Path(res.get("out") or res.get("out_stl") or out_file).name
        print(
            f"  -> [{status_tag}] {display_name} | supports={rep['total_supports']} "
            f"| islands={ia['total_islands']} (raster={ia['raster_islands']}+fine={ia['fine_mesh_minima_added']}, "
            f"plate={ia['anchored_to_plate']}, mini={ia['anchored_mini_bridge']}, unanchored={ia['unanchored_count']}) "
            f"| truss={rep['total_truss_braces']} ({rep['brace_per_support']}/pil, cross={ta['xy_edge_crossings']}, pil_hit={ta['pillar_interferences']}) "
            f"| area={rep['total_contact_area_mm2']} mm² in {res['total_wall_sec']}s",
            flush=True,
        )
        for failure in ia["unanchored_islands"]:
            print(json.dumps(failure, ensure_ascii=False), flush=True)
        results.append(res)

    summary_path = out_dir / f"batch_{args.tier.lower()}_{args.tip_mode}{tag}{mode_tag}_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
