"""CLI entry point: generate deterministic Standard/Thin supports into a new .chitubox file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mini_support.formats.chitubox_writer import (
    ChituboxEditor,
    StandaloneSupportTemplate,
    export_chitubox_to_stl,
    read_model_triangles,
)
from mini_support.generator.pipeline import generate_deterministic_supports
from mini_support.generator.config import build_v061_config

def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic miniature SLA support generator -> .chitubox")
    ap.add_argument("--in", dest="inp", required=True, help="Input posed .chitubox project")
    ap.add_argument("--raw-stl", help="Optional original STL in matching triangle order")
    ap.add_argument("--allow-unanchored-islands", action="store_true")
    ap.add_argument("--out", required=True, help="New output .chitubox project (COW, must not exist)")
    ap.add_argument("--visible-depth", type=float, default=None)
    ap.add_argument("--v061-mode", choices=("default", "A", "B"), default="default")
    ap.add_argument("--tip-mode", choices=("single", "selective_dogleg"), default="selective_dogleg")
    ap.add_argument("--tier", choices=["Standard", "Thin"], default="Thin")
    ap.add_argument("--print-layer-mm", type=float, default=0.03, help="Target print layer height for fine-detail island check")
    ap.add_argument("--export-stl", action=argparse.BooleanOptionalAction, default=True, help="Also export combined supported binary .stl (Z_min=0)")
    ap.add_argument("--report-json", default="", help="Optional path to save diagnostic JSON")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    config = None
    if args.v061_mode != "default":
        config = build_v061_config(args.tier, args.v061_mode)
        tag = f"_v061{args.v061_mode}"
        if not out.stem.endswith(tag):
            out = out.with_stem(out.stem + tag)
        rp = Path(args.report_json) if args.report_json else out.with_suffix(".json")
        args.report_json = str(rp if rp.stem.endswith(tag) else rp.with_stem(rp.stem + tag))

    print(f"[1/3] Reading posed model mesh from {inp}...")
    tris, plate_z = read_model_triangles(inp)
    print(f"  Loaded {len(tris):,} triangles, build plate Z = {plate_z:.3f} mm")

    print(f"[2/3] Running deterministic physics generator ({args.tier}, print_layer={args.print_layer_mm} mm)...")
    from mini_support.formats.stl import read_stl_triangles
    raw = read_stl_triangles(Path(args.raw_stl)) if args.raw_stl else None
    specs, braces, report = generate_deterministic_supports(
        tris, plate_z, raw_triangles=raw, visible_depth_override=args.visible_depth, tier=args.tier,
        tip_mode=args.tip_mode, print_layer_mm=args.print_layer_mm, config=config,
    )
    report["v061_mode"] = args.v061_mode
    print(json.dumps(report, ensure_ascii=False, indent=2))

    audit = report["island_audit"]
    eng_status = report.get("engineering_audit", {}).get("status", "PASS")
    if (not audit["passed"] or eng_status == "FAIL") and not args.allow_unanchored_islands:
        if args.report_json:
            rp = Path(args.report_json)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps({"report": report, "exported": False}, indent=2), encoding="utf-8")
        raise SystemExit(
            f"[BLOCKED] Engineering/Island audit FAILED (status={eng_status}, "
            f"unanchored={audit['unanchored_count']}/{audit['total_islands']})! Refusing silent export."
        )

    print(f"[3/3] Writing {len(specs)} standalone supports + {len(braces)} sub=3 struts/bridges to {out}...")
    tpl = StandaloneSupportTemplate.from_bundled()
    ed = ChituboxEditor(inp)
    ed.replace_all_supports(tpl, specs, braces=braces)
    meta = ed.save(out)
    print(f"  Saved: {meta['output']} ({meta['new_record_count']} records, {meta['inserted_geo_bytes']:,} B cache)")

    stl_meta = None
    if args.export_stl:
        stl_meta = export_chitubox_to_stl(out, out.with_suffix(".stl"), z_zero_plate=True)
        print(f"  Saved STL: {stl_meta['stl_output']} ({stl_meta['triangles']:,} tris)")

    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps({"report": report, "exported": True, "write_meta": meta, "stl_meta": stl_meta}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
