"""CLI tool: Physics-based SLA/MSLA release orientation recommender for .stl or .chitubox."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mini_support.formats.chitubox_writer import read_model_triangles
from mini_support.formats.stl import read_stl_triangles
from mini_support.generator.orientation_advisor import recommend_orientations


def _load_triangles(path: Path):
    ext = path.suffix.lower()
    if ext == ".stl":
        return read_stl_triangles(path)
    if ext == ".chitubox":
        tris, _ = read_model_triangles(path)
        return tris
    raise ValueError(f"Unsupported input format: {ext} (expected .stl or .chitubox)")


def _print_table(name: str, res: dict) -> None:
    b = res["baseline_original"]
    print(f"\n=== {name} ({res['triangles']:,} tris | screened {res['candidates_screened']} -> exact {res['candidates_refined']} in {res['timing_sec']['total']:.2f}s) ===")
    print(
        f"  原始姿态 (0, 0, 0): 峰值截面={b['peak_area_mm2']:.1f} mm² | 最大突变={b['max_area_jump_mm2']:.1f} mm² "
        f"| 孤岛={b['island_count']} | 悬垂面积={b['overhang_area_mm2']:.1f} mm² | 吸盘={b['suction_cup_layers']}层 "
        f"| 高度={b['print_height_mm']:.1f} mm | 综合分={b['composite_score']:.3f}"
    )
    print("  推荐排名 | 旋转(Rx, Ry) | 总倾角 | 峰值截面 | 最大突变 | 孤岛 | 悬垂面积 | 吸盘层 | 高度 | 综合分 | 说明")
    print("  " + "-" * 104)
    for rank, r in enumerate(res["top_recommendations"], start=1):
        tag = "*" if r["is_original"] else f"#{rank}"
        print(
            f"  {tag:6s}  | ({r['rx_deg']:+5.0f}°, {r['ry_deg']:+5.0f}°) | {r['tilt_from_z_deg']:5.1f}° | "
            f"{r['peak_area_mm2']:7.1f} | {r['max_area_jump_mm2']:7.1f} | {r['island_count']:4d} | "
            f"{r['overhang_area_mm2']:7.1f} | {r['suction_cup_layers']:5d} | {r['print_height_mm']:5.1f} | "
            f"{r['composite_score']:6.3f} | {r['notes']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="SLA/MSLA physical peel & orientation advisor")
    ap.add_argument("--in", dest="inp", required=True, help="Input .stl, .chitubox, or folder of .stl files")
    ap.add_argument("--top", type=int, default=4, help="Number of top orientations to show")
    ap.add_argument("--front-axis", default="none", help="Optional front-facing axis to protect (+X/-X/+Y/-Y/none)")
    ap.add_argument("--out-json", default="", help="Optional path to save full JSON report")
    args = ap.parse_args()

    target = Path(args.inp)
    files = sorted(target.glob("*.stl")) if target.is_dir() else [target]
    all_results = {}
    for fp in files:
        tris = _load_triangles(fp)
        res = recommend_orientations(tris, top_k=args.top, front_axis=args.front_axis)
        _print_table(fp.name, res)
        all_results[fp.name] = res

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {out}")


if __name__ == "__main__":
    main()
