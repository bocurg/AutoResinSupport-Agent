"""Statistical aggregation and Markdown baseline report builder for Task 2."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry.mesh_analysis import quantile_summary


def one_to_one_match_tips(
    tips_a: list[dict[str, Any]],
    tips_b: list[dict[str, Any]],
    max_dist: float = 0.25,
) -> dict[str, Any]:
    """Greedy closest-first 1-to-1 Euclidean matching between two scene-space tip lists."""
    if not tips_a or not tips_b:
        return {"matched": 0, "total_a": len(tips_a), "total_b": len(tips_b), "pairs": [], "dists": []}
    pa = np.array([t["xyz"] for t in tips_a], dtype=np.float64)
    pb = np.array([t["xyz"] for t in tips_b], dtype=np.float64)
    diff = pa[:, None, :] - pb[None, :, :]
    dmat = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))

    # Gather candidate pairs within max_dist and sort ascending.
    ia, ib = np.nonzero(dmat <= max_dist)
    if len(ia) == 0:
        return {"matched": 0, "total_a": len(tips_a), "total_b": len(tips_b), "pairs": [], "dists": []}
    order = np.argsort(dmat[ia, ib])
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for k in order.tolist():
        i, j = int(ia[k]), int(ib[k])
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((tips_a[i], tips_b[j], float(dmat[i, j])))
    return {
        "matched": len(pairs),
        "total_a": len(tips_a),
        "total_b": len(tips_b),
        "pairs": pairs,
        "dists": [p[2] for p in pairs],
    }


def _fmt_q(q: dict[str, Any]) -> str:
    if q["n"] == 0:
        return "—"
    return f"{q['p10']:.3f} / {q['p25']:.3f} / **{q['p50']:.3f}** / {q['p75']:.3f} / {q['p90']:.3f} / {q['p95']:.3f} (n={q['n']})"


def _aggregate_cohort(records: list[dict[str, Any]]) -> dict[str, Any]:
    tip_pd = [x for r in records for x in r["tip_point_diams"]]
    tip_td = [x for r in records for x in r["tip_upper_diams"]]
    pillar_d = [x for r in records for x in r["pillar_diams"]]
    tip_len = [x for r in records for x in r["tip_lengths"]]
    pen = [x for r in records for x in r["penetrations"]]
    nn_all = [x for r in records for x in r["nn_all"]]
    nn_08 = [x for r in records for x in r["nn_thin_08"]]
    nn_12 = [x for r in records for x in r["nn_thin_12"]]
    nn_15 = [x for r in records for x in r["nn_thin_15"]]
    counts = [r["contact_count"] for r in records]
    brace_ratios = [
        r["brace_count"] / r["contact_count"] for r in records if r["contact_count"] > 0
    ]
    branch_ratios = [
        r["branch_count"] / r["contact_count"] for r in records if r["contact_count"] > 0
    ]
    mini_ratios = [
        r["mini_count"] / r["contact_count"] for r in records if r["contact_count"] > 0
    ]
    shrink_non_unit = sum(
        1 for r in records if any(abs(s - 1.0) > 1e-6 for s in r["shrink_scale"])
    )
    return {
        "file_count": len(records),
        "shrink_non_unit_files": shrink_non_unit,
        "contacts_per_file": quantile_summary(counts),
        "brace_ratio": quantile_summary(brace_ratios),
        "branch_ratio": quantile_summary(branch_ratios),
        "mini_ratio": quantile_summary(mini_ratios),
        "tip_point_diameter": quantile_summary(tip_pd),
        "tip_upper_diameter": quantile_summary(tip_td),
        "pillar_diameter": quantile_summary(pillar_d),
        "tip_length": quantile_summary(tip_len),
        "penetration": quantile_summary(pen),
        "nn_all": quantile_summary(nn_all),
        "nn_thin_08": quantile_summary(nn_08),
        "nn_thin_12": quantile_summary(nn_12),
        "nn_thin_15": quantile_summary(nn_15),
    }


def _thickness_bins(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges = [
        ("≤ 0.6 mm (极薄剑刃/披风边)", 0.0, 0.6),
        ("0.6–1.2 mm (细武器/手指/尾尖)", 0.6, 1.2),
        ("1.2–2.0 mm (纤细肢体/小甲片)", 1.2, 2.0),
        ("2.0–4.0 mm (中等躯干/腿臂)", 2.0, 4.0),
        ("4.0–8.0 mm (较厚胸甲/躯干)", 4.0, 8.0),
        ("> 8.0 mm (厚重主体/底座)", 8.0, 1e9),
    ]
    samples = [
        g for r in records if r["geom_status"] == "ok"
        for g in r["geom_samples"]
        if (g.get("eff_thick") or g.get("ray_thick")) is not None and g.get("pd") is not None
    ]
    rows = []
    for label, lo, hi in edges:
        sub = [g for g in samples if lo < (g.get("eff_thick") or g["ray_thick"]) <= hi]
        rows.append({
            "bin": label,
            "n": len(sub),
            "tip_point_diameter": quantile_summary([g["pd"] for g in sub]),
            "pillar_diameter": quantile_summary([g["pillar_d"] for g in sub if g.get("pillar_d") is not None]),
            "nn_dist": quantile_summary([g["nn_dist"] for g in sub if g.get("nn_dist") is not None]),
        })
    return rows


def _island_growth_bins(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples = [
        g for r in records if r["geom_status"] == "ok"
        for g in r["geom_samples"]
        if g.get("is_island_anchor") and g.get("pd") is not None and g.get("area_p15") is not None
    ]
    edges = [
        ("微小孤岛 (A@+1.5 ≤ 0.5 mm²)", 0.0, 0.5),
        ("小型孤岛 (0.5–2.0 mm²)", 0.5, 2.0),
        ("中型孤岛 (2.0–6.0 mm²)", 2.0, 6.0),
        ("大型承载面 (6.0–15.0 mm²)", 6.0, 15.0),
        ("重型主截面 (> 15.0 mm²)", 15.0, 1e9),
    ]
    rows = []
    for label, lo, hi in edges:
        sub = [g for g in samples if lo <= g["area_p15"] < hi]
        rows.append({
            "bin": label,
            "n": len(sub),
            "area_p05": quantile_summary([g["area_p05"] for g in sub if g.get("area_p05") is not None]),
            "area_p15": quantile_summary([g["area_p15"] for g in sub if g.get("area_p15") is not None]),
            "area_p30": quantile_summary([g["area_p30"] for g in sub if g.get("area_p30") is not None]),
            "tip_point_diameter": quantile_summary([g["pd"] for g in sub]),
            "pillar_diameter": quantile_summary([g["pillar_d"] for g in sub if g.get("pillar_d") is not None]),
        })
    return rows


def analyze_std_thin_pairs(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for r in records:
        pk = r["entry"].get("pair_key")
        tier = r["entry"].get("tier")
        if pk and tier in ("Standard", "Thin"):
            by_key.setdefault(pk, {})[tier] = r

    pair_rows: list[dict[str, Any]] = []
    same_geom = 0
    same_pose = 0
    matched_std_pd: list[float] = []
    matched_thin_pd: list[float] = []
    matched_delta_pd: list[float] = []
    matched_delta_pillar: list[float] = []
    match_rates_010: list[float] = []
    match_rates_025: list[float] = []
    match_rates_050: list[float] = []

    for pk, pair in sorted(by_key.items()):
        if "Standard" not in pair or "Thin" not in pair:
            continue
        rs, rt = pair["Standard"], pair["Thin"]
        hs = rs["objects"][0]["mesh_hash"] if rs["object_count"] == 1 and rs["objects"] else None
        ht = rt["objects"][0]["mesh_hash"] if rt["object_count"] == 1 and rt["objects"] else None
        geom_eq = bool(hs and ht and hs == ht)
        pose_eq = False
        if rs["object_count"] == 1 and rt["object_count"] == 1 and rs["objects"] and rt["objects"]:
            ros, rot = rs["objects"][0]["rotation"], rt["objects"][0]["rotation"]
            pose_eq = all(
                ros.get(k) is not None and rot.get(k) is not None and abs(ros[k] - rot[k]) < 0.05
                for k in ("x", "y", "z")
            )
        if geom_eq:
            same_geom += 1
        if pose_eq:
            same_pose += 1

        m010 = one_to_one_match_tips(rs["scene_tips"], rt["scene_tips"], max_dist=0.10)
        m025 = one_to_one_match_tips(rs["scene_tips"], rt["scene_tips"], max_dist=0.25)
        m050 = one_to_one_match_tips(rs["scene_tips"], rt["scene_tips"], max_dist=0.50)
        denom = max(len(rs["scene_tips"]), 1)
        r010 = m010["matched"] / denom
        r025 = m025["matched"] / denom
        r050 = m050["matched"] / denom
        if geom_eq and pose_eq:
            match_rates_010.append(r010)
            match_rates_025.append(r025)
            match_rates_050.append(r050)
            for ta, tb, _ in m025["pairs"]:
                if ta.get("pd") is not None and tb.get("pd") is not None:
                    matched_std_pd.append(ta["pd"])
                    matched_thin_pd.append(tb["pd"])
                    matched_delta_pd.append(tb["pd"] - ta["pd"])
                if ta.get("pillar_d") is not None and tb.get("pillar_d") is not None:
                    matched_delta_pillar.append(tb["pillar_d"] - ta["pillar_d"])

        ps = quantile_summary(rs["tip_point_diams"])
        pt = quantile_summary(rt["tip_point_diams"])
        bs = quantile_summary(rs["pillar_diams"])
        bt = quantile_summary(rt["pillar_diams"])
        pair_rows.append({
            "pair_key": pk,
            "model_name": rs["objects"][0]["name"] if rs["objects"] else Path(rs["entry"]["member_path"] or rs["entry"]["container_path"]).name,
            "studio": rs["entry"]["studio"],
            "domain": rs["entry"]["domain"],
            "same_mesh_hash": geom_eq,
            "same_pose": pose_eq,
            "std_contacts": rs["contact_count"],
            "thin_contacts": rt["contact_count"],
            "std_braces": rs["brace_count"],
            "thin_braces": rt["brace_count"],
            "match_rate_010": round(r010, 4),
            "match_rate_025": round(r025, 4),
            "match_rate_050": round(r050, 4),
            "std_pd_p50": ps["p50"],
            "thin_pd_p50": pt["p50"],
            "std_pillar_p50": bs["p50"],
            "thin_pillar_p50": bt["p50"],
        })

    # Compute exact shrink ratio on matched tips where std pd > 0.
    shrink_ratios = [
        t / s for s, t in zip(matched_std_pd, matched_thin_pd) if s > 1e-6
    ]
    summary = {
        "pair_count": len(pair_rows),
        "same_mesh_hash_count": same_geom,
        "same_pose_count": same_pose,
        "match_rate_010": quantile_summary(match_rates_010),
        "match_rate_025": quantile_summary(match_rates_025),
        "match_rate_050": quantile_summary(match_rates_050),
        "matched_tips_n": len(matched_delta_pd),
        "matched_std_pd": quantile_summary(matched_std_pd),
        "matched_thin_pd": quantile_summary(matched_thin_pd),
        "matched_delta_pd": quantile_summary(matched_delta_pd),
        "matched_ratio_thin_over_std": quantile_summary(shrink_ratios),
        "matched_delta_pillar": quantile_summary(matched_delta_pillar),
    }
    return pair_rows, summary


def build_reports(
    records: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    dup_count: int,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Primary clean miniature cohorts (exclude autosave, hollow_test, ships_scifi, multi-object >1?).
    clean_mini = [
        r for r in records
        if r["entry"]["domain"] in ("miniature", "weapon_part", "shield_bit", "prop_bit")
        and r["contact_count"] > 0
    ]
    std_mini = [r for r in clean_mini if r["entry"]["tier"] == "Standard"]
    thin_mini = [r for r in clean_mini if r["entry"]["tier"] == "Thin"]
    atlas_mini = [r for r in clean_mini if r["entry"]["tier"] == "Atlas_Alt"]
    default_mini = [r for r in clean_mini if r["entry"]["tier"] == "Default_Studio"]
    ships = [r for r in records if r["entry"]["domain"] == "ship_scifi" and r["contact_count"] > 0]

    cohorts = {
        "clean_mini_all": _aggregate_cohort(clean_mini),
        "standard_paired": _aggregate_cohort(std_mini),
        "thin_paired": _aggregate_cohort(thin_mini),
        "atlas_alt": _aggregate_cohort(atlas_mini),
        "default_studio_unpaired": _aggregate_cohort(default_mini),
        "ships_scifi_reference": _aggregate_cohort(ships),
    }

    by_studio: dict[str, dict[str, Any]] = {}
    for studio in sorted({r["entry"]["studio"] for r in clean_mini}):
        sub = [r for r in clean_mini if r["entry"]["studio"] == studio]
        by_studio[studio] = _aggregate_cohort(sub)

    pair_rows, pair_summary = analyze_std_thin_pairs(records)

    geom_std = [r for r in clean_mini if r["geom_status"] == "ok" and r["entry"]["tier"] != "Thin"]
    geom_thin = [r for r in clean_mini if r["geom_status"] == "ok" and r["entry"]["tier"] == "Thin"]
    thick_std = _thickness_bins(geom_std)
    thick_thin = _thickness_bins(geom_thin)
    island_std = _island_growth_bins(geom_std)
    island_thin = _island_growth_bins(geom_thin)

    # Save tabular artifacts.
    with (out_dir / "file_inventory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "studio", "tier", "domain", "source_kind", "container_path", "member_path",
            "appVersion", "object_count", "mesh_hash", "scene_x", "scene_y", "scene_z",
            "shrink_x", "shrink_y", "shrink_z", "layer_h_um",
            "contacts", "braces", "mini", "branched", "model_to_model",
            "pd_p50", "pillar_p50", "nn_all_p50", "nn_thin08_p50", "geom_status",
        ])
        for r in records:
            e = r["entry"]
            sd = r["scene_dim"] or {}
            mh = r["objects"][0]["mesh_hash"] if r["objects"] else ""
            w.writerow([
                e["studio"], e["tier"], e["domain"], e["source_kind"], e["container_path"], e["member_path"],
                r["appVersion"], r["object_count"], mh, sd.get("x"), sd.get("y"), sd.get("z"),
                *r["shrink_scale"], r["normal_layer_height_um"],
                r["contact_count"], r["brace_count"], r["mini_count"], r["branch_count"], r["model_to_model_count"],
                quantile_summary(r["tip_point_diams"])["p50"],
                quantile_summary(r["pillar_diams"])["p50"],
                quantile_summary(r["nn_all"])["p50"],
                quantile_summary(r["nn_thin_08"])["p50"],
                r["geom_status"],
            ])

    with (out_dir / "paired_std_thin.csv").open("w", newline="", encoding="utf-8-sig") as f:
        if pair_rows:
            w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            w.writeheader()
            w.writerows(pair_rows)

    with (out_dir / "per_file_metrics.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            slim = {k: v for k, v in r.items() if k not in ("scene_tips", "geom_samples")}
            f.write(json.dumps(slim, ensure_ascii=False) + "\n")

    summary = {
        "total_unique_readable": len(records),
        "duplicate_skipped": dup_count,
        "failed_count": len(failures),
        "failures": failures[:50],
        "clean_mini_count": len(clean_mini),
        "geom_analyzed_std_or_default": len(geom_std),
        "geom_analyzed_thin": len(geom_thin),
        "cohorts": cohorts,
        "by_studio": by_studio,
        "pair_summary": pair_summary,
        "thickness_bins_std_default": thick_std,
        "thickness_bins_thin": thick_thin,
        "island_growth_std_default": island_std,
        "island_growth_thin": island_thin,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build human-readable Markdown baseline report.
    lines: list[str] = []
    lines.append("# 微缩棋子大师预支撑工艺参数基线表（Task 2 v1）")
    lines.append("")
    lines.append("> 数据来源：只读扫描本地 `.lys` 工程目录（含散落 `.lys` 及 `.zip/.7z/.rar` 归档）。")
    lines.append("> 坐标口径：场景原生坐标系（`Rz @ Ry @ Rx`，`support.tip` / `tipNormal` 位于未旋转模型局部空间）；树脂导出补偿 `shrinkScaleX/Y/Z` 已显式隔离，不混入场景几何。")
    lines.append("> 记录净化：已严格剔除 `type == 0` 或 `parentTipId != None` 的柱间连杆（braces），所有直径与间距仅统计真实接触模型的支撑点。")
    lines.append("")
    lines.append("## 1. 扫描总览与数据边界")
    lines.append("")
    lines.append(f"- 去重后成功读取工程：**{len(records)}** 个（跳过内容重复 **{dup_count}** 个，解析失败 **{len(failures)}** 个）")
    lines.append(f"- 纳入微缩棋子主基线（`miniature`/`weapon_part`/`shield_bit`/`prop_bit` 且有效接触点 > 0）：**{len(clean_mini)}** 个")
    lines.append(f"  - 配对确认 `Standard`：**{len(std_mini)}** 个")
    lines.append(f"  - 配对确认 `Thin`：**{len(thin_mini)}** 个")
    lines.append(f"  - Atlas 备选方案 (`Atlas_Alt`)：**{len(atlas_mini)}** 个")
    lines.append(f"  - 未配对工作室默认 (`Default_Studio`)：**{len(default_mini)}** 个（按评审规范不擅自标作 Standard）")
    lines.append(f"- 非微缩参考（科幻舰船 `ship_scifi`，单独隔离）：**{len(ships)}** 个")
    lines.append(f"- 完成 3D 射线厚度 + 局部孤岛截面积分析：**Standard/默认 {len(geom_std)} 个 + Thin {len(geom_thin)} 个**")
    lines.append(f"- 存在非 100% 树脂导出 `shrinkScale` 的微缩工程数：**{cohorts['clean_mini_all']['shrink_non_unit_files']}** 个（已在计算前隔离）")
    lines.append("")

    lines.append("## 2. 核心参数分位数总表（P10 / P25 / **P50** / P75 / P90 / P95，单位 mm）")
    lines.append("")
    lines.append("| 组别 | 文件数 | 接触点数/件 (P50) | 尖端直径 `pointDiameter` | 柱身直径 `join/tip.diameter` | 尖端长度 `tip.length` | 全局最近邻间距 NN |")
    lines.append("|---|---:|---:|---|---|---|---|")
    label_map = [
        ("standard_paired", "Standard（配对）"),
        ("thin_paired", "Thin（配对）"),
        ("atlas_alt", "Atlas 备选支撑"),
        ("default_studio_unpaired", "未配对工作室默认"),
        ("ships_scifi_reference", "舰船参考（隔离）"),
    ]
    for key, label in label_map:
        c = cohorts[key]
        cnt_p50 = c["contacts_per_file"]["p50"]
        cnt_str = f"{cnt_p50:.0f}" if cnt_p50 is not None else "—"
        lines.append(
            f"| {label} | {c['file_count']} | {cnt_str} | "
            f"{_fmt_q(c['tip_point_diameter'])} | {_fmt_q(c['pillar_diameter'])} | "
            f"{_fmt_q(c['tip_length'])} | {_fmt_q(c['nn_all'])} |"
        )
    lines.append("")

    lines.append("### 拓扑与辅助参数（微缩主基线）")
    lines.append("")
    lines.append("| 组别 | 连杆/接触比 (P50) | 分叉挂主柱比例 (P50) | 模型上生小撑 `mini` 比例 (P50) | 穿透深度 `penetration` (P50/P95) |")
    lines.append("|---|---:|---:|---:|---:|")
    for key, label in label_map[:4]:
        c = cohorts[key]
        def _p50(q: dict[str, Any]) -> str:
            return f"{q['p50']:.3f}" if q["p50"] is not None else "—"
        pen = c["penetration"]
        pen_s = f"{pen['p50']:.3f} / {pen['p95']:.3f}" if pen["n"] else "—"
        lines.append(f"| {label} | {_p50(c['brace_ratio'])} | {_p50(c['branch_ratio'])} | {_p50(c['mini_ratio'])} | {pen_s} |")
    lines.append("")

    lines.append("## 3. 按工作室/系列拆分（防风格混淆）")
    lines.append("")
    lines.append("| 工作室/系列 | 文件数 | 接触点数 P50 | `pointDiameter` P25 / **P50** / P75 / P95 | 柱身直径 P50 | 全局 NN 间距 P50 |")
    lines.append("|---|---:|---:|---|---:|---:|")
    for st, c in by_studio.items():
        pd = c["tip_point_diameter"]
        pd_s = f"{pd['p25']:.3f} / **{pd['p50']:.3f}** / {pd['p75']:.3f} / {pd['p95']:.3f}" if pd["n"] else "—"
        pl = c["pillar_diameter"]["p50"]
        nn = c["nn_all"]["p50"]
        cn = c["contacts_per_file"]["p50"]
        lines.append(
            f"| {st} | {c['file_count']} | {cn:.0f} | {pd_s} | "
            f"{f'{pl:.3f}' if pl is not None else '—'} | {f'{nn:.3f}' if nn is not None else '—'} |"
        )
    lines.append("")

    lines.append("## 4. Standard vs Thin 同模配对逐点对比")
    lines.append("")
    lines.append(f"- 配对总数：**{pair_summary['pair_count']}** 组（同网格 Hash：**{pair_summary['same_mesh_hash_count']}** 组，同姿态（<0.05°）：**{pair_summary['same_pose_count']}** 组）")
    lines.append(f"- 一对一落点匹配率（仅统计同几何+同姿态组）：")
    lines.append(f"  - `≤ 0.10 mm`: {_fmt_q(pair_summary['match_rate_010'])}")
    lines.append(f"  - `≤ 0.25 mm`: {_fmt_q(pair_summary['match_rate_025'])}")
    lines.append(f"  - `≤ 0.50 mm`: {_fmt_q(pair_summary['match_rate_050'])}")
    lines.append(f"- 成功一对一匹配接触点（`≤ 0.25 mm`）：**{pair_summary['matched_tips_n']}** 对")
    lines.append(f"  - Standard `pointDiameter`: {_fmt_q(pair_summary['matched_std_pd'])}")
    lines.append(f"  - Thin `pointDiameter`: {_fmt_q(pair_summary['matched_thin_pd'])}")
    lines.append(f"  - Δ(`Thin - Standard`) 尖端直径: {_fmt_q(pair_summary['matched_delta_pd'])}")
    lines.append(f"  - `Thin / Standard` 尖端直径比: {_fmt_q(pair_summary['matched_ratio_thin_over_std'])}")
    lines.append(f"  - Δ(`Thin - Standard`) 柱身直径: {_fmt_q(pair_summary['matched_delta_pillar'])}")
    lines.append("")

    lines.append("## 5. 局部射线厚度（`eff_thick = min(法向内射, 垂直向上)`）→ 尖端/柱身直径映射")
    lines.append("")
    lines.append("### 5.1 Standard / 工作室默认（物理兜底主参考）")
    lines.append("")
    lines.append("| 局部射线厚度区间 | 样本点 n | `pointDiameter` P10 / P25 / **P50** / P75 / P90 / P95 | 柱身直径 P50 | NN 间距 P50 |")
    lines.append("|---|---:|---|---:|---:|")
    for row in thick_std:
        pl = row["pillar_diameter"]["p50"]
        nn = row["nn_dist"]["p50"]
        lines.append(
            f"| {row['bin']} | {row['n']} | {_fmt_q(row['tip_point_diameter'])} | "
            f"{f'{pl:.3f}' if pl is not None else '—'} | {f'{nn:.3f}' if nn is not None else '—'} |"
        )
    lines.append("")
    lines.append("### 5.2 Thin（无痕轻撑）")
    lines.append("")
    lines.append("| 局部射线厚度区间 | 样本点 n | `pointDiameter` P10 / P25 / **P50** / P75 / P90 / P95 | 柱身直径 P50 | NN 间距 P50 |")
    lines.append("|---|---:|---|---:|---:|")
    for row in thick_thin:
        pl = row["pillar_diameter"]["p50"]
        nn = row["nn_dist"]["p50"]
        lines.append(
            f"| {row['bin']} | {row['n']} | {_fmt_q(row['tip_point_diameter'])} | "
            f"{f'{pl:.3f}' if pl is not None else '—'} | {f'{nn:.3f}' if nn is not None else '—'} |"
        )
    lines.append("")

    lines.append("## 6. 薄边边缘缝合间距（NN 3D 距离，mm）")
    lines.append("")
    lines.append("| 组别 | 全部接触点 NN | 厚度 ≤ 0.8 mm 薄边缝合 NN | 厚度 ≤ 1.2 mm 细部 NN | 厚度 ≤ 1.5 mm NN |")
    lines.append("|---|---|---|---|---|")
    for label, recs in [("Standard/默认 (geom)", geom_std), ("Thin (geom)", geom_thin)]:
        c = _aggregate_cohort(recs)
        lines.append(
            f"| {label} | {_fmt_q(c['nn_all'])} | {_fmt_q(c['nn_thin_08'])} | "
            f"{_fmt_q(c['nn_thin_12'])} | {_fmt_q(c['nn_thin_15'])} |"
        )
    lines.append("")

    lines.append("## 7. 孤岛锚点 vs 上方 `+0.5 / +1.5 / +3.0 mm` 局部连通截面积")
    lines.append("")
    lines.append("> 判定口径：向下法向 `nz <= -0.35` 且接触点下方 `0.12 mm` 处局部连通面积 `<= 0.05 mm²` 视为孤岛出生锚点。")
    lines.append("")
    lines.append("### 7.1 Standard / 工作室默认")
    lines.append("")
    lines.append("| `+1.5 mm` 局部截面积区间 | 锚点数 n | A@+0.5 P50 | A@+1.5 P50 | A@+3.0 P50 | `pointDiameter` P25 / **P50** / P75 / P90 | 柱身直径 P50 |")
    lines.append("|---|---:|---:|---:|---:|---|---:|")
    for row in island_std:
        def _mp(q: dict[str, Any]) -> str:
            return f"{q['p50']:.3f}" if q["p50"] is not None else "—"
        pd = row["tip_point_diameter"]
        pd_s = f"{pd['p25']:.3f} / **{pd['p50']:.3f}** / {pd['p75']:.3f} / {pd['p90']:.3f}" if pd["n"] else "—"
        lines.append(
            f"| {row['bin']} | {row['n']} | {_mp(row['area_p05'])} | {_mp(row['area_p15'])} | {_mp(row['area_p30'])} | "
            f"{pd_s} | {_mp(row['pillar_diameter'])} |"
        )
    lines.append("")
    lines.append("### 7.2 Thin")
    lines.append("")
    lines.append("| `+1.5 mm` 局部截面积区间 | 锚点数 n | A@+0.5 P50 | A@+1.5 P50 | A@+3.0 P50 | `pointDiameter` P25 / **P50** / P75 / P90 | 柱身直径 P50 |")
    lines.append("|---|---:|---:|---:|---:|---|---:|")
    for row in island_thin:
        def _mp(q: dict[str, Any]) -> str:
            return f"{q['p50']:.3f}" if q["p50"] is not None else "—"
        pd = row["tip_point_diameter"]
        pd_s = f"{pd['p25']:.3f} / **{pd['p50']:.3f}** / {pd['p75']:.3f} / {pd['p90']:.3f}" if pd["n"] else "—"
        lines.append(
            f"| {row['bin']} | {row['n']} | {_mp(row['area_p05'])} | {_mp(row['area_p15'])} | {_mp(row['area_p30'])} | "
            f"{pd_s} | {_mp(row['pillar_diameter'])} |"
        )
    lines.append("")

    if failures:
        lines.append("## 8. 异常/解析失败样本（隔离清单）")
        lines.append("")
        for fl in failures[:25]:
            lines.append(f"- `{fl['source']}`: {fl['error']}")
        if len(failures) > 25:
            lines.append(f"- ...（共 {len(failures)} 个失败条目，详见 `summary.json`）")
        lines.append("")

    (out_dir / "baseline_table.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
