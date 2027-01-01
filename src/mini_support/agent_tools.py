"""Universal AI Tool Engine for conversational SLA support generation & adjustment.

Works identically across:
- Built-in OpenAI-compatible AI Chat (GPT / Gemini / DeepSeek / Qwen / OpenRouter / Ollama)
- Standard MCP Server (Cursor / Windsurf / Antigravity / Gemini CLI / OpenAI Codex)
- Direct Python / CLI scripting
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .formats.chitubox_writer import export_chitubox_to_stl, write_chitubox_from_triangles
from .formats.stl import parse_stl_triangles, read_stl_triangles, write_stl_triangles
from .generator.config import SupportTierConfig, build_v075_config, build_v080_config
from .generator.epic import detect_epic
from .generator.face_mask import FaceMask, load_face_mask, validate_face_mask
from .generator.orientation_advisor import OrientationCandidate, recommend_orientations
from .generator.pipeline import generate_deterministic_supports


SYSTEM_PROMPT = """你是「微缩棋子 SLA/MSLA 智能支撑工艺工程师」（mini-support v0.8.0）。
你连接了本地确定性光固化物理打支撑引擎（默认 v0.8.0 A），支持直接读取用户本地的 `.stl` 文件，运行两阶段球面离型姿态推荐、生成带工程审计与无交叉 3D Warren 桁架连杆的支撑，并输出原生 `.chitubox` 工程文件供 CHITUBOX 打开微调和切片。

## 核心规则与参数知识（v0.8.0 A）
- 选面与朝向分离。已在工作台绑定的选面会自动应用，也可指定 face_mask_path 指向对应原始 STL 的 .face_mask.json。不要推测面索引。保护面尖端上限 0.18 mm。
- sacrificial_strength 默认沿用选面文件，medium 用于常规牺牲面，用户要求强化时才用 strong。epic_scale 省略时自动识别，可显式开关。sparse 默认关闭。贴板用 on_plate 或 z_lift_mm=0。手填角度才允许倒挂。
- 两档预设：
  - `Thin`（无痕轻撑，微缩棋子推荐默认）：可见常规面 `0.18 mm`、薄边/细武器 `0.16 mm`、隐藏底部重锚 `0.42 mm`、柱身 `0.86–1.05 mm` + `0.56 mm` Warren 桁架连杆。
  - `Standard`（稳妥高通过率，大件/重件推荐）：可见常规面 `0.18 mm`（可调粗）、底部重锚 `0.42 mm`、柱身 `0.95–1.10 mm` + `0.62 mm` 桁架连杆。
- 常见自然语言调整映射（通过 `adjust_last_supports` 或 `generate_supports` 的参数执行）：
  - 「反面才是可见面 / 翻面 / 把正面朝上」→ 使用 `flip_rx=True` / `flip_ry=True`，或直接指定 `rx_deg=180, ry_deg=0`（背朝下）。
  - 「再后仰 15 度 / 角度平一点」→ 调整 `delta_rx` / `delta_ry` 或直接指定 `rx_deg` / `ry_deg`。
  - 「尖端再细一点 / 粗一点」→ 调 `tip_scale`（如 `0.85` 细 15%、`1.15` 粗 15%）或直接指定 `heavy_tip_diam`、`body_tip_diam`、`thin_edge_tip_diam`。
  - 「支撑太密了 / 太稀了」→ 调 `spacing_scale`（`>1.0` 如 `1.2` 更疏、`<1.0` 如 `0.8` 更密）。
  - 「连杆太密 / 少一点 / 关掉连杆 / 加粗连杆」→ 调 `enable_truss_bracing`、`brace_z_step_mm`（增大变疏，如 `6.5`）、`brace_max_neighbors`（如 `2`）、`brace_diam_mm`（如 `0.70`）。
  - 「抬高改到 6 mm」→ 调 `z_lift_mm=6.0`。

## 回复要求
1. 每次收到模型路径先调用工具执行，**严禁编造支撑数量、审计状态、接触面积或文件路径**。
2. 每次生成新工程都写入新版本号文件（不覆盖旧版）；若工程审计返回 `FAIL`（`exported=false`），必须明确告知用户已拦截导出并给出调角度或参数的建议，严禁谎称可直接打印。
3. 导出成功后清晰报出：输出 `.chitubox` 完整路径、审计状态（`PASS` / `REVIEW`）、旋转角 `(Rx, Ry)`、支撑数、孤岛数、连杆数、总接触面积，并询问用户是否需要翻面、调密或改粗细。
"""


_PAINT_OPTIONS = {
    "face_mask_path": {"type": "string", "description": "Local .face_mask.json for this exact STL"},
    "sacrificial_strength": {"type": "string", "enum": ["medium", "strong"]},
    "epic_scale": {"type": "boolean", "description": "Omit to detect miniature scale automatically"},
    "on_plate": {"type": "boolean", "description": "Place directly on the build plate"},
    "sparse": {"type": "boolean", "description": "Increase optional spacing only"},
    "export_stl": {"type": "boolean", "description": "Also export the supported STL"},
}


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_model",
            "description": "Inspect a local .stl model's triangle count and bounding box dimensions (mm).",
            "parameters": {
                "type": "object",
                "properties": {
                    "stl_path": {"type": "string", "description": "Absolute path to local .stl file"},
                },
                "required": ["stl_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_orientation",
            "description": "Run 2-stage spherical orientation analysis on a local .stl and return Top-K SLA release orientations (minimizing peak area, layer jump, islands, overhangs, suction cups), plus inverted recommendations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stl_path": {"type": "string", "description": "Absolute path to local .stl file"},
                    "top_k": {"type": "integer", "default": 4, "description": "Number of top angles to return"},
                    "front_axis": {
                        "type": "string",
                        "default": "none",
                        "description": "Optional front-facing axis to keep pointing upward: +X, -X, +Y, -Y, +Z, -Z, or none",
                    },
                    "allow_invert": {
                        "type": "boolean",
                        "default": False,
                        "description": "Allow inverted (>70 deg) poses as top auto-selection (false by default)",
                    },
                },
                "required": ["stl_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_supports",
            "description": "Generate deterministic v0.8.0 A physics supports + 3D Warren truss bracing from a local .stl, run engineering audit, and write a native .chitubox project (blocked on audit FAIL unless allow_unanchored_islands=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    "stl_path": {"type": "string", "description": "Absolute path to local .stl file"},
                    **_PAINT_OPTIONS,
                    "tier": {"type": "string", "enum": ["Thin", "Standard"], "default": "Thin"},
                    "rx_deg": {"type": "number", "description": "Optional X rotation in degrees (auto-recommended if omitted)"},
                    "ry_deg": {"type": "number", "description": "Optional Y rotation in degrees (auto-recommended if omitted)"},
                    "z_lift_mm": {"type": "number", "default": 5.0, "description": "Lift height above build plate in mm"},
                    "front_axis": {"type": "string", "default": "none"},
                    "allow_invert": {"type": "boolean", "default": False, "description": "Legacy option. Only explicit manual angles permit inversion in v0.8.0."},
                    "allow_unanchored_islands": {"type": "boolean", "default": False, "description": "Diagnostic override: export .chitubox even if engineering/island audit returns FAIL"},
                    "out_dir": {"type": "string", "description": "Optional output folder (defaults to workspace outputs/)"},
                    "tip_scale": {"type": "number", "default": 1.0, "description": "Multiply all tip diameters (e.g. 0.85 thinner, 1.15 thicker)"},
                    "spacing_scale": {"type": "number", "default": 1.0, "description": "Multiply support spacing (>1.0 sparser, <1.0 denser)"},
                    "pillar_scale": {"type": "number", "default": 1.0, "description": "Multiply pillar diameters"},
                    "heavy_tip_diam": {"type": "number", "description": "Explicit bottom heavy anchor tip diameter (mm)"},
                    "body_tip_diam": {"type": "number", "description": "Explicit regular body tip diameter (mm)"},
                    "thin_edge_tip_diam": {"type": "number", "description": "Explicit thin-edge tip diameter (mm)"},
                    "enable_truss_bracing": {"type": "boolean", "default": True},
                    "brace_diam_mm": {"type": "number", "description": "Cross-brace strut diameter in mm (default 0.56-0.62)"},
                    "brace_z_step_mm": {"type": "number", "description": "Vertical spacing between brace bays in mm (larger = sparser)"},
                    "brace_max_neighbors": {"type": "integer", "description": "Max truss neighbor pillars per pillar (1-4, default 2-3)"},
                },
                "required": ["stl_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_last_supports",
            "description": "Incrementally tweak the most recently generated .chitubox job (flip side, adjust angle, tip thickness, density, truss bracing, tier, or lift) and write a new versioned .chitubox file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "stl_path": {"type": "string", "description": "Revalidate the previous mask on a new STL"},
                    "flip_rx": {"type": "boolean", "default": False, "description": "Negate previous rx_deg (e.g. +30 -> -30 to swap visible/hidden face)"},
                    "flip_ry": {"type": "boolean", "default": False, "description": "Negate previous ry_deg"},
                    "delta_rx": {"type": "number", "default": 0.0, "description": "Add degrees to previous rx_deg"},
                    "delta_ry": {"type": "number", "default": 0.0, "description": "Add degrees to previous ry_deg"},
                    "rx_deg": {"type": "number", "description": "Override exact rx_deg"},
                    "ry_deg": {"type": "number", "description": "Override exact ry_deg"},
                    **_PAINT_OPTIONS,
                    "tier": {"type": "string", "enum": ["Thin", "Standard"]},
                    "z_lift_mm": {"type": "number"},
                    "tip_scale": {"type": "number"},
                    "spacing_scale": {"type": "number"},
                    "pillar_scale": {"type": "number"},
                    "heavy_tip_diam": {"type": "number"},
                    "body_tip_diam": {"type": "number"},
                    "thin_edge_tip_diam": {"type": "number"},
                    "enable_truss_bracing": {"type": "boolean"},
                    "brace_diam_mm": {"type": "number"},
                    "brace_z_step_mm": {"type": "number"},
                    "brace_max_neighbors": {"type": "integer"},
                    "allow_unanchored_islands": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_outputs",
            "description": "List generated .chitubox projects and their metrics from this session.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def build_config_with_overrides(tier: str, overrides: dict[str, Any]) -> SupportTierConfig:
    legacy = overrides.get("_legacy_dispatch", False)
    base = build_v075_config(tier, "A") if legacy else build_v080_config(
        tier, "A", epic_scale=bool(overrides.get("epic_scale")),
        on_plate=bool(overrides.get("on_plate") or overrides.get("z_lift_mm") == 0),
        sparse=bool(overrides.get("sparse")),
        sacrificial_strength=overrides.get("sacrificial_strength") or "medium",
    )
    tip_scale = float(overrides.get("tip_scale") or 1.0)
    sp_scale = float(overrides.get("spacing_scale") or 1.0)
    pil_scale = float(overrides.get("pillar_scale") or 1.0)

    def _clamp(v: float, lo: float, hi: float) -> float:
        return round(max(lo, min(hi, v)), 3)

    body_d = _clamp(float(overrides.get("body_tip_diam") or base.body_tip_diam * tip_scale), 0.14, 0.60)
    heavy_d = _clamp(float(overrides.get("heavy_tip_diam") or base.heavy_tip_diam * tip_scale), 0.20, 0.80)
    edge_d = _clamp(float(overrides.get("thin_edge_tip_diam") or base.thin_edge_tip_diam * tip_scale), 0.12, 0.45)

    return replace(
        base,
        heavy_tip_diam=heavy_d,
        hidden_heavy_tip_diam=heavy_d,
        body_tip_diam=body_d,
        visible_max_tip_diam=body_d,
        island_min_tip_diam=body_d,
        slender_tip_diam=_clamp(base.slender_tip_diam * tip_scale, 0.12, 0.50),
        thin_edge_tip_diam=edge_d,
        heavy_pillar_diam=_clamp(base.heavy_pillar_diam * pil_scale, 0.70, 2.00),
        body_pillar_diam=_clamp(base.body_pillar_diam * pil_scale, 0.70, 1.80),
        slender_pillar_diam=_clamp(base.slender_pillar_diam * pil_scale, 0.65, 1.60),
        thin_edge_pillar_diam=_clamp(base.thin_edge_pillar_diam * pil_scale, 0.65, 1.60),
        thin_edge_spacing_mm=_clamp(base.thin_edge_spacing_mm * sp_scale, 0.55, 3.00),
        overhang_spacing_mm=_clamp(base.overhang_spacing_mm * sp_scale, 0.80, 4.00),
        min_spacing_mm=_clamp(base.min_spacing_mm * sp_scale, 0.40, 2.00),
        enable_truss_bracing=bool(
            base.enable_truss_bracing
            if overrides.get("enable_truss_bracing") is None
            else overrides["enable_truss_bracing"]
        ),
        brace_diam_mm=_clamp(float(overrides.get("brace_diam_mm") or base.brace_diam_mm), 0.45, 1.30),
        brace_z_step_mm=_clamp(float(overrides.get("brace_z_step_mm") or base.brace_z_step_mm), 2.5, 14.0),
        brace_max_neighbors=max(1, min(4, int(overrides.get("brace_max_neighbors") or base.brace_max_neighbors))),
    )


class SupportAgentSession:
    """Stateful tool executor backing Chat UI, CLI chat, and MCP server."""

    def __init__(self, default_out_dir: str | Path | None = None) -> None:
        self.default_out_dir = Path(default_out_dir or (Path.cwd() / "outputs")).resolve()
        self.default_out_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []
        self.last_params: dict[str, Any] | None = None
        self.bound_masks: dict[Path, FaceMask] = {}

    def bind_mask(self, path: str | Path, mask: FaceMask) -> None:
        """Keep a validated snapshot for quick actions and subsequent chat turns."""
        fp = Path(path).expanduser().resolve()
        self.bound_masks[fp] = mask
        if self.last_params and self.last_params["stl_path"] == str(fp):
            self.last_params.update(face_mask=mask.to_dict(), sacrificial_strength=mask.sacrificial_strength,
                                    _legacy_dispatch=False)

    def _next_versioned_path(self, out_dir: Path, stem: str, tier: str, version: str) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        v = 1
        while True:
            cand = out_dir / f"{stem}_{tier.lower()}_v{version.replace('.', '')}A_v{v}.chitubox"
            if not any(cand.with_suffix(s).exists() for s in (".chitubox", ".stl", ".report.json")):
                return cand
            v += 1

    def inspect_model(self, stl_path: str) -> dict[str, Any]:
        fp = Path(stl_path).expanduser().resolve()
        if not fp.exists():
            raise FileNotFoundError(f"STL not found: {fp}")
        tris = read_stl_triangles(fp)
        mn = tris.reshape(-1, 3).min(axis=0)
        mx = tris.reshape(-1, 3).max(axis=0)
        dim = mx - mn
        return {
            "stl_path": str(fp),
            "triangles": int(len(tris)),
            "dimensions_mm": {"x": round(float(dim[0]), 2), "y": round(float(dim[1]), 2), "z": round(float(dim[2]), 2)},
            "max_span_mm": round(float(dim.max()), 2),
        }

    def recommend_orientation(
        self, stl_path: str, top_k: int = 4, front_axis: str = "none", allow_invert: bool = False
    ) -> dict[str, Any]:
        fp = Path(stl_path).expanduser().resolve()
        if not fp.exists():
            raise FileNotFoundError(f"STL not found: {fp}")
        tris = read_stl_triangles(fp)
        res = recommend_orientations(
            tris, top_k=int(top_k), front_axis=front_axis, allow_invert=bool(allow_invert)
        )
        res["stl_path"] = str(fp)
        return res

    def generate_supports(self, **kwargs: Any) -> dict[str, Any]:
        t0 = time.time()
        fp = Path(kwargs["stl_path"]).expanduser().resolve()
        if not fp.exists():
            raise FileNotFoundError(f"STL not found: {fp}")

        tier = str(kwargs.get("tier") or "Thin")
        z_lift = float(kwargs.get("z_lift_mm") if kwargs.get("z_lift_mm") is not None else 5.0)
        front_axis = str(kwargs.get("front_axis") or "none")
        if tier not in ("Thin", "Standard") or not np.isfinite(z_lift) or z_lift < 0:
            raise ValueError("Expected Thin/Standard and a non-negative finite lift")
        for key in ("epic_scale", "sparse", "on_plate", "export_stl"):
            if kwargs.get(key) is not None and type(kwargs[key]) is not bool:
                raise ValueError(f"{key} must be boolean")
        if kwargs.get("on_plate"):
            z_lift = 0.
        legacy = bool(kwargs.pop("_legacy_dispatch", False))
        allow_invert = legacy and bool(kwargs.get("allow_invert", False))
        allow_unanchored = bool(kwargs.get("allow_unanchored_islands", False))
        out_dir = Path(kwargs["out_dir"]).expanduser().resolve() if kwargs.get("out_dir") else self.default_out_dir

        raw = fp.read_bytes()
        raw_tris = parse_stl_triangles(raw, fp)
        if not np.isfinite(raw_tris).all():
            raise ValueError("Non-finite STL coordinates")
        mask_data = kwargs.get("face_mask", self.bound_masks.get(fp))
        if kwargs.get("face_mask_path") is not None:
            if kwargs.get("face_mask") is not None:
                raise ValueError("Supply only one of face_mask_path and face_mask")
            mask = load_face_mask(kwargs["face_mask_path"], raw, len(raw_tris))
        elif mask_data is not None:
            mask = validate_face_mask(mask_data, raw, len(raw_tris))
        else:
            mask = None
        del raw
        if mask or z_lift == 0:
            legacy = False
        strength = kwargs.get("sacrificial_strength")
        if strength is None:
            strength = mask.sacrificial_strength if mask else "medium"
        if strength not in ("medium", "strong"):
            raise ValueError("Invalid sacrificial_strength")
        epic = kwargs.get("epic_scale")
        if not legacy and epic is None:
            span = np.ptp(raw_tris.reshape(-1, 3), axis=0).max()
            epic = 6. <= span <= 18. or detect_epic(raw_tris) is not None
        cfg = build_config_with_overrides(tier, dict(
            kwargs, _legacy_dispatch=legacy, z_lift_mm=z_lift, on_plate=z_lift == 0.,
            epic_scale=epic, sacrificial_strength=strength))
        rx = kwargs.get("rx_deg")
        ry = kwargs.get("ry_deg")
        ori_note = "manual"
        if rx is None and ry is None:
            ori = recommend_orientations(
                raw_tris, top_k=3, front_axis=front_axis, allow_invert=allow_invert
            )
            choices = [ori.get("selected"), *ori.get("top_recommendations", []),
                       *ori.get("ranked_recommendations", [])]
            best = next((row for row in choices if row and (legacy or OrientationCandidate(
                row["rx_deg"], row["ry_deg"]).rotation_matrix()[2, 2] >= 0)),
                dict(rx_deg=0., ry_deg=0., notes="upright fallback"))
            rx, ry = float(best["rx_deg"]), float(best["ry_deg"])
            ori_note = best.get("notes", "auto")
        else:
            rx = float(rx or 0.0)
            ry = float(ry or 0.0)

        if not np.isfinite([rx, ry]).all():
            raise ValueError("Non-finite angle")
        R = OrientationCandidate(rx, ry, 0.0).rotation_matrix()
        rot_tris = raw_tris @ R.T
        v_flat = rot_tris.reshape(-1, 3)
        center = 0.5 * (v_flat.min(axis=0) + v_flat.max(axis=0))
        centered_tris = rot_tris - center

        min_z = float(centered_tris[:, :, 2].min())
        base_bot_z = min_z - (z_lift - 1.0)

        specs, braces, report = generate_deterministic_supports(
            centered_tris, base_bot_z, raw_triangles=raw_tris, tier=tier, config=cfg, face_mask=mask
        )
        out_path = self._next_versioned_path(out_dir, fp.stem, tier, cfg.generator_version)
        report_path = out_path.with_suffix(".report.json")

        audit_status = str(report.get("engineering_audit", {}).get("status", "PASS"))
        island_passed = bool(report.get("island_audit", {}).get("passed", True))
        failed = (not island_passed) or (audit_status == "FAIL")

        exported = False
        stl_out = None
        project = None
        print_warning: str | None = None
        if failed and not allow_unanchored:
            print_warning = (
                f"Engineering/Island audit FAILED (status={audit_status}, "
                f"unanchored={report['island_audit']['unanchored_count']}). "
                "Export blocked by zero-silent-drop policy."
            )
        else:
            if failed:
                print_warning = "Diagnostic only (audit FAIL override). Do not print without review."
            if specs:
                write_chitubox_from_triangles(
                    out_path, centered_tris, fp.name, specs, braces=braces, z_lift_mm=z_lift
                )
                project = str(out_path)
                if kwargs.get("export_stl"):
                    stl_out = out_path.with_suffix(".stl")
                    export_chitubox_to_stl(out_path, stl_out, z_zero_plate=True)
            elif cfg.on_plate and not failed and report["island_audit"].get("anchored_direct_to_plate"):
                # CHITUBOX requires standalone columns. A direct plate job can have only bridges.
                parts = [centered_tris]
                if braces:
                    from .formats.chitubox_writer import StandaloneSupportTemplate, _materialize_brace
                    template = StandaloneSupportTemplate.from_bundled()
                    for brace in braces:
                        _, chunks = _materialize_brace(template, brace)
                        parts.extend(np.frombuffer(b, "<f4").reshape(-1, 3, 3) for b in chunks if b)
                combined = np.concatenate(parts)
                combined[:, :, 2] -= min_z
                stl_out = out_path.with_suffix(".stl")
                write_stl_triangles(stl_out, combined, header_text="mini-support v0.8.0 plate")
            else:
                print_warning = "No exportable standalone supports."
            exported = bool(project or stl_out)

        # Save active parameters for subsequent conversational adjustments!
        self.last_params = {
            "stl_path": str(fp),
            "out_dir": str(out_dir),
            "_legacy_dispatch": legacy,
            "face_mask": mask.to_dict() if mask else None,
            "sacrificial_strength": strength,
            "epic_scale": kwargs.get("epic_scale"),
            "sparse": bool(kwargs.get("sparse")),
            "export_stl": bool(kwargs.get("export_stl")),
            "tier": tier,
            "rx_deg": rx,
            "ry_deg": ry,
            "z_lift_mm": z_lift,
            "front_axis": front_axis,
            "allow_invert": allow_invert,
            "allow_unanchored_islands": allow_unanchored,
            "tip_scale": float(kwargs.get("tip_scale") or 1.0),
            "spacing_scale": float(kwargs.get("spacing_scale") or 1.0),
            "pillar_scale": float(kwargs.get("pillar_scale") or 1.0),
            "heavy_tip_diam": kwargs.get("heavy_tip_diam"),
            "body_tip_diam": kwargs.get("body_tip_diam"),
            "thin_edge_tip_diam": kwargs.get("thin_edge_tip_diam"),
            "enable_truss_bracing": cfg.enable_truss_bracing,
            "brace_diam_mm": cfg.brace_diam_mm,
            "brace_z_step_mm": cfg.brace_z_step_mm,
            "brace_max_neighbors": cfg.brace_max_neighbors,
        }
        result: dict[str, Any] = {
            "exported": exported,
            "audit_status": audit_status,
            "print_warning": print_warning,
            "output_chitubox": project,
            "output_stl": str(stl_out) if stl_out else None,
            "mask_stl_sha256": mask.stl_sha256 if mask else None,
            "sacrificial_strength": strength,
            "epic_scale": bool(epic),
            "on_plate": cfg.on_plate,
            "sparse": bool(kwargs.get("sparse")),
            "report_json": str(report_path),
            "stl_path": str(fp),
            "tier": tier,
            "generator_version": report.get("generator_version", cfg.generator_version),
            "rotation_deg": {"rx": rx, "ry": ry, "rz": 0.0},
            "orientation_note": ori_note,
            "z_lift_mm": z_lift,
            "applied_config": {
                "tip_diams_mm": [cfg.thin_edge_tip_diam, cfg.slender_tip_diam, cfg.body_tip_diam, cfg.heavy_tip_diam],
                "spacing_mm": [cfg.thin_edge_spacing_mm, cfg.overhang_spacing_mm],
                "truss_bracing": cfg.enable_truss_bracing,
                "brace_diam_mm": cfg.brace_diam_mm,
                "brace_z_step_mm": cfg.brace_z_step_mm,
                "brace_max_neighbors": cfg.brace_max_neighbors,
            },
            "metrics": report,
            "file_size_mb": round((out_path if project else stl_out).stat().st_size / (1024 * 1024), 2) if exported else 0.0,
            "total_wall_sec": round(time.time() - t0, 2),
        }
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        if mask:
            self.bind_mask(fp, replace(mask, sacrificial_strength=strength))
        if exported:
            self.history.append(result)
        return result

    def adjust_last_supports(self, **kwargs: Any) -> dict[str, Any]:
        if self.last_params is None:
            raise ValueError("No previous support job in this session. Call generate_supports first.")
        merged = dict(self.last_params)
        if _PAINT_OPTIONS.keys() & kwargs.keys() or "face_mask" in kwargs:
            merged["_legacy_dispatch"] = False
        if "face_mask_path" in kwargs or "face_mask" in kwargs:
            merged.pop("face_mask", None)
            merged.pop("sacrificial_strength", None)
        if kwargs.get("on_plate") is False and merged["z_lift_mm"] == 0:
            merged["z_lift_mm"] = 5.
        if kwargs.get("flip_rx"):
            merged["rx_deg"] = -float(merged["rx_deg"])
        if kwargs.get("flip_ry"):
            merged["ry_deg"] = -float(merged["ry_deg"])
        if kwargs.get("delta_rx"):
            merged["rx_deg"] = float(merged["rx_deg"]) + float(kwargs["delta_rx"])
        if kwargs.get("delta_ry"):
            merged["ry_deg"] = float(merged["ry_deg"]) + float(kwargs["delta_ry"])

        for key in (
            "stl_path", "face_mask", *_PAINT_OPTIONS,
            "rx_deg", "ry_deg", "tier", "z_lift_mm", "allow_unanchored_islands",
            "heavy_tip_diam", "body_tip_diam", "thin_edge_tip_diam",
            "enable_truss_bracing", "brace_diam_mm", "brace_z_step_mm", "brace_max_neighbors",
        ):
            if kwargs.get(key) is not None:
                merged[key] = kwargs[key]

        for skey in ("tip_scale", "spacing_scale", "pillar_scale"):
            if kwargs.get(skey) is not None:
                merged[skey] = float(merged.get(skey, 1.0)) * float(kwargs[skey])
                if skey == "tip_scale":
                    merged["heavy_tip_diam"] = None
                    merged["body_tip_diam"] = None
                    merged["thin_edge_tip_diam"] = None

        return self.generate_supports(**merged)

    def list_outputs(self) -> dict[str, Any]:
        return {
            "count": len(self.history),
            "outputs": [
                {
                    "output_chitubox": h["output_chitubox"],
                    "output_stl": h["output_stl"],
                    "audit_status": h["audit_status"],
                    "tier": h["tier"],
                    "rotation_deg": h["rotation_deg"],
                    "total_supports": h["metrics"]["total_supports"],
                    "total_braces": h["metrics"]["total_braces"],
                    "total_contact_area_mm2": h["metrics"]["total_contact_area_mm2"],
                }
                for h in self.history
            ],
        }

    def dispatch(self, name: str, arguments: dict[str, Any], *, current: bool = False) -> dict[str, Any]:
        if name == "inspect_model":
            return self.inspect_model(**arguments)
        if name == "recommend_orientation":
            return self.recommend_orientation(**arguments)
        if name == "generate_supports":
            # The pre-0.8 Python dispatch API promises a v075 project. New clients
            # opt in at the protocol boundary, or by supplying any new option.
            legacy = not (current or "face_mask" in arguments or _PAINT_OPTIONS.keys() & arguments.keys())
            return self.generate_supports(**dict(arguments, _legacy_dispatch=legacy))
        if name == "adjust_last_supports":
            return self.adjust_last_supports(**arguments)
        if name == "list_outputs":
            return self.list_outputs()
        raise ValueError(f"Unknown tool: {name}")
