<div align="center">

# AutoResinSupport-Agent

**Deterministic physics-based SLA / MSLA auto-support engine for tabletop miniatures — with 3D Warren truss bracing, spherical orientation optimization, LLM natural-language control, engineering audits, and direct `.stl` / native `.chitubox` export.**

**English** | [简体中文](./README.zh-CN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-orange.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![Version](https://img.shields.io/badge/Engine-v0.7.5-green.svg)](./pyproject.toml)

</div>

---

## Key Features

- **Lightweight Pure-Python Geometry Kernel**: Depends only on `numpy`, `scipy`, and `msgpack` — no FreeCAD, Blender, or external slicer CLI required.
- **2-Stage Spherical Orientation Advisor** (`orientation_advisor.py`): Scores peak cross-section area, layer-to-layer area jumps, disconnected islands, downward overhang area, suction cups, and optional front-face protection. Reports full spherical rankings (including inverted `> 90°` candidates as opt-in recommendations while keeping auto-placement upright `≤ 70°` by default).
- **Fine Island Detection & Zero-Silent-Drop Audit**: Targets `0.03 mm` print layers using adaptive bulk slicing combined with continuous-mesh Morse local-minima checks and mandatory post-routing Island & Engineering Audits (`PASS` / `REVIEW` / `FAIL`).
- **Surface Classification & Craft Tiering (`Thin` / `Standard`)**: Classifies `SOLE`, `MATING`, `HIDDEN`, `VISIBLE`, and `PROTECTED` zones so heavy anchors stay on hidden/thick regions while typical visible surfaces keep slender needle-cone tips (`0.15–0.18 mm`, with audited exceptions for certified load-bearing or rod contacts).
- **Contact Proofs & Branch-Level Relay Planning (`v0.7.5 A`)**:
  - Convex apex seats (`apex_contact.py`), sloped-birth inboard footprints (`birth_footprint.py`), and explicit double-ended bent mini-bridges (`bridge_planner.py`, `contact_proof.py`).
  - Split `early_bearing_area` vs `mature_bearing_area` accounting so weak tip contacts (`apex`, shallow rescues, bridges) trigger targeted branch-local relay supports on sustained low-margin limbs and cantilevers without spamming already-stable regions (`relay.py`, `coverage_audit.py`).
- **Planar Warren Truss Bracing**: Generates collision-checked inter-pillar Warren / X-bay trusses checked for XY edge crossings, pillar interferences, and model clearance, with clean break-off margins below the skin.
- **Direct Supported `.stl` & Native `.chitubox` Export**: Exports ready-to-slice merged binary `.stl` files (usable in any resin slicer: Lychee, CHITUBOX, Anycubic Photon Workshop, Elegoo Satellite, PrusaSlicer, etc.) as well as standalone native `.chitubox` projects with editable support records and synced frustum caches.
- **Natural-Language LLM Control**: Drive orientation, support generation, flipping, density/tip/truss tweaks via natural language through the built-in Local Web Chat Studio, Terminal CLI Chat, standard MCP Server, or OpenAI Function Calling — compatible with **DeepSeek, OpenAI GPT, Google Gemini, Qwen, OpenRouter, local Ollama**, or any OpenAI-compatible API.

---

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/bocurg/AutoResinSupport-Agent.git
cd AutoResinSupport-Agent

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -e ".[dev]"
```

On Windows, you can also double-click `install_windows.bat` (creates `.venv` and installs `mini-support` in editable mode).

---

## Quick Start (CLI)

### 1. Auto-Orient & Generate Supports (`v0.7.5 A`, Recommended)

```bash
# Single STL (Thin tier, recommended for 28-32 mm miniatures)
python scripts/auto_support_stl.py \
  --in path/to/miniature.stl \
  --out-dir outputs \
  --v075-mode A \
  --tier Thin

# Batch process a directory of STLs
python scripts/auto_support_stl.py \
  --in path/to/stl_folder \
  --out-dir outputs \
  --v075-mode A \
  --tier Thin
```

### 2. Common CLI Options

```bash
# Manual orientation (e.g., flip a multi-legged creature back-down)
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v075-mode A --rx 180 --ry 0

# Protect a miniature's front face (use `=` for negative axis flags!)
python scripts/auto_support_stl.py \
  --in path/to/hero.stl --out-dir outputs \
  --v075-mode A --front-axis=-Y

# Direct build-plate seating (e.g., Epic-scale pedestal miniatures)
python scripts/auto_support_stl.py \
  --in path/to/epic_mini.stl --out-dir outputs \
  --v075-mode A --on-plate

# Relax the default <=70 deg upright cap to allow steeply tilted / inverted (>90 deg) candidates
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v075-mode A --allow-invert
```

---

## Natural-Language LLM Control

All interactive interfaces (`web_app.py`, `cli_chat.py`, `mcp_server.py`) share the same deterministic **`v0.7.5 A`** tool engine (`src/mini_support/agent_tools.py`) and enforce the same `PASS / REVIEW / FAIL` audit gate.

### 1. Local Web Chat Studio (Zero External Dependencies)

```bash
python scripts/web_app.py
# Or double-click start_web.bat on Windows -> opens http://127.0.0.1:8765
```

- **Offline one-click actions (no API key required)**: Compute optimal tilt, generate `Thin`, generate `Standard`, or flip and re-run locally with zero network requests.
- **Connect any OpenAI-compatible LLM**: Built-in presets for **DeepSeek**, **OpenAI GPT**, **Google Gemini**, **Qwen (DashScope)**, **OpenRouter**, **local Ollama**, or a custom Base URL.
- **Example natural-language prompts**:
  - *"Find the best release orientation for this STL and generate Thin supports with 3D truss bracing."*
  - *"That side is the front face — flip it over and re-generate, and make the truss braces 30% sparser."*
  - *"Make tips 15% thinner and set Z-lift to 6 mm."*
  - *"Switch to Standard tier and thicken bottom heavy anchors to 0.48 mm."*
- **Privacy & Credential Handling**: API keys are held in page memory only (not persisted to `localStorage`) and automatically cleared when switching providers. Online chat sends your messages, local file paths, and tool summary JSON to the chosen LLM provider (raw `.stl` / `.chitubox` binaries are never uploaded).

### 2. Terminal AI Chat

```bash
# Provider-isolated env vars: DEEPSEEK_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY / DASHSCOPE_API_KEY / OPENROUTER_API_KEY
python scripts/cli_chat.py --provider deepseek
python scripts/cli_chat.py --provider openai
python scripts/cli_chat.py --provider gemini
python scripts/cli_chat.py --provider ollama   # local, no API key needed
```

### 3. Standard MCP Server (Cursor / Windsurf / Cline / Antigravity / Gemini CLI / Codex)

Add `scripts/mcp_server.py` to your MCP client configuration (see [`integrations/mcp_config_example.json`](./integrations/mcp_config_example.json)):

```json
{
  "mcpServers": {
    "mini-support": {
      "command": "/path/to/mini-support/.venv/bin/python",
      "args": ["/path/to/mini-support/scripts/mcp_server.py"],
      "env": {
        "MINI_SUPPORT_OUT_DIR": "/path/to/mini-support/outputs"
      }
    }
  }
}
```

Exposed tools (also exported as OpenAI Function Calling JSON in [`integrations/openai_tools.json`](./integrations/openai_tools.json) with [`integrations/SYSTEM_PROMPT.md`](./integrations/SYSTEM_PROMPT.md)):
1. `inspect_model` — triangle count and bounding-box dimensions
2. `recommend_orientation` — 2-stage spherical orientation rankings (including `inverted_recommendations`)
3. `generate_supports` — run `v0.7.5 A` engine + audit + `.chitubox` export
4. `adjust_last_supports` — iteratively flip, tilt, rescale tips/spacing, toggle/tune trusses, or change Z-lift into a new versioned `.chitubox`
5. `list_outputs` — list generated projects and metrics from the current session

---

## Outputs & Engineering Audit

For a normal passing/review run in CLI (`--v075-mode A --tier Thin`), each STL generates:

- `<stem>_thin_selective_dogleg_truss_v075A.chitubox` (or `*_plate.chitubox` when `--on-plate`) — Native CHITUBOX project.
- `<stem>_thin_selective_dogleg_truss_v075A.stl` — Combined model + support preview mesh (unless `--no-export-stl`).
- `<stem>_thin_selective_dogleg_truss_v075A.report.json` — Full engineering audit report:
  - `support_report.island_audit`: `passed`, `total_islands`, `raster_islands`, `fine_mesh_minima_added`, `anchored_to_plate`, `anchored_mini_bridge`, `unanchored_count`.
  - `support_report.engineering_audit`: `status` (`PASS` / `REVIEW` / `FAIL`), arm/truss checks, minimum clearances, `island_diagnostics`, `branch_diagnostics`, and `front_coverage`.
  - `orientation`: baseline vs ranked spherical candidates (including `inverted_recommendations`).
- Plus `batch_*_summary.json` for CLI batch runs.

> **Zero-Silent-Drop Policy**: If `support_report.island_audit.passed` is `false` or `support_report.engineering_audit.status == "FAIL"`, **all entry points (CLI, Web, CLI Chat, MCP)** write only the diagnostic `.report.json` and block `.chitubox` export unless `allow_unanchored_islands` is explicitly enabled for inspection.

---

## Scope & Known Limitations

- **Validated on author's real MSLA resin prints (0.03 mm layer height)**: 28–40 mm heroines with flowing capes, slender weapons/arms, large mechanical weapons, and multi-legged creatures.
- **Experimental**: Ultra-small Epic-scale (6–10 mm) `on_plate=True` miniatures with large, heavily textured overhangs directly above pedestals can still report `FAIL` when strict `0.08 mm` bridge clearance, `0.28 mm` root clearance, and `10°` visible departure angle limits leave no collision-free path for small upper relief islands. Raising the model off-plate (`on_plate=False`) or manual touch-up in CHITUBOX is recommended for such cases.

---

## Major Modules Overview

```text
src/mini_support/
├── assets/         # Neutral sanitized CHITUBOX template header & support chain metadata
├── formats/        # Native .chitubox reader/writer, .lys reader, STL I/O
├── geometry/       # Scene transforms and mesh queries
├── analysis/       # Read-only .lys corpus parser and statistics utilities
├── generator/      # Core deterministic support engine:
│   ├── config.py             # Versioned immutable presets (v0.6 -> v0.7.5 A)
│   ├── orientation_advisor.py# 2-stage spherical orientation optimizer
│   ├── epic.py               # Pedestal detection & bed-constrained poses
│   ├── mesh_ops.py           # Triangle soup BVH, ray queries, slicing & cone checks
│   ├── plate.py              # Build-plate context and bed-phase geometry
│   ├── surface_classifier.py # Visibility / protection / thickness classification
│   ├── self_carrying.py      # Micro-island self-carrying checks & host veto
│   ├── birth_ring.py         # Expanding overhang & blade birth/seam windows
│   ├── adaptive.py           # Load windows, faceted sites & exposed overhang grading
│   ├── apex_contact.py       # Convex tip/ridge seat proofs
│   ├── birth_footprint.py    # Sloped-birth inboard contact proofs
│   ├── bridge_planner.py     # Explicit double-ended straight/bent mini-bridges
│   ├── contact_proof.py      # Printed-plane seat & first-layer parent witnesses
│   ├── relay.py              # Early/mature bearing accounting & branch relays
│   ├── coverage_audit.py     # Same-skin front coverage & supply-drop audits
│   ├── local_repair.py       # Transactional two-pin local re-planning
│   ├── structure.py          # Spatial support index, arm & truss collision rules
│   └── pipeline.py           # End-to-end deterministic generation pipeline
├── agent_tools.py  # Stateful v0.7.5 A tool session for Chat / Web / MCP
└── llm_client.py   # Zero-dependency OpenAI-compatible tool-calling client
scripts/            # auto_support_stl.py, web_app.py, cli_chat.py, mcp_server.py, ...
integrations/       # OpenAI tool schemas, system prompt, and MCP config example
tests/              # 330+ deterministic unit & regression tests
```

---

## Testing

```bash
pytest -q --tb=short
```

All core tests run on synthetic geometry with zero external model dependencies (optional local `.chitubox` fixture tests auto-skip unless `MINI_SUPPORT_FIXTURE_DIR` is set). GitHub Actions CI is configured in [`.github/workflows/ci.yml`](./.github/workflows/ci.yml) for Ubuntu & Windows on Python 3.11 and 3.13.

---

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE) (`LicenseRef-MITNC-1.0`, source-available).
