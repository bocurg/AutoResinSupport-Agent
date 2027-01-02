<div align="center">

# AutoResinSupport-Agent

**Deterministic physics-based SLA / MSLA auto-support engine for tabletop miniatures — with an offline 3D Sacrificial & Protected Face Painter, 3D Warren truss bracing, spherical orientation optimization, LLM natural-language control, engineering audits, and direct `.stl` / native `.chitubox` export.**

**English** | [简体中文](./README.zh-CN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-orange.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![Version](https://img.shields.io/badge/Engine-v0.8.1-green.svg)](./pyproject.toml)

</div>

---

## What's New in v0.8.1

- **Anisotropic Slender-Triangle Sampling (`v081.py`)**: Detects long, narrow mesh facets across all three edges (`L ≥ 0.80 mm`, aspect `L/H ≥ 3`) regardless of small triangle area (`≤ 0.5 mm²`) and generates cached 1D axial samples (`~0.275 mm` pitch) without quadratic grid blow-up — closing blind spots on thin cylindrical shafts, spears, gun barrels, and long beveled edges.
- **Angle-Aware Shallow Rod Coverage (`birth=True` & `birth=False`)**:
  - Tracks both island-born shafts (tolerating tiny dead-end collar/pommel cap splits without aborting) and outward-growing `birth=False` narrow stems via `lineages()` + cross-section walks.
  - Enforces elevation-aware unsupported span targets (`≤ 25°: ≤ 1.10 mm`, `25°–40°: ≤ 1.35 mm`, `40°–50°: ≤ 1.80 mm`, `> 50°` unchanged) using normal-plane downward ray fans (`down - (down·u)u`, `±15°/±30°/±45°`) so shallow shafts land directly on their underside.
  - Optionally allows user-painted sacrificial **free rod tails** (`rod_tail`) to upgrade up to `0.20–0.22 mm` under full geometric checks while keeping shaft bodies at `0.16 mm`.
- **Rapid-Expansion Birth Planning & Epic Shallow Sacrificial Tiers**:
  - Introduces independent `rapid_birth` detection (leaving `primary_birth` untouched) with early multi-layer windows (`RAPID_BIRTH_LAYERS = (1, 2, 3, 4, 5, 6, 8, 12, 16)`) to seat 2–3 anchors within `+0.06–0.15 mm` before explosive cross-section jumps (such as raised miniature feet).
  - Adds Epic-scale shallow-thickness sacrificial tiers (`0.20 mm / 0.016 mm` at `thick ≥ 0.16 mm`, `0.22 mm / 0.019 mm` at `thick ≥ 0.20 mm`) gated by `nz ≤ -0.75`, inset, protection margin, cone clearance, and opposite-wall probing.
- **Versioned Rollout & New Diagnostics**: Freezes `v0.8.0 A` configuration and adds `V081Config` (`--v081-mode A`, 4 independent feature flags) with `shallow_rod_coverage` and `rapid_birth_audit` engineering diagnostics.

## Highlights from v0.8.0

- **Offline 3D Face Painter (Sacrificial & Protected Zones)** (`start_face_painter.bat` / `scripts/face_painter.py` / `/face-painter`):
  - Zero-CDN native WebGL2 3D viewport with Web Worker BVH picking and exact raw-STL face-order preservation.
  - **Dual Selection Modes**: **Smart Patch Flood-Fill** (click once to select a whole coplanar/smooth patch by adjustable `5°–65°` crease angle) + **Spherical Brush Paint** (adjustable radius with visible-face occlusion so paint never bleeds through thin walls), plus Eraser and `Ctrl+Z` / `Ctrl+Y` Undo/Redo.
  - **Sacrificial vs Protected Faces**: Mark **Sacrificial** surfaces (red/orange) to place denser, heavier anchors (`0.22–0.38 mm` in `medium`, up to `0.42 mm / 0.075 mm` depth in `strong`), and **Protected** fine surfaces (cyan/blue) to cap tips at `≤ 0.18 mm` and block heavy upgrades without leaving floating islands unanchored.
  - **Sidecar `.face_mask.json` + Folder Queue + Batch Support**: Saves `<model>.face_mask.json` directly beside each STL (`Save Beside STL` / `Save & Next ▶`), auto-loads existing sidecars when revisiting a model, supports native Windows file/folder pickers, and runs **one-click folder batch processing** in both the Web UI and CLI (`--v081-mode A` / `--v080-mode A` auto-discovers sidecars automatically).
  - **Bilingual UI (`EN` / `中文`)**: Instant language switching synced across both the 3D Face Painter and Local Web Studio.
- **v0.8.0 A Reliability-First Support Engine**:
  - **Proven Birth Contacts & Safe Depth Ladder**: Runs printed-layer `seat_area()` proof on critical direct births, searches nearby solid seats when an exact seed is unprovable, and steps safely through `0.026 → 0.012 mm` penetration without piercing thin shells.
  - **Small-Part & Continuous Armor Birth Coverage**: Scales birth anchoring down to sub-4 mm² parts (`Hatch` / `Head`) with local birth spacing, adds continuous birth-edge coverage for straight/sloped lower armor lips, and supports multi-height short-column truss bracing.
  - **Decoupled Epic-Scale Pipeline (`epic_scale` / `on_plate` / `sparse`)**: Separates fine `0.03/0.04 mm` Epic analysis from pedestal bed placement and optional sparsity (off by default), retires unreliable `0.15 mm` tips from normal load-bearing tiers, tightens micro `self_carrying` host proofs, adds Z-neighbor `rod_gaps` search, and adds reverse column-corridor search (`corridor_search.py`).

---

## Key Features

- **Lightweight Pure-Python Geometry Kernel**: Depends only on `numpy`, `scipy`, and `msgpack` — no FreeCAD, Blender, or external slicer CLI required.
- **2-Stage Spherical Orientation Advisor** (`orientation_advisor.py`): Scores peak cross-section area, layer-to-layer area jumps, disconnected islands, downward overhang area, suction cups, and optional front-face protection. Keeps automatic orientation upright (`R[2,2] >= 0`) while allowing explicit manual angles (`--rx` / `--ry`).
- **Fine Island Detection & Zero-Silent-Drop Audit**: Targets `0.03 mm` print layers using adaptive bulk slicing combined with continuous-mesh Morse local-minima checks and mandatory post-routing Island & Engineering Audits (`PASS` / `REVIEW` / `FAIL`).
- **Surface Classification, User Face Masks & Craft Tiering (`Thin` / `Standard`)**: Combines automatic `SOLE`, `MATING`, `HIDDEN`, `VISIBLE`, and `PROTECTED` classification with user-painted sacrificial/protected masks through a unified `contact_policy` evaluated at every final landed contact.
- **Contact Proofs, Corridor Search & Branch-Level Relays**:
  - Convex apex seats (`apex_contact.py`), sloped-birth inboard footprints (`birth_footprint.py`), birth-plane search (`birth_plane.py`), reverse column-corridor joint search (`corridor_search.py`), and explicit double-ended bent mini-bridges (`bridge_planner.py`, `contact_proof.py`).
  - Split `early_bearing_area` vs `mature_bearing_area` accounting so weak tip contacts trigger targeted branch-local relay supports without spamming already-stable regions (`relay.py`, `coverage_audit.py`).
- **Planar Warren Truss Bracing**: Generates collision-checked inter-pillar Warren / X-bay trusses (including multi-height short-column bracing) checked for XY edge crossings, pillar interferences, and model clearance.
- **Direct Supported `.stl` & Native `.chitubox` Export**: Exports ready-to-slice merged binary `.stl` files (usable in Lychee, CHITUBOX, Anycubic Photon Workshop, Elegoo Satellite, PrusaSlicer, etc.) as well as standalone native `.chitubox` projects.
- **Natural-Language LLM Control**: Drive orientation, support generation, face-mask workflows, flipping, and tip/density/truss tweaks via the Local Web Studio, Terminal CLI Chat, standard MCP Server, or OpenAI Function Calling — compatible with **DeepSeek, OpenAI GPT, Google Gemini, Qwen, OpenRouter, local Ollama**, or any OpenAI-compatible API.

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

## Offline 3D Face Painter & Batch Workflow

Launch the offline 3D Face Painter (zero external dependencies, runs 100% locally):

```bash
python scripts/face_painter.py
# Or double-click start_face_painter.bat on Windows -> opens http://127.0.0.1:8765/face-painter
```

### Recommended Multi-Model Workflow
1. Click **Open Folder** (or **Open STL** / paste a local folder path) to load an entire folder of `.stl` miniatures.
2. Use **Smart Patch** (click a flat/smooth surface, adjust crease angle `5°–65°`) or **Brush** (paint curved zones) to mark **Sacrificial** (red/orange) and **Protected** (cyan/blue) faces.
3. Click **Save & Next ▶** (or **Save Beside STL**) to write `<model>.face_mask.json` directly beside each `.stl` file. Orientation is decoupled from face masks, so masks remain valid under any print angle.
4. Once all models are painted, click **Batch Process Folder** right inside the UI (or run the CLI below) — every STL automatically picks up its sidecar `<model>.face_mask.json` and exports ready-to-slice `.chitubox` + supported `.stl` files.

---

## Quick Start (CLI)

### 1. Auto-Orient & Generate Supports (`v0.8.1 A`, Recommended)

```bash
# Single STL (Thin tier, recommended for miniatures; use --v080-mode A for legacy v0.8.0 baseline)
python scripts/auto_support_stl.py \
  --in path/to/miniature.stl \
  --out-dir outputs \
  --v081-mode A \
  --tier Thin

# Batch process a directory of STLs (auto-discovers <model>.face_mask.json sidecars!)
python scripts/auto_support_stl.py \
  --in path/to/stl_folder \
  --out-dir outputs \
  --v081-mode A \
  --tier Thin
```

### 2. Common CLI Options

```bash
# Explicit face mask + strong sacrificial anchor preset (up to 0.42 mm / 0.075 mm depth)
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v081-mode A --face-mask path/to/model.face_mask.json --sacrificial-strength strong

# Manual orientation (e.g., tilt a hatch/hull so its painted sacrificial underside faces down)
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v081-mode A --rx 48 --ry 0

# Protect a miniature's front face (use `=` for negative axis flags!)
python scripts/auto_support_stl.py \
  --in path/to/hero.stl --out-dir outputs \
  --v081-mode A --front-axis=-Y

# Fine Epic-scale analysis / direct build-plate seating / optional sparse spacing
python scripts/auto_support_stl.py \
  --in path/to/epic_mini.stl --out-dir outputs \
  --v081-mode A --epic-scale --on-plate

# Ignore sidecar .face_mask.json files during batch CLI runs
python scripts/auto_support_stl.py \
  --in path/to/stl_folder --out-dir outputs \
  --v081-mode A --no-sidecar-masks
```

---

## Natural-Language LLM Control

All interactive interfaces (`web_app.py`, `face_painter.py`, `cli_chat.py`, `mcp_server.py`) share the deterministic **`v0.8.1 A`** tool engine (`src/mini_support/agent_tools.py`) and enforce the same `PASS / REVIEW / FAIL` audit gate.

### 1. Local Web Studio (Zero External Dependencies, Bilingual `EN` / `中文`)

```bash
python scripts/web_app.py
# Or double-click start_web.bat on Windows -> opens http://127.0.0.1:8765
```

- **Offline one-click actions (no API key required)**: Open the 3D Face Painter, compute optimal tilt, generate `Thin`, generate `Standard`, flip and re-run, or **Batch Process Folder** (automatically applying sidecar `.face_mask.json` files) with zero network requests.
- **Connect any OpenAI-compatible LLM**: Built-in presets for **DeepSeek**, **OpenAI GPT**, **Google Gemini**, **Qwen (DashScope)**, **OpenRouter**, **local Ollama**, or a custom Base URL.
- **Privacy & Credential Handling**: API keys are held in page memory only (never persisted to `localStorage`) and automatically cleared when switching providers. Online chat sends only text messages, local file paths, and tool summary JSON to the chosen LLM provider (raw `.stl` / `.chitubox` binaries are never uploaded).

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
3. `generate_supports` — run `v0.8.1 A` engine (with optional `face_mask_path`, `sacrificial_strength`, `epic_scale`, `sparse`, `on_plate`) + audit + `.chitubox` / `.stl` export
4. `adjust_last_supports` — iteratively flip, tilt, rescale tips/spacing, toggle/tune trusses, or change Z-lift while preserving bound face masks
5. `list_outputs` — list generated projects and metrics from the current session

---

## Outputs & Engineering Audit

For a normal passing/review run in CLI (`--v081-mode A --tier Thin`), each STL generates:

- `<stem>_thin_selective_dogleg_truss_v081A.chitubox` (or `*_plate.chitubox` when `--on-plate`) — Native CHITUBOX project.
- `<stem>_thin_selective_dogleg_truss_v081A.stl` — Combined model + support preview mesh (unless `--no-export-stl`).
- `<stem>_thin_selective_dogleg_truss_v081A.report.json` — Full engineering audit report (`island_audit`, `engineering_audit`, `mask_contacts`, `shallow_rod_coverage`, `rapid_birth_audit`, `small_birth_windows`, `corridor_audit`, and `orientation`).
- Plus `batch_*_summary.json` for CLI / Web batch runs.

> **Zero-Silent-Drop Policy**: If `support_report.island_audit.passed` is `false` or `support_report.engineering_audit.status == "FAIL"`, **all entry points (CLI, Web, Face Painter, CLI Chat, MCP)** write only the diagnostic `.report.json` and block `.chitubox` export unless `allow_unanchored_islands` is explicitly enabled for inspection.

---

## Major Modules Overview

```text
src/mini_support/
├── assets/         # Neutral sanitized CHITUBOX template header & support chain metadata
├── formats/        # Native .chitubox reader/writer, .lys reader, STL I/O
├── geometry/       # Scene transforms and mesh queries
├── analysis/       # Read-only .lys corpus parser and statistics utilities
├── web/            # Offline WebGL2 3D Face Painter (index.html, painter.js, viewport.js, geometry.js, mesh-worker.js, service.py)
├── generator/      # Core deterministic support engine:
│   ├── config.py             # Versioned immutable presets (v0.6 -> v0.8.1 A)
│   ├── face_mask.py          # Raw-STL RLE sacrificial/protected face mask schema & sidecar helpers
│   ├── orientation_advisor.py# 2-stage spherical orientation optimizer
│   ├── epic.py               # Pedestal detection & bed-constrained poses
│   ├── mesh_ops.py           # Triangle soup BVH, ray queries, slicing & cone checks
│   ├── plate.py              # Build-plate context and bed-phase geometry
│   ├── surface_classifier.py # Visibility / protection / thickness & user mask rim classification
│   ├── self_carrying.py      # Micro-island self-carrying checks & host veto
│   ├── birth_ring.py         # Expanding overhang & blade birth/seam windows
│   ├── birth_plane.py        # Birth-plane guided anchor search
│   ├── corridor_search.py    # Reverse column-corridor joint search (v0.7.8+)
│   ├── adaptive.py           # Load windows, faceted sites & exposed overhang grading
│   ├── apex_contact.py       # Convex tip/ridge seat proofs
│   ├── birth_footprint.py    # Sloped-birth inboard contact proofs
│   ├── bridge_planner.py     # Explicit double-ended straight/bent mini-bridges
│   ├── contact_proof.py      # Printed-plane seat & first-layer parent witnesses
│   ├── relay.py              # Early/mature bearing accounting & branch relays
│   ├── coverage_audit.py     # Same-skin front coverage, birth-edge & supply-drop audits
│   ├── local_repair.py       # Transactional local re-planning
│   ├── structure.py          # Spatial support index, arm & truss collision rules
│   ├── v081.py               # Anisotropic slender sampling, shallow rod tracks & rapid birth paths
│   └── pipeline.py           # End-to-end deterministic generation pipeline
├── agent_tools.py  # Stateful v0.8.1 A tool session for Chat / Web / Face Painter / MCP
└── llm_client.py   # Zero-dependency OpenAI-compatible tool-calling client
scripts/            # auto_support_stl.py, face_painter.py, web_app.py, cli_chat.py, mcp_server.py
integrations/       # OpenAI tool schemas, system prompt, and MCP config example
tests/              # 438+ deterministic unit & regression tests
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
