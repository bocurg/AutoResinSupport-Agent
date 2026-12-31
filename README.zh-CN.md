<div align="center">

# AutoResinSupport-Agent

**面向微缩棋子的确定性物理 SLA / MSLA 自动支撑引擎 — 支持 3D Warren 桁架连杆、球面离型姿态优化、大模型自然语言操控、工程审计，支持直接输出带支撑 `.stl` 与原生 `.chitubox` 工程。**

[English](./README.md) | **简体中文**

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-orange.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![Version](https://img.shields.io/badge/Engine-v0.7.5-green.svg)](./pyproject.toml)

</div>

---

## 核心特性

- **极轻纯 Python 几何内核**：核心仅依赖 `numpy`、`scipy` 和 `msgpack`，无需安装 FreeCAD、Blender 或外部切片器 CLI。
- **两阶段球面姿态优化器**（`orientation_advisor.py`）：综合评估峰值截面积、层间面积突变、孤岛数量、下倾悬垂面积、吸盘风险与可选正面保护；报告输出含翻面（`> 90°`）在内的完整球面排名，自动落位默认保持正置（`≤ 70°`），可按需手动指定或开启。
- **精细孤岛检测与零静默漏岛审计**：以 `0.03 mm` 打印层为目标，结合自适应体切片与连续网格 Morse 极小值分析，并在路由后强制执行孤岛与工程审计（`PASS` / `REVIEW` / `FAIL`）。
- **表面分级与双档工艺**（`Thin` / `Standard`）：自动区分 `SOLE`（底面）、`MATING`（拼接面）、`HIDDEN`（隐藏面）、`VISIBLE`（可见面）与 `PROTECTED`（保护面），重锚点集中在隐藏厚实面，常规可见面目标保持 `0.15–0.18 mm` 细针尖（仅对经审计的承重/细杆/关键位允许例外）。
- **真实接触认证与分支级接力补强（`v0.7.5 A`）**：
  - 支持凸尖/凸棱认证（`apex_contact.py`）、斜坡内移足迹认证（`birth_footprint.py`）与显式双端独立法向折桥（`bridge_planner.py`、`contact_proof.py`）。
  - 拆分 `early_bearing_area`（早期承载）与 `mature_bearing_area`（成熟承载），对起于极弱接触（`apex`、浅刺入救援、短桥）且持续低余量的细肢体/悬臂分支定点接力补强，避免在已稳固区域滥增废点（`relay.py`、`coverage_audit.py`）。
- **平面 Warren 桁架连杆**：对柱间 Warren / 底部 X 型桁架执行 XY 交叉、柱体干涉与模型间隙检查，并在表皮下方预留易剥离断离区。
- **直接输出带支撑 `.stl` 与原生 `.chitubox`**：既可直接导出合并好的二进制带支撑 `.stl`（兼容任意光固化切片软件：Lychee、CHITUBOX、Anycubic Photon Workshop、Elegoo Satellite、PrusaSlicer 等），也支持直出可二次编辑的原生 `.chitubox` 工程。
- **大模型自然语言操控**：内置零依赖本地 Web 对话工作台、终端 AI 对话、标准 MCP Server 与 OpenAI Function Calling Schema，原生适配 **DeepSeek、OpenAI GPT、Google Gemini、通义千问 Qwen、OpenRouter、本地 Ollama** 及任意 OpenAI 兼容接口。

---

## 安装

需要 **Python 3.11+**。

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

Windows 用户也可以直接双击运行 `install_windows.bat`（自动创建 `.venv` 并以可编辑模式安装 `mini-support`）。

---

## 快速上手（命令行 CLI）

### 1. 自动推荐姿态并生成支撑（推荐 `v0.7.5 A`）

```bash
# 单个 STL（Thin 档，推荐用于 28-32 mm 微缩棋子）
python scripts/auto_support_stl.py \
  --in path/to/miniature.stl \
  --out-dir outputs \
  --v075-mode A \
  --tier Thin

# 批量处理整个文件夹的 STL
python scripts/auto_support_stl.py \
  --in path/to/stl_folder \
  --out-dir outputs \
  --v075-mode A \
  --tier Thin
```

### 2. 常用 CLI 参数

```bash
# 手动指定姿态（例如将多足生物翻成背部朝下打印）
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v075-mode A --rx 180 --ry 0

# 保护模型正面（注意负轴参数必须用 `=` 连接！）
python scripts/auto_support_stl.py \
  --in path/to/hero.stl --out-dir outputs \
  --v075-mode A --front-axis=-Y

# 底座直接贴板模式（如 Epic 级带底座超微缩件）
python scripts/auto_support_stl.py \
  --in path/to/epic_mini.stl --out-dir outputs \
  --v075-mode A --on-plate

# 放宽默认 <=70° 正置上限，允许自动采纳大倾角/翻面（>90°）候选
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v075-mode A --allow-invert
```

---

## 大模型自然语言操控（LLM Agent）

所有交互入口（`web_app.py`、`cli_chat.py`、`mcp_server.py`）统一调用确定性 **`v0.7.5 A`** 工具引擎（`src/mini_support/agent_tools.py`），并执行统一的 `PASS / REVIEW / FAIL` 审计拦截。

### 1. 本地 Web 对话工作台（零额外依赖）

```bash
python scripts/web_app.py
# Windows 也可直接双击 start_web.bat，自动打开 http://127.0.0.1:8765
```

- **离线免 Key 快捷操作**：支持一键算最优倾角、一键 `Thin`、一键 `Standard`、一键翻面重打，全程纯本地运行、零网络请求。
- **接入任意 OpenAI 兼容大模型**：内置 **DeepSeek**、**OpenAI GPT**、**Google Gemini**、**通义千问 Qwen**、**OpenRouter**、**本地 Ollama** 预设，也支持自定义 Base URL。
- **自然语言指令示例**：
  - *「帮我分析这个 STL 的最优离型角度，并用 Thin 档生成带 3D 桁架连杆的 .chitubox」*
  - *「反面才是可见面，帮我翻过来重打一版，连杆再疏 30%」*
  - *「支撑尖端再细 15%，抬高改到 6 mm」*
  - *「这个件有点重，切 Standard 档，底部重锚加粗到 0.48 mm」*
- **隐私与密钥隔离**：API Key 仅保存在当前浏览器页面内存中（不写入 `localStorage`），切换服务商时自动清空密钥并重置会话。联网对话时仅将聊天文本、模型路径与工具返回摘要发往所选服务商（绝不上传原始 `.stl` / `.chitubox` 二进制文件）。

### 2. 终端 AI 对话

```bash
# 按服务商严格隔离环境变量：DEEPSEEK_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY / DASHSCOPE_API_KEY / OPENROUTER_API_KEY
python scripts/cli_chat.py --provider deepseek
python scripts/cli_chat.py --provider openai
python scripts/cli_chat.py --provider gemini
python scripts/cli_chat.py --provider ollama   # 本地运行，免 API Key
```

### 3. 标准 MCP Server（适配 Cursor / Windsurf / Cline / Antigravity / Gemini CLI / Codex）

将 `scripts/mcp_server.py` 配入你的 MCP 客户端（参考 [`integrations/mcp_config_example.json`](./integrations/mcp_config_example.json)）：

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

暴露的 5 个标准工具（同时提供 OpenAI Function Calling 描述文件 [`integrations/openai_tools.json`](./integrations/openai_tools.json) 与提示词 [`integrations/SYSTEM_PROMPT.md`](./integrations/SYSTEM_PROMPT.md)）：
1. `inspect_model` — 检查 `.stl` 面数与三维包络尺寸
2. `recommend_orientation` — 运行两阶段球面姿态推荐（含 `inverted_recommendations`）
3. `generate_supports` — 运行 `v0.7.5 A` 引擎、执行工程审计并生成 `.chitubox`
4. `adjust_last_supports` — 基于上次任务做增量翻面、调角度、调尖端粗细/间距/连杆/抬高，并输出新版本号文件
5. `list_outputs` — 查看本会话全部已生成工程与指标

---

## 输出文件与工程审计

常规通过/复核场景下（CLI `--v075-mode A --tier Thin`），每个 STL 会输出：

- `<stem>_thin_selective_dogleg_truss_v075A.chitubox`（贴板模式带 `_plate`）— 原生 CHITUBOX 工程。
- `<stem>_thin_selective_dogleg_truss_v075A.stl` — 模型与支撑合并预览网格（可通过 `--no-export-stl` 关闭）。
- `<stem>_thin_selective_dogleg_truss_v075A.report.json` — 确定性工程审计报告：
  - `support_report.island_audit`：`passed`、`total_islands`、`raster_islands`、`fine_mesh_minima_added`、`anchored_to_plate`、`anchored_mini_bridge`、`unanchored_count`。
  - `support_report.engineering_audit`：`status`（`PASS` / `REVIEW` / `FAIL`）、支臂/桁架统计、最小净隙、`island_diagnostics`、`branch_diagnostics` 与 `front_coverage`。
  - `orientation`：原始姿态基准与球面排名候选（含 `inverted_recommendations`）。
- 批量 CLI 运行另输出 `batch_*_summary.json`。

> **零静默漏岛原则**：只要 `support_report.island_audit.passed` 为 `false` 或 `support_report.engineering_audit.status == "FAIL"`，**全部入口（CLI、Web、终端对话、MCP）**均默认只写诊断 `.report.json` 并阻止导出 `.chitubox`，除非显式开启 `allow_unanchored_islands` 诊断开关。

---

## 适用范围与当前已知边界

- **作者实机验证范围（MSLA 光固化，0.03 mm 层厚）**：28–40 mm 披风人形、细长武器/手臂、大体积机甲武器以及多足生物模型。
- **实验性场景**：对于 6–10 mm 级别的 Epic 超微缩底座贴板件（`on_plate=True`），若底座正上方存在大面积重雕刻悬垂结构，在严格保持 `0.08 mm` 桥净隙、`0.28 mm` 根部净隙与 `10°` 可见面出射角约束下，上部细小浮雕孤岛仍可能触发 `FAIL`。此类极端场景建议取消贴板（`on_plate=False` 抬高倾角）或在 CHITUBOX 中人工微调补点。

---

## 主要模块概览

```text
src/mini_support/
├── assets/         # 净化后的中性 CHITUBOX 工程头与基础支撑链模板
├── formats/        # 原生 .chitubox 读写器、.lys 只读解析器、STL 读写
├── geometry/       # 场景坐标变换与基础网格查询
├── analysis/       # 只读 .lys 解析与统计辅助模块
├── generator/      # 核心确定性支撑引擎：
│   ├── config.py             # 版本冻结配置预设（v0.6 -> v0.7.5 A）
│   ├── orientation_advisor.py# 两阶段球面离型姿态优化器
│   ├── epic.py               # 微缩底座识别与贴板姿态约束
│   ├── mesh_ops.py           # 三角面片 BVH、射线查询、切片与圆锥间隙检查
│   ├── plate.py              # 构建平台上下文与底层相位几何
│   ├── surface_classifier.py # 可见性 / 保护面 / 厚度分级
│   ├── self_carrying.py      # 微小孤岛自承重判据与宿主否决
│   ├── birth_ring.py         # 扩张悬垂与刃部出生/接缝窗口
│   ├── adaptive.py           # 承载窗口、折面判据与外露悬垂分级
│   ├── apex_contact.py       # 凸尖/凸棱接触认证
│   ├── birth_footprint.py    # 斜坡出生内移足迹认证
│   ├── bridge_planner.py     # 显式双端直桥/折桥规划器
│   ├── contact_proof.py      # 真实打印层接触面积与首层父连通认证
│   ├── relay.py              # 早期/成熟承载核算与小分支接力补强
│   ├── coverage_audit.py     # 同表面前缘覆盖与供给跌落审计
│   ├── local_repair.py       # 事务式双支撑局部重排
│   ├── structure.py          # 空间支撑索引、支臂与桁架碰撞规则
│   └── pipeline.py           # 端到端确定性支撑生成主管线
├── agent_tools.py  # 面向 Chat / Web / MCP 的 v0.7.5 A 工具会话
└── llm_client.py   # 零依赖 OpenAI 兼容工具调用客户端
scripts/            # auto_support_stl.py、web_app.py、cli_chat.py、mcp_server.py 等
integrations/       # OpenAI Tool Schema、系统提示词与 MCP 配置示例
tests/              # 330+ 确定性单元与回归测试
```

---

## 运行测试

```bash
pytest -q --tb=short
```

全部核心测试均基于合成几何体运行，不依赖任何外部模型文件（可选的本地 `.chitubox` 夹具测试在未设置 `MINI_SUPPORT_FIXTURE_DIR` 时自动跳过）。GitHub Actions CI 配置见 [`.github/workflows/ci.yml`](./.github/workflows/ci.yml)（Ubuntu / Windows × Python 3.11 / 3.13）。

---

## 协议（License）

本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)（`LicenseRef-MITNC-1.0`，Source-Available 源码可见协议）。
