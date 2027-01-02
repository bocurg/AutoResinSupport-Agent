<div align="center">

# AutoResinSupport-Agent

**面向微缩棋子的确定性物理 SLA / MSLA 自动支撑引擎 — 内置离线 3D 牺牲面/保护面选面工具、3D Warren 桁架连杆、球面离型姿态优化、大模型自然语言操控与工程审计，支持直接输出带支撑 `.stl` 与原生 `.chitubox` 工程。**

[English](./README.md) | **简体中文**

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-orange.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](./pyproject.toml)
[![Version](https://img.shields.io/badge/Engine-v0.8.1-green.svg)](./pyproject.toml)

</div>

---

## v0.8.1 新增亮点

- **各向异性细长三角面片采样（`v081.py`）**：同时检测三角形全部三条边（`L ≥ 0.80 mm` 且长宽比 `L/H ≥ 3`），即使面积 `≤ 0.5 mm²` 也会沿长边按 `~0.275 mm` 步长做 1D 内部均匀采样并按网格缓存（避免二次方点云爆炸），彻底消除长柄圆柱、枪管、长矛与细长斜棱底面的漏采样盲区。
- **倾角感知浅杆连续覆盖（同时覆盖孤岛长柄与 `birth=False` 外伸长柄）**：
  - 主干追踪容忍尾端台阶凸环/挂帽剥离出的微小死端分叉，同时通过切片 `lineages()` + 横截面追踪识别从主体外伸的浅倾角细杆。
  - 按杆身相对平台倾角自动控制真实无支撑跨度（`≤ 25°: ≤ 1.10 mm`、`25°–40°: ≤ 1.35 mm`、`40°–50°: ≤ 1.80 mm`、`> 50°` 近垂直杆保持原有稀疏策略），并用杆身法截面朝下射线扇区（`down - (down·u)u` 及 `±15°/±30°/±45°`）直接命中杆身正下沿。
  - 若用户主动为杆件自由尾端涂抹 sacrificial，经完整几何校验后允许尾端（`rod_tail`）升级至 `0.20–0.22 mm`，杆身主体仍保持 `0.16 mm`。
- **快速膨胀孤岛早期多层锚定（`rapid_birth`）& Epic 薄底浅厚 sacrificial 档位**：
  - 在不改动 `primary_birth` 语义的前提下新增独立 `rapid_birth` 识别与早期窗口（`RAPID_BIRTH_LAYERS = (1, 2, 3, 4, 5, 6, 8, 12, 16)`），在诞生后 `+0.06–0.15 mm` 内优先落座 2–3 个分散承载点，避免非最低点悬空脚掌等快速膨胀分支早期拉断。
  - 为 Epic 8mm 级薄鞋底/薄结构在用户涂抹 sacrificial 区域新增 `0.20 mm / 0.016 mm`（厚度 `≥ 0.16 mm`）与 `0.22 mm / 0.019 mm`（厚度 `≥ 0.20 mm`）两档，严格校验 `nz ≤ -0.75`、内缩边距、保护距离、圆锥间隙与对侧薄壳穿透。
- **版本冻结与新增审计**：保留并冻结 `v0.8.0 A` 全部配置与行为，新开 `V081Config`（CLI `--v081-mode A`，4 个独立开关可消融），并在报告中新增 `shallow_rod_coverage` 与 `rapid_birth_audit` 结构化诊断字段。

## v0.8.0 核心亮点回顾

- **离线 3D 牺牲面 / 保护面选面工具**（`start_face_painter.bat` / `scripts/face_painter.py` / `/face-painter`）：
  - 零外部 CDN 的纯本地 WebGL2 3D 视口，Web Worker 后台构建邻接图与 BVH 拾取，严格保持原始 STL 三角面序不重排、不删退化面。
  - **双模式选面交互**：**智能选面**（点一下按折痕夹角 `5°–65°` 泛洪扩选整块平面/底面/拼接面）+ **球形画笔涂抹**（笔刷半径可调，默认开启「仅涂可见正向面」遮挡检测，绝不穿透薄壳），支持橡皮擦与 `Ctrl+Z` / `Ctrl+Y` 撤销重做。
  - **牺牲面 + 保护面互斥标记**：标为 **牺牲面（红/橙）** 的区域放开更密更重支撑（`medium` 默认 `0.22–0.38 mm`，`strong` 强力档可达 `0.42 mm / 0.075 mm` 入深）；标为 **保护面（青/蓝）** 的精细正面严格封顶尖端 `≤ 0.18 mm`、禁止重锚与粗尖升级，同时孤岛必需时仍保留细尖以免漏岛。
  - **旁侧 `.face_mask.json` + 整夹连刷 + 一键批量**：点 **「存到模型旁」** 或 **「保存并下一个 ▶」** 直接将 `<模型名>.face_mask.json` 写到原 STL 旁边（Windows 原生文件/文件夹选择框，不再复制临时副本）；重新打开自动恢复选面；网页与 CLI（`--v081-mode A` / `--v080-mode A`）批量处理时自动读取每个模型旁的选面文件。
  - **中 / 英文双语界面**：3D 选面页与主工作台右上角一键切换 `EN` / `中文` 并跨页同步。
- **`v0.8.0 A` 可靠性优先支撑引擎**：
  - **真实打印层起印承载证明 + 安全阶梯入深**：关键直接起印强制经过 `seat_area()` 真实接触面积证明，原位不可证时自动搜索同分支邻近厚实落点，并在不穿薄壳上限内按 `0.026 → 0.012 mm` 阶梯试探。
  - **小件起印多点锚定 & 装甲连续起印刃**：为小跨度/小截面零件（如舱盖、头雕）提供独立小起印分支与局部间距加密；新增连续起印刃覆盖检查与短柱多高度合法桁架连杆。
  - **Epic 超微缩三维解耦（`epic_scale` / `on_plate` / `sparse`）**：将 `0.03/0.04 mm` 精细分析、贴板接板与可选稀疏减量（默认关闭）拆为独立维度；淘汰易脱尖的 `0.15 mm` 常规承载尖端，收紧 `self_carrying` 宿主证明，新增细杆 Z 向邻层搜索（`rod_gaps`）与反向柱廊联合搜索（`corridor_search.py`）。

---

## 核心特性

- **极轻纯 Python 几何内核**：核心仅依赖 `numpy`、`scipy` 和 `msgpack`，无需安装 FreeCAD、Blender 或外部切片器 CLI。
- **两阶段球面姿态优化器**（`orientation_advisor.py`）：综合评估峰值截面积、层间面积突变、孤岛数量、下倾悬垂面积、吸盘风险与可选正面保护；自动选姿保持正置（`R[2,2] >= 0`），同时支持人工手动指定任意角度（`--rx` / `--ry`）。
- **精细孤岛检测与零静默漏岛审计**：以 `0.03 mm` 打印层为目标，结合自适应体切片与连续网格 Morse 极小值分析，并在路由后强制执行孤岛与工程审计（`PASS` / `REVIEW` / `FAIL`）。
- **自动表面分级 + 用户选面掩码 + 双档工艺**（`Thin` / `Standard`）：通过统一 `contact_policy` 在每个最终落点上综合执行自动表面分类（`SOLE` / `MATING` / `HIDDEN` / `VISIBLE` / `PROTECTED`）与用户手绘牺牲面/保护面策略。
- **接触认证、柱廊搜索与分支接力补强**：
  - 集成凸尖/凸棱认证（`apex_contact.py`）、斜坡内移足迹认证（`birth_footprint.py`）、起印平面搜索（`birth_plane.py`）、反向柱廊搜索（`corridor_search.py`）与显式双端折桥（`bridge_planner.py`、`contact_proof.py`）。
  - 拆分 `early_bearing_area` 与 `mature_bearing_area`，对弱接触起印分支做定点接力补强（`relay.py`、`coverage_audit.py`）。
- **平面 Warren 桁架连杆**：对柱间 Warren / 底部 X 型桁架及短柱多高度连杆执行 XY 交叉、柱体干涉与模型间隙检查。
- **直接输出带支撑 `.stl` 与原生 `.chitubox`**：既可直接导出合并好的二进制带支撑 `.stl`（兼容 Lychee、CHITUBOX、Anycubic Photon Workshop、Elegoo Satellite、PrusaSlicer 等任意光固化切片器），也支持直出可二次编辑的原生 `.chitubox` 工程。
- **大模型自然语言操控**：内置离线 Web 工作台、终端 AI 对话、标准 MCP Server 与 OpenAI Function Calling Schema，原生适配 **DeepSeek、OpenAI GPT、Google Gemini、通义千问 Qwen、OpenRouter、本地 Ollama** 及任意 OpenAI 兼容接口。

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

## 离线 3D 选面工具与整夹批量工作流

启动纯离线 3D 选面工具（零外部依赖，全本地运行）：

```bash
python scripts/face_painter.py
# Windows 直接双击 start_face_painter.bat，自动打开 http://127.0.0.1:8765/face-painter
```

### 推荐整盘棋子批量操作流程
1. 点 **「打开文件夹」**（或 **「打开 STL」** / 直接粘贴本地文件夹路径），顶部自动出现该目录下全部 STL 的切换队列（标注 `✓ 已选面` / `○ 未选面`）。
2. 用 **智能选面**（点一下按折痕夹角选中整块拼接面/底面/背面）或 **画笔**（涂抹曲面）标记 **牺牲面（红/橙）** 与 **保护面（青/蓝）**。
3. 点 **「保存并下一个 ▶」**（或 **「存到模型旁」**），直接把 `<模型名>.face_mask.json` 保存到每个 STL 旁边。选面与朝向完全独立，任意旋转姿态下均 1:1 生效。
4. 全部刷完后，直接在界面点 **「批量处理当前文件夹」**（或运行下方 CLI 批量命令），引擎自动读取每个模型旁的 `.face_mask.json`，批量产出 `.chitubox` 和带支撑 `.stl`。

---

## 快速上手（命令行 CLI）

### 1. 自动推荐姿态并生成支撑（推荐 `v0.8.1 A`）

```bash
# 单个 STL（Thin 档，微缩棋子推荐默认；如需复现 v0.8.0 基线可传 --v080-mode A）
python scripts/auto_support_stl.py \
  --in path/to/miniature.stl \
  --out-dir outputs \
  --v081-mode A \
  --tier Thin

# 批量处理整个文件夹的 STL（自动识别每个模型旁的 <模型名>.face_mask.json！）
python scripts/auto_support_stl.py \
  --in path/to/stl_folder \
  --out-dir outputs \
  --v081-mode A \
  --tier Thin
```

### 2. 常用 CLI 参数

```bash
# 显式指定选面文件 + 强力牺牲面重锚（最高 0.42 mm / 0.075 mm 入深）
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v081-mode A --face-mask path/to/model.face_mask.json --sacrificial-strength strong

# 手动指定姿态（例如把舱盖/车体倾斜，让手绘牺牲底面朝下）
python scripts/auto_support_stl.py \
  --in path/to/model.stl --out-dir outputs \
  --v081-mode A --rx 48 --ry 0

# 保护模型正面（注意负轴参数必须用 `=` 连接！）
python scripts/auto_support_stl.py \
  --in path/to/hero.stl --out-dir outputs \
  --v081-mode A --front-axis=-Y

# Epic 超微缩精细分析 / 底座直接贴板模式
python scripts/auto_support_stl.py \
  --in path/to/epic_mini.stl --out-dir outputs \
  --v081-mode A --epic-scale --on-plate

# 批量运行时忽略旁侧 .face_mask.json
python scripts/auto_support_stl.py \
  --in path/to/stl_folder --out-dir outputs \
  --v081-mode A --no-sidecar-masks
```

---

## 大模型自然语言操控（LLM Agent）

所有交互入口（`web_app.py`、`face_painter.py`、`cli_chat.py`、`mcp_server.py`）统一调用确定性 **`v0.8.1 A`** 工具引擎（`src/mini_support/agent_tools.py`），并执行统一的 `PASS / REVIEW / FAIL` 审计拦截。

### 1. 本地 Web 对话工作台（零额外依赖，支持 `EN` / `中文` 切换）

```bash
python scripts/web_app.py
# Windows 也可直接双击 start_web.bat，自动打开 http://127.0.0.1:8765
```

- **离线免 Key 快捷操作**：一键打开 3D 选面工具、算最优倾角、一键 `Thin` / `Standard`、一键翻面重打、一键 **批量处理所在文件夹（自动应用旁侧 `.face_mask.json`）**，全程纯本地零网络请求。
- **接入任意 OpenAI 兼容大模型**：内置 **DeepSeek**、**OpenAI GPT**、**Google Gemini**、**通义千问 Qwen**、**OpenRouter**、**本地 Ollama** 预设，也支持自定义 Base URL。
- **隐私与密钥隔离**：API Key 仅保存在当前浏览器页面内存中（不写入 `localStorage`），切换服务商时自动清空密钥并重置会话。联网对话时仅发送聊天文本、路径与摘要 JSON（绝不上传 `.stl` / `.chitubox` 二进制文件）。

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
3. `generate_supports` — 运行 `v0.8.1 A` 引擎（支持 `face_mask_path`、`sacrificial_strength`、`epic_scale`、`sparse`、`on_plate`）并导出 `.chitubox` / `.stl`
4. `adjust_last_supports` — 基于上次任务做增量翻面、调角度、调尖端粗细/间距/连杆/抬高（自动保留已绑定选面并校验 STL 哈希）
5. `list_outputs` — 查看本会话全部已生成工程与指标

---

## 输出文件与工程审计

常规通过/复核场景下（CLI `--v081-mode A --tier Thin`），每个 STL 会输出：

- `<stem>_thin_selective_dogleg_truss_v081A.chitubox`（贴板模式带 `_plate`）— 原生 CHITUBOX 工程。
- `<stem>_thin_selective_dogleg_truss_v081A.stl` — 模型与支撑合并预览网格（可通过 `--no-export-stl` 关闭）。
- `<stem>_thin_selective_dogleg_truss_v081A.report.json` — 确定性工程审计报告（含 `island_audit`、`engineering_audit`、`mask_contacts`、`shallow_rod_coverage`、`rapid_birth_audit`、`small_birth_windows`、`corridor_audit` 与 `orientation`）。
- 批量 CLI / Web 运行另输出 `batch_*_summary.json`。

> **零静默漏岛原则**：只要 `support_report.island_audit.passed` 为 `false` 或 `support_report.engineering_audit.status == "FAIL"`，**全部入口**（CLI、Web、3D 选面页、终端对话、MCP）均默认只写诊断 `.report.json` 并阻止导出 `.chitubox`，除非显式开启 `allow_unanchored_islands` 诊断开关。

---

## 主要模块概览

```text
src/mini_support/
├── assets/         # 净化后的中性 CHITUBOX 工程头与基础支撑链模板
├── formats/        # 原生 .chitubox 读写器、.lys 只读解析器、STL 读写
├── geometry/       # 场景坐标变换与基础网格查询
├── analysis/       # 只读 .lys 解析与统计辅助模块
├── web/            # 离线 WebGL2 3D 选面工具（index.html、painter.js、viewport.js、geometry.js、mesh-worker.js、service.py）
├── generator/      # 核心确定性支撑引擎：
│   ├── config.py             # 版本冻结配置预设（v0.6 -> v0.8.1 A）
│   ├── face_mask.py          # 原始 STL RLE 牺牲面/保护面掩码协议与旁侧文件读写
│   ├── orientation_advisor.py# 两阶段球面离型姿态优化器
│   ├── epic.py               # 微缩底座识别与贴板姿态约束
│   ├── mesh_ops.py           # 三角面片 BVH、射线查询、切片与圆锥间隙检查
│   ├── plate.py              # 构建平台上下文与底层相位几何
│   ├── surface_classifier.py # 可见性 / 保护面 / 厚度与用户选面边界分级
│   ├── self_carrying.py      # 微小孤岛自承重判据与宿主否决
│   ├── birth_ring.py         # 扩张悬垂与刃部出生/接缝窗口
│   ├── birth_plane.py        # 起印平面引导锚点搜索
│   ├── corridor_search.py    # 反向柱廊联合搜索（v0.7.8+）
│   ├── adaptive.py           # 承载窗口、折面判据与外露悬垂分级
│   ├── apex_contact.py       # 凸尖/凸棱接触认证
│   ├── birth_footprint.py    # 斜坡出生内移足迹认证
│   ├── bridge_planner.py     # 显式双端直桥/折桥规划器
│   ├── contact_proof.py      # 真实打印层接触面积与首层父连通认证
│   ├── relay.py              # 早期/成熟承载核算与小分支接力补强
│   ├── coverage_audit.py     # 同表面前缘覆盖、连续起印刃与供给跌落审计
│   ├── local_repair.py       # 事务式局部重排
│   ├── structure.py          # 空间支撑索引、支臂与桁架碰撞规则
│   ├── v081.py               # 各向异性细长面片采样、浅杆覆盖轨迹与快速膨胀起印分析
│   └── pipeline.py           # 端到端确定性支撑生成主管线
├── agent_tools.py  # 面向 Chat / Web / 3D 选面 / MCP 的 v0.8.1 A 工具会话
└── llm_client.py   # 零依赖 OpenAI 兼容工具调用客户端
scripts/            # auto_support_stl.py、face_painter.py、web_app.py、cli_chat.py、mcp_server.py
integrations/       # OpenAI Tool Schema、系统提示词与 MCP 配置示例
tests/              # 438+ 确定性单元与回归测试
```

---

## 运行测试

```bash
pytest -q --tb=short
```

全部核心测试均基于合成几何体运行，不依赖任何外部模型文件（可选的本地 `.chitubox` 夹具测试在未设置 `MINI_SUPPORT_FIXTURE_DIR` 时自动跳过）。GitHub Actions CI 配置见 [`.github/workflows/ci.yml`](./.github/workflows/ci.yml)（Ubuntu / Windows × Python 3.11 / 3.13）。

---

## 协议（License）

本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)（`LicenseRef-MITNC-1.0`, Source-Available 源码可见协议）。
