"""Zero-dependency Local Web Chat Studio for mini-support (GPT / Gemini / DeepSeek / Ollama)."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import webbrowser
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mini_support.agent_tools import SupportAgentSession
from mini_support.llm_client import ConversationalSupportAgent, LLMConfig, PROVIDER_PRESETS

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>mini-support · 微缩棋子 AI 自动支撑工作台</title>
<style>
  :root {
    --bg: #0f131a; --panel: #171d27; --card: #1f2735; --border: #2c374b;
    --text: #e6edf7; --muted: #8ea0b8; --accent: #4eaeee; --ok: #4ad295; --warn: #f5b942;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: grid; grid-template-columns: 330px 1fr; }
  aside { background: var(--panel); border-right: 1px solid var(--border); padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
  main { display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  h1 { font-size: 17px; margin: 0; display: flex; align-items: center; gap: 8px; }
  .badge { font-size: 11px; background: #1e3a52; color: var(--accent); padding: 2px 7px; border-radius: 99px; }
  .sec { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
  .sec-title { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 3px; }
  input, select, textarea { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px; font-size: 13px; }
  input:focus, select:focus, textarea:focus { outline: 1px solid var(--accent); border-color: var(--accent); }
  button { background: var(--accent); color: #08121d; border: none; border-radius: 7px; padding: 8px 12px; font-weight: 600; font-size: 13px; cursor: pointer; }
  button:hover { filter: brightness(1.08); }
  button.sec-btn { background: #263245; color: var(--text); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .row { display: flex; gap: 8px; }
  .row > * { flex: 1; }
  #chat-log { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 840px; padding: 12px 15px; border-radius: 12px; line-height: 1.55; font-size: 14px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #1f3c5c; border: 1px solid #2e5984; }
  .msg.bot { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); }
  .tool-card { margin-top: 8px; padding: 10px 12px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; font-size: 12px; color: var(--muted); }
  .tool-card .ok { color: var(--ok); font-weight: 600; }
  .tool-card .path { color: var(--accent); font-family: Consolas, monospace; margin: 4px 0; }
  .quick-bar { padding: 8px 20px; border-top: 1px solid var(--border); background: var(--panel); display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { background: #232d3f; color: var(--text); border: 1px solid var(--border); padding: 5px 10px; border-radius: 99px; font-size: 12px; cursor: pointer; }
  .chip:hover { border-color: var(--accent); color: var(--accent); }
  .composer { padding: 12px 20px 16px; background: var(--panel); display: flex; gap: 10px; align-items: flex-end; }
  .composer textarea { min-height: 44px; max-height: 130px; resize: vertical; }
  .out-item { font-size: 12px; background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 8px; }
  .out-item b { color: var(--ok); }
</style>
</head>
<body>
<aside>
  <div>
    <h1>mini-support <span class="badge">v0.7.5</span></h1>
    <div style="font-size:12px;color:var(--muted);margin-top:4px;">确定性光固化物理 + 3D 桁架连杆 · 原生 .chitubox</div>
  </div>

  <div class="sec">
    <div class="sec-title">1. 模型文件（本地路径）</div>
    <div>
      <label>STL 文件路径（可直接拖文件进框或粘贴路径）</label>
      <input id="stlPath" placeholder="例如 D:\models\knight.stl" />
    </div>
    <div class="row">
      <button class="sec-btn" onclick="directAction('orient')">仅算最优倾角</button>
      <button onclick="directAction('thin')">本地一键 Thin</button>
    </div>
    <div class="row">
      <button class="sec-btn" onclick="directAction('standard')">本地一键 Standard</button>
      <button class="sec-btn" onclick="directAction('flip')">一键翻面重打</button>
    </div>
    <div style="font-size:11px;color:var(--muted);">提示：上面 4 个按钮无需 API Key 即可离线直接运行；下方接入任意 AI 后可自然语言微调！</div>
  </div>

  <div class="sec">
    <div class="sec-title">2. 接入任意对话 AI（可选）</div>
    <div>
      <label>AI 服务商预设</label>
      <select id="provider" onchange="applyPreset()">
        <option value="deepseek">DeepSeek (推荐性价比)</option>
        <option value="openai">OpenAI GPT</option>
        <option value="gemini">Google Gemini</option>
        <option value="qwen">通义千问 Qwen</option>
        <option value="openrouter">OpenRouter</option>
        <option value="ollama">本地 Ollama (免 Key)</option>
        <option value="custom">自定义 OpenAI 兼容接口</option>
      </select>
    </div>
    <div>
      <label>Base URL</label>
      <input id="baseUrl" />
    </div>
    <div>
      <label>Model</label>
      <input id="model" />
    </div>
    <div>
      <label>API Key（仅存当前页面内存；联网对话时发往所选服务商，离线快捷按钮不联网）</label>
      <input id="apiKey" type="password" autocomplete="off" placeholder="sk-... 或 AIza..." />
    </div>
  </div>

  <div class="sec" style="flex:1;min-height:120px;">
    <div class="sec-title">3. 本次生成的 .chitubox</div>
    <div id="outputs" style="display:flex;flex-direction:column;gap:6px;overflow-y:auto;">
      <div style="font-size:12px;color:var(--muted);">尚无产出文件</div>
    </div>
  </div>
</aside>

<main>
  <div id="chat-log">
    <div class="msg bot">你好！我是 <b>mini-support</b> 微缩棋子自动支撑助手。
1. 在左侧粘贴本地 <code>.stl</code> 路径，可以直接点「本地一键 Thin」免 Key 秒出原生 <code>.chitubox</code>；
2. 填好 DeepSeek / GPT / Gemini / Ollama 的 API Key 后，就可以直接和我对话调整，比如：
   • 「帮我给这个 STL 算最优离型角度，再用 Thin 档打支撑」
   • 「反面才是可见面，帮我翻过来重打，连杆再疏 30%」
   • 「这个大件有点重，切 Standard 档，底部重锚加粗到 0.50 mm」</div>
  </div>

  <div class="quick-bar">
    <span class="chip" onclick="fillPrompt('帮我分析这个 STL 的最优离型旋转角度，并用 Thin 档生成带 3D 桁架连杆的 .chitubox')">自动倾角 + Thin 打支撑</span>
    <span class="chip" onclick="fillPrompt('刚才那个面是看不见的背面/反面才是可见面，帮我把模型翻面重打一版')">翻面重打</span>
    <span class="chip" onclick="fillPrompt('支撑尖端再细 15%，连杆跨距放宽到 6.5 mm 稀疏一点')">尖端更细 + 连杆变疏</span>
    <span class="chip" onclick="fillPrompt('换成 Standard 稳妥档，底部重锚加粗到 0.48 mm')">切 Standard + 加强重锚</span>
    <span class="chip" onclick="fillPrompt('关掉交叉连杆，只保留独立支撑重出一版')">关闭连杆</span>
  </div>

  <div class="composer">
    <textarea id="prompt" placeholder="输入自然语言调整要求，回车发送（Shift+Enter 换行）..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendChat();}"></textarea>
    <button id="sendBtn" onclick="sendChat()">发送</button>
  </div>
</main>

<script>
const PRESETS = __PRESETS_JSON__;

function loadSettings() {
  const saved = JSON.parse(localStorage.getItem('mini_support_cfg') || '{}');
  // Purge any legacy persisted API key from older versions.
  if (saved.apiKey) {
    delete saved.apiKey;
    localStorage.setItem('mini_support_cfg', JSON.stringify(saved));
  }
  document.getElementById('provider').value = saved.provider || 'deepseek';
  applyPreset(false, false);
  if (saved.baseUrl) document.getElementById('baseUrl').value = saved.baseUrl;
  if (saved.model) document.getElementById('model').value = saved.model;
  if (saved.stlPath) document.getElementById('stlPath').value = saved.stlPath;
}

function saveSettings() {
  localStorage.setItem('mini_support_cfg', JSON.stringify({
    provider: document.getElementById('provider').value,
    baseUrl: document.getElementById('baseUrl').value.trim(),
    model: document.getElementById('model').value.trim(),
    stlPath: document.getElementById('stlPath').value.trim().replace(/^"|"$/g, ''),
  }));
}

function applyPreset(save=true, clearKey=true) {
  const p = document.getElementById('provider').value;
  if (PRESETS[p]) {
    document.getElementById('baseUrl').value = PRESETS[p].base_url;
    document.getElementById('model').value = PRESETS[p].model;
  }
  if (clearKey) {
    document.getElementById('apiKey').value = '';
    fetch('/api/reset', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' }).catch(() => {});
  }
  if (save) saveSettings();
}

function makeRevealButton(filePath, label) {
  const btn = document.createElement('button');
  btn.className = 'sec-btn';
  btn.style.cssText = 'margin-top:6px;padding:4px 8px;font-size:11px;';
  btn.textContent = label;
  btn.addEventListener('click', () => revealFile(filePath));
  return btn;
}

function appendMsg(role, text, toolEvents=[]) {
  const log = document.getElementById('chat-log');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  for (const ev of toolEvents) {
    const card = document.createElement('div');
    card.className = 'tool-card';
    const r = ev.result || {};
    const head = document.createElement('div');
    head.append('工具 ');
    const badge = document.createElement('span');
    badge.className = 'ok';
    badge.textContent = String(ev.name || '');
    head.appendChild(badge);
    head.append(ev.ok ? ' ✓' : ' ✗');
    card.appendChild(head);

    if (r.exported === false && r.audit_status === 'FAIL') {
      const warn = document.createElement('div');
      warn.style.color = '#ff7b7b';
      warn.textContent = `工程审计 FAIL（未锚定孤岛: ${(r.metrics || {}).unanchored_islands ?? '?'}），已阻止导出 .chitubox。`;
      card.appendChild(warn);
      if (r.report_json) {
        const rp = document.createElement('div');
        rp.className = 'path';
        rp.textContent = r.report_json;
        card.appendChild(rp);
      }
    } else if (r.output_chitubox) {
      const m = r.metrics || {};
      const pathEl = document.createElement('div');
      pathEl.className = 'path';
      pathEl.textContent = r.output_chitubox;
      card.appendChild(pathEl);
      const info = document.createElement('div');
      const rot = r.rotation_deg || {};
      info.textContent = `档位: ${r.tier} | 审计: ${r.audit_status || 'OK'} | 旋转: (${rot.rx}°, ${rot.ry}°) | 支撑: ${m.total_supports} (孤岛 ${m.island_births_detected}) | 连杆: ${m.total_braces} | 面积: ${m.total_contact_area_mm2} mm² | 耗时: ${r.total_wall_sec}s`;
      card.appendChild(info);
      card.appendChild(makeRevealButton(r.output_chitubox, '在文件夹中定位'));
    } else if (r.top_recommendations && r.top_recommendations.length) {
      const top = r.top_recommendations[0];
      const info = document.createElement('div');
      info.textContent = `推荐 #1: (${top.rx_deg}°, ${top.ry_deg}°) | 峰值截面 ${top.peak_area_mm2} mm² | 最大突变 ${top.max_area_jump_mm2} mm² | 孤岛 ${top.island_count} | ${top.notes || ''}`;
      card.appendChild(info);
    } else if (r.error) {
      const err = document.createElement('div');
      err.style.color = '#ff7b7b';
      err.textContent = String(r.error);
      card.appendChild(err);
    }
    div.appendChild(card);
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function refreshOutputs() {
  const res = await fetch('/api/outputs').then(r => r.json());
  const box = document.getElementById('outputs');
  if (!res.outputs || !res.outputs.length) return;
  box.textContent = '';
  for (const o of res.outputs.slice().reverse()) {
    const el = document.createElement('div');
    el.className = 'out-item';
    const fname = (o.output_chitubox || '').split(/[\\/]/).pop();
    const row1 = document.createElement('div');
    const b = document.createElement('b');
    b.textContent = fname;
    row1.appendChild(b);
    row1.append(` (${o.tier})`);
    el.appendChild(row1);
    const row2 = document.createElement('div');
    row2.style.color = 'var(--muted)';
    const rot = o.rotation_deg || {};
    row2.textContent = `(${rot.rx}°,${rot.ry}°) · ${o.total_supports}撑 / ${o.total_braces}连杆 · ${o.total_contact_area_mm2}mm²`;
    el.appendChild(row2);
    if (o.output_chitubox) {
      el.appendChild(makeRevealButton(o.output_chitubox, '打开所在位置'));
    }
    box.appendChild(el);
  }
}

async function revealFile(p) {
  await fetch('/api/reveal', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({path: p}) });
}

function fillPrompt(txt) {
  document.getElementById('prompt').value = txt;
  document.getElementById('prompt').focus();
}

async function directAction(kind) {
  saveSettings();
  const stl = document.getElementById('stlPath').value.trim().replace(/^"|"$/g, '');
  if (!stl && kind !== 'flip') { alert('请先在左侧填入本地 .stl 文件路径'); return; }
  appendMsg('user', `[本地免 Key 快捷操作] ${kind} → ${stl || '上次任务'}`);
  const resp = await fetch('/api/direct', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ action: kind, stl_path: stl })
  }).then(r => r.json());
  if (resp.error) appendMsg('bot', '执行失败：' + resp.error);
  else {
    const r = resp.result || {};
    const msg = r.exported === false
      ? '工程审计未通过（FAIL），已按零静默漏岛策略阻止导出 .chitubox，请查看报告并调整姿态或参数。'
      : (r.audit_status === 'REVIEW'
          ? '本地引擎执行完成（状态 REVIEW，建议在 CHITUBOX 中重点复核后再切片）。'
          : '本地引擎执行完成，可在 CHITUBOX 中打开查看！');
    appendMsg('bot', msg, [{name: resp.tool, ok: r.exported !== false, result: r}]);
    refreshOutputs();
  }
}

async function sendChat() {
  saveSettings();
  const promptEl = document.getElementById('prompt');
  let text = promptEl.value.trim();
  if (!text) return;
  const stl = document.getElementById('stlPath').value.trim().replace(/^"|"$/g, '');
  const fullText = (stl && !text.toLowerCase().includes('.stl')) ? `[当前选中模型: ${stl}]\n${text}` : text;
  promptEl.value = '';
  appendMsg('user', text);

  const btn = document.getElementById('sendBtn');
  btn.disabled = true; btn.textContent = '运行中...';
  try {
    const resp = await fetch('/api/chat', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        message: fullText,
        base_url: document.getElementById('baseUrl').value.trim(),
        model: document.getElementById('model').value.trim(),
        api_key: document.getElementById('apiKey').value.trim(),
      })
    }).then(r => r.json());
    if (resp.error) appendMsg('bot', '调用出错：' + resp.error);
    else {
      appendMsg('bot', resp.reply || '(完成)', resp.tool_events || []);
      refreshOutputs();
    }
  } catch (e) {
    appendMsg('bot', '网络或本地服务异常：' + e);
  } finally {
    btn.disabled = false; btn.textContent = '发送';
  }
}

loadSettings();
</script>
</body>
</html>
"""


def make_handler(agent: ConversationalSupportAgent) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()
    page_bytes = HTML_PAGE.replace(
        "__PRESETS_JSON__", json.dumps(PROVIDER_PRESETS, ensure_ascii=False)
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, data: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
            elif self.path == "/api/outputs":
                self._send_json(agent.session.list_outputs())
            else:
                self.send_error(404)

        def _origin_ok(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return True
            return origin.startswith(("http://127.0.0.1:", "http://localhost:", "http://[::1]:"))

        def do_POST(self) -> None:
            if not self._origin_ok():
                self._send_json({"error": "Forbidden cross-origin request"}, code=403)
                return
            try:
                body = self._read_json()
                if self.path == "/api/reset":
                    with lock:
                        agent.reset_conversation()
                    self._send_json({"ok": True})
                elif self.path == "/api/chat":
                    cfg = LLMConfig(
                        base_url=body.get("base_url") or PROVIDER_PRESETS["deepseek"]["base_url"],
                        api_key=body.get("api_key") or "",
                        model=body.get("model") or PROVIDER_PRESETS["deepseek"]["model"],
                    )
                    with lock:
                        res = agent.chat(str(body.get("message") or ""), cfg)
                    self._send_json(res)
                elif self.path == "/api/direct":
                    action = body.get("action")
                    stl = body.get("stl_path", "")
                    with lock:
                        if action == "orient":
                            out = agent.session.recommend_orientation(stl, top_k=4)
                            tool = "recommend_orientation"
                        elif action == "thin":
                            out = agent.session.generate_supports(stl_path=stl, tier="Thin")
                            tool = "generate_supports"
                        elif action == "standard":
                            out = agent.session.generate_supports(stl_path=stl, tier="Standard")
                            tool = "generate_supports"
                        elif action == "flip":
                            out = agent.session.adjust_last_supports(flip_rx=True)
                            tool = "adjust_last_supports"
                        else:
                            raise ValueError(f"Unknown action: {action}")
                    self._send_json({"tool": tool, "result": out})
                elif self.path == "/api/reveal":
                    target = Path(str(body.get("path") or ""))
                    if target.exists() and sys.platform == "win32":
                        subprocess.Popen(["explorer", f"/select,{target}"])
                    self._send_json({"ok": True})
                else:
                    self.send_error(404)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, code=200)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="mini-support local Web Chat UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out-dir", default=str(_ROOT / "outputs"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    session = SupportAgentSession(default_out_dir=args.out_dir)
    agent = ConversationalSupportAgent(session)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(agent))
    url = f"http://{args.host}:{args.port}"
    print(f"mini-support Web Studio running at {url}")
    print(f"Outputs folder: {session.default_out_dir}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
