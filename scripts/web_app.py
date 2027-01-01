"""Zero-dependency Local Web Chat Studio for mini-support (GPT / Gemini / DeepSeek / Ollama)."""
from __future__ import annotations

import argparse
from urllib.parse import parse_qs, urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid
import webbrowser
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mini_support.agent_tools import SupportAgentSession
from mini_support.generator.face_mask import load_face_mask, sidecar_mask_path
from mini_support.web.service import (
    ASSETS, MAX_JSON, MAX_STL, STATIC, folder_list, local_dir, local_file, mask_request, mesh_response, native_pick_path,
)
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
  <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:8px;">
    <div>
      <h1>mini-support <span class="badge">v0.8.0</span></h1>
      <div id="subTitle" style="font-size:12px;color:var(--muted);margin-top:4px;">确定性光固化物理 + 3D 桁架连杆 · 原生 .chitubox</div>
    </div>
    <button id="langBtn" class="sec-btn" style="padding:4px 9px;font-size:11px;flex-shrink:0;" onclick="toggleLang()">EN</button>
  </div>

  <div class="sec">
    <div id="sec1Title" class="sec-title">1. 模型文件（本地路径）</div>
    <div>
      <label id="lblStlPath">STL 文件或文件夹路径（拖入文件请打开 3D 选面工具）</label>
      <input id="stlPath" placeholder="例如 D:\models\knight.stl 或文件夹路径" />
    </div>
    <div class="row">
      <button id="btnPainter" class="sec-btn" onclick="saveSettings(); window.open('/face-painter', '_blank', 'noopener')">打开 3D 牺牲面/保护面选面工具</button>
    </div>
    <div id="maskStatus" style="font-size:12px;color:var(--ok)">未绑定选面</div>
    <div class="row">
      <button id="btnOrient" class="sec-btn" onclick="directAction('orient')">仅算最优倾角</button>
      <button id="btnThin" onclick="directAction('thin')">本地一键 Thin</button>
    </div>
    <div class="row">
      <button id="btnStd" class="sec-btn" onclick="directAction('standard')">本地一键 Standard</button>
      <button id="btnFlip" class="sec-btn" onclick="directAction('flip')">一键翻面重打</button>
    </div>
    <div class="row">
      <button id="btnBatchFolder" class="sec-btn" onclick="runBatchFolder(false)">批量处理所在文件夹 (自动用选面)</button>
    </div>
    <div id="hintOffline" style="font-size:11px;color:var(--muted);">提示：上面按钮无需 API Key 即可离线运行，会自动读取模型旁的 .face_mask.json 选面文件！</div>
  </div>

  <div class="sec">
    <div id="sec2Title" class="sec-title">2. 接入任意对话 AI（可选）</div>
    <div>
      <label id="lblProvider">AI 服务商预设</label>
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
      <label id="lblApiKey">API Key（仅存当前页面内存；联网对话时发往所选服务商，离线快捷按钮不联网）</label>
      <input id="apiKey" type="password" autocomplete="off" placeholder="sk-... / AIza..." />
    </div>
  </div>

  <div class="sec" style="flex:1;min-height:120px;">
    <div id="sec3Title" class="sec-title">3. 本次生成的 .chitubox</div>
    <div id="outputs" style="display:flex;flex-direction:column;gap:6px;overflow-y:auto;">
      <div id="emptyOut" style="font-size:12px;color:var(--muted);">尚无产出文件</div>
    </div>
  </div>
</aside>

<main>
  <div id="chat-log">
    <div id="welcomeMsg" class="msg bot">你好！我是 <b>mini-support</b> 微缩棋子自动支撑助手。
1. 在左侧粘贴本地 <code>.stl</code> 或文件夹路径，可直接点「本地一键 Thin」或「批量处理所在文件夹」（自动读取模型旁的 <code>.face_mask.json</code>）；
2. 点「打开 3D 牺牲面/保护面选面工具」可逐个点选/涂抹牺牲面并保存到模型旁；
3. 填好 DeepSeek / GPT / Gemini / Ollama 的 API Key 后，也可以直接自然语言微调参数。</div>
  </div>

  <div class="quick-bar" id="quickBar">
    <span class="chip" data-zh="自动倾角 + Thin 打支撑" data-en="Auto Orient + Thin" data-pzh="帮我分析这个 STL 的最优离型旋转角度，并用 Thin 档生成带 3D 桁架连杆的 .chitubox" data-pen="Analyze optimal orientation for this STL and generate Thin truss supports (.chitubox)" onclick="fillChip(this)">自动倾角 + Thin 打支撑</span>
    <span class="chip" data-zh="翻面重打" data-en="Flip & Regenerate" data-pzh="刚才那个面是看不见的背面/反面才是可见面，帮我把模型翻面重打一版" data-pen="Flip the model to the opposite side and regenerate supports" onclick="fillChip(this)">翻面重打</span>
    <span class="chip" data-zh="尖端更细 + 连杆变疏" data-en="Finer Tips + Sparser Braces" data-pzh="支撑尖端再细 15%，连杆跨距放宽到 6.5 mm 稀疏一点" data-pen="Make tips 15% thinner and widen brace spacing to 6.5 mm" onclick="fillChip(this)">尖端更细 + 连杆变疏</span>
    <span class="chip" data-zh="切 Standard + 加强重锚" data-en="Standard + Heavy Anchors" data-pzh="换成 Standard 稳妥档，底部重锚加粗到 0.48 mm" data-pen="Switch to Standard tier and set heavy anchors to 0.48 mm" onclick="fillChip(this)">切 Standard + 加强重锚</span>
    <span class="chip" data-zh="关闭连杆" data-en="Disable Braces" data-pzh="关掉交叉连杆，只保留独立支撑重出一版" data-pen="Disable truss bracing and regenerate standalone supports" onclick="fillChip(this)">关闭连杆</span>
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
    } else if (r.output_chitubox || r.output_stl) {
      const m = r.metrics || {};
      const pathEl = document.createElement('div');
      pathEl.className = 'path';
      pathEl.textContent = r.output_chitubox || r.output_stl;
      card.appendChild(pathEl);
      const info = document.createElement('div');
      const rot = r.rotation_deg || {};
      info.textContent = `档位: ${r.tier} | 审计: ${r.audit_status || 'OK'} | 旋转: (${rot.rx}°, ${rot.ry}°) | 支撑: ${m.total_supports} (孤岛 ${m.island_births_detected}) | 连杆: ${m.total_braces} | 面积: ${m.total_contact_area_mm2} mm² | 耗时: ${r.total_wall_sec}s`;
      card.appendChild(info);
      card.appendChild(makeRevealButton(r.output_chitubox || r.output_stl, '在文件夹中定位'));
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
    const fname = (o.output_chitubox || o.output_stl || '').split(/[\\/]/).pop();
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
    if (o.output_chitubox || o.output_stl) {
      el.appendChild(makeRevealButton(o.output_chitubox || o.output_stl, '打开所在位置'));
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

const I18N = {
  zh: {
    title: 'mini-support · 微缩棋子 AI 自动支撑工作台',
    sub: '确定性光固化物理 + 3D 桁架连杆 · 原生 .chitubox',
    langBtn: 'EN',
    sec1: '1. 模型文件（本地路径）',
    lblPath: 'STL 文件或文件夹路径（拖入文件请打开 3D 选面工具）',
    phPath: '例如 D:\\models\\knight.stl 或文件夹路径',
    btnPainter: '打开 3D 牺牲面/保护面选面工具',
    btnOrient: '仅算最优倾角', btnThin: '本地一键 Thin',
    btnStd: '本地一键 Standard', btnFlip: '一键翻面重打',
    btnBatch: '批量处理所在文件夹 (自动用选面)',
    hintOffline: '提示：上面按钮无需 API Key 即可离线运行，会自动读取模型旁的 .face_mask.json 选面文件！',
    sec2: '2. 接入任意对话 AI（可选）', lblProvider: 'AI 服务商预设',
    lblApiKey: 'API Key（仅存当前页面内存；联网对话时发往所选服务商，离线快捷按钮不联网）',
    sec3: '3. 本次生成的 .chitubox', emptyOut: '尚无产出文件',
    phPrompt: '输入自然语言调整要求，回车发送（Shift+Enter 换行）...', sendBtn: '发送',
    unbound: '未绑定选面', waiting: '等待确认模型',
    welcome: '你好！我是 mini-support 微缩棋子自动支撑助手。\n1. 在左侧粘贴本地 .stl 或文件夹路径，可直接点「本地一键 Thin」或「批量处理所在文件夹」（自动读取模型旁的 .face_mask.json）；\n2. 点「打开 3D 牺牲面/保护面选面工具」可逐个点选/涂抹牺牲面并保存到模型旁；\n3. 填好 DeepSeek / GPT / Gemini / Ollama 的 API Key 后，也可以直接自然语言微调参数。',
  },
  en: {
    title: 'mini-support · Resin Miniature Auto-Support Studio',
    sub: 'Deterministic SLA Physics + 3D Truss Bracing · Native .chitubox',
    langBtn: '中文',
    sec1: '1. Model File / Folder (Local Path)',
    lblPath: 'STL file or folder path (use 3D Face Painter for drag & drop)',
    phPath: 'e.g. D:\\models\\knight.stl or folder path',
    btnPainter: 'Open 3D Sacrificial / Protected Face Painter',
    btnOrient: 'Orientation Only', btnThin: 'Quick Thin (Local)',
    btnStd: 'Quick Standard (Local)', btnFlip: 'Flip & Regenerate',
    btnBatch: 'Batch Process Folder (Auto Sidecar Masks)',
    hintOffline: 'Tip: Buttons above run 100% offline with no API key, automatically loading <model>.face_mask.json sidecars!',
    sec2: '2. Connect Any Chat LLM (Optional)', lblProvider: 'Provider Preset',
    lblApiKey: 'API Key (RAM only; sent only on chat, offline buttons never call external APIs)',
    sec3: '3. Generated .chitubox Outputs', emptyOut: 'No outputs yet',
    phPrompt: 'Describe support adjustments, Enter to send (Shift+Enter for newline)...', sendBtn: 'Send',
    unbound: 'No face mask bound', waiting: 'Waiting for path',
    welcome: 'Welcome to mini-support!\n1. Paste a local .stl or folder path on the left to run offline Quick Thin or Batch Process Folder (auto-applies sidecar .face_mask.json files);\n2. Open the 3D Face Painter to mark sacrificial/protected faces and save sidecars beside each model;\n3. Optionally add an API key to tune parameters via natural language.',
  }
};
let lang = localStorage.getItem('mini_support_lang') || 'zh';
function applyLang() {
  const t = I18N[lang] || I18N.zh;
  document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
  document.title = t.title;
  document.getElementById('langBtn').textContent = t.langBtn;
  document.getElementById('subTitle').textContent = t.sub;
  document.getElementById('sec1Title').textContent = t.sec1;
  document.getElementById('lblStlPath').textContent = t.lblPath;
  document.getElementById('stlPath').placeholder = t.phPath;
  document.getElementById('btnPainter').textContent = t.btnPainter;
  document.getElementById('btnOrient').textContent = t.btnOrient;
  document.getElementById('btnThin').textContent = t.btnThin;
  document.getElementById('btnStd').textContent = t.btnStd;
  document.getElementById('btnFlip').textContent = t.btnFlip;
  document.getElementById('btnBatchFolder').textContent = t.btnBatch;
  document.getElementById('hintOffline').textContent = t.hintOffline;
  document.getElementById('sec2Title').textContent = t.sec2;
  document.getElementById('lblProvider').textContent = t.lblProvider;
  document.getElementById('lblApiKey').textContent = t.lblApiKey;
  document.getElementById('sec3Title').textContent = t.sec3;
  const eo = document.getElementById('emptyOut'); if (eo) eo.textContent = t.emptyOut;
  document.getElementById('prompt').placeholder = t.phPrompt;
  document.getElementById('sendBtn').textContent = t.sendBtn;
  const wm = document.getElementById('welcomeMsg'); if (wm) wm.textContent = t.welcome;
  document.querySelectorAll('#quickBar .chip').forEach(el => {
    el.textContent = lang === 'en' ? el.dataset.en : el.dataset.zh;
  });
}
function toggleLang() {
  lang = lang === 'zh' ? 'en' : 'zh';
  localStorage.setItem('mini_support_lang', lang);
  applyLang();
  refreshBinding();
}
function fillChip(el) {
  fillPrompt(lang === 'en' ? el.dataset.pen : el.dataset.pzh);
}

async function runBatchFolder(onlyMasked) {
  saveSettings();
  const p = document.getElementById('stlPath').value.trim().replace(/^"|"$/g, '');
  if (!p) { alert(lang === 'en' ? 'Enter a local STL or folder path first' : '请先填入本地 .stl 或文件夹路径'); return; }
  appendMsg('user', (lang === 'en' ? '[Batch Folder] ' : '[批量处理文件夹] ') + p);
  const start = await fetch('/api/batch/start', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ folder_path: p, only_masked: !!onlyMasked, tier: 'Thin', export_stl: true })
  }).then(r => r.json());
  if (start.error) { appendMsg('bot', (lang === 'en' ? 'Batch failed: ' : '批量启动失败：') + start.error); return; }
  const log = document.getElementById('chat-log');
  const div = document.createElement('div');
  div.className = 'msg bot';
  div.textContent = (lang === 'en' ? `Batch started (${start.total} models) -> ${start.out_dir}` : `批量任务已启动（共 ${start.total} 个模型）→ ${start.out_dir}`);
  log.appendChild(div); log.scrollTop = log.scrollHeight;
  const poll = async () => {
    const st = await fetch('/api/batch/status?job_id=' + encodeURIComponent(start.job_id)).then(r => r.json());
    const lines = [(lang === 'en'
      ? `Batch [${st.done}/${st.total}] ${st.status}${st.current ? ' · ' + st.current : ''} (masked: ${st.masked_count}, exported: ${st.exported_count}, blocked: ${st.blocked_count})`
      : `批量进度 [${st.done}/${st.total}] ${st.status}${st.current ? ' · ' + st.current : ''}（用选面 ${st.masked_count} / 导出 ${st.exported_count} / 拦截 ${st.blocked_count}）`)];
    for (const it of (st.items || [])) {
      lines.push(`• ${it.name}${it.mask_used ? ' [mask]' : ''}: ${it.error ? 'ERROR ' + it.error : (it.exported ? it.audit_status : 'BLOCKED')} (${it.total_supports || 0} sup / ${it.total_braces || 0} brace)`);
    }
    div.textContent = lines.join('\n');
    if (st.status === 'done' || st.status === 'error') {
      if (st.out_dir) div.appendChild(makeRevealButton(st.out_dir, lang === 'en' ? 'Open Output Folder' : '打开输出文件夹'));
      refreshOutputs();
    } else {
      setTimeout(poll, 1200);
    }
  };
  setTimeout(poll, 600);
}

const modelInput = document.getElementById('stlPath');
async function refreshBinding() {
  const display = document.getElementById('maskStatus');
  const t = I18N[lang] || I18N.zh;
  const path = modelInput.value.trim().replace(/^"|"$/g, '');
  display.textContent = t.unbound;
  if (!path || !path.toLowerCase().endsWith('.stl')) return;
  try {
    const data = await fetch('/api/face-mask/status', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({stl_path:path})}).then(r => r.json());
    if (path !== modelInput.value.trim().replace(/^"|"$/g, '')) return;
    if (data.bound) {
      const src = data.source === 'sidecar' ? (lang === 'en' ? ' (sidecar)' : '（旁侧文件）') : '';
      display.textContent = lang === 'en'
        ? `Bound${src} · Sacrificial ${data.sacrificial} · Protected ${data.protected} · ${data.strength}`
        : `已绑定${src} · 牺牲 ${data.sacrificial} 面 · 保护 ${data.protected} 面 · ${data.strength}`;
    }
    if (data.error) display.textContent = data.error;
  } catch { display.textContent = lang === 'en' ? 'Status unavailable' : '无法确认选面状态'; }
}
loadSettings();
applyLang();
modelInput.addEventListener('input', () => document.getElementById('maskStatus').textContent = (I18N[lang] || I18N.zh).waiting);
modelInput.addEventListener('change', refreshBinding);
window.addEventListener('storage', e => {
  if (e.key === 'mini_support_lang') { lang = localStorage.getItem('mini_support_lang') || 'zh'; applyLang(); refreshBinding(); }
  if (e.key === 'mini_support_binding' && e.newValue) {
    modelInput.value = JSON.parse(e.newValue).path;
    saveSettings();
    refreshBinding();
    refreshOutputs();
  }
});
window.addEventListener('focus', () => {refreshBinding(); refreshOutputs();});
refreshBinding();
refreshOutputs();
</script>
</body>
</html>
"""


def make_handler(agent: ConversationalSupportAgent) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()
    batch_lock = threading.Lock()
    batch_jobs: dict[str, dict[str, Any]] = {}
    known_files: set[Path] = set()
    page_bytes = HTML_PAGE.replace(
        "__PRESETS_JSON__", json.dumps(PROVIDER_PRESETS, ensure_ascii=False)
    ).encode("utf-8")

    def _start_batch_job(body: dict[str, Any]) -> dict[str, Any]:
        folder_info = folder_list(body.get("folder_path") or body.get("path") or body.get("stl_path"))
        folder = Path(folder_info["folder"])
        only_masked = bool(body.get("only_masked", False))
        candidates = [f for f in folder_info["files"] if (not only_masked or f["sidecar_valid"])]
        if not candidates:
            raise ValueError("文件夹中没有符合条件的 STL 模型" if not only_masked else "该文件夹内没有已保存有效选面文件(.face_mask.json)的模型")
        out_raw = body.get("out_dir")
        out_dir = local_dir(out_raw, create=True) if out_raw else (folder / "supported_v080")
        out_dir.mkdir(parents=True, exist_ok=True)
        known_files.add(out_dir.resolve())
        tier = str(body.get("tier") or "Thin")
        z_lift = float(body.get("z_lift_mm") if body.get("z_lift_mm") is not None else 5.0)
        export_stl = bool(body.get("export_stl", True))
        allow_unanchored = bool(body.get("allow_unanchored_islands", False))
        sparse = bool(body.get("sparse", False))
        epic_scale = body.get("epic_scale")
        rx_deg = body.get("rx_deg")
        ry_deg = body.get("ry_deg")

        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "folder": str(folder),
            "out_dir": str(out_dir),
            "only_masked": only_masked,
            "done": 0,
            "total": len(candidates),
            "current": candidates[0]["name"],
            "masked_count": 0,
            "exported_count": 0,
            "blocked_count": 0,
            "items": [],
        }
        with batch_lock:
            batch_jobs[job_id] = job

        def _worker():
            try:
                for entry in candidates:
                    stl_p = Path(entry["path"])
                    with batch_lock:
                        job["current"] = stl_p.name
                    sidecar = sidecar_mask_path(stl_p)
                    mask_dict = None
                    mask_used = False
                    item: dict[str, Any] = {"name": stl_p.name, "stl_path": str(stl_p), "mask_used": False}
                    try:
                        if sidecar.is_file():
                            m = load_face_mask(sidecar, stl_p)
                            mask_dict = m.to_dict()
                            mask_used = True
                            item["mask_used"] = True
                            item["sidecar_path"] = str(sidecar)
                        gen_kwargs: dict[str, Any] = {
                            "stl_path": str(stl_p),
                            "out_dir": str(out_dir),
                            "tier": tier,
                            "z_lift_mm": z_lift,
                            "export_stl": export_stl,
                            "allow_unanchored_islands": allow_unanchored,
                            "sparse": sparse,
                        }
                        if epic_scale is not None:
                            gen_kwargs["epic_scale"] = bool(epic_scale)
                        if rx_deg is not None or ry_deg is not None:
                            gen_kwargs["rx_deg"] = float(rx_deg or 0.0)
                            gen_kwargs["ry_deg"] = float(ry_deg or 0.0)
                        if mask_dict is not None:
                            gen_kwargs["face_mask"] = mask_dict
                        with lock:
                            res = agent.session.generate_supports(**gen_kwargs)
                        for key in ("report_json", "output_chitubox", "output_stl"):
                            if res.get(key):
                                known_files.add(Path(res[key]).resolve())
                        met = res.get("metrics") or {}
                        item.update({
                            "exported": bool(res.get("exported")),
                            "audit_status": res.get("audit_status"),
                            "total_supports": met.get("total_supports", 0),
                            "total_braces": met.get("total_truss_braces", 0),
                            "unanchored": (met.get("island_audit") or {}).get("unanchored_count", 0),
                            "output_chitubox": res.get("output_chitubox"),
                            "output_stl": res.get("output_stl"),
                            "report_json": res.get("report_json"),
                            "wall_sec": res.get("total_wall_sec"),
                        })
                        with batch_lock:
                            if mask_used:
                                job["masked_count"] += 1
                            if item["exported"]:
                                job["exported_count"] += 1
                            else:
                                job["blocked_count"] += 1
                    except Exception as exc:
                        item["exported"] = False
                        item["error"] = f"{type(exc).__name__}: {exc}"
                        with batch_lock:
                            job["blocked_count"] += 1
                    with batch_lock:
                        job["items"].append(item)
                        job["done"] += 1
                summary_p = out_dir / f"batch_summary_{job_id}.json"
                with batch_lock:
                    job["current"] = ""
                    job["status"] = "done"
                    job["summary_json"] = str(summary_p)
                    snapshot = dict(job, items=list(job["items"]))
                summary_p.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
                known_files.add(summary_p.resolve())
            except Exception as exc:
                with batch_lock:
                    job["status"] = "error"
                    job["error"] = f"{type(exc).__name__}: {exc}"

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "total": len(candidates), "folder": str(folder), "out_dir": str(out_dir)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, raw, mime, code=200, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if self.path.startswith("/face-painter"):
                self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'none'")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, data, code=200):
            self._send(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                       "application/json; charset=utf-8", code)

        def _read(self, limit):
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= limit or "Transfer-Encoding" in self.headers:
                raise ValueError(f"请求体为空或超过 {limit // 1024**2} MB")
            raw = self.rfile.read(n)
            if len(raw) != n:
                raise ValueError("请求体不完整")
            return raw

        def _origin_ok(self, required=False):
            port = self.server.server_port
            hosts = {f"{h}:{port}" for h in ("localhost", "127.0.0.1", "[::1]")}
            if port == 80:
                hosts.update(("localhost", "127.0.0.1", "[::1]"))
            host = self.headers.get("Host")
            origins = self.headers.get_all("Origin", [])
            return (host in hosts and len(self.headers.get_all("Host", [])) == 1 and
                    (origins == [f"http://{host}"] or (not required and not origins)) and
                    self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site"))

        def _mesh(self, **kwargs):
            raw, headers = mesh_response(agent.session, **kwargs)
            self._send(raw, "application/octet-stream", headers=headers)

        def do_GET(self):
            route = urlsplit(self.path)
            if not self._origin_ok(required=route.path == "/api/mesh"):
                return self._send_json({"error": "Forbidden origin"}, 403)
            if route.path in ("/", "/index.html"):
                self._send(page_bytes, "text/html; charset=utf-8")
            elif route.path in STATIC:
                name, mime = STATIC[route.path]
                self._send((ASSETS / name).read_bytes(), mime + "; charset=utf-8")
            elif route.path == "/api/outputs":
                self._send_json(agent.session.list_outputs())
            elif route.path == "/api/batch/status":
                query = parse_qs(route.query)
                jid = query.get("job_id", [""])[0]
                with batch_lock:
                    job = batch_jobs.get(jid)
                    snap = dict(job, items=list(job["items"])) if job else None
                if snap is None:
                    self._send_json({"error": "Unknown batch job"}, 404)
                else:
                    self._send_json(snap)
            elif route.path == "/api/mesh":
                query = parse_qs(route.query)
                try:
                    self._mesh(path=query.get("stl_path", query.get("path", [""]))[0])
                except (OSError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, 400)
            else:
                self.send_error(404)

        def _direct(self, body):
            action = body.get("action", "generate")
            params = {k: body[k] for k in (
                "face_mask", "face_mask_path", "sacrificial_strength", "rx_deg", "ry_deg",
                "z_lift_mm", "on_plate", "epic_scale", "sparse", "export_stl") if k in body}
            if "face_mask_path" in params:
                params["face_mask_path"] = str(local_file(params["face_mask_path"], ".face_mask.json", MAX_JSON))
            if action == "flip":
                if body.get("stl_path"):
                    params["stl_path"] = str(local_file(body["stl_path"], ".stl", MAX_STL))
                out = agent.session.adjust_last_supports(flip_rx=True, **params)
                tool = "adjust_last_supports"
            else:
                stl = str(local_file(body.get("stl_path"), ".stl", MAX_STL))
                if action == "orient":
                    out = agent.session.recommend_orientation(stl, top_k=4)
                    tool = "recommend_orientation"
                elif action in ("thin", "standard", "generate"):
                    tier = body.get("tier", "Thin") if action == "generate" else action.title()
                    out = agent.session.generate_supports(stl_path=stl, tier=tier, **params)
                    tool = "generate_supports"
                else:
                    raise ValueError(f"Unknown action: {action}")
            for key in ("report_json", "output_chitubox", "output_stl"):
                if out.get(key):
                    known_files.add(Path(out[key]).resolve())
            return {"tool": tool, "result": out}

        def do_POST(self):
            if not self._origin_ok(required=True):
                return self._send_json({"error": "Forbidden cross-origin request"}, 403)
            try:
                mime = self.headers.get_content_type()
                if self.path == "/api/mesh" and mime == "application/octet-stream":
                    return self._mesh(upload=self._read(MAX_STL), filename=self.headers.get("X-STL-Name", ""))
                if mime != "application/json":
                    return self._send_json({"error": "Expected JSON"}, 415)
                body = json.loads(self._read(MAX_JSON).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/mesh":
                    return self._mesh(path=body.get("stl_path", body.get("path")))
                if self.path == "/api/browse":
                    chosen = native_pick_path(str(body.get("kind") or "stl"), str(body.get("initial_dir") or ""))
                    return self._send_json({"path": chosen, "cancelled": chosen is None})
                if self.path == "/api/folder/list":
                    return self._send_json(folder_list(body.get("path") or body.get("folder") or body.get("stl_path")))
                if self.path == "/api/batch/start":
                    return self._send_json(_start_batch_job(body))
                with lock:
                    if self.path.startswith("/api/face-mask/"):
                        res = mask_request(agent.session, self.path.rsplit("/", 1)[1], body)
                        if res.get("face_mask_path"):
                            known_files.add(Path(res["face_mask_path"]).resolve())
                    elif self.path == "/api/reset":
                        agent.reset_conversation()
                        res = {"ok": True}
                    elif self.path == "/api/chat":
                        cfg = LLMConfig(
                            base_url=body.get("base_url") or PROVIDER_PRESETS["deepseek"]["base_url"],
                            api_key=body.get("api_key") or "",
                            model=body.get("model") or PROVIDER_PRESETS["deepseek"]["model"],
                        )
                        res = agent.chat(str(body.get("message") or ""), cfg)
                    elif self.path == "/api/direct":
                        res = self._direct(body)
                    elif self.path == "/api/reveal":
                        target = Path(str(body.get("path") or "")).resolve()
                        allowed = target in known_files or any(
                            h.get(k) == str(target) for h in agent.session.history
                            for k in ("output_chitubox", "output_stl", "report_json"))
                        if not allowed or not (target.is_file() or target.is_dir()):
                            raise ValueError("仅允许定位当前会话产出的文件或目录")
                        if sys.platform == "win32":
                            if target.is_dir():
                                subprocess.Popen(["explorer", str(target)])
                            else:
                                subprocess.Popen(["explorer", f"/select,{target}"])
                        res = {"ok": True}
                    else:
                        return self._send_json({"error": "Unknown route"}, 404)
                self._send_json(res)
            except (ConnectionResetError, BrokenPipeError):
                return
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, code=400)

    return Handler


def main(start_page="") -> None:
    ap = argparse.ArgumentParser(description="mini-support local Web Chat UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out-dir", default=str(_ROOT / "outputs"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        ap.error("This studio only serves the loopback interface")
    session = SupportAgentSession(default_out_dir=args.out_dir)
    agent = ConversationalSupportAgent(session)
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(agent))
    except OSError:
        # Starting the other shortcut should open a tab on the same session.
        from http.client import HTTPConnection
        conn = HTTPConnection(args.host, args.port, timeout=2)
        try:
            conn.request("GET", "/face-painter")
            response = conn.getresponse()
            if response.status != 200 or response.read(100_000) != (ASSETS / "index.html").read_bytes():
                raise RuntimeError("Port already occupied. Choose a different --port.")
        finally:
            conn.close()
        url = f"http://{args.host}:{args.port}{start_page}"
        print(f"Using running mini-support studio at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return
    url = f"http://{args.host}:{server.server_port}{start_page}"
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
