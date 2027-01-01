"""Zero-dependency OpenAI-compatible LLM client with automatic tool-calling loop.

Works with OpenAI GPT, Google Gemini (OpenAI endpoint), DeepSeek, Qwen, Kimi,
OpenRouter, SiliconFlow, Ollama, vLLM, or any /chat/completions compatible server.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import urllib.error
import urllib.request
from typing import Any

from .agent_tools import OPENAI_TOOL_SCHEMAS, SYSTEM_PROMPT, SupportAgentSession

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "label": "OpenAI GPT",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "env_var": "OPENAI_API_KEY",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "env_var": "GEMINI_API_KEY",
    },
    "qwen": {
        "label": "通义千问 Qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "env_var": "DASHSCOPE_API_KEY",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openai/gpt-4o-mini",
        "env_var": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "label": "本地 Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
        "env_var": "",
    },
}


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.2
    timeout_sec: int = 120


def _post_chat_completions(cfg: LLMConfig, messages: list[dict[str, Any]]) -> dict[str, Any]:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": cfg.model,
        "messages": messages,
        "tools": OPENAI_TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": cfg.temperature,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key or 'ollama'}",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"LLM API HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM API connection error: {exc.reason}") from exc


class ConversationalSupportAgent:
    """Multi-turn LLM agent driving SupportAgentSession via standard tool calling."""

    def __init__(self, session: SupportAgentSession) -> None:
        self.session = session
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    def reset_conversation(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def chat(self, user_text: str, cfg: LLMConfig, max_tool_rounds: int = 6) -> dict[str, Any]:
        self.messages.append({"role": "user", "content": user_text})
        tool_events: list[dict[str, Any]] = []

        for _ in range(max_tool_rounds):
            resp = _post_chat_completions(cfg, self.messages)
            choices = resp.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty response from LLM: {resp}")
            msg = choices[0]["message"]
            tool_calls = msg.get("tool_calls") or []
            # Keep assistant message cleanly structured for next round
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self.messages.append(assistant_msg)

            if not tool_calls:
                return {
                    "reply": msg.get("content") or "",
                    "tool_events": tool_events,
                    "last_output": self.session.history[-1] if self.session.history else None,
                }

            for tc in tool_calls:
                fn = tc["function"]
                name = fn["name"]
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = self.session.dispatch(name, args, current=True)
                    ok = True
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                    ok = False

                tool_events.append({"name": name, "arguments": args, "ok": ok, "result": result})
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })

        return {
            "reply": "已达到单轮最大工具调用次数，请查看工具执行结果并继续指示。",
            "tool_events": tool_events,
            "last_output": self.session.history[-1] if self.session.history else None,
        }
