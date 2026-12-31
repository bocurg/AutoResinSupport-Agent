"""Terminal conversational chat client for mini-support (GPT / Gemini / DeepSeek / Qwen / Ollama)."""
from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mini_support.agent_tools import SupportAgentSession
from mini_support.llm_client import ConversationalSupportAgent, LLMConfig, PROVIDER_PRESETS


def _resolve_api_key(explicit_key: str, provider: str, custom_base_url: str) -> str:
    if explicit_key:
        return explicit_key
    if custom_base_url:
        return os.environ.get("LLM_API_KEY", "")
    env_var = PROVIDER_PRESETS[provider].get("env_var", "")
    if env_var:
        return os.environ.get(env_var, "")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Terminal AI Chat for mini-support")
    ap.add_argument("--provider", choices=list(PROVIDER_PRESETS.keys()), default="deepseek")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--out-dir", default=str(_ROOT / "outputs"))
    args = ap.parse_args()

    preset = PROVIDER_PRESETS[args.provider]
    api_key = _resolve_api_key(args.api_key, args.provider, args.base_url)
    cfg = LLMConfig(
        base_url=args.base_url or preset["base_url"],
        api_key=api_key,
        model=args.model or preset["model"],
    )
    if not cfg.api_key and args.provider != "ollama":
        cfg.api_key = getpass.getpass(f"请输入 {preset['label']} API Key: ").strip()

    agent = ConversationalSupportAgent(SupportAgentSession(default_out_dir=args.out_dir))
    print(f"\n=== mini-support CLI Chat v0.7.5 ({preset['label']} / {cfg.model}) ===")
    print(f"输出目录: {agent.session.default_out_dir}")
    print("提示：联网对话会将对话内容与工具返回路径发往所选模型服务；输入 exit 退出。\n")

    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "q"):
            break
        try:
            res = agent.chat(text, cfg)
            for ev in res["tool_events"]:
                status = "OK" if ev["ok"] else "ERR"
                print(f"  [工具 {ev['name']}: {status}]")
            print(f"\nAI> {res['reply']}\n")
        except Exception as exc:
            print(f"\n[错误] {exc}\n")


if __name__ == "__main__":
    main()
