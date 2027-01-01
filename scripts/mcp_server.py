"""Zero-dependency MCP (Model Context Protocol) stdio server for mini-support.

Compatible with Cursor, Windsurf, Cline, Gemini CLI, Antigravity, OpenAI Codex,
and any MCP-compliant AI client.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

# Ensure src/ is importable even when launched directly without editable install.
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mini_support import __version__
from mini_support.agent_tools import OPENAI_TOOL_SCHEMAS, SupportAgentSession


def _mcp_tools() -> list[dict[str, Any]]:
    tools = []
    for item in OPENAI_TOOL_SCHEMAS:
        fn = item["function"]
        tools.append({
            "name": fn["name"],
            "description": fn["description"],
            "inputSchema": fn["parameters"],
        })
    return tools


def _write_msg(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    out_dir = os.environ.get("MINI_SUPPORT_OUT_DIR") or str(_ROOT / "outputs")
    session = SupportAgentSession(default_out_dir=out_dir)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and expect no reply.
        if req_id is None and method.startswith("notifications/"):
            continue

        if method == "initialize":
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mini-support", "version": __version__},
                },
            })
        elif method == "tools/list":
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": _mcp_tools()},
            })
        elif method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                res = session.dispatch(name, args, current=True)
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                })
            except Exception as exc:
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                        "isError": True,
                    },
                })
        elif method == "ping":
            _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
        else:
            _write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
