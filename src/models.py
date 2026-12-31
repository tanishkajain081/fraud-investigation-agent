"""Choose which AI model runs the agent: Gemini or Claude.

Set AGENT_PROVIDER in .env to "gemini" or "claude". The agent keeps its conversation in
Gemini's format, so ask_claude translates it on the way out and back.
"""
import os
import time

import httpx

from src.agent import RULES, TOOLS, AgentError, ServiceError, ask_gemini, send

CLAUDE_URL = "https://api.anthropic.com/v1/messages"


def _schema(value):
    """Claude wants lowercase type names: "string" rather than "STRING"."""
    if isinstance(value, dict):
        return {key: item.lower() if key == "type" and isinstance(item, str) else _schema(item)
                for key, item in value.items()}
    return [_schema(item) for item in value] if isinstance(value, list) else value


CLAUDE_TOOLS = [
    {"name": tool["name"], "description": tool["description"],
     "input_schema": _schema(tool.get("parameters", {"type": "OBJECT", "properties": {}}))}
    for tool in TOOLS
]


def _to_claude(message: dict) -> dict:
    if "claude" in message:
        # Claude's own message goes back unchanged, including its thinking.
        return {"role": "assistant", "content": message["claude"]}
    content = []
    for part in message["parts"]:
        if "functionResponse" in part:
            result = part["functionResponse"]
            content.append({"type": "tool_result", "tool_use_id": result["id"],
                            "content": str(result["response"])})
        else:
            content.append({"type": "text", "text": part["text"]})
    return {"role": "user", "content": content}


def ask_claude(messages: list, client: httpx.Client | None = None, wait=time.sleep,
               usage: dict | None = None) -> dict:
    """Send the conversation and return Claude's next message. Records tokens and model used."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise ServiceError("ANTHROPIC_API_KEY is missing. Add it to your .env file.")
    model = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
    reply = send("Claude", CLAUDE_URL, {"x-api-key": key, "anthropic-version": "2023-06-01"}, {
        "model": model,
        "max_tokens": 8000,
        "system": RULES,
        "messages": [_to_claude(message) for message in messages],
        "tools": CLAUDE_TOOLS,
    }, client, wait)
    if usage is not None:
        counts = reply.get("usage", {})
        usage["model"] = reply.get("model", model)
        usage["tokens"] = (usage.get("tokens", 0) + counts.get("input_tokens", 0)
                           + counts.get("output_tokens", 0))
    content = reply.get("content")
    if not content:
        raise AgentError("Claude sent an empty reply.")
    if reply.get("stop_reason") == "max_tokens":
        raise AgentError("Claude's reply was cut off before it finished.")
    parts = [{"functionCall": {"name": block["name"], "args": block["input"], "id": block["id"]}}
             for block in content if block["type"] == "tool_use"]
    return {"role": "model", "parts": parts, "claude": content}


PROVIDERS = {"gemini": ask_gemini, "claude": ask_claude}


def ask_model(messages: list, **options) -> dict:
    name = os.getenv("AGENT_PROVIDER", "gemini").lower()
    if name not in PROVIDERS:
        raise ServiceError(f"AGENT_PROVIDER must be one of: {', '.join(PROVIDERS)}.")
    return PROVIDERS[name](messages, **options)
