"""Choose which AI model runs the agent: Gemini, Claude, or a local model through Ollama.

Set AGENT_PROVIDER in .env to "gemini", "claude" or "ollama". The agent keeps its
conversation in Gemini's format, so the others translate it on the way out and back.
"""
import os
import time

import httpx

from src.agent import RULES, TOOLS, AgentError, ServiceError, ask_gemini, send

CLAUDE_URL = "https://api.anthropic.com/v1/messages"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MEMORY = 16384  # tokens the local model can hold at once


def _schema(value):
    """Claude and Ollama want lowercase type names: "string" rather than "STRING"."""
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


OLLAMA_TOOLS = [
    {"type": "function", "function": {"name": tool["name"], "description": tool["description"],
                                      "parameters": tool["input_schema"]}}
    for tool in CLAUDE_TOOLS
]


def _to_ollama(message: dict) -> list[dict]:
    if "ollama" in message:
        return [message["ollama"]]
    return [
        {"role": "tool", "tool_name": part["functionResponse"]["name"],
         "content": str(part["functionResponse"]["response"])}
        if "functionResponse" in part else {"role": "user", "content": part["text"]}
        for part in message["parts"]
    ]


def ask_ollama(messages: list, client: httpx.Client | None = None, wait=time.sleep,
               usage: dict | None = None) -> dict:
    """Ask a model running on this computer. Free, private, and nothing leaves the machine."""
    model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
    reply = send("Ollama", OLLAMA_URL, {}, {
        "model": model,
        "messages": [{"role": "system", "content": RULES},
                     *(item for message in messages for item in _to_ollama(message))],
        "tools": OLLAMA_TOOLS,
        "think": True,
        "stream": False,
        "options": {"num_ctx": OLLAMA_MEMORY, "num_predict": 4000, "temperature": 0, "seed": 42},
    }, client, wait, timeout=900, hint="Open the Ollama app and try again.")
    read, wrote = reply.get("prompt_eval_count", 0), reply.get("eval_count", 0)
    if usage is not None:
        usage["model"] = reply.get("model", model)
        usage["tokens"] = usage.get("tokens", 0) + read + wrote
    # Ollama silently drops the oldest text when memory is full, so stop instead.
    if read + wrote >= OLLAMA_MEMORY:
        raise AgentError("The case was too long for the local model's memory.")
    if reply.get("done_reason") == "length":
        raise AgentError("The local model's reply was cut off before it finished.")
    answer = reply["message"]
    parts = [{"functionCall": {"name": call["function"]["name"],
                               "args": call["function"].get("arguments") or {}}}
             for call in answer.get("tool_calls") or []]
    return {"role": "model", "parts": parts, "ollama": answer}


PROVIDERS = {"gemini": ask_gemini, "claude": ask_claude, "ollama": ask_ollama}


def ask_model(messages: list, **options) -> dict:
    name = os.getenv("AGENT_PROVIDER", "gemini").lower()
    if name not in PROVIDERS:
        raise ServiceError(f"AGENT_PROVIDER must be one of: {', '.join(PROVIDERS)}.")
    return PROVIDERS[name](messages, **options)
