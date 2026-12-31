import json

import httpx
import pytest

from src.agent import ServiceError, investigate
from src.models import CLAUDE_TOOLS, ask_claude, ask_model

PAYMENT = {"id": 7, "from_account": "1-A", "to_account": "1-B", "amount": 500.0}


class FakeCase:
    payment = PAYMENT

    def connections(self, account):
        return {"pays": {"accounts": 3, "payments": 4}}


def claude_reply(*blocks, stop="tool_use"):
    return httpx.Response(200, json={"content": list(blocks), "stop_reason": stop,
                                     "model": "claude-test",
                                     "usage": {"input_tokens": 100, "output_tokens": 20}})


def test_full_investigation_with_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    thinking = {"type": "thinking", "thinking": "", "signature": "abc"}
    replies = iter([
        claude_reply({"type": "text", "text": "Let me think."}, stop="end_turn"),  # no tool used
        claude_reply(thinking, {"type": "tool_use", "id": "t1", "name": "connections",
                                "input": {"account": "1-A"}}),
        claude_reply({"type": "tool_use", "id": "t2", "name": "submit_report", "input": {
            "verdict": "looks_normal", "summary": "Fine.",
            "claims": [{"text": "Payment of 500", "payment_ids": [7]}]}}),
    ])
    sent, usage = [], {}

    def answer(request):
        sent.append(json.loads(request.content))
        return next(replies)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    report = investigate(FakeCase(), log=lambda line: None,
                         ask=lambda messages: ask_claude(messages, client, usage=usage))

    assert report["verdict"] == "looks_normal" and report["tools_used"] == ["connections"]
    assert usage == {"model": "claude-test", "tokens": 360}
    last = sent[-1]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "user", "assistant", "user"]
    assert last[3]["content"][0] == thinking                       # thinking returned unchanged
    assert last[4]["content"][0]["tool_use_id"] == "t1"
    assert "temperature" not in sent[0]                            # Claude would reject it


def test_tool_descriptions_are_in_claudes_format():
    text = json.dumps(CLAUDE_TOOLS)
    assert "STRING" not in text and "OBJECT" not in text
    assert all(tool["input_schema"]["type"] == "object" for tool in CLAUDE_TOOLS)


def test_missing_key_and_unknown_provider(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_PROVIDER", "claude")
    with pytest.raises(ServiceError, match="ANTHROPIC_API_KEY"):
        ask_model([])
    monkeypatch.setenv("AGENT_PROVIDER", "other")
    with pytest.raises(ServiceError, match="gemini, claude"):
        ask_model([])
