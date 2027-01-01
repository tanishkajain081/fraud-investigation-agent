import json

import httpx
import pytest

from src.agent import AgentError, ServiceError, investigate
from src.models import CLAUDE_TOOLS, OLLAMA_MEMORY, ask_claude, ask_model, ask_ollama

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
    with pytest.raises(ServiceError, match="gemini, claude, ollama"):
        ask_model([])


def ollama_reply(*calls, **extra):
    message = {"role": "assistant", "content": "", "thinking": "Hmm.",
               "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]}
    return httpx.Response(200, json={"model": "local-test", "message": message,
                                     "done_reason": "stop", "prompt_eval_count": 100,
                                     "eval_count": 20, **extra})


def test_full_investigation_with_a_local_model():
    replies = iter([
        ollama_reply(),  # used no tool, so the agent must remind it
        ollama_reply(("connections", {"account": "1-A"})),
        ollama_reply(("submit_report", {"verdict": "looks_normal", "summary": "Fine.",
                                        "claims": [{"text": "Fine", "payment_ids": [7]}]})),
    ])
    sent, usage = [], {}

    def answer(request):
        sent.append(json.loads(request.content))
        return next(replies)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    report = investigate(FakeCase(), log=lambda line: None,
                         ask=lambda messages: ask_ollama(messages, client, usage=usage))
    assert report["tools_used"] == ["connections"]
    assert usage == {"model": "local-test", "tokens": 360}
    last = sent[-1]["messages"]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user", "assistant", "tool"]
    assert last[-1]["tool_name"] == "connections" and "'accounts': 3" in last[-1]["content"]


@pytest.mark.parametrize("extra", [{"done_reason": "length"}, {"prompt_eval_count": OLLAMA_MEMORY}])
def test_cut_off_local_replies_count_as_failures(extra):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: ollama_reply(**extra)))
    with pytest.raises(AgentError) as caught:
        ask_ollama([{"role": "user", "parts": [{"text": "hi"}]}], client)
    assert not isinstance(caught.value, ServiceError)


def test_ollama_problems_are_explained():
    def closed(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ServiceError, match="Open the Ollama app"):
        ask_ollama([], httpx.Client(transport=httpx.MockTransport(closed)))
    missing = httpx.MockTransport(lambda r: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(ServiceError, match="model not found"):
        ask_ollama([], httpx.Client(transport=missing))
