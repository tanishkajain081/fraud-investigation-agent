import json

import duckdb
import httpx
import pytest

from src.agent import AgentError, ServiceError, ask_gemini, investigate
from src.check import problems
from src.tools import Case


@pytest.fixture
def case():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE transactions AS SELECT * FROM (VALUES
                (1, TIMESTAMP '2022-09-01 09:00', '1-A', '1-B', 500.00, 0),
                (2, TIMESTAMP '2022-09-01 10:00', '1-B', '1-C', 490.50, 1),
                (3, TIMESTAMP '2022-09-01 11:00', '1-C', '1-A', 480.25, 1),
                (4, TIMESTAMP '2022-09-01 11:00', '1-C', '1-D', 77777.00, 1),
                (5, TIMESTAMP '2022-09-01 12:00', '1-C', '1-B', 88888.00, 1)
            ) AS t(id, ts, from_account, to_account, amount_paid, is_laundering)""")
        db.execute("ALTER TABLE transactions ADD COLUMN payment_currency VARCHAR DEFAULT 'Yen'")
        db.execute("ALTER TABLE transactions ADD COLUMN payment_format VARCHAR DEFAULT 'ACH'")
        db.execute("ALTER TABLE transactions ADD COLUMN split VARCHAR DEFAULT 'val'")
        yield Case(db, 3)  # C pays A, which closes the circle A -> B -> C -> A


def everything(case):
    return [case.payment, case.find_circle()] + [
        result for account in ("1-A", "1-B", "1-C", "1-D")
        for result in (case.account_profile(account), case.recent_activity(account),
                       case.connections(account), case.pair_history(account, "1-B"))]


def test_tools_never_show_the_answer_or_the_future(case):
    text = json.dumps(everything(case))
    assert "is_laundering" not in text and "split" not in text
    assert "88888" not in text   # one hour later
    assert "77777" not in text   # same minute, so not known yet


def test_finds_the_full_circle(case):
    circles = case.find_circle()["circles"]
    assert [[p["id"] for p in circle] for circle in circles] == [[1, 2]]


def test_pair_history_and_recent_activity(case):
    history = case.pair_history("1-A", "1-B")
    assert history["sender_to_receiver"]["count"] == 1
    assert history["receiver_to_sender"]["count"] == 0
    assert [p["id"] for p in case.recent_activity("1-C")["money_in"]] == [2]


def test_unknown_payment(case):
    with pytest.raises(ValueError):
        Case(case.db, 999)


def report(text="C received 490.5 from B", ids=(2,), verdict="suspicious"):
    return {"verdict": verdict, "summary": "s", "claims": [{"text": text, "payment_ids": list(ids)}]}


def test_check_accepts_real_evidence(case):
    assert problems(report(), everything(case)) == []
    assert problems(report("1-C received 490.50 at 10:00 on 2022-09-01"), everything(case)) == []


@pytest.mark.parametrize("bad", [
    report(ids=[999]),                      # payment that doesn't exist
    report(ids=[5]),                        # real, but in the future
    report(ids=[]),                         # no evidence
    report("C received 50,000 from B"),     # invented amount
    report(verdict="guilty"),
    {"verdict": "suspicious", "claims": []},
    {"verdict": "suspicious", "claims": ["C is bad"]},
])
def test_check_rejects_bad_reports(case, bad):
    assert problems(bad, everything(case))


def call(name, **inputs):
    return {"role": "model", "parts": [{"functionCall": {"name": name, "args": inputs}}]}


def test_agent_must_fix_a_rejected_report(case):
    replies = iter([call("recent_activity", account="1-C"),
                    call("submit_report", **report("C received 50,000 from B")),
                    call("submit_report", **report())])
    logs = []
    result = investigate(case, ask=lambda messages: next(replies), log=logs.append)
    assert result["verdict"] == "suspicious" and result["tools_used"] == ["recent_activity"]
    assert any("rejected" in line for line in logs)


def test_agent_survives_bad_tool_calls(case):
    replies = iter([call("delete_everything"), call("connections", wrong="x"),
                    call("submit_report", **report("Payment of 480.25", ids=[3]))])
    result = investigate(case, ask=lambda messages: next(replies), log=lambda line: None)
    assert result["tools_used"] == []


def test_agent_gives_up_instead_of_guessing(case):
    with pytest.raises(AgentError):
        investigate(case, ask=lambda m: call("submit_report", **report(ids=[999])), log=lambda l: None)


def test_gemini_request_and_retry(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    message = call("find_circle")
    replies = iter([httpx.Response(429), httpx.Response(200, json={"candidates": [{"content": message}]})])
    sent = []

    def answer(request):
        sent.append(request)
        return next(replies)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    assert ask_gemini([{"role": "user", "parts": []}], client, wait=lambda s: None) == message
    assert len(sent) == 2 and "test-key" not in str(sent[0].url)


def test_gemini_error_is_reported(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": {"message": "bad key"}})))
    with pytest.raises(AgentError, match="bad key"):
        ask_gemini([], client)


def test_empty_reply_is_not_treated_as_an_outage(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"candidates": [{"finishReason": "OTHER"}]})))
    with pytest.raises(AgentError) as caught:
        ask_gemini([], client)
    assert not isinstance(caught.value, ServiceError)
