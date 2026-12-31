import duckdb
import pytest

from src.agent import ServiceError
from src.evaluate import choose_cases, likely_range, read_results, run, summarise


@pytest.fixture
def db():
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE transactions AS
            SELECT i AS id, TIMESTAMP '2022-09-07' + to_minutes(i::INT) AS ts, 'A' || i AS from_account,
                   'B' AS to_account, 100.0 AS amount_paid, 'Yen' AS payment_currency,
                   'ACH' AS payment_format, (i % 3 = 0)::TINYINT AS is_laundering, 'val' AS split
            FROM range(200) t(i)""")
        yield connection


@pytest.fixture
def cases(db, tmp_path):
    flagged = tmp_path / "flagged.csv"
    flagged.write_text("id,score\n" + "\n".join(f"{i},0.5" for i in range(200)))
    assert choose_cases(db, flagged) == choose_cases(db, flagged)  # same cases every time
    return choose_cases(db, flagged)


def test_cases_are_balanced_even_when_stopped_early(cases):
    assert len(cases) == 50 and len({c[0] for c in cases}) == 50
    assert sum(c[1] for c in cases) == 25
    assert sum(c[1] for c in cases[:10]) == 5


def reply(messages, usage):
    usage["model"] = "test-model"
    usage["tokens"] = usage.get("tokens", 0) + 10
    payment_id = int(messages[0]["parts"][0]["text"].split("'id': ")[1].split(",")[0])
    return {"parts": [{"functionCall": {"name": "submit_report", "args": {
        "verdict": "suspicious", "summary": "",
        "claims": [{"text": "Checked", "payment_ids": [payment_id]}]}}}]}


def test_stops_when_gemini_is_unavailable_then_carries_on(db, cases, tmp_path):
    path, calls = tmp_path / "results" / "agent.csv", []

    def limited(messages, usage):
        calls.append(1)
        if len(calls) == 4:
            raise ServiceError("limit reached")
        return reply(messages, usage)

    with pytest.raises(ServiceError):
        run(db, cases[:6], path, ask=limited)
    assert len(read_results(path)) == 3
    run(db, cases[:6], path, ask=reply)
    rows = read_results(path)
    assert [int(r["id"]) for r in rows] == [c[0] for c in cases[:6]]
    assert all(r["tokens"] == "10" and r["model"] == "test-model" for r in rows)
    assert summarise(rows)["right"] == 3  # always saying suspicious gets half right


def test_failed_cases_are_never_correct():
    rows = [{"is_laundering": "1", "verdict": "failed", "model_score": "0.9"},
            {"is_laundering": "0", "verdict": "failed", "model_score": "0.1"}]
    result = summarise(rows)
    assert result["right"] == 0 and result["score_right"] == 2


def test_likely_range():
    low, high = likely_range(25, 50)
    assert (round(low, 2), round(high, 2)) == (0.37, 0.63)
