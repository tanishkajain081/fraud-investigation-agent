import random
from datetime import datetime, timedelta

import duckdb

from src.history import build

START = datetime(2022, 9, 1)


def history(payments):
    """Build history for (minute, sender, receiver) payments. Returns {id: row}."""
    with duckdb.connect() as db:
        db.execute("CREATE TABLE transactions "
                   "(id BIGINT, ts TIMESTAMP, from_account VARCHAR, to_account VARCHAR)")
        db.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?)", [
            (i, START + timedelta(minutes=minute), sender, receiver)
            for i, (minute, sender, receiver) in enumerate(payments)
        ])
        build(db)
        result = db.execute("SELECT * FROM history ORDER BY id")
        names = [column[0] for column in result.description]
        return {row[0]: dict(zip(names, row)) for row in result.fetchall()}


def test_circle_example():
    rows = history([(0, "A", "B"), (10, "B", "C"), (20, "C", "A")])
    assert rows[0]["sender_sent"] == 0         # nothing had happened yet
    assert rows[1]["sender_received"] == 1     # B had just been paid by A
    assert rows[2]["sender_received"] == 1     # C had just been paid by B
    assert rows[2]["receiver_sent"] == 1       # A had sent money out earlier


def test_money_sent_straight_back():
    rows = history([(0, "A", "B"), (10, "B", "A")])
    assert [rows[i]["paid_back"] for i in (0, 1)] == [0, 1]


def test_same_minute_is_not_the_past():
    rows = history([(5, "A", "B"), (5, "A", "C")])
    assert [rows[i]["sender_sent"] for i in (0, 1)] == [0, 0]


def test_older_than_two_days_is_forgotten():
    rows = history([(0, "A", "B"), (3 * 24 * 60, "A", "C")])
    assert rows[1]["sender_sent"] == 0


def test_future_payments_change_nothing():
    past = [(0, "A", "B"), (10, "B", "C"), (20, "A", "C")]
    future = [(30, "C", "A"), (40, "B", "A"), (50, "A", "B")]
    before, after = history(past), history(past + future)
    assert all(before[i] == after[i] for i in before)


def test_matches_a_slow_but_simple_version():
    rng = random.Random(1)
    payments = [(rng.randrange(6000), rng.choice("ABCDE"), rng.choice("ABCDE"))
                for _ in range(400)]
    rows = history(payments)
    for i, (now, sender, receiver) in enumerate(payments):
        past = [(s, r) for minute, s, r in payments
                if now - 2 * 24 * 60 <= minute <= now - 1 and s != r]
        assert rows[i] == {
            "id": i,
            "sender_sent": sum(s == sender for s, _ in past),
            "sender_received": sum(r == sender for _, r in past),
            "sender_paid_to": len({r for s, r in past if s == sender}),
            "receiver_sent": sum(s == receiver for s, _ in past),
            "receiver_received": sum(r == receiver for _, r in past),
            "receiver_paid_by": len({s for s, r in past if r == receiver}),
            "pair_payments": past.count((sender, receiver)),
            "paid_back": 0 if sender == receiver else past.count((receiver, sender)),
        }
