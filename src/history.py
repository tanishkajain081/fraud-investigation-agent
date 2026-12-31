"""Work out what each account had been doing BEFORE each payment.

Usage: python -m src.history

Everything looks back over the previous two days only:
- never at the same minute or later, because the bank couldn't know that yet
- never further back, because a count that keeps growing would give away the date
"""
import time

import duckdb

from src.load import DB_PATH

WINDOW = "RANGE BETWEEN INTERVAL 2 DAY PRECEDING AND INTERVAL 1 MINUTE PRECEDING"

ACCOUNT_SQL = f"""
CREATE OR REPLACE TEMP TABLE account_history AS
WITH events AS (
    -- Each payment is two events: money out of one account, money into another.
    SELECT id, ts, 'out' AS side, from_account AS account, to_account AS other
    FROM transactions
    UNION ALL
    SELECT id, ts, 'in', to_account, from_account FROM transactions
)
SELECT id, side,
       count(*) FILTER (WHERE side = 'out' AND account <> other) OVER past            AS sent,
       count(*) FILTER (WHERE side = 'in' AND account <> other) OVER past             AS received,
       count(DISTINCT other) FILTER (WHERE side = 'out' AND account <> other) OVER past AS paid_to,
       count(DISTINCT other) FILTER (WHERE side = 'in' AND account <> other) OVER past  AS paid_by
FROM events
WINDOW past AS (PARTITION BY account ORDER BY ts {WINDOW})
"""

PAIR_SQL = f"""
CREATE OR REPLACE TEMP TABLE pair_history AS
SELECT id,
       -- Payments between the same two accounts, split by direction.
       CASE WHEN from_account < to_account THEN up ELSE down END AS same_direction,
       CASE WHEN from_account < to_account THEN down ELSE up END AS paid_back
FROM (
    SELECT id, from_account, to_account,
           count(*) FILTER (WHERE from_account < to_account) OVER past AS up,
           count(*) FILTER (WHERE from_account > to_account) OVER past AS down
    FROM transactions
    WHERE from_account <> to_account
    WINDOW past AS (
        PARTITION BY least(from_account, to_account), greatest(from_account, to_account)
        ORDER BY ts {WINDOW}
    )
)
"""

COMBINE_SQL = """
CREATE OR REPLACE TABLE history AS
SELECT t.id,
       s.sent     AS sender_sent,        -- payments the sender made
       s.received AS sender_received,    -- payments the sender got
       s.paid_to  AS sender_paid_to,     -- different accounts the sender paid (fan-out)
       r.sent     AS receiver_sent,
       r.received AS receiver_received,
       r.paid_by  AS receiver_paid_by,   -- different accounts that paid the receiver (fan-in)
       coalesce(p.same_direction, 0) AS pair_payments,  -- sender paid this receiver before
       coalesce(p.paid_back, 0)      AS paid_back       -- receiver paid this sender before
FROM transactions t
JOIN account_history s ON s.id = t.id AND s.side = 'out'
JOIN account_history r ON r.id = t.id AND r.side = 'in'
LEFT JOIN pair_history p ON p.id = t.id
ORDER BY t.id
"""


def build(db: duckdb.DuckDBPyConnection) -> None:
    for sql in (ACCOUNT_SQL, PAIR_SQL, COMBINE_SQL):
        db.execute(sql)


def main() -> None:
    if not DB_PATH.is_file():
        raise SystemExit("No database yet. Run python -m src.load first.")
    print("Building account history. This can take a few minutes...")
    start = time.time()
    with duckdb.connect(str(DB_PATH)) as db:
        build(db)
        rows = db.execute("SELECT count(*) FROM history").fetchone()[0]
    print(f"Done: {rows:,} payments in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
