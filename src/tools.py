"""The look-ups an investigator can use on one flagged payment.

Every tool reads the same restricted view: only payments made BEFORE the flagged one
(plus the flagged payment itself), and never the is_laundering answer.
"""
from datetime import datetime
from decimal import Decimal

import duckdb

ROWS = 8  # payments shown per list, to keep results short
SHOWN = ("id, strftime(ts, '%Y-%m-%d %H:%M') AS time, from_account, to_account, "
         "amount_paid AS amount, payment_currency AS currency, payment_format AS format")


class Case:
    """One flagged payment and the tools for investigating it."""

    def __init__(self, db: duckdb.DuckDBPyConnection, payment_id: int):
        self.db = db
        found = db.execute("SELECT ts FROM transactions WHERE id = ?", [payment_id]).fetchone()
        if found is None:
            raise ValueError(f"Payment {payment_id} does not exist.")
        self.payment_id, self.ts = int(payment_id), found[0]
        # Both values come from our own database, so they are safe to place in the view.
        db.execute(f"""
            CREATE OR REPLACE TEMP VIEW visible AS
            SELECT * EXCLUDE (is_laundering, split) FROM transactions
            WHERE ts < TIMESTAMP '{self.ts}' OR id = {self.payment_id}
        """)
        db.execute(f"CREATE OR REPLACE TEMP VIEW past AS "
                   f"SELECT * FROM visible WHERE id <> {self.payment_id}")
        self.payment = self._rows(f"SELECT {SHOWN} FROM visible WHERE id = ?", [payment_id])[0]

    def _rows(self, sql: str, values: list | None = None) -> list[dict]:
        result = self.db.execute(sql, values or [])
        names = [column[0] for column in result.description]
        return [{name: _plain(value) for name, value in zip(names, row)}
                for row in result.fetchall()]

    def pair_history(self, sender: str, receiver: str) -> dict:
        """Earlier payments between two accounts, in both directions."""
        def one_way(a, b):
            count = self._rows("SELECT count(*) AS n FROM past "
                               "WHERE from_account = ? AND to_account = ?", [a, b])[0]["n"]
            latest = self._rows(f"SELECT {SHOWN} FROM past WHERE from_account = ? "
                                f"AND to_account = ? ORDER BY ts DESC, id DESC LIMIT {ROWS}", [a, b])
            return {"count": count, "latest": latest}
        return {"sender_to_receiver": one_way(sender, receiver),
                "receiver_to_sender": one_way(receiver, sender)}

    def account_profile(self, account: str) -> dict:
        """What is normal for an account: how many payments, and typical and largest amounts."""
        def side(column):
            return self._rows(f"""
                SELECT payment_currency AS currency, count(*) AS payments,
                       median(amount_paid::DOUBLE) AS typical_amount,
                       max(amount_paid) AS largest_amount,
                       arg_max(id, amount_paid) AS largest_payment_id
                FROM past WHERE {column} = ? AND from_account <> to_account
                GROUP BY 1 ORDER BY payments DESC LIMIT {ROWS}""", [account])
        return {"sent": side("from_account"), "received": side("to_account")}

    def recent_activity(self, account: str, hours: int = 48) -> dict:
        """The latest money in and out of an account."""
        hours = max(1, min(int(hours), 240))
        def side(column):
            return self._rows(f"""
                SELECT {SHOWN} FROM past WHERE {column} = ? AND from_account <> to_account
                AND ts >= ?::TIMESTAMP - to_hours(?) ORDER BY ts DESC, id DESC LIMIT {ROWS}""",
                [account, self.ts, hours])
        return {"hours": hours, "money_in": side("to_account"), "money_out": side("from_account")}

    def connections(self, account: str) -> dict:
        """How many different accounts this one pays, and is paid by."""
        def side(mine, other):
            return self._rows(f"""
                SELECT count(DISTINCT {other}) AS accounts, count(*) AS payments
                FROM past WHERE {mine} = ? AND from_account <> to_account""", [account])[0]
        return {"pays": side("from_account", "to_account"),
                "paid_by": side("to_account", "from_account")}

    def find_circle(self) -> dict:
        """Earlier payments that carried money from the receiver back to the sender."""
        start, end = self.payment["to_account"], self.payment["from_account"]
        if start == end:
            return {"circles": [], "note": "The sender and receiver are the same account."}
        paths = self.db.execute("""
            WITH p AS (SELECT id, ts, from_account AS a, to_account AS b FROM past
                       WHERE from_account <> to_account),
            first AS (SELECT * FROM p WHERE a = $start),
            last AS (SELECT * FROM p WHERE b = $end)
            SELECT [id] AS ids, ts AS finished FROM first WHERE b = $end
            UNION ALL
            SELECT [f.id, l.id], l.ts FROM first f JOIN last l ON f.b = l.a AND f.ts <= l.ts
            UNION ALL
            SELECT [f.id, m.id, l.id], l.ts
            FROM first f JOIN p m ON f.b = m.a AND f.ts <= m.ts
                         JOIN last l ON m.b = l.a AND m.ts <= l.ts
            WHERE m.b <> $start AND f.b <> $end
            ORDER BY len(ids), finished DESC, ids LIMIT 3
        """, {"start": start, "end": end}).fetchall()
        circles = [[self._rows(f"SELECT {SHOWN} FROM past WHERE id = ?", [i])[0] for i in ids]
                   for ids, _ in paths]
        return {"circles": circles}


def _plain(value):
    """Make a database value safe for JSON."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value
