"""Turn payments into the numbers and categories the model learns from."""
import duckdb
import pandas as pd

CATEGORIES = ["payment_format", "payment_currency"]
NUMBERS = ["hour", "amount_vs_typical", "same_bank", "same_account"]
HISTORY = ["sender_sent", "sender_received", "sender_paid_to", "receiver_sent",
           "receiver_received", "receiver_paid_by", "pair_payments", "paid_back"]
FEATURES = CATEGORIES + NUMBERS + HISTORY

# The date is left out on purpose: the model should learn behaviour, not the calendar.
SQL = """
WITH typical AS (
    -- 1,000 yen and 1,000 dollars are very different, so each amount is compared
    -- with the typical amount in its own currency. Train rows only: using val or
    -- test here would leak the future.
    SELECT payment_currency, median(ln(1 + amount_paid::DOUBLE)) AS typical_amount
    FROM transactions WHERE split = 'train'
    GROUP BY payment_currency
)
SELECT t.id,
       t.payment_format,
       t.payment_currency,
       hour(t.ts)                                        AS hour,
       ln(1 + t.amount_paid::DOUBLE) - typical_amount    AS amount_vs_typical,
       (t.from_bank = t.to_bank)::TINYINT                AS same_bank,
       (t.from_account = t.to_account)::TINYINT          AS same_account,
       h.* EXCLUDE (id),
       t.is_laundering
FROM transactions t
JOIN history h ON h.id = t.id
LEFT JOIN typical USING (payment_currency)
WHERE t.split = ?
ORDER BY t.id
"""


def load_split(db: duckdb.DuckDBPyConnection, split: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return the features and the answers for one split."""
    data = db.execute(SQL, [split]).df()
    for column in CATEGORIES:
        known = db.execute(
            f"SELECT DISTINCT {column} FROM transactions "
            f"WHERE split = 'train' AND {column} IS NOT NULL ORDER BY 1"
        ).df()[column]
        # The same category list for every split. Values never seen in train become missing.
        data[column] = pd.Categorical(
            data[column].where(data[column].isin(known)), categories=known
        )
    # Rows are labelled by payment id, so a score can be traced back to its payment.
    data = data.set_index("id")
    return data[FEATURES], data["is_laundering"]
