"""Load the raw transactions CSV into DuckDB and split it by time.

Usage: python -m src.load ~/fraud-data/HI-Small_Trans.csv
"""
import sys
from pathlib import Path

import duckdb

DB_PATH = Path.home() / "fraud-data" / "transactions.duckdb"

# The CSV has two columns called "Account", so we give every column our own name.
COLUMNS = {
    "ts": "TIMESTAMP",
    "from_bank": "VARCHAR",
    "from_account": "VARCHAR",
    "to_bank": "VARCHAR",
    "to_account": "VARCHAR",
    "amount_received": "DECIMAL(24,6)",
    "receiving_currency": "VARCHAR",
    "amount_paid": "DECIMAL(24,6)",
    "payment_currency": "VARCHAR",
    "payment_format": "VARCHAR",
    "is_laundering": "TINYINT",
}


def load(csv_path: Path, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as db:
        db.execute("DROP TABLE IF EXISTS history")  # out of date once the data is reloaded
        db.execute(
            """
            CREATE OR REPLACE TABLE transactions AS
            WITH raw AS (
                SELECT * FROM read_csv(
                    ?, header = false, skip = 1, columns = ?,
                    timestampformat = '%Y/%m/%d %H:%M'
                )
            ),
            ordered AS (
                SELECT row_number() OVER (
                           ORDER BY ts, from_bank, from_account, to_bank, to_account,
                                    amount_paid, amount_received, payment_format
                       ) AS id,
                       * REPLACE (
                           -- The same account number can exist at two banks.
                           from_bank || '-' || from_account AS from_account,
                           to_bank || '-' || to_account AS to_account
                       )
                FROM raw
                WHERE ts < TIMESTAMP '2022-09-11'  -- later days are almost all laundering
            ),
            cuts AS (
                SELECT quantile_disc(ts, 0.6) AS train_end,
                       quantile_disc(ts, 0.8) AS val_end
                FROM ordered
            )
            -- Train on the past, tune on the next slice, test on the latest slice.
            SELECT ordered.*,
                   CASE WHEN ts < train_end THEN 'train'
                        WHEN ts < val_end THEN 'val'
                        ELSE 'test' END AS split
            FROM ordered, cuts
            ORDER BY id
            """,
            [str(csv_path), COLUMNS],
        )


def summary(db_path: Path) -> list[tuple]:
    with duckdb.connect(str(db_path), read_only=True) as db:
        return db.execute(
            """
            SELECT split, count(*), sum(is_laundering)::INT, min(ts), max(ts)
            FROM transactions GROUP BY split ORDER BY min(ts)
            """
        ).fetchall()


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    csv_path = Path(sys.argv[1]).expanduser()
    if not csv_path.is_file():
        sys.exit(f"File not found: {csv_path}")

    load(csv_path, DB_PATH)
    print(f"{'split':<6} {'rows':>10} {'laundering':>11}  period")
    for split, rows, laundering, start, end in summary(DB_PATH):
        print(f"{split:<6} {rows:>10,} {laundering:>11,}  {start:%d %b %H:%M} to {end:%d %b %H:%M}")
    print(f"\nSaved to {DB_PATH}")


if __name__ == "__main__":
    main()
