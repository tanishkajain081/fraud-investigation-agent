import duckdb
import pytest

from src.load import load, summary

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering")


@pytest.fixture
def db_path(tmp_path):
    # 100 payments, one per minute, written newest first to prove that load() sorts them.
    rows = [
        f"2022/09/01 {m // 60:02d}:{m % 60:02d},010,A{m % 7},020,A{m % 5},10.50,US Dollar,"
        f"10.50,US Dollar,ACH,{int(m % 10 == 0)}"
        for m in reversed(range(100))
    ]
    csv_path = tmp_path / "transactions.csv"
    csv_path.write_text("\n".join([HEADER, *rows]))
    path = tmp_path / "test.duckdb"
    load(csv_path, path)
    return path


def test_no_rows_are_lost(db_path):
    assert sum(rows for _, rows, *_ in summary(db_path)) == 100


def test_splits_never_overlap_in_time(db_path):
    train, val, test = summary(db_path)
    assert [train[0], val[0], test[0]] == ["train", "val", "test"]
    assert train[4] < val[3] and val[4] < test[3]


def test_split_sizes_are_about_60_20_20(db_path):
    sizes = [rows for _, rows, *_ in summary(db_path)]
    assert sizes == pytest.approx([60, 20, 20], abs=1)


def test_same_account_number_at_two_banks_stays_separate(db_path):
    with duckdb.connect(str(db_path), read_only=True) as db:
        shared = db.execute(
            "SELECT count(*) FROM transactions a JOIN transactions b ON a.from_account = b.to_account"
        ).fetchone()[0]
        bank = db.execute("SELECT DISTINCT from_bank FROM transactions").fetchall()
    assert shared == 0
    assert bank == [("010",)]  # leading zeros are kept


def test_very_large_yen_payment_is_kept_exactly(tmp_path):
    # Real row from the dataset: over 1 trillion yen in one payment.
    csv_path = tmp_path / "large.csv"
    csv_path.write_text(
        f"{HEADER}\n2022/09/06 17:49,019925,803D95360,0210185,803DA4620,"
        "1046302363293.48,Yen,1046302363293.48,Yen,ACH,0\n"
    )
    path = tmp_path / "large.duckdb"
    load(csv_path, path)
    with duckdb.connect(str(path), read_only=True) as db:
        amount = db.execute("SELECT amount_paid FROM transactions").fetchone()[0]
    assert str(amount) == "1046302363293.480000"
