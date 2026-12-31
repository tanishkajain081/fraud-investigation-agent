import duckdb
import pytest

from src.features import FEATURES, load_split
from src.history import build
from src.train import best_threshold, evaluate


@pytest.fixture
def db():
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE transactions AS SELECT * FROM (VALUES
                (1, TIMESTAMP '2022-09-01 09:00', '1', '1-A', '1', '1-B', 100, 'Yen', 'ACH', 0, 'train'),
                (2, TIMESTAMP '2022-09-01 10:00', '1', '1-A', '2', '2-C', 100, 'Yen', 'Cash', 1, 'train'),
                (3, TIMESTAMP '2022-09-07 11:00', '1', '1-A', '1', '1-A', 100, 'Yen', 'ACH', 0, 'val'),
                (4, TIMESTAMP '2022-09-07 12:00', '1', '1-A', '2', '2-C', 999999, 'Yen', 'Barter', 1, 'val')
            ) AS t(id, ts, from_bank, from_account, to_bank, to_account, amount_paid,
                   payment_currency, payment_format, is_laundering, split)
        """)
        build(connection)
        yield connection


def test_the_answer_and_the_date_are_not_features():
    assert not {"is_laundering", "ts", "id", "split"} & set(FEATURES)


def test_typical_amount_comes_from_train_only(db):
    features, _ = load_split(db, "val")
    # Train's typical amount is 100, so val's huge payment must not shift it.
    assert features["amount_vs_typical"][0] == pytest.approx(0)
    assert features["amount_vs_typical"][1] > 5


def test_same_bank_and_same_account(db):
    features, answers = load_split(db, "val")
    assert features["same_bank"].tolist() == [1, 0]
    assert features["same_account"].tolist() == [1, 0]
    assert answers.tolist() == [0, 1]


def test_unseen_category_becomes_missing(db):
    features, _ = load_split(db, "val")
    assert features["payment_format"].isna().tolist() == [False, True]


def test_blank_category_is_allowed(db):
    db.execute("UPDATE transactions SET payment_format = NULL WHERE id = 1")
    features, _ = load_split(db, "train")
    assert features["payment_format"].isna().tolist() == [True, False]


def test_precision_and_recall():
    # The mall example: 10 thieves, 20 people stopped, 5 of them thieves.
    answers = [1] * 10 + [0] * 90
    flagged = [1] * 5 + [0] * 5 + [1] * 15 + [0] * 75
    result = evaluate(answers, flagged)
    assert (result["precision"], result["recall"]) == (0.25, 0.5)


def test_flagging_nothing_scores_zero():
    assert evaluate([1, 0], [0, 0])["f1"] == 0


def test_threshold_separates_a_perfect_model():
    assert best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.8)
