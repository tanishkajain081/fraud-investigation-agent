"""Train an XGBoost model and compare it with two simple baselines.

Usage: python -m src.train NAME    (NAME labels this experiment, e.g. baseline)

Scores come from the validation split. The test split stays untouched until the
end of the project, so our choices can't be tuned to it.
"""
import csv
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

from src.features import FEATURES, load_split
from src.load import DB_PATH

RESULTS_PATH = Path("results/experiments.csv")
FLAGGED_PATH = DB_PATH.parent / "flagged.csv"  # what the agent will investigate


def best_threshold(answers, scores) -> float:
    """Pick the cut-off with the best balance of precision and recall (F1)."""
    precision, recall, thresholds = precision_recall_curve(answers, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(answers, flagged) -> dict:
    answers, flagged = np.asarray(answers, bool), np.asarray(flagged, bool)
    caught = int((answers & flagged).sum())
    precision = caught / flagged.sum() if flagged.any() else 0.0
    recall = caught / answers.sum() if answers.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if caught else 0.0
    return {"flagged": int(flagged.sum()), "caught": caught,
            "precision": precision, "recall": recall, "f1": f1}


def train(x_train, y_train, x_val, y_val) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=6,
        eval_metric="aucpr",
        early_stopping_rounds=30,   # stop when validation stops improving
        enable_categorical=True,
        random_state=42,
    )
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return model


def show(name: str, result: dict) -> None:
    print(f"{name:<18} {result['flagged']:>9,} {result['caught']:>7,} "
          f"{result['precision']:>10.2%} {result['recall']:>8.2%} {result['f1']:>8.4f}")


def save(name: str, pr_auc: float, result: dict) -> None:
    """Add this experiment to the results file, replacing an earlier run of the same name."""
    header = ["name", "features", "val_pr_auc", "precision", "recall", "f1"]
    rows = []
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open(newline="") as file:
            rows = [row for row in csv.reader(file)][1:]
    rows = [row for row in rows if row[0] != name]
    rows.append([name, " ".join(FEATURES), f"{pr_auc:.4f}",
                 *(f"{result[key]:.4f}" for key in ("precision", "recall", "f1"))])
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    with RESULTS_PATH.open("w", newline="") as file:
        csv.writer(file).writerows([header, *rows])


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if not DB_PATH.is_file():
        sys.exit("No database yet. Run python -m src.load first.")

    name = sys.argv[1]
    print("Loading features...")
    with duckdb.connect(str(DB_PATH), read_only=True) as db:
        if not db.execute("SELECT 1 FROM duckdb_tables() WHERE table_name = 'history'").fetchone():
            sys.exit("No account history yet. Run python -m src.history first.")
        x_train, y_train = load_split(db, "train")
        x_val, y_val = load_split(db, "val")

    print("Training...")
    model = train(x_train, y_train, x_val, y_val)
    scores = model.predict_proba(x_val)[:, 1]
    pr_auc = average_precision_score(y_val, scores)
    flagged = scores >= best_threshold(y_val, scores)
    result = evaluate(y_val, flagged)

    print(f"\nValidation: {len(y_val):,} payments, {int(y_val.sum()):,} laundering\n")
    print(f"{'':<18} {'flagged':>9} {'caught':>7} {'precision':>10} {'recall':>8} {'F1':>8}")
    show("flag nothing", evaluate(y_val, np.zeros(len(y_val))))
    show("flag all ACH", evaluate(y_val, x_val["payment_format"] == "ACH"))
    show(name, result)
    print(f"\nPR-AUC: {pr_auc:.4f} (random guessing: {y_val.mean():.4f})")

    print("\nWhat the model used most:")
    for feature, share in sorted(
        zip(FEATURES, model.feature_importances_), key=lambda pair: -pair[1]
    ):
        print(f"  {feature:<20} {share:.1%}")
    save(name, pr_auc, result)

    # Only the id and score are saved. The agent must never see the right answer.
    pd.DataFrame({"id": x_val.index[flagged], "score": scores[flagged]}).to_csv(
        FLAGGED_PATH, index=False)
    print(f"\nSaved {result['flagged']:,} flagged payments to {FLAGGED_PATH}")


if __name__ == "__main__":
    main()
