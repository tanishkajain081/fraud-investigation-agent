"""Investigate one payment the model flagged.

Usage: python -m src.investigate            (the most suspicious one)
       python -m src.investigate 5          (the 5th most suspicious)
"""
import json
import sys
from pathlib import Path

import duckdb
from dotenv import load_dotenv

from src.agent import AgentError, investigate
from src.load import DB_PATH
from src.models import ask_model
from src.tools import Case
from src.train import FLAGGED_PATH

REPORTS = Path("reports")


def main() -> None:
    rank = sys.argv[1] if len(sys.argv) == 2 else "1"
    if len(sys.argv) > 2 or not rank.isdigit() or int(rank) < 1:
        sys.exit(__doc__)
    if not FLAGGED_PATH.is_file():
        sys.exit("No flagged payments yet. Run python -m src.train graph_history first.")
    load_dotenv()

    with duckdb.connect(str(DB_PATH), read_only=True) as db:
        flagged = db.execute("SELECT id, score FROM read_csv(?) ORDER BY score DESC, id",
                             [str(FLAGGED_PATH)]).fetchall()
        if int(rank) > len(flagged):
            sys.exit(f"Only {len(flagged)} payments were flagged.")
        payment_id, score = flagged[int(rank) - 1]
        case = Case(db, payment_id)
        p = case.payment
        print(f"Payment {p['id']}: {p['from_account']} -> {p['to_account']}")
        print(f"{p['amount']:,.2f} {p['currency']} by {p['format']}, {p['time']}"
              f" (model score {score:.2f})\n\nInvestigating:")
        try:
            report = investigate(case, ask=ask_model)
        except AgentError as error:
            sys.exit(f"\n{error}")

    print(f"\nVerdict: {report['verdict'].replace('_', ' ').upper()}\n{report['summary']}\n\nEvidence:")
    for claim in report["claims"]:
        print(f"  - {claim['text']} [payments {', '.join(map(str, claim['payment_ids']))}]")
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{p['id']}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
