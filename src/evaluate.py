"""Test the agent on flagged payments: half real laundering, half false alarms.

Usage: python -m src.evaluate NAME          (all 50 cases)
       python -m src.evaluate NAME 10       (only the first 10)

NAME labels this version of the agent. Results are saved after every case, so if
the AI service's limit is reached, run the same command later to carry on.
"""
import csv
import math
import sys
import time
from functools import partial
from pathlib import Path

import duckdb
from dotenv import load_dotenv

from src.agent import AgentError, ServiceError, investigate
from src.load import DB_PATH
from src.models import ask_model
from src.tools import Case
from src.train import FLAGGED_PATH

PER_GROUP = 25
FIELDS = ["id", "is_laundering", "model_score", "verdict", "tools", "rejected_reports",
          "tokens", "seconds", "model"]


def choose_cases(db: duckdb.DuckDBPyConnection, flagged_path: Path) -> list[tuple]:
    """Pick the same shuffled cases every time, alternating laundering and false alarms."""
    return db.execute("""
        WITH shuffled AS (
            SELECT f.id, t.is_laundering, f.score,
                   row_number() OVER (PARTITION BY t.is_laundering
                                      ORDER BY md5('cases-1-' || f.id)) AS place
            FROM read_csv(?) f JOIN transactions t USING (id)
        )
        SELECT id, is_laundering, score FROM shuffled
        WHERE place <= ? ORDER BY place, is_laundering DESC
    """, [str(flagged_path), PER_GROUP]).fetchall()


def read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def add_result(path: Path, row: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def likely_range(right: int, total: int) -> tuple[float, float]:
    """95% range for a success rate (Wilson interval). Few cases means a wide range."""
    z, rate = 1.96, right / total
    middle = (rate + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return middle - spread, middle + spread


def summarise(rows: list[dict]) -> dict:
    laundering = [r for r in rows if int(r["is_laundering"])]
    false_alarms = [r for r in rows if not int(r["is_laundering"])]
    caught = sum(r["verdict"] == "suspicious" for r in laundering)
    # A failed investigation is never counted as a correct answer.
    cleared = sum(r["verdict"] in ("looks_normal", "not_enough_evidence") for r in false_alarms)
    # A fair rival: call the same number of cases suspicious, using only the model's score.
    ranked = sorted(rows, key=lambda r: -float(r["model_score"]))
    top = ranked[:len(laundering)]
    score_right = (sum(int(r["is_laundering"]) for r in top)
                   + sum(not int(r["is_laundering"]) for r in ranked[len(laundering):]))
    return {"total": len(rows), "laundering": len(laundering), "false_alarms": len(false_alarms),
            "caught": caught, "cleared": cleared, "right": caught + cleared,
            "score_right": score_right}


def show(rows: list[dict]) -> None:
    s = summarise(rows)
    print(f"\n{'verdict':<22} {'laundering':>10} {'false alarm':>12}")
    for verdict in ("suspicious", "looks_normal", "not_enough_evidence", "failed"):
        counts = [sum(r["verdict"] == verdict and int(r["is_laundering"]) == truth for r in rows)
                  for truth in (1, 0)]
        print(f"{verdict.replace('_', ' '):<22} {counts[0]:>10} {counts[1]:>12}")

    low, high = likely_range(s["right"], s["total"])
    print(f"\nLaundering called suspicious:     {s['caught']}/{s['laundering']}")
    print(f"False alarms not called suspicious: {s['cleared']}/{s['false_alarms']}")
    print(f"\nAgent accuracy:         {s['right'] / s['total']:.0%} "
          f"(likely between {low:.0%} and {high:.0%})")
    print(f"Always say suspicious:  {s['laundering'] / s['total']:.0%}")
    print(f"Model score alone:      {s['score_right'] / s['total']:.0%}")
    average = {key: sum(float(r[key]) for r in rows) / len(rows)
               for key in ("tools", "tokens", "seconds")}
    print(f"\nPer case: {average['tools']:.1f} tools, {average['tokens']:,.0f} tokens, "
          f"{average['seconds']:.0f} seconds")
    print(f"Models used: {', '.join(sorted({r['model'] for r in rows if r['model']}))}")
    print(f"Reports rejected by the checker: {sum(int(r['rejected_reports']) for r in rows)}")


def run(db, cases: list[tuple], path: Path, ask=ask_model) -> None:
    done = {int(row["id"]) for row in read_results(path)}
    for number, (payment_id, is_laundering, score) in enumerate(cases, start=1):
        if payment_id in done:
            continue
        usage, start = {}, time.time()
        try:
            report = investigate(Case(db, payment_id), ask=partial(ask, usage=usage),
                                 log=lambda line: None)
        except ServiceError:
            raise                       # not the agent's fault: stop, and carry on later
        except AgentError:
            report = {"verdict": "failed", "tools_used": [], "rejected_reports": 0}
        add_result(path, {
            "id": payment_id, "is_laundering": is_laundering, "model_score": f"{score:.4f}",
            "verdict": report["verdict"], "tools": len(report["tools_used"]),
            "rejected_reports": report["rejected_reports"],
            "tokens": usage.get("tokens", 0), "seconds": f"{time.time() - start:.1f}",
            "model": usage.get("model", ""),
        })
        # The right answer isn't printed here, so you can judge the verdicts fairly.
        print(f"{number:>3}/{len(cases)}  payment {payment_id}: {report['verdict']}")


def main() -> None:
    args = sys.argv[1:]
    if not args or len(args) > 2 or not args[0].replace("_", "").isalnum() \
            or (len(args) == 2 and (not args[1].isdigit() or int(args[1]) < 2)):
        sys.exit(__doc__)
    if not FLAGGED_PATH.is_file():
        sys.exit("No flagged payments yet. Run python -m src.train graph_history first.")
    load_dotenv()
    path = Path("results") / f"agent_{args[0]}.csv"
    if any(row.get("model") is None for row in read_results(path)):
        sys.exit(f"{path} was made by an older version of this test. Please use a new NAME.")

    stopped = None
    with duckdb.connect(str(DB_PATH), read_only=True) as db:
        cases = choose_cases(db, FLAGGED_PATH)
        cases = cases[:int(args[1])] if len(args) == 2 else cases
        try:
            run(db, cases, path)
        except (ServiceError, KeyboardInterrupt) as error:
            stopped = str(error) or "Stopped."

    wanted = {case[0] for case in cases}
    rows = [row for row in read_results(path) if int(row["id"]) in wanted]
    if len(rows) >= 2:
        show(rows)
    if stopped:
        sys.exit(f"\n{stopped}\n{len(rows)} of {len(cases)} cases are done and saved. "
                 "Run the same command again to carry on.")


if __name__ == "__main__":
    main()
