"""Run one read-only SQL query. Usage: python -m src.query "SELECT ..." """
import sys

import duckdb

from src.load import DB_PATH


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    if not DB_PATH.is_file():
        sys.exit("No database yet. Run python -m src.load first.")
    with duckdb.connect(str(DB_PATH), read_only=True) as db:
        try:
            db.sql(sys.argv[1]).show(max_rows=50)
        except duckdb.Error as error:
            sys.exit(str(error))


if __name__ == "__main__":
    main()
