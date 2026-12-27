import sqlite3
from pathlib import Path


DB_PATH = Path("storage/vietsentinel.db")


def check_database():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        tables = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        print("DATABASE TABLES:")

        for table_row in tables:

            table = table_row["name"]

            # Escape table name before using it in SQL.
            safe_table = '"' + table.replace('"', '""') + '"'

            print(f"\nTABLE: {table}")

            columns = conn.execute(
                f"PRAGMA table_info({safe_table})"
            ).fetchall()

            print("COLUMNS:")
            print([column["name"] for column in columns])

            count = conn.execute(
                f"SELECT COUNT(*) FROM {safe_table}"
            ).fetchone()[0]

            print("TOTAL RECORDS:", count)

            records = conn.execute(
                f"SELECT * FROM {safe_table} LIMIT 10"
            ).fetchall()

            print("SAMPLE RECORDS:")

            for record in records:
                print(dict(record))

    finally:
        conn.close()


if __name__ == "__main__":
    check_database()