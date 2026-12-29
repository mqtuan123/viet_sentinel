import sqlite3
import json
from pathlib import Path
from typing import Any
import os
from contextlib import contextmanager
from typing import Generator

BASE_DIR = Path(__file__).resolve().parent.parent

STORAGE_DIR = BASE_DIR / "storage"

STORAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DB_PATH = Path(
    os.getenv(
        "DATABASE_PATH",
        str(STORAGE_DIR / "vietsentinel.db")
    )
)

DB_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

SCHEMA_PATH = (
    BASE_DIR / "database" / "schema.sql"
)
@contextmanager
def get_connection() -> Generator[sqlite3.Connection,None,None]:

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()

def init_db():
    """Initialize SQLite database."""

    with get_connection() as conn:

        schema = SCHEMA_PATH.read_text(
            encoding="utf-8"
        )

        conn.executescript(schema)

    print(f"Database initialized: {DB_PATH}")


def _save_request(
    conn,
    request_type: str,
    item_count: int,
    inference_time_ms: float,
    request_latency_ms: float
) -> int:
    """Insert request metadata and return request ID."""

    cursor = conn.execute(
        """
        INSERT INTO prediction_requests (
            request_type,
            item_count,
            inference_time_ms,
            request_latency_ms
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            request_type,
            item_count,
            inference_time_ms,
            request_latency_ms
        )
    )

    return cursor.lastrowid


def _save_predictions(
    conn,
    request_id: int,
    predictions: list[dict[str, Any]]
):
    """Insert prediction results."""

    records = [
        (
            request_id,
            item["text"],
            item["label"],
            item["confidence"],
            json.dumps(
                item["probabilities"],
                ensure_ascii=False
            )
        )
        for item in predictions
    ]

    conn.executemany(
        """
        INSERT INTO predictions (
            request_id,
            text,
            label,
            confidence,
            probabilities
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        records
    )


def save_prediction(result: dict[str, Any]) -> int:
    """Save one prediction request."""

    prediction = result["prediction"]

    with get_connection() as conn:

        request_id = _save_request(
            conn=conn,
            request_type="single",
            item_count=1,
            inference_time_ms=result["inference_time_ms"],
            request_latency_ms=result["request_latency_ms"]
        )

        _save_predictions(
            conn,
            request_id,
            [prediction]
        )

    return request_id


def save_batch_predictions(
    result: dict[str, Any]
) -> int:
    """Save a batch prediction request."""

    predictions = result["predictions"]

    with get_connection() as conn:

        request_id = _save_request(
            conn=conn,
            request_type="batch",
            item_count=len(predictions),
            inference_time_ms=result["inference_time_ms"],
            request_latency_ms=result["request_latency_ms"]
        )

        _save_predictions(
            conn,
            request_id,
            predictions
        )

    return request_id


def get_predictions(
    label: str | None = None,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0
) -> list[dict[str, Any]]:
    """Retrieve prediction history."""

    query = """
        SELECT
            p.id,
            p.request_id,
            p.text,
            p.label,
            p.confidence,
            p.probabilities,
            r.request_type,
            r.inference_time_ms,
            r.request_latency_ms,
            r.created_at

        FROM predictions p

        JOIN prediction_requests r
            ON p.request_id = r.id

        WHERE 1 = 1
    """

    params = []

    if label:
        query += " AND LOWER(p.label) = LOWER(?)"
        params.append(label)

    if search:
        query += " AND p.text LIKE ?"
        params.append(f"%{search}%")

    query += """
        ORDER BY p.id DESC
        LIMIT ? OFFSET ?
    """

    params.extend([limit, offset])

    with get_connection() as conn:

        rows = conn.execute(
            query,
            params
        ).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        item["probabilities"] = json.loads(
            item["probabilities"]
        )

        results.append(item)

    return results


def delete_prediction(prediction_id: int) -> bool:
    """Delete one prediction."""

    with get_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM predictions
            WHERE id = ?
            """,
            (prediction_id,)
        )

        return cursor.rowcount > 0


def get_request_count() -> int:
    """Count prediction requests."""

    with get_connection() as conn:

        result = conn.execute(
            "SELECT COUNT(*) FROM prediction_requests"
        ).fetchone()

    return result[0]


def get_prediction_count() -> int:
    """Count individual predictions."""

    with get_connection() as conn:

        result = conn.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()

    return result[0]
