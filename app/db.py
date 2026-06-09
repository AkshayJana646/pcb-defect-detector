import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("DB_PATH", str(Path(__file__).parent / "detections.db")))

SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_runs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT NOT NULL,
    filename             TEXT NOT NULL,
    confidence_threshold REAL NOT NULL,
    total_defects        INTEGER NOT NULL,
    inference_ms         REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_items (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         INTEGER NOT NULL REFERENCES detection_runs(id),
    class_name     TEXT NOT NULL,
    count          INTEGER NOT NULL,
    avg_confidence REAL NOT NULL
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def log_detection(filename, confidence_threshold, total_defects, inference_ms, detections):
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO detection_runs
               (timestamp, filename, confidence_threshold, total_defects, inference_ms)
               VALUES (?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                filename,
                confidence_threshold,
                total_defects,
                inference_ms,
            ),
        )
        run_id = cursor.lastrowid

        for d in detections:
            conn.execute(
                """INSERT INTO detection_items (run_id, class_name, count, avg_confidence)
                   VALUES (?, ?, ?, ?)""",
                (run_id, d["class"], d["count"], d["avg_confidence"]),
            )

        conn.commit()
        return run_id
    finally:
        conn.close()


def get_history(limit=50):
    conn = get_connection()
    try:
        runs = conn.execute(
            """SELECT id, timestamp, filename, confidence_threshold, total_defects, inference_ms
               FROM detection_runs ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()

        history = []
        for run in runs:
            items = conn.execute(
                """SELECT class_name, count, avg_confidence
                   FROM detection_items WHERE run_id = ?""",
                (run["id"],),
            ).fetchall()
            history.append({
                "id": run["id"],
                "timestamp": run["timestamp"],
                "filename": run["filename"],
                "confidence_threshold": run["confidence_threshold"],
                "total_defects": run["total_defects"],
                "inference_ms": run["inference_ms"],
                "detections": [
                    {"class": i["class_name"], "count": i["count"], "avg_confidence": i["avg_confidence"]}
                    for i in items
                ],
            })
        return history
    finally:
        conn.close()


def get_stats():
    conn = get_connection()
    try:
        totals = conn.execute(
            """SELECT COUNT(*) AS total_images,
                      COALESCE(SUM(total_defects), 0) AS total_defects,
                      COALESCE(AVG(inference_ms), 0) AS avg_inference_ms
               FROM detection_runs"""
        ).fetchone()

        by_class = conn.execute(
            """SELECT class_name, SUM(count) AS total_count, AVG(avg_confidence) AS avg_confidence
               FROM detection_items
               GROUP BY class_name
               ORDER BY total_count DESC"""
        ).fetchall()

        return {
            "total_images_processed": totals["total_images"],
            "total_defects_found": totals["total_defects"],
            "avg_inference_ms": round(totals["avg_inference_ms"], 1),
            "defects_by_class": [
                {
                    "class": row["class_name"],
                    "total_count": row["total_count"],
                    "avg_confidence": round(row["avg_confidence"], 3),
                }
                for row in by_class
            ],
        }
    finally:
        conn.close()
