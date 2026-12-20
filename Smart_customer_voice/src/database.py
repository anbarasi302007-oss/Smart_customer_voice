"""SQLite storage for uploads and analyzed feedback."""
import sqlite3
from datetime import datetime

import pandas as pd

from src.config import DB_PATH

FEEDBACK_COLS = ["review_id", "review_text", "clean_text", "rating", "review_date", "product", "sentiment",
                 "sentiment_confidence", "neg_score", "complaint_category", "complaint_confidence"]


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, uploaded_at TEXT,
            n_records INTEGER, is_synthetic INTEGER DEFAULT 0)""")
        c.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, upload_id INTEGER, review_id TEXT, review_text TEXT,
            clean_text TEXT, rating REAL, review_date TEXT, product TEXT, sentiment TEXT,
            sentiment_confidence REAL, neg_score REAL, complaint_category TEXT, complaint_confidence REAL,
            FOREIGN KEY(upload_id) REFERENCES uploads(id))""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_feedback_upload ON feedback(upload_id)")


def save_upload(df: pd.DataFrame, filename: str, is_synthetic: bool = False) -> int:
    init_db()
    with get_conn() as c:
        cur = c.execute("INSERT INTO uploads (filename, uploaded_at, n_records, is_synthetic) VALUES (?,?,?,?)",
                        (filename, datetime.now().strftime("%Y-%m-%d %H:%M"), len(df), int(is_synthetic)))
        upload_id = cur.lastrowid
        out = df[FEEDBACK_COLS].copy()
        out["review_date"] = pd.to_datetime(out["review_date"]).dt.strftime("%Y-%m-%d")
        out["upload_id"] = upload_id
        out.to_sql("feedback", c, if_exists="append", index=False)
    return upload_id


def list_uploads() -> pd.DataFrame:
    init_db()
    with get_conn() as c:
        return pd.read_sql_query("SELECT * FROM uploads ORDER BY id DESC", c)


def load_feedback(upload_id: int) -> pd.DataFrame:
    init_db()
    with get_conn() as c:
        df = pd.read_sql_query("SELECT * FROM feedback WHERE upload_id = ?", c, params=(int(upload_id),))
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    return df.drop(columns=["id", "upload_id"])


def delete_upload(upload_id: int):
    with get_conn() as c:
        c.execute("DELETE FROM feedback WHERE upload_id = ?", (int(upload_id),))
        c.execute("DELETE FROM uploads WHERE id = ?", (int(upload_id),))
