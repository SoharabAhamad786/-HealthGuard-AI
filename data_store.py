import json
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv()
DB_PATH = Path(os.environ.get("HEALTHGUARD_HISTORY_DB", BASE_DIR / "healthguard_history.db"))


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_analysis(created_at, payload):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO analyses (created_at, payload) VALUES (?, ?)",
        (created_at, json.dumps(payload)),
    )
    conn.commit()
    conn.close()


def save_document(created_at, payload):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO documents (created_at, payload) VALUES (?, ?)",
        (created_at, json.dumps(payload)),
    )
    conn.commit()
    conn.close()


def load_recent_analyses(limit=20):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT created_at, payload FROM analyses ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()
    return [{"created_at": row[0], **json.loads(row[1])} for row in rows]


def load_recent_documents(limit=20):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT created_at, payload FROM documents ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()
    return [{"created_at": row[0], **json.loads(row[1])} for row in rows]
