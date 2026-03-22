import os
import sqlite3
import hashlib

from dotenv import load_dotenv

load_dotenv()

def get_connection():
    # This creates a local database file called users.db
    db_path = os.environ.get("USER_AUTH_DB", "users.db")
    return sqlite3.connect(db_path, check_same_thread=False)

def create_table():
    conn = get_connection()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (email TEXT PRIMARY KEY, phone TEXT, password TEXT)''')
    conn.commit()
    conn.close()

def make_hash(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def add_user(email, phone, password):
    conn = get_connection()
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (email, phone, password) VALUES (?, ?, ?)",
                  (email, phone, make_hash(password)))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False # User already exists

def login_user(email, password):
    conn = get_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE email = ? AND password = ?",
              (email, make_hash(password)))
    data = c.fetchall()
    conn.close()
    return data
