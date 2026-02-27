import sqlite3
import hashlib

# Connect to SQLite database
def create_connection():
    conn = sqlite3.connect('health_users.db', check_same_thread=False)
    return conn

def create_table():
    conn = create_connection()
    c = conn.cursor()
    # Create Users Table
    c.execute('CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY, phone TEXT, password TEXT)')
    # Create Health Records Table (Optional: to save history)
    c.execute('CREATE TABLE IF NOT EXISTS records(email TEXT, risk_score REAL, date TIMESTAMP DEFAULT CURRENT_TIMESTAMP)')
    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def add_user(email, phone, password):
    conn = create_connection()
    c = conn.cursor()
    try:
        c.execute('INSERT INTO users(email, phone, password) VALUES (?,?,?)', 
                  (email, phone, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def login_user(email, password):
    conn = create_connection()
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE email =? AND password = ?', 
              (email, hash_password(password)))
    data = c.fetchall()
    conn.close()
    return data