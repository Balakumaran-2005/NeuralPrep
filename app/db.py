import sqlite3

DB_NAME = "placement.db"

def get_conn():
    return sqlite3.connect(DB_NAME, check_same_thread=False)

def init_db():
    conn = get_conn()
    cur = conn.cursor()

    # Colleges
    cur.execute("""
    CREATE TABLE IF NOT EXISTS colleges (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        college_name TEXT,
        officer_name TEXT,
        email TEXT UNIQUE,
        password TEXT
    )
    """)

    # Students
    cur.execute("""
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        college_id INTEGER,
        password TEXT
    )
    """)

    # Events (mock interviews)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        college_id INTEGER,
        company TEXT,
        role TEXT,
        created_by INTEGER
    )
    """)

    # Interview results
    cur.execute("""
    CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        event_id INTEGER,
        feedback TEXT
    )
    """)

    conn.commit()
    conn.close()
