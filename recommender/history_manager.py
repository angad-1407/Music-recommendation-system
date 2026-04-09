import sqlite3
import datetime
import os

DB_PATH = os.path.join("..", "data", "history.db")


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS listening_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_name TEXT,
            artists TEXT,
            timestamp TEXT,
            track_index INTEGER
        )
    ''')
    conn.commit()
    conn.close()


def add_to_history(track_name, artists, track_index):
    track_index = int(track_index)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    timestamp = datetime.datetime.now().isoformat()
    c.execute('''
        INSERT INTO listening_history (track_name, artists, timestamp, track_index)
        VALUES (?, ?, ?, ?)
    ''', (track_name, artists, timestamp, track_index))
    conn.commit()
    conn.close()


def get_recent_history(limit=50):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT track_name, artists, timestamp, track_index 
        FROM listening_history 
        ORDER BY timestamp DESC LIMIT ?
    ''', (limit,))
    rows = c.fetchall()
    conn.close()
    return rows


def get_hourly_history(hour, limit=50):
    # Fetch songs played around specific hour
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT track_name, artists, timestamp, track_index 
        FROM listening_history 
        WHERE strftime('%H', timestamp) = ?
        ORDER BY timestamp DESC LIMIT ?
    ''', (f"{hour:02d}", limit))
    rows = c.fetchall()
    conn.close()
    return rows

init_db()
