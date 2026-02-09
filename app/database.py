import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Any

# Define the database file name
DB_NAME = "penguin_logs.db"

def get_db_connection():
    """Establishes a connection to the SQLite database."""
    conn = sqlite3.connect(DB_NAME)
    # This allows us to access columns by name (row['id']) instead of index (row[0])
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """
    Creates the table if it doesn't exist.
    Call this once when the application starts.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create table with:
    # - Auto-incrementing ID
    # - Timestamp (defaulting to current time)
    # - Input/Output stored as TEXT (containing JSON)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            input_json TEXT,
            output_json TEXT
        )
    ''')
    
    conn.commit()
    conn.close()
    print(f"Database {DB_NAME} initialized.")

def log_request(input_data: Dict[str, Any], output_data: Dict[str, Any]):
    """
    Saves a request/response pair to the database.
    
    Args:
        input_data: The dictionary received from the user (e.g., image, location)
        output_data: The dictionary sent back (e.g., species prediction)
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    # Convert Python dictionaries to JSON strings for storage
    input_str = json.dumps(input_data, default=str)
    output_str = json.dumps(output_data, default=str)

    cursor.execute(
        "INSERT INTO logs (input_json, output_json) VALUES (?, ?)",
        (input_str, output_str)
    )
    
    conn.commit()
    conn.close()

def get_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """
    Retrieves the most recent logs for the UI.
    Returns a list of dictionaries.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get latest logs first
    cursor.execute("SELECT * FROM logs ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    
    # Convert SQLite rows back to Python dictionaries
    clean_logs = []
    for row in rows:
        clean_logs.append({
            "id": row["id"],
            "timestamp": row["timestamp"],
            # Parse the JSON strings back into objects so the HTML can read them easily
            "input": json.loads(row["input_json"]),
            "output": json.loads(row["output_json"])
        })
        
    conn.close()
    return clean_logs