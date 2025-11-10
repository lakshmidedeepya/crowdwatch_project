import sqlite3
import datetime
from config import DB_FILE

def setup_database():
    """
    Initialize or connect to the SQLite database.
    Creates two tables:
        1. incidents       -> stores alert-level events
        2. frame_metrics   -> stores per-frame feature statistics
    """
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # --- Table 1: Incidents (occupancy status logs) ---
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME NOT NULL,
            status TEXT NOT NULL,
            occupancy_percent REAL NOT NULL
        )
    ''')

    # --- Table 2: Frame Metrics (continuous per-frame analysis) ---
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS frame_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_path TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            occupancy_classical REAL,
            count_csrnet REAL,
            hog_mean REAL,
            keypoint_count INTEGER,
            texture_energy REAL,
            texture_contrast REAL,
            texture_homogeneity REAL,
            texture_correlation REAL
        )
    ''')

    conn.commit()
    return conn


# -------------------------------------------------------------------
#  Incident Logging (Existing)
# -------------------------------------------------------------------
def log_incident(conn, status, occupancy):
    """
    Log critical or warning incidents with timestamps.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO incidents(timestamp, status, occupancy_percent) VALUES (?, ?, ?)",
        (timestamp, status, occupancy)
    )
    conn.commit()


# -------------------------------------------------------------------
#  Frame-Level Feature Logging (New)
# -------------------------------------------------------------------
def log_frame_metrics(conn,
                      frame_path: str,
                      occupancy_classical: float = None,
                      count_csrnet: float = None,
                      hog_mean: float = None,
                      keypoint_count: int = None,
                      texture_features: dict = None):
    """
    Log per-frame metrics such as occupancy, crowd count, HOG, keypoints, texture.

    Args:
        conn: SQLite connection.
        frame_path: Path of the current frame.
        occupancy_classical: % occupancy from background subtraction.
        count_csrnet: Predicted count from CSRNet.
        hog_mean: Mean HOG intensity.
        keypoint_count: Number of keypoints detected.
        texture_features: dict containing texture measures 
                          (energy, contrast, homogeneity, correlation)
    """
    if texture_features is None:
        texture_features = {}

    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO frame_metrics (
            frame_path,
            occupancy_classical,
            count_csrnet,
            hog_mean,
            keypoint_count,
            texture_energy,
            texture_contrast,
            texture_homogeneity,
            texture_correlation
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        frame_path,
        occupancy_classical,
        count_csrnet,
        hog_mean,
        keypoint_count,
        texture_features.get("energy"),
        texture_features.get("contrast"),
        texture_features.get("homogeneity"),
        texture_features.get("correlation")
    ))

    conn.commit()


# -------------------------------------------------------------------
#  Optional: Query / Debug helpers
# -------------------------------------------------------------------
def get_recent_incidents(conn, limit=10):
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,))
    return cursor.fetchall()


def get_latest_frame_metrics(conn, limit=10):
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM frame_metrics ORDER BY id DESC LIMIT ?", (limit,))
    return cursor.fetchall()


def get_average_metrics(conn):
    """
    Compute aggregate statistics (useful for performance summaries)
    """
    cursor = conn.cursor()
    cursor.execute('''
        SELECT
            AVG(occupancy_classical),
            AVG(count_csrnet),
            AVG(hog_mean),
            AVG(keypoint_count),
            AVG(texture_energy)
        FROM frame_metrics
    ''')
    return cursor.fetchone()
