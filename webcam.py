# webcam.py (FULL UPDATED)
# Adds live similarity status for UI:
#   GET /api/recognition_status?camera=inside|outside
# Returns:
#   { ok, status: no_face|unknown|candidate|match, name, code, similarity, ts }

from typing import Dict, List, Optional, Tuple
import asyncio
import threading
import time
import datetime
import os
import sqlite3
import secrets
import hashlib
from collections import deque
import json
import cv2
import numpy as np
# Anti spoof (Silent Face Anti Spoofing)
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

from fastapi import FastAPI, File, Form, UploadFile, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, Response, RedirectResponse
from fastapi.staticfiles import StaticFiles

from face_engine import FaceEngine
from face_db import FaceDatabase, MAX_SAMPLES_PER_PERSON

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;20000000|max_delay;0|buffer_size;0"
)

FACE_DB_LOCK = threading.Lock()
FACE_DB_VERSION = 0
FACE_ENGINE_LOCK = threading.Lock()   # add this line

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin@123"
COLOR_SPOOF_PINK = (255, 0, 255)  # BGR pink for fake faces

REG_TOTAL_SAMPLES = 240
REG_PHASE_SIZE = 20
REG_EXTRA_SAMPLES_MAX = 0
REG_MAX_SAMPLES_TOTAL = REG_TOTAL_SAMPLES  # no extra samples
REG_SIMILARITY_UPDATE_STEP = 10  # keep, but it will only matter at 240 now


REG_PHASES = [
    # 0 to 20
    {"key": "center", "title": "Look straight", "hint": "Look straight and keep face centered"},

    # 21 to 40
    {"key": "left", "title": "Turn left", "hint": "Turn your face slightly left"},

    # 41 to 60
    {"key": "right", "title": "Turn right", "hint": "Turn your face slightly right"},

    # 61 to 80
    {"key": "up", "title": "Look up", "hint": "Look slightly up"},

    # 81 to 100
    {"key": "down", "title": "Look down", "hint": "Look slightly down"},

    # 101 to 120
    {"key": "close", "title": "Move closer", "hint": "Move closer to camera"},

    # 121 to 140
    {"key": "far", "title": "Move backward", "hint": "Move slightly backward"},

    # 141 to 160
    {"key": "tilt_left", "title": "Tilt left", "hint": "Tilt your head slightly left"},

    # 161 to 180
    {"key": "tilt_right", "title": "Tilt right", "hint": "Tilt your head slightly right"},

    # 181 to 200  (new filler step so mask becomes 201 to 220)
    {"key": "center_again", "title": "Look straight again", "hint": "Look straight again and keep face centered"},

    # 201 to 220  (your requirement)
    {"key": "mask", "title": "Cover half face or mask", "hint": "Cover mouth area or wear a mask and look straight"},

    # 221 to 240  (your requirement)
    {"key": "glasses", "title": "Wear glasses", "hint": "Wear glasses and look straight with face centered"},
]


def _phase_info(captured: int) -> Dict:
    if captured < 0:
        captured = 0

    idx = captured // REG_PHASE_SIZE
    if idx >= len(REG_PHASES):
        idx = len(REG_PHASES) - 1

    phase = REG_PHASES[idx]
    phase_start = idx * REG_PHASE_SIZE
    phase_captured = captured - phase_start
    if phase_captured < 0:
        phase_captured = 0
    if phase_captured > REG_PHASE_SIZE:
        phase_captured = REG_PHASE_SIZE

    return {
        "index": idx,
        "key": phase["key"],
        "title": phase["title"],
        "hint": phase["hint"],
        "phase_size": REG_PHASE_SIZE,
        "phase_captured": phase_captured,
        "phase_remaining": max(0, REG_PHASE_SIZE - phase_captured),
        "total_needed": REG_TOTAL_SAMPLES,
        "total_captured": captured,
        "total_remaining": max(0, REG_TOTAL_SAMPLES - captured),
    }


MIN_DET_SCORE_REG = 0.55
MIN_FACE_SIZE_REG = 80

PROCESS_SCALE = 1.0
JPEG_QUALITY = 75
DETECTION_INTERVAL = 0.02
MIN_DET_SCORE_RTSP = 0.20
MIN_FACE_SIZE_RTSP = 20

MATCH_THRESHOLD = 0.40
VIDEO_DELAY_SECONDS = 0.0
ANTI_SPOOF_ENABLED = True

# If score is below threshold, treat as spoof and ignore
# ANTI_SPOOF_THRESHOLD = 0.60

# # Minimum crop size to evaluate texture properly
# ANTI_SPOOF_MIN_CROP = 100
# Scanning logic for unknown faces
SCANNING_GRACE_SECONDS = 1.2

# If unknown face is smaller than this, treat as partial and show Scanning
UNKNOWN_PARTIAL_MIN_SIDE_PX = int(MIN_FACE_SIZE_RTSP * 1.6)  # example 44 if MIN_FACE_SIZE_RTSP is 28

# Also treat as partial if bbox area is too small vs frame
UNKNOWN_PARTIAL_MIN_AREA_RATIO = 0.018  # 1.8 percent of frame area

# SECURITY_VIDEO_DELAY_SECONDS = 0.0  # change to 0,1,2,3 as you want

# RTSP_CONFIG_PATH = "data/rtsp_config.json"
# def load_rtsp_config():
#     if not os.path.exists(RTSP_CONFIG_PATH):
#         return None
#     try:
#         with open(RTSP_CONFIG_PATH, "r") as f:
#             return json.load(f)
#     except Exception:
#         return None


# def save_rtsp_config(data: Dict):
#     os.makedirs(os.path.dirname(RTSP_CONFIG_PATH), exist_ok=True)
#     with open(RTSP_CONFIG_PATH, "w") as f:
#         json.dump(data, f)

# CAMERA_RTSP = {
#     "inside": 0,
#     "outside": 0,
# }
# Use RTSP for both cameras
# CAMERA_RTSP = {
#     "inside":  "rtsp://admin:admin%40123@192.168.1.65:554/unicast/c3/s1/live",
#     "outside": "rtsp://admin:admin%40123@192.168.1.65:554/unicast/c4/s1/live",
# }

# Default empty, will be set from setup screen
CAMERA_RTSP = {
    "inside": None,
    "outside": None,
}

# _cfg = get_camera_config()
# if _cfg:
#     CAMERA_RTSP["inside"] = _cfg.get("inside") or None
#     CAMERA_RTSP["outside"] = _cfg.get("outside") or None

PINK = (255, 0, 255)  # BGR

CAPTURE_WIDTH = 1920
CAPTURE_HEIGHT = 1080
ANTI_SPOOF_ENABLED = True
ANTI_SPOOF_DEVICE_ID = 0   # GPU id, use 0 or -1 based on your repo support
ANTI_SPOOF_MODEL_DIR = "./resources/anti_spoof_models"

# Decision rule
ANTI_SPOOF_REAL_LABEL = 1
ANTI_SPOOF_MIN_REAL_SCORE = 0.85   # tune: 0.75 to 0.90
ANTI_SPOOF_MIN_FACE_SIDE_PX = 40   # skip spoof check if face too small

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "snapface.db")

UNKNOWN_DIR = os.path.join(DATA_DIR, "unknown")
os.makedirs(UNKNOWN_DIR, exist_ok=True)

CAPTURES_DIR = os.path.join(DATA_DIR, "captures")
os.makedirs(CAPTURES_DIR, exist_ok=True)

CAPTURES_EMP_DIR = os.path.join(CAPTURES_DIR, "employee")
CAPTURES_VIS_DIR = os.path.join(CAPTURES_DIR, "visitor")
CAPTURES_HR_DIR  = os.path.join(CAPTURES_DIR, "hr")

os.makedirs(CAPTURES_EMP_DIR, exist_ok=True)
os.makedirs(CAPTURES_VIS_DIR, exist_ok=True)
os.makedirs(CAPTURES_HR_DIR, exist_ok=True)

LAST_FACE_JPEG: Dict[str, bytes] = {}
LAST_FACE_TS: Dict[str, float] = {}
LAST_FACE_LOCK = threading.Lock()

# ---------------- NEW: live similarity store ----------------

LATEST_MATCH_LOCK = threading.Lock()
LATEST_MATCH: Dict[str, Dict] = {
    "inside": {"status": "no_face", "name": "", "code": "", "similarity": 0.0, "ts": 0.0},
    "outside": {"status": "no_face", "name": "", "code": "", "similarity": 0.0, "ts": 0.0},
}


def _set_latest_match(camera: str, status: str, name: str = "", code: str = "", similarity: float = 0.0):
    with LATEST_MATCH_LOCK:
        LATEST_MATCH[camera] = {
            "status": status,
            "name": name or "",
            "code": code or "",
            "similarity": float(similarity or 0.0),
            "ts": time.time(),
        }


def _get_latest_match(camera: str) -> Dict:
    with LATEST_MATCH_LOCK:
        return dict(
            LATEST_MATCH.get(
                camera,
                {"status": "no_face", "name": "", "code": "", "similarity": 0.0, "ts": 0.0},
            )
        )


# ---------------- DB helpers ----------------

def db_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def get_camera_config() -> Optional[Dict]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT inside_rtsp, outside_rtsp, inside_roi, outside_roi FROM camera_config WHERE id=1")
    row = cur.fetchone()
    conn.close()
    if not row:
        return None

    inside = (row["inside_rtsp"] or "").strip()
    outside = (row["outside_rtsp"] or "").strip()

    inside_roi = (row["inside_roi"] or "").strip()
    outside_roi = (row["outside_roi"] or "").strip()

    def parse_roi(s):
        try:
            j = json.loads(s) if s else None
            if isinstance(j, list) and len(j) >= 3:
                return j
        except Exception:
            pass
        return None

    return {
        "inside": inside,
        "outside": outside,
        "inside_roi": parse_roi(inside_roi),
        "outside_roi": parse_roi(outside_roi),
    }
def set_camera_roi(inside_roi: Optional[List], outside_roi: Optional[List]) -> None:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE camera_config SET inside_roi=?, outside_roi=?, updated_at=? WHERE id=1",
        (
            json.dumps(inside_roi) if inside_roi else "",
            json.dumps(outside_roi) if outside_roi else "",
            datetime.datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()

ROI_LOCK = threading.Lock()

# Stored ROI points from set_region.html are in canvas coords (1280x720)
ROI_BASE_W = 1280
ROI_BASE_H = 720

# DB stores list of [x,y] (ints)
CAMERA_ROI: Dict[str, Optional[List[List[int]]]] = {"inside": None, "outside": None}


def _scale_poly_to_frame(poly: List[List[int]], frame_w: int, frame_h: int) -> List[List[int]]:
    """
    Convert ROI points saved in 1280x720 canvas space into current frame space.
    """
    if not poly or frame_w <= 0 or frame_h <= 0:
        return poly

    sx = float(frame_w) / float(ROI_BASE_W)
    sy = float(frame_h) / float(ROI_BASE_H)

    out = []
    for p in poly:
        try:
            x = int(round(float(p[0]) * sx))
            y = int(round(float(p[1]) * sy))
            out.append([x, y])
        except Exception:
            pass
    return out


def _point_in_poly(px: int, py: int, poly_xy: List[List[int]]) -> bool:
    try:
        pts = np.array(poly_xy, dtype=np.int32).reshape((-1, 1, 2))
        res = cv2.pointPolygonTest(pts, (float(px), float(py)), False)
        return res >= 0
    except Exception:
        return False


def face_inside_roi(camera: str, x1: int, y1: int, x2: int, y2: int, frame_w: int, frame_h: int) -> bool:
    """
    ROI gate for detections across all pages.
    If ROI is not set -> allow all.
    Uses bbox center point for test.
    """
    with ROI_LOCK:
        poly = CAMERA_ROI.get(camera)

    if not poly:
        return True

    # scale polygon to current frame resolution
    poly_scaled = _scale_poly_to_frame(poly, frame_w, frame_h)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return _point_in_poly(cx, cy, poly_scaled)

def draw_roi_on_frame(frame: np.ndarray, cam: str) -> np.ndarray:
    roi = CAMERA_ROI.get(cam)
    if not roi:
        return frame

    if not isinstance(roi, list) or len(roi) < 3:
        return frame

    h, w = frame.shape[:2]

    # ROI is stored in 1280x720 space, scale to frame
    poly = _scale_poly_to_frame(roi, w, h)

    pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], True, (0, 255, 255), 2)

    cv2.putText(
        frame,
        "ROI",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )
    return frame

def set_camera_config(inside: str, outside: str) -> None:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "UPDATE camera_config SET inside_rtsp=?, outside_rtsp=?, updated_at=? WHERE id=1",
        (inside.strip(), outside.strip(), datetime.datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()

def has_camera_config() -> bool:
    cfg = get_camera_config()
    if not cfg:
        return False
    return bool((cfg.get("inside") or "").strip()) and bool((cfg.get("outside") or "").strip())

def _ensure_column(conn: sqlite3.Connection, table: str, col: str, col_def: str):
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table})")
    cols = [r["name"] for r in cur.fetchall()]
    if col not in cols:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")
        conn.commit()
def init_db():
    conn = db_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        role TEXT NOT NULL,
        person_name TEXT NOT NULL,
        person_code TEXT NOT NULL UNIQUE,
        mobile TEXT NOT NULL,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS camera_config (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        inside_rtsp TEXT,
        outside_rtsp TEXT,
        inside_roi TEXT,
        outside_roi TEXT,
        updated_at TEXT
    )
    """)

    cur.execute(
        "INSERT OR IGNORE INTO camera_config (id, inside_rtsp, outside_rtsp, inside_roi, outside_roi, updated_at) "
        "VALUES (1,'','','','',?)",
        (datetime.datetime.utcnow().isoformat(),)
    )

    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_code TEXT NOT NULL,
        person_name TEXT NOT NULL,
        person_type TEXT NOT NULL DEFAULT 'employee',
        event_type TEXT NOT NULL,
        camera TEXT NOT NULL,
        ts TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS unknown_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera TEXT NOT NULL,
        ts TEXT NOT NULL,
        image_path TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS person_captures (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_code TEXT NOT NULL,
        person_name TEXT NOT NULL,
        role TEXT NOT NULL,
        person_type TEXT NOT NULL,
        event_type TEXT NOT NULL,
        camera TEXT NOT NULL,
        ts TEXT NOT NULL,
        image_path TEXT NOT NULL
    )
    """)

    cur.execute("CREATE INDEX IF NOT EXISTS idx_att_code_ts ON attendance_logs(person_code, ts)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_unknown_ts ON unknown_logs(ts)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pc_code_ts ON person_captures(person_code, ts)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pc_ts ON person_captures(ts)")

    conn.commit()
    conn.close()



def get_user_code_by_name(person_name: str) -> Optional[str]:
    if not person_name:
        return None
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT person_code FROM users WHERE lower(person_name)=lower(?) LIMIT 1",
        (person_name.strip(),),
    )
    row = cur.fetchone()
    conn.close()
    return row["person_code"] if row else None


def hash_password(password: str, salt: Optional[str] = None) -> str:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        200_000,
    )
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, salt, _hexd = stored.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        test = hash_password(password, salt)
        return secrets.compare_digest(test, stored)
    except Exception:
        return False


def get_user_by_username(username: str) -> Optional[Dict]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_code(person_code: str) -> Optional[Dict]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE person_code = ?", (person_code,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def list_users() -> List[Dict]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, role, person_name, person_code, mobile, username, created_at "
        "FROM users ORDER BY id DESC"
    )
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_user(
    user_id: int,
    role: str,
    person_name: str,
    person_code: str,
    mobile: str,
    username: str,
) -> Tuple[bool, str]:
    conn = db_conn()
    cur = conn.cursor()

    cur.execute("SELECT id FROM users WHERE id = ?", (user_id,))
    if not cur.fetchone():
        conn.close()
        return False, "User not found"

    cur.execute("SELECT id FROM users WHERE username = ? AND id != ?", (username, user_id))
    if cur.fetchone():
        conn.close()
        return False, "Username already exists"

    cur.execute("SELECT id FROM users WHERE person_code = ? AND id != ?", (person_code, user_id))
    if cur.fetchone():
        conn.close()
        return False, "ID already exists"

    cur.execute(
        "UPDATE users SET role=?, person_name=?, person_code=?, mobile=?, username=? WHERE id=?",
        (role, person_name, person_code, mobile, username, user_id),
    )
    conn.commit()
    conn.close()
    return True, "User updated"


def delete_user(user_id: int) -> Tuple[bool, str]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT id FROM users WHERE id = ?", (user_id,))
    if not cur.fetchone():
        conn.close()
        return False, "User not found"
    cur.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    return True, "User deleted"


def reset_user_password(user_id: int, new_password: str = "123456") -> Tuple[bool, str]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT id FROM users WHERE id = ?", (user_id,))
    if not cur.fetchone():
        conn.close()
        return False, "User not found"
    cur.execute(
        "UPDATE users SET password_hash=? WHERE id=?",
        (hash_password(new_password), user_id),
    )
    conn.commit()
    conn.close()
    return True, f"Password reset done. New password is {new_password}"


def _read_html(path: str) -> HTMLResponse:
    if not os.path.exists(path):
        return HTMLResponse(f"<h3>Missing file</h3><p>{path} not found.</p>", status_code=404)
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


def decode_image_to_frame(file_bytes: bytes) -> Optional[np.ndarray]:
    if not file_bytes:
        return None
    arr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


def _fmt_time_iso(ts: str) -> str:
    try:
        dt = datetime.datetime.fromisoformat(ts)
        return dt.strftime("%I:%M %p").lstrip("0")
    except Exception:
        return ""


def _fmt_date_iso(ts: str) -> str:
    try:
        dt = datetime.datetime.fromisoformat(ts)
        return dt.strftime("%d.%m.%Y")
    except Exception:
        return ""


init_db()

app = FastAPI(title="SnapFace")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# face_engine = FaceEngine(use_gpu=True, cuda_device_id=0, min_det_score=MIN_DET_SCORE_REG)
# two engines to avoid min_det_score conflict
face_engine_reg = FaceEngine(use_gpu=True, cuda_device_id=0, min_det_score=MIN_DET_SCORE_REG)
face_engine_rt  = FaceEngine(use_gpu=True, cuda_device_id=0, min_det_score=MIN_DET_SCORE_RTSP)

face_db = FaceDatabase(db_path="data/face_db.pkl")
face_db.load()


def _try_rebuild_face_db_cache():
    for fn in [
        "rebuild_index",
        "build_index",
        "rebuild_cache",
        "build_cache",
        "refresh",
        "prepare",
        "update_index",
    ]:
        if hasattr(face_db, fn):
            try:
                getattr(face_db, fn)()
                return True
            except Exception:
                pass
    return False


def persist_face_db_and_refresh():
    global FACE_DB_VERSION
    with FACE_DB_LOCK:
        try:
            if hasattr(face_db, "save"):
                face_db.save()
            elif hasattr(face_db, "persist"):
                face_db.persist()
        except Exception:
            pass

        # this must happen, otherwise match_best uses old mean matrix
        try:
            if hasattr(face_db, "rebuild_index"):
                face_db.rebuild_index()
            elif hasattr(face_db, "rebuild_cache"):
                face_db.rebuild_cache()
            elif hasattr(face_db, "build_cache"):
                face_db.build_cache()
        except Exception:
            pass

        FACE_DB_VERSION += 1



def is_face_registered(person_code: str) -> bool:
    pc = (person_code or "").strip()
    if not pc:
        return False

    u = get_user_by_code(pc)
    user_name = (u.get("person_name") or "").strip().lower() if u else ""

    try:
        for rec in (face_db.records or []):
            embs = rec.get("embeddings", []) or []
            if len(embs) <= 0:
                continue

            code = (rec.get("code") or "").strip()
            if code and code == pc:
                return True

            if not code and user_name:
                if (rec.get("name") or "").strip().lower() == user_name:
                    return True
    except Exception:
        return False

    return False


# ---------------- Sessions ----------------

SESSIONS: Dict[str, Dict] = {}
SESSION_TTL_SECONDS = 24 * 3600


def create_session(username: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = {"username": username, "role": role, "exp": time.time() + SESSION_TTL_SECONDS}
    return token


def get_session(token: Optional[str]) -> Optional[Dict]:
    if not token:
        return None
    s = SESSIONS.get(token)
    if not s:
        return None
    if time.time() > float(s.get("exp", 0)):
        try:
            del SESSIONS[token]
        except Exception:
            pass
        return None
    return s


def require_admin(request: Request):
    token = request.cookies.get("sf_session")
    s = get_session(token)
    if not s:
        return None, RedirectResponse(url="/", status_code=302)
    if (s.get("role") or "").lower() != "admin":
        return None, RedirectResponse(url="/", status_code=302)
    return s, None


def require_employee(request: Request):
    token = request.cookies.get("sf_session")
    s = get_session(token)
    if not s:
        return None, RedirectResponse(url="/", status_code=302)
    if (s.get("role") or "").lower() != "employee":
        return None, RedirectResponse(url="/", status_code=302)
    return s, None


def require_hr(request: Request):
    token = request.cookies.get("sf_session")
    s = get_session(token)
    if not s:
        return None, RedirectResponse(url="/", status_code=302)
    if (s.get("role") or "").lower() != "hr":
        return None, RedirectResponse(url="/", status_code=302)
    return s, None


def require_security(request: Request):
    token = request.cookies.get("sf_session")
    s = get_session(token)
    if not s:
        return None, RedirectResponse(url="/", status_code=302)
    if (s.get("role") or "").lower() != "security":
        return None, RedirectResponse(url="/", status_code=302)
    return s, None


def require_employee_json(request: Request):
    s, redir = require_employee(request)
    if redir:
        return None, JSONResponse({"ok": False, "message": "Employee login required"}, status_code=401)
    return s, None


def require_hr_json(request: Request):
    s, redir = require_hr(request)
    if redir:
        return None, JSONResponse({"ok": False, "message": "HR login required"}, status_code=401)
    return s, None


def require_security_json(request: Request):
    s, redir = require_security(request)
    if redir:
        return None, JSONResponse({"ok": False, "message": "Security login required"}, status_code=401)
    return s, None


def require_admin_json(request: Request):
    s, redir = require_admin(request)
    if redir:
        return None, JSONResponse({"ok": False, "message": "Admin login required"}, status_code=401)
    return s, None


# ---------------- Attendance logging ----------------

ATT_THROTTLE_SECONDS = 3.0
_last_att_ts: Dict[str, float] = {}

PERSON_STATE_LOCK = threading.Lock()
PERSON_STATE: Dict[str, Dict] = {}
STATE_COOLDOWN_SECONDS = 4.0


def _get_state(person_code: str) -> Dict:
    with PERSON_STATE_LOCK:
        return PERSON_STATE.get(person_code, {"status": "out", "ts": 0.0})


def _set_state(person_code: str, status: str):
    with PERSON_STATE_LOCK:
        PERSON_STATE[person_code] = {"status": status, "ts": time.time()}


def log_attendance(person_code: str, person_name: str, person_type: str, event_type: str, camera: str):
    now = time.time()

    st = _get_state(person_code)
    last_status = st.get("status", "out")
    last_ts = float(st.get("ts", 0.0))

    if (now - last_ts) < STATE_COOLDOWN_SECONDS:
        return

    if event_type == "in":
        if last_status == "in":
            return
        _set_state(person_code, "in")
    else:
        if last_status == "out":
            return
        _set_state(person_code, "out")

    k = f"{person_code}:{event_type}"
    last = _last_att_ts.get(k, 0.0)
    if (now - last) < ATT_THROTTLE_SECONDS:
        return
    _last_att_ts[k] = now

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO attendance_logs (person_code, person_name, person_type, event_type, camera, ts) VALUES (?,?,?,?,?,?)",
        (person_code, person_name, (person_type or "employee").lower(), event_type, camera, datetime.datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


# ---------------- Unknown logging ----------------

UNKNOWN_THROTTLE_SECONDS = 6.0
_last_unknown_ts: Dict[str, float] = {}



def log_unknown(camera: str, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
    now = time.time()
    key = f"{camera}"
    last = _last_unknown_ts.get(key, 0.0)
    if (now - last) < UNKNOWN_THROTTLE_SECONDS:
        return
    _last_unknown_ts[key] = now

    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    pad = 18
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop is None or crop.size == 0:
        return

    ts = datetime.datetime.now()
    fname = f"{ts.strftime('%Y%m%d_%H%M%S')}_{camera}_{int(now*1000)}.jpg"
    fpath = os.path.join(UNKNOWN_DIR, fname)

    okc, jpgc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not okc:
        return
    try:
        with open(fpath, "wb") as f:
            f.write(jpgc.tobytes())
    except Exception:
        return

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO unknown_logs (camera, ts, image_path) VALUES (?,?,?)",
        (camera, ts.isoformat(), fpath),
    )
    conn.commit()
    conn.close()

PERSON_CAPTURE_THROTTLE_SECONDS = 4.0
_last_person_capture_ts: Dict[str, float] = {}

def _get_role_by_code(person_code: str) -> str:
    u = get_user_by_code(person_code)
    if not u:
        return "employee"
    return (u.get("role") or "employee").strip().lower()

def _role_dir(role: str) -> str:
    r = (role or "").lower()
    if r == "visitor":
        return CAPTURES_VIS_DIR
    if r == "hr":
        return CAPTURES_HR_DIR
    return CAPTURES_EMP_DIR

def log_person_capture(
    person_code: str,
    person_name: str,
    person_type: str,
    event_type: str,
    camera: str,
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
):
    now = time.time()
    key = f"{person_code}:{event_type}:{camera}"
    last = _last_person_capture_ts.get(key, 0.0)
    if (now - last) < PERSON_CAPTURE_THROTTLE_SECONDS:
        return
    _last_person_capture_ts[key] = now

    if frame is None or frame.size == 0:
        return

    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]

    pad = 18
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop is None or crop.size == 0:
        return

    role = _get_role_by_code(person_code)
    out_dir = _role_dir(role)

    ts = datetime.datetime.now()
    fname = f"{ts.strftime('%Y%m%d_%H%M%S')}_{person_code}_{camera}_{event_type}_{int(now*1000)}.jpg"
    fpath = os.path.join(out_dir, fname)

    okc, jpgc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not okc:
        return

    try:
        with open(fpath, "wb") as f:
            f.write(jpgc.tobytes())
    except Exception:
        return

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO person_captures
        (person_code, person_name, role, person_type, event_type, camera, ts, image_path)
        VALUES (?,?,?,?,?,?,?,?)
        """,
        (
            person_code,
            person_name,
            role,
            (person_type or "employee").lower(),
            (event_type or "").lower(),
            camera,
            ts.isoformat(),
            fpath,
        ),
    )
    conn.commit()
    conn.close()

def get_unknown_recent_rows(limit: int = 80) -> List[Dict]:
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, camera, ts, image_path
        FROM unknown_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    out = []
    for r in rows:
        iid = int(r["id"])
        out.append(
            {
                "person": "Unknown",
                "person_type": "unknown",
                "event": "SEEN",
                "time": _fmt_time_iso(r.get("ts") or ""),
                "date": _fmt_date_iso(r.get("ts") or ""),
                "capture_url": f"/api/hr/unknown_image?id={iid}&ts={int(time.time())}",
                "camera": r.get("camera") or "",
            }
        )
    return out


# ---------------- Summaries ----------------

def get_daily_summary_for_code(person_code: str, limit: int = 200) -> List[Dict]:
    person_code = (person_code or "").strip()
    if not person_code:
        return []

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT person_code,
               person_name,
               substr(ts,1,10) as day,
               MIN(CASE WHEN event_type='in' THEN ts END) as first_in,
               MAX(CASE WHEN event_type='out' THEN ts END) as last_out,
               SUM(CASE WHEN event_type='in' THEN 1 ELSE 0 END) as entries
        FROM attendance_logs
        WHERE person_code=?
        GROUP BY person_code, person_name, day
        ORDER BY day DESC
        LIMIT ?
        """,
        (person_code, limit),
    )
    rows = cur.fetchall()
    conn.close()

    def fmt_time(ts: Optional[str]) -> str:
        if not ts:
            return ""
        try:
            dt = datetime.datetime.fromisoformat(ts)
            return dt.strftime("%I:%M %p").lstrip("0")
        except Exception:
            return ""

    def fmt_date(d: str) -> str:
        try:
            dt = datetime.datetime.strptime(d, "%Y-%m-%d")
            return dt.strftime("%d.%m.%Y")
        except Exception:
            return d

    def fmt_duration(sec: int) -> str:
        if sec <= 0:
            return ""
        m, s = divmod(sec, 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        if m > 0:
            return f"{m}m {s}s"
        return f"{s}s"

    out = []
    for r in rows:
        day = r["day"]
        first_in = r["first_in"]
        last_out = r["last_out"]
        entries = int(r["entries"] or 0)

        total_seconds = 0
        if first_in and last_out:
            try:
                t1 = datetime.datetime.fromisoformat(first_in)
                t2 = datetime.datetime.fromisoformat(last_out)
                total_seconds = max(0, int((t2 - t1).total_seconds()))
            except Exception:
                total_seconds = 0

        code = r["person_code"]
        out.append(
            {
                "person_code": code,
                "person": r["person_name"],
                "date": fmt_date(day),
                "in_time": fmt_time(first_in),
                "out_time": fmt_time(last_out),
                "entries": entries,
                "total_duration": fmt_duration(total_seconds),
                "capture_url": f"/api/employee/capture_image?code={code}&ts={int(time.time())}",
            }
        )
    return out

def get_daily_summary_by_type(person_type: str, limit: int = 200) -> List[Dict]:
    person_type = (person_type or "").lower()
    conn = db_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT person_code,
               person_name,
               substr(ts,1,10) as day,
               MIN(CASE WHEN event_type='in' THEN ts END) as first_in,
               MAX(CASE WHEN event_type='out' THEN ts END) as last_out,
               SUM(CASE WHEN event_type='in' THEN 1 ELSE 0 END) as entries
        FROM attendance_logs
        WHERE lower(person_type)=?
        GROUP BY person_code, person_name, day
        ORDER BY day DESC
        LIMIT ?
        """,
        (person_type, limit),
    )
    rows = cur.fetchall()

    def fmt_time(ts: Optional[str]) -> str:
        if not ts:
            return ""
        try:
            dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt.strftime("%I:%M %p").lstrip("0")
        except Exception:
            return ""

    def fmt_date(day: str) -> str:
        try:
            dt = datetime.datetime.strptime(day, "%Y-%m-%d")
            return dt.strftime("%d.%m.%Y")
        except Exception:
            return day

    def fmt_duration(sec: int) -> str:
        if sec <= 0:
            return ""
        m, s = divmod(sec, 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        if m > 0:
            return f"{m}m {s}s"
        return f"{s}s"

    out = []
    now_ts = int(time.time())

    for r in rows:
        code = r["person_code"]
        day = r["day"]
        first_in = r["first_in"]
        last_out = r["last_out"]
        entries = int(r["entries"] or 0)

        # Duration
        total_seconds = 0
        if first_in and last_out:
            try:
                t1 = datetime.datetime.fromisoformat(first_in.replace("Z", "+00:00"))
                t2 = datetime.datetime.fromisoformat(last_out.replace("Z", "+00:00"))
                total_seconds = max(0, int((t2 - t1).total_seconds()))
            except Exception:
                total_seconds = 0

        # Day accurate capture id from person_captures
        cur.execute(
            """
            SELECT id
            FROM person_captures
            WHERE lower(person_type)=?
              AND person_code=?
              AND substr(ts,1,10)=?
            ORDER BY id DESC
            LIMIT 1
            """,
            (person_type, code, day),
        )
        cap = cur.fetchone()
        capture_id = int(cap["id"]) if cap else None

        out.append(
            {
                "person_code": code,
                "person": r["person_name"],
                "date": fmt_date(day),
                "in_time": fmt_time(first_in),
                "out_time": fmt_time(last_out),
                "entries": entries,
                "total_duration": fmt_duration(total_seconds),
                # IMPORTANT: use capture_id endpoint (day accurate)
                "capture_url": f"/api/hr/capture_image_by_id?id={capture_id}&ts={now_ts}"if capture_id else "",
            }
        )

    conn.close()
    return out


# ---------------- Shared webcam capture ----------------

class SharedWebcamCapture:
    def __init__(self, index: int, width: int, height: int):
        self.index = index
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest: Optional[Tuple[np.ndarray, float]] = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # def _open(self) -> Optional[cv2.VideoCapture]:
    #     cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
    #     if not cap.isOpened():
    #         try:
    #             cap.release()
    #         except Exception:
    #             pass
    #         return None
    #     cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
    #     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
    #     return cap
    def _open(self) -> Optional[cv2.VideoCapture]:
        # Try best backends for Windows
        for api in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(self.index, api)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                return cap
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
        return None

    def _loop(self):
        cap = None
        while self._running:
            try:
                if cap is None:
                    cap = self._open()
                    if cap is None:
                        time.sleep(0.4)
                        continue
                    with self._lock:
                        self._cap = cap

                ok, frame = cap.read()
                if not ok or frame is None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    with self._lock:
                        self._cap = None
                    time.sleep(0.2)
                    continue

                with self._lock:
                    self._latest = (frame, time.time())

            except Exception:
                time.sleep(0.1)

        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        with self._lock:
            self._cap = None

    def get(self) -> Optional[Tuple[np.ndarray, float]]:
        with self._lock:
            if self._latest is None:
                return None
            fr, ts = self._latest
            return fr.copy(), ts


SHARED_WEBCAMS: Dict[int, SharedWebcamCapture] = {}


def get_or_create_shared_webcam(index: int) -> SharedWebcamCapture:
    if index not in SHARED_WEBCAMS:
        SHARED_WEBCAMS[index] = SharedWebcamCapture(index, CAPTURE_WIDTH, CAPTURE_HEIGHT)
    return SHARED_WEBCAMS[index]


# ---------------- Ultra fast worker ----------------

class FastFrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame: Optional[Tuple[np.ndarray, float]] = None

    def put(self, frame: np.ndarray, ts: float):
        with self.lock:
            self.frame = (frame, ts)

    def get(self) -> Optional[Tuple[np.ndarray, float]]:
        with self.lock:
            return self.frame


# SECURITY delay seconds (example 2.0). Keep as env var if you want.
SECURITY_VIDEO_DELAY_SECONDS = 0.0
def apply_camera_config_to_workers():
    cfg = get_camera_config()
    if cfg:
        CAMERA_RTSP["inside"] = (cfg.get("inside") or "").strip() or None
        CAMERA_RTSP["outside"] = (cfg.get("outside") or "").strip() or None

    for name, w in workers.items():
        with w._url_lock:
            w._url = CAMERA_RTSP.get(name)
            w._need_reconnect = True

class UltraFastCameraWorker:
    def __init__(self, cam_name: str, url, security_delay_seconds: float = 0.0):
        self.cam_name = cam_name

        self._url_lock = threading.Lock()
        self._url = url
        self._need_reconnect = True
        self._local_face_db_version = -1

        self.running = False
        self.raw_frames = FastFrameBuffer()

        # JPEG output locks
        self.jpeg_lock = threading.Lock()

        # Realtime output for Admin HR Employee Register etc
        self.latest_jpeg_live: Optional[bytes] = None

        # Security delayed buffer output
        self.delay_seconds = float(security_delay_seconds or 0.0)
        self.annot_buffer = deque(maxlen=400)  # stores (ts, jpg)

        self.capture_thread: Optional[threading.Thread] = None
        self.detect_thread: Optional[threading.Thread] = None
        self.encode_thread: Optional[threading.Thread] = None

        self.last_detect_time = 0.0
        self.unknown_scan_until = 0.0
        
        # ============ ADD THESE LINES ============
        # Temporal filtering for anti-spoofing
        self.spoof_history = deque(maxlen=5)  # Store last 5 spoof decisions
        self.spoof_threshold = 3  # Require 3/5 frames to agree
        self.last_face_bbox = None  # Track last face position
        self.face_tracking_threshold = 50  # Pixels movement threshold
        # ============ END OF ADDED LINES ============

        # Anti spoof smoothing per camera worker (reduces false rejects)
        self.spoof_lock = threading.Lock()
        self.spoof_scores = deque(maxlen=12)   # last scores
        self.spoof_last_ts = 0.0

        # latest detection store
        self.latest_faces_lock = threading.Lock()
        self.latest_faces: List[Dict] = []
        self.latest_faces_ts: float = 0.0
        # Anti spoof init
        self.anti_spoof_model = None
        self.anti_spoof_cropper = None
        self.anti_spoof_model_files = []

        if ANTI_SPOOF_ENABLED:
            try:
                self.anti_spoof_model = AntiSpoofPredict(ANTI_SPOOF_DEVICE_ID)
                self.anti_spoof_cropper = CropImage()
                self.anti_spoof_model_files = [
                    f for f in os.listdir(ANTI_SPOOF_MODEL_DIR) if not f.startswith(".")
                ]
            except Exception:
                self.anti_spoof_model = None
                self.anti_spoof_cropper = None
                self.anti_spoof_model_files = []

        self._shared_webcam: Optional[SharedWebcamCapture] = None
        if isinstance(url, int):
            self._shared_webcam = get_or_create_shared_webcam(url)
            
    def _lbp_hist(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape[:2]
        if h < 3 or w < 3:
            return np.zeros((256,), dtype=np.float32)

        center = gray[1:-1, 1:-1]
        codes = np.zeros_like(center, dtype=np.uint8)

        codes |= ((gray[0:-2, 0:-2] >= center).astype(np.uint8) << 7)
        codes |= ((gray[0:-2, 1:-1] >= center).astype(np.uint8) << 6)
        codes |= ((gray[0:-2, 2:  ] >= center).astype(np.uint8) << 5)
        codes |= ((gray[1:-1, 2:  ] >= center).astype(np.uint8) << 4)
        codes |= ((gray[2:  , 2:  ] >= center).astype(np.uint8) << 3)
        codes |= ((gray[2:  , 1:-1] >= center).astype(np.uint8) << 2)
        codes |= ((gray[2:  , 0:-2] >= center).astype(np.uint8) << 1)
        codes |= ((gray[1:-1, 0:-2] >= center).astype(np.uint8) << 0)

        hist = np.bincount(codes.reshape(-1), minlength=256).astype(np.float32)
        s = float(hist.sum()) + 1e-9
        return hist / s

    def anti_spoof_texture_score(self, face_bgr: np.ndarray) -> float:
        if face_bgr is None or face_bgr.size == 0:
            return 0.0

        h, w = face_bgr.shape[:2]

        # Upscale to help feature extraction (still limited by original pixels)
        if min(h, w) < 96:
            face_bgr = cv2.resize(face_bgr, (128, 128), interpolation=cv2.INTER_CUBIC)
            h, w = face_bgr.shape[:2]

        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())

        hist = self._lbp_hist(gray)
        ent = float(-(hist * np.log(hist + 1e-9)).sum())

        blur_n = max(0.0, min(1.0, (blur - 15.0) / 120.0))
        contrast_n = max(0.0, min(1.0, (contrast - 10.0) / 60.0))
        ent_n = max(0.0, min(1.0, (ent - 3.5) / 2.0))

        score = (0.45 * ent_n) + (0.35 * contrast_n) + (0.20 * blur_n)
        return float(max(0.0, min(1.0, score)))

    def is_same_face(self, new_bbox, old_bbox, threshold=50) -> bool:
        if old_bbox is None:
            return False

        x1_new, y1_new, x2_new, y2_new = new_bbox
        x1_old, y1_old, x2_old, y2_old = old_bbox

        cx_new = (x1_new + x2_new) // 2
        cy_new = (y1_new + y2_new) // 2
        cx_old = (x1_old + x2_old) // 2
        cy_old = (y1_old + y2_old) // 2

        dx = cx_new - cx_old
        dy = cy_new - cy_old
        dist = (dx * dx + dy * dy) ** 0.5
        return dist < float(threshold)


    def enhanced_anti_spoof_check(self, frame_bgr: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> bool:
        """
        Anti spoof with temporal smoothing.
        If same face continues, require majority of recent frames to be real.
        If new face appears, reset history and decide quickly.
        """
        # Check if this is the same face as previous
        same = self.is_same_face(bbox_xyxy, self.last_face_bbox, threshold=self.face_tracking_threshold)

        # If new face, reset history
        if not same:
            self.spoof_history.clear()

        # Update last bbox
        self.last_face_bbox = bbox_xyxy

        # Get current decision from model and texture
        current_ok = self.anti_spoof_pass(frame_bgr, bbox_xyxy)

        # Add to history
        self.spoof_history.append(bool(current_ok))

        # If not enough history yet, return current decision
        if len(self.spoof_history) < 3:
            return bool(current_ok)

        # Majority vote from history
        real_count = sum(1 for v in self.spoof_history if v)
        needed = max(2, (len(self.spoof_history) // 2) + 1)  # majority
        return real_count >= needed

        # -------- public getters --------
    def get_frame_live(self) -> Optional[bytes]:
        with self.jpeg_lock:
            return self.latest_jpeg_live

    def get_frame_security_delayed(self) -> Optional[bytes]:
        # if delay is disabled, same as live
        if self.delay_seconds <= 0:
            return self.get_frame_live()

        now = time.time()
        target_ts = now - self.delay_seconds

        with self.jpeg_lock:
            if not self.annot_buffer:
                return self.latest_jpeg_live

            chosen = None
            for ts, jpg in self.annot_buffer:
                if ts <= target_ts:
                    chosen = jpg
                else:
                    break

            # if nothing old enough, return oldest available
            return chosen if chosen is not None else self.annot_buffer[0][1]

    def get_frame(self) -> Optional[bytes]:
        # backward compatibility
        return self.get_frame_live()

    # -------- start --------
    def start(self):
        if self.running:
            return
        self.running = True

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.detect_thread  = threading.Thread(target=self._detect_loop,  daemon=True)
        self.encode_thread  = threading.Thread(target=self._encode_loop,  daemon=True)

        self.capture_thread.start()
        self.detect_thread.start()
        self.encode_thread.start()

    # -------- internals --------
    def _make_rtsp_low_latency_url(self, u: str) -> str:
        if not isinstance(u, str):
            return u
        if u.startswith("rtsp://"):
            q = "&" if "?" in u else "?"
            return u + q + "fflags=nobuffer&flags=low_delay&analyzeduration=0&probesize=32"
        return u

    def _capture_loop(self):
        cap = None
        active_url = None

        while self.running:
            try:
                with self._url_lock:
                    want_url = self._url
                    want_reconnect = self._need_reconnect

                # if url not set
                if want_url is None or (isinstance(want_url, str) and not want_url.strip()):
                    time.sleep(0.3)
                    continue

                # Webcam (shared)
                if isinstance(want_url, int):
                    if self._shared_webcam is None:
                        self._shared_webcam = get_or_create_shared_webcam(want_url)
                    self._shared_webcam.start()
                    data = self._shared_webcam.get()
                    if data is None:
                        time.sleep(0.005)
                        continue
                    frame, ts = data
                    self.raw_frames.put(frame, ts)
                    time.sleep(0.001)
                    continue

                # RTSP
                want_url2 = self._make_rtsp_low_latency_url(want_url)

                if want_reconnect or cap is None or active_url != want_url2:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None

                    active_url = want_url2
                    cap = cv2.VideoCapture(active_url, cv2.CAP_FFMPEG)
                    if not cap.isOpened():
                        time.sleep(0.6)
                        continue

                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass

                    with self._url_lock:
                        self._need_reconnect = False

                ok, frame = cap.read()
                if not ok or frame is None:
                    with self._url_lock:
                        self._need_reconnect = True
                    time.sleep(0.08)
                    continue

                self.raw_frames.put(frame, time.time())

            except Exception:
                time.sleep(0.05)

        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    def _refresh_face_db_if_needed(self):
        global FACE_DB_VERSION
        if self._local_face_db_version == FACE_DB_VERSION:
            return
        self._local_face_db_version = FACE_DB_VERSION
    def anti_spoof_pass(self, frame_bgr: np.ndarray, bbox_xyxy: Tuple[int,int,int,int]) -> bool:
        """
        Uses existing detected face bbox (xyxy) so spoof model runs correctly.
        Returns True only if model says REAL with enough confidence.
        If spoof model not ready, return True so system still runs.
        """
        if not ANTI_SPOOF_ENABLED:
            return True

        if self.anti_spoof_model is None or self.anti_spoof_cropper is None:
            return True

        if frame_bgr is None or frame_bgr.size == 0:
            return True

        try:
            x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            if min(w, h) < ANTI_SPOOF_MIN_FACE_SIDE_PX:
                return True

            # Anti spoof repo expects bbox as [x, y, w, h]
            bbox = [x1, y1, w, h]

            prediction = np.zeros((1, 3), dtype=np.float32)

            for model_name in self.anti_spoof_model_files:
                h_input, w_input, model_type, scale = parse_model_name(model_name)
                param = {
                    "org_img": frame_bgr,
                    "bbox": bbox,
                    "scale": scale,
                    "out_w": w_input,
                    "out_h": h_input,
                    "crop": True,
                }
                if scale is None:
                    param["crop"] = False

                img = self.anti_spoof_cropper.crop(**param)
                prediction += self.anti_spoof_model.predict(
                    img,
                    os.path.join(ANTI_SPOOF_MODEL_DIR, model_name),
                )

            label = int(np.argmax(prediction))
            score = float(prediction[0][label])
            
            # ============ NEW TEXTURE CHECK ============
            # Get texture score
            face_crop = frame_bgr[y1:y2, x1:x2]
            texture_score = self.anti_spoof_texture_score(face_crop)
            texture_ok = texture_score > 0.4  # Adjust threshold as needed
            
            # Combined decision: require BOTH model and texture to pass
            model_ok = (label == ANTI_SPOOF_REAL_LABEL) and (score >= ANTI_SPOOF_MIN_REAL_SCORE)
            
            return model_ok and texture_ok
            # ============ END OF NEW CODE ============

        except Exception:
            return True



    def _detect_loop(self):
        while self.running:
            self._refresh_face_db_if_needed()

            frame_data = self.raw_frames.get()
            if frame_data is None:
                time.sleep(0.003)
                continue

            frame, frame_ts = frame_data
            now = time.time()
            if now - self.last_detect_time < DETECTION_INTERVAL:
                time.sleep(0.001)
                continue
            self.last_detect_time = now

            h, w = frame.shape[:2]
            small = cv2.resize(frame, None, fx=PROCESS_SCALE, fy=PROCESS_SCALE)

            # 1) Face detection
            with FACE_ENGINE_LOCK:
                faces = face_engine_rt.detect_faces(small)

            if not faces:
                _set_latest_match(self.cam_name, "no_face", "", "", 0.0)
                with self.latest_faces_lock:
                    self.latest_faces = []
                    self.latest_faces_ts = frame_ts
                time.sleep(0.002)
                continue

            faces = sorted(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                reverse=True,
            )[:4]

            detected: List[Dict] = []
            frame_area = float(max(1, w * h))

            for f in faces:
                sx1, sy1, sx2, sy2 = f.bbox
                x1 = int(sx1 / PROCESS_SCALE)
                y1 = int(sy1 / PROCESS_SCALE)
                x2 = int(sx2 / PROCESS_SCALE)
                y2 = int(sy2 / PROCESS_SCALE)

                x1 = max(0, min(w - 1, x1))
                y1 = max(0, min(h - 1, y1))
                x2 = max(0, min(w, x2))
                y2 = max(0, min(h, y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                # ROI check
                if not face_inside_roi(self.cam_name, x1, y1, x2, y2, w, h):
                    continue

                det_score = float(getattr(f, "det_score", 1.0))
                face_w = x2 - x1
                face_h = y2 - y1
                face_area_ratio = float(face_w * face_h) / frame_area

                if det_score < MIN_DET_SCORE_RTSP:
                    continue
                if min(face_w, face_h) < MIN_FACE_SIZE_RTSP:
                    continue

                # Replace with:
                # 2) Enhanced anti-spoof check with temporal filtering
                # 2) Anti spoof check (enhanced)
                if ANTI_SPOOF_ENABLED:
                    ok_real = self.enhanced_anti_spoof_check(frame, (x1, y1, x2, y2))
                    if not ok_real:
                        # Fake face detected: ignore completely (no bbox, no label, no unknown logging)
                        _set_latest_match(self.cam_name, "spoof", "", "", 0.0)
                        continue

                # if ANTI_SPOOF_ENABLED:
                #     ok_real = self.enhanced_anti_spoof_check(frame, (x1, y1, x2, y2))
                #     if not ok_real:
                #         _set_latest_match(self.cam_name, "spoof", "", "", 0.0)
                #         detected.append({
                #             "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                #             "name": "",
                #             "known": False,
                #             "person_type": "spoof",
                #             "code": None,
                #             "score": 0.0,
                #             "det_score": det_score,
                #             "label": "FAKE",
                #             "spoof": True,
                #         })
                #         continue



                # 3) Embedding
                with FACE_ENGINE_LOCK:
                    emb = face_engine_rt.get_normalized_embedding(f)

                with FACE_DB_LOCK:
                    rec, score = face_db.match_best(emb)

                score_val = float(score) if score is not None else 0.0

                # Decide if this is a partial face (only matters for unknown)
                # Partial decision tuned for 1920x1080:
# Use stronger size check, and a much smaller area ratio threshold.
               
                min_side = min(face_w, face_h)

                # Partial only if face is genuinely small
                is_partial = (min_side < UNKNOWN_PARTIAL_MIN_SIDE_PX) or (face_area_ratio < UNKNOWN_PARTIAL_MIN_AREA_RATIO)



                # Matched case (even if partial, show name if it matches)
                if rec is not None and score_val >= MATCH_THRESHOLD:
                    name = rec.get("name", "Unknown")
                    person_type = (rec.get("person_type") or "employee").lower()
                    code = rec.get("code") or get_user_code_by_name(name)

                    _set_latest_match(self.cam_name, "match", name, code or "", score_val)

                    if code:
                        event_type = "in" if self.cam_name == "inside" else "out"
                        log_attendance(code, name, person_type, event_type, self.cam_name)
                        event_type = "in" if self.cam_name == "inside" else "out"
                        log_attendance(code, name, person_type, event_type, self.cam_name)

                        # NEW: save this user image to disk + DB
                        log_person_capture(
                            person_code=code,
                            person_name=name,
                            person_type=person_type,
                            event_type=event_type,
                            camera=self.cam_name,
                            frame=frame,
                            bbox=(x1, y1, x2, y2),
                        )

                        # Store face crop for tables
                        try:
                            pad = 18
                            cx1 = max(0, x1 - pad)
                            cy1 = max(0, y1 - pad)
                            cx2 = min(w, x2 + pad)
                            cy2 = min(h, y2 + pad)
                            crop = frame[cy1:cy2, cx1:cx2]
                            if crop is not None and crop.size > 0:
                                okc, jpgc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
                                if okc:
                                    with LAST_FACE_LOCK:
                                        LAST_FACE_JPEG[code] = jpgc.tobytes()
                                        LAST_FACE_TS[code] = time.time()
                        except Exception:
                            pass

                    detected.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "name": name,
                        "known": True,
                        "person_type": person_type,
                        "code": code,
                        "score": score_val,
                        "det_score": det_score,
                        "label": (f"{code} {name}" if code else name),
                    })
                    continue

                # Unknown case
                # If partial unknown, show Scanning and do not log unknown yet
                # Unknown case
                # Unknown handling with grace timer
                if is_partial:
                    # Start or extend grace window
                    if now > self.unknown_scan_until:
                        self.unknown_scan_until = now + SCANNING_GRACE_SECONDS

                    # During grace window show Scanning
                    if now <= self.unknown_scan_until:
                        _set_latest_match(self.cam_name, "scanning", "", "", score_val)
                        detected.append({
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "name": "Unknown",
                            "known": False,
                            "person_type": "unknown",
                            "code": None,
                            "score": score_val,
                            "det_score": det_score,
                            "label": "Scanning",
                        })
                        continue

                    # Grace window finished, still partial, now show Unknown
                    _set_latest_match(self.cam_name, "unknown", "", "", score_val)
                    detected.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "name": "Unknown",
                        "known": False,
                        "person_type": "unknown",
                        "code": None,
                        "score": score_val,
                        "det_score": det_score,
                        "label": "Unknown",
                    })
                    continue

                # Full unknown (not partial) must always show Unknown immediately
                self.unknown_scan_until = 0.0
                _set_latest_match(self.cam_name, "unknown", "", "", score_val)

                if score_val < (MATCH_THRESHOLD - 0.05):
                    log_unknown(self.cam_name, frame, (x1, y1, x2, y2))

                detected.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "name": "Unknown",
                    "known": False,
                    "person_type": "unknown",
                    "code": None,
                    "score": score_val,
                    "det_score": det_score,
                    "label": "Unknown",
                })



            with self.latest_faces_lock:
                self.latest_faces = detected
                self.latest_faces_ts = frame_ts

            time.sleep(0.001)



    def _encode_loop(self):
        while self.running:
            frame_data = self.raw_frames.get()
            if frame_data is None:
                time.sleep(0.002)
                continue

            frame, frame_ts = frame_data
            out = frame.copy()
            out = draw_roi_on_frame(out, self.cam_name)

            with self.latest_faces_lock:
                faces_to_draw = list(self.latest_faces)

            for f in faces_to_draw:
                x1, y1, x2, y2 = f["x1"], f["y1"], f["x2"], f["y2"]
                known = bool(f.get("known", False))
                person_type = (f.get("person_type") or "employee").lower()
                code = f.get("code")

                if known:
                    color = (255, 0, 0) if person_type == "visitor" else (0, 255, 0)
                    label = f.get("label") or (f"{code} {f.get('name','')}".strip())
                else:
                    color = (0, 0, 255)
                    label = f.get("label", "Unknown")   # Scanning or Unknown



                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                cv2.putText(out, label, (x1, max(0, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)


            ok, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                jpg_bytes = jpeg.tobytes()
                now = time.time()
                with self.jpeg_lock:
                    # always update live
                    self.latest_jpeg_live = jpg_bytes

                    # security buffer only if enabled
                    if self.delay_seconds > 0:
                        self.annot_buffer.append((now, jpg_bytes))

                        # trim very old frames
                        cutoff = now - (self.delay_seconds + 5.0)
                        while self.annot_buffer and self.annot_buffer[0][0] < cutoff:
                            self.annot_buffer.popleft()

            time.sleep(0.001)


    def get_frame(self) -> Optional[bytes]:
        return self.get_frame_live()




workers: Dict[str, UltraFastCameraWorker] = {
    name: UltraFastCameraWorker(name, url, security_delay_seconds=SECURITY_VIDEO_DELAY_SECONDS)
    for name, url in CAMERA_RTSP.items()
}

@app.on_event("startup")
def startup_all():
    # Load RTSP and ROI from DB
    cfg = get_camera_config()
    if cfg:
        CAMERA_RTSP["inside"] = (cfg.get("inside") or "").strip() or None
        CAMERA_RTSP["outside"] = (cfg.get("outside") or "").strip() or None

        # Load ROI into CAMERA_ROI so face_inside_roi works
        with ROI_LOCK:
            CAMERA_ROI["inside"] = cfg.get("inside_roi")
            CAMERA_ROI["outside"] = cfg.get("outside_roi")

    # Apply RTSP to workers
    apply_camera_config_to_workers()

    # Start workers
    for w in workers.values():
        w.start()

    print("[Startup] RTSP and ROI loaded, workers started")


# ---------------- Pages ----------------

@app.get("/", response_class=HTMLResponse)
async def login_page():
    return _read_html("static/general_login.html")


@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    _s, redir = require_admin(request)
    if redir:
        return redir
    return _read_html("static/register_page.html")

@app.get("/register_page", response_class=HTMLResponse)
async def register_page_alias(request: Request):
    _s, redir = require_admin(request)
    if redir:
        return redir
    return _read_html("static/register_page.html")

@app.get("/go_face_register", response_class=HTMLResponse)
async def go_face_register(request: Request):
    # add your auth check if needed
    with open("static/go_face_register.html", "r", encoding="utf-8") as f:
        return f.read()
    
@app.get("/employee", response_class=HTMLResponse)
async def employee_page(request: Request):
    _s, redir = require_employee(request)
    if redir:
        return redir
    return _read_html("static/employee.html")


@app.get("/hr", response_class=HTMLResponse)
async def hr_page(request: Request):
    _s, redir = require_hr(request)
    if redir:
        return redir
    return _read_html("static/hr.html")



@app.get("/security", response_class=HTMLResponse)
async def security_page(request: Request):
    _s, redir = require_security(request)
    if redir:
        return redir
    return _read_html("static/security.html")


@app.get("/logout")
async def logout_page(request: Request):
    token = request.cookies.get("sf_session")
    if token and token in SESSIONS:
        try:
            del SESSIONS[token]
        except Exception:
            pass
    resp = RedirectResponse(url="/", status_code=302)
    resp.delete_cookie("sf_session")
    return resp

async def _read_payload_any(request: Request) -> Dict:
    """
    Supports both FormData and JSON payloads.
    Returns a normal dict.
    """
    try:
        form = await request.form()
        if form:
            return dict(form)
    except Exception:
        pass

    try:
        js = await request.json()
        if isinstance(js, dict):
            return js
    except Exception:
        pass

    return {}

# ---------------- Auth ----------------

@app.post("/api/login")
async def api_login(username: str = Form(...), password: str = Form(...)):
    username = (username or "").strip()
    password = (password or "").strip()

    # Admin login (fixed)
    if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
        token = create_session(username=ADMIN_USERNAME, role="admin")
    
        redirect = "/register" if has_camera_config() else "/setup"
        resp = JSONResponse({"ok": True, "role": "admin", "redirect": redirect})
        resp.set_cookie("sf_session", token, httponly=True, samesite="lax")
        return resp

    u = get_user_by_username(username)
    if not u:
        return JSONResponse({"ok": False, "message": "Invalid username or password"}, status_code=401)
    if not verify_password(password, u["password_hash"]):
        return JSONResponse({"ok": False, "message": "Invalid username or password"}, status_code=401)

    role = (u["role"] or "").lower()
    token = create_session(username=u["username"], role=role)

    if role == "employee":
        redirect = "/employee"
    elif role == "hr":
        redirect = "/hr"
    elif role == "security":
        redirect = "/security"
    elif role == "admin":
        redirect = "/register" if has_camera_config() else "/setup"

    else:
        redirect = "/employee"

    resp = JSONResponse({"ok": True, "role": role, "redirect": redirect})
    resp.set_cookie("sf_session", token, httponly=True, samesite="lax")
    return resp



# ---------------- Stream APIs ----------------

@app.get("/api/cam_stream")
def cam_stream(camera: str = "inside"):
    worker = workers.get(camera)
    if not worker:
        return JSONResponse({"ok": False, "message": "camera not found"}, status_code=404)

    def gen():
        boundary = b"--frame\r\n"
        while True:
            jpg = worker.get_frame_live()
            if not jpg:
                time.sleep(0.02)
                continue
            yield boundary
            yield b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.02)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/security/cam_stream")
def security_cam_stream(camera: str = "inside"):
    worker = workers.get(camera)
    if not worker:
        return JSONResponse({"ok": False, "message": "camera not found"}, status_code=404)

    def gen():
        boundary = b"--frame\r\n"
        while True:
            jpg = worker.get_frame_security_delayed()
            if not jpg:
                time.sleep(0.02)
                continue
            yield boundary
            yield b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")



@app.get("/api/cam_snapshot")
async def cam_snapshot(camera: str = Query("inside", pattern="^(inside|outside)$")):
    worker = workers[camera]
    frame = worker.get_frame()
    if frame is None:
        return JSONResponse({"ok": False, "message": "No frame available"}, status_code=503)
    return Response(content=frame, media_type="image/jpeg")

def _encode_jpeg(frame: np.ndarray, quality: int = 70) -> Optional[bytes]:
    try:
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if ok:
            return jpeg.tobytes()
    except Exception:
        pass
    return None


@app.get("/api/cam_stream_raw")
async def cam_stream_raw(camera: str = Query(..., pattern="^(inside|outside)$")):
    worker = workers[camera]
    boundary = "frame"

    async def gen():
        while True:
            data = worker.raw_frames.get()   # raw frame, no overlay
            if data:
                frame, _ts = data
                jpeg = _encode_jpeg(frame, quality=70)
                if jpeg:
                    yield (
                        b"--" + boundary.encode()
                        + b"\r\nContent-Type: image/jpeg\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
            await asyncio.sleep(0.01)

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


@app.get("/api/cam_snapshot_raw")
async def cam_snapshot_raw(camera: str = Query("inside", regex="^(inside|outside)$")):
    worker = workers[camera]
    data = worker.raw_frames.get()
    if not data:
        return JSONResponse({"ok": False, "message": "No frame available"}, status_code=503)

    frame, _ts = data
    jpeg = _encode_jpeg(frame, quality=80)
    if not jpeg:
        return JSONResponse({"ok": False, "message": "Encode failed"}, status_code=500)

    return Response(content=jpeg, media_type="image/jpeg")


# ---------------- NEW: Recognition status API ----------------

@app.get("/api/recognition_status")
async def api_recognition_status(camera: str = Query("inside", pattern="^(inside|outside)$")):
    data = _get_latest_match(camera)
    return {"ok": True, **data}


@app.get("/api/hr/employee_daily_summary")
async def api_hr_employee_daily_summary(request: Request, limit: int = Query(200, ge=1, le=600)):
    _s, err = require_hr_json(request)
    if err:
        return err
    rows = get_daily_summary_by_type("employee", limit=limit)
    return {"ok": True, "rows": rows}


@app.get("/api/hr/visitor_daily_summary")
async def api_hr_visitor_daily_summary(request: Request, limit: int = Query(200, ge=1, le=600)):
    _s, err = require_hr_json(request)
    if err:
        return err
    rows = get_daily_summary_by_type("visitor", limit=limit)
    return {"ok": True, "rows": rows}

@app.get("/api/hr/captures_recent")
async def api_hr_captures_recent(request: Request, limit: int = Query(120, ge=1, le=500)):
    _s, err = require_hr_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, person_code, person_name, role, person_type, event_type, camera, ts
        FROM person_captures
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    out = []
    for r in rows:
        iid = int(r["id"])
        out.append(
            {
                "person": r.get("person_name") or "",
                "person_code": r.get("person_code") or "",
                "role": (r.get("role") or "").lower(),
                "person_type": (r.get("person_type") or "").lower(),
                "event": (r.get("event_type") or "").upper(),
                "time": _fmt_time_iso(r.get("ts") or ""),
                "date": _fmt_date_iso(r.get("ts") or ""),
                "camera": (r.get("camera") or ""),
                "capture_url": f"/api/hr/capture_image_by_id?id={iid}&ts={int(time.time())}",
            }
        )
    return {"ok": True, "rows": out}


@app.get("/api/hr/capture_image_by_id")
async def api_hr_capture_image_by_id(request: Request, id: int = Query(..., ge=1)):
    _s, err = require_hr_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT image_path FROM person_captures WHERE id=?", (id,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=404)

    path = row["image_path"]
    if not os.path.exists(path):
        return Response(status_code=404)

    try:
        with open(path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except Exception:
        return Response(status_code=500)


@app.get("/api/security/capture_image_by_id")
async def api_security_capture_image_by_id(request: Request, id: int = Query(..., ge=1)):
    _s, err = require_security_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT image_path FROM person_captures WHERE id=?", (id,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=404)

    path = row["image_path"]
    if not os.path.exists(path):
        return Response(status_code=404)

    try:
        with open(path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except Exception:
        return Response(status_code=500)
 
# @app.get("/api/hr/unknown_recent")
# async def api_hr_unknown_recent(request: Request, limit: int = Query(120, ge=1, le=500)):
#     _s, err = require_hr_json(request)
#     if err:
#         return err

#     conn = db_conn()
#     cur = conn.cursor()
#     cur.execute(
#         "SELECT id, camera, ts FROM unknown_logs ORDER BY id DESC LIMIT ?",
#         (limit,),
#     )
#     rows = [dict(r) for r in cur.fetchall()]
#     conn.close()

#     out = []
#     for r in rows:
#         iid = int(r["id"])
#         out.append(
#             {
#                 "time": _fmt_time_iso(r.get("ts") or ""),
#                 "date": _fmt_date_iso(r.get("ts") or ""),
#                 "camera": (r.get("camera") or "").capitalize() + " area" if r.get("camera") else "",
#                 "capture_url": f"/api/hr/unknown_image?id={iid}&ts={int(time.time())}",
#             }
#         )
#     return {"ok": True, "rows": out}


@app.get("/api/hr/capture_image")
async def api_hr_capture_image(request: Request, code: str = Query(...)):
    _s, err = require_hr_json(request)
    if err:
        return err

    person_code = (code or "").strip()

    # 1) try memory first
    with LAST_FACE_LOCK:
        jpg = LAST_FACE_JPEG.get(person_code)
    if jpg:
        return Response(content=jpg, media_type="image/jpeg")

    # 2) fallback to last saved file
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT image_path FROM person_captures WHERE person_code=? ORDER BY id DESC LIMIT 1",
        (person_code,),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=204)

    path = row["image_path"]
    if not os.path.exists(path):
        return Response(status_code=204)

    try:
        with open(path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except Exception:
        return Response(status_code=500)



@app.get("/api/hr/unknown_image")
async def api_hr_unknown_image(request: Request, id: int = Query(..., ge=1)):
    _s, err = require_hr_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT image_path FROM unknown_logs WHERE id=?", (id,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=404)

    path = row["image_path"]
    if not os.path.exists(path):
        return Response(status_code=404)

    try:
        with open(path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except Exception:
        return Response(status_code=500)


# ---------------- Employee APIs ----------------
def _get_employee_user_from_session(request: Request) -> Optional[Dict]:
    token = request.cookies.get("sf_session")
    s = get_session(token)
    if not s:
        return None
    username = (s.get("username") or "").strip()
    if not username:
        return None
    return get_user_by_username(username)


@app.get("/api/employee/recent_events")
async def api_employee_recent_events(request: Request, limit: int = Query(80, ge=1, le=200)):
    _s, err = require_employee_json(request)
    if err:
        return err

    u = _get_employee_user_from_session(request)
    if not u:
        return {"ok": True, "registered": False, "rows": []}

    code = (u.get("person_code") or "").strip()
    if not code:
        return {"ok": True, "registered": False, "rows": []}

    registered = is_face_registered(code)

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT person_name, person_type, event_type, camera, ts
        FROM attendance_logs
        WHERE person_code=?
        ORDER BY id DESC
        LIMIT ?
        """,
        (code, limit),
    )
    rows = cur.fetchall()
    conn.close()

    out = []
    now_ts = int(time.time())
    for r in rows:
        out.append(
            {
                "person": r["person_name"] or "",
                "person_code": code,
                "person_type": (r["person_type"] or "employee").lower(),
                "event": (r["event_type"] or "").upper(),
                "time": _fmt_time_iso(r["ts"] or ""),
                "date": _fmt_date_iso(r["ts"] or ""),
                "camera": r["camera"] if "camera" in r.keys() else "",
                # employee can fetch their own latest capture
                "capture_url": f"/api/employee/capture_image?code={code}&ts={now_ts}",
            }
        )

    return {"ok": True, "registered": registered, "rows": out}


@app.get("/api/employee/daily_summary")
async def api_employee_daily_summary(request: Request, limit: int = Query(200, ge=1, le=400)):
    _s, err = require_employee_json(request)
    if err:
        return err

    u = _get_employee_user_from_session(request)
    if not u:
        return {"ok": True, "registered": False, "rows": []}

    code = (u.get("person_code") or "").strip()
    if not code:
        return {"ok": True, "registered": False, "rows": []}

    registered = is_face_registered(code)

    rows = get_daily_summary_for_code(code, limit=limit)

    # sort latest date first (dd.mm.yyyy)
    rows_sorted = sorted(
        rows,
        key=lambda x: ddmmyyyy_to_epoch(x.get("date", "")),
        reverse=True,
    )

    return {"ok": True, "registered": registered, "rows": rows_sorted}


def ddmmyyyy_to_epoch(ddmmyyyy: str) -> int:
    try:
        d, m, y = ddmmyyyy.split(".")
        return int(datetime.datetime(int(y), int(m), int(d)).timestamp())
    except Exception:
        return 0


@app.get("/api/employee/capture_image")
async def api_employee_capture_image(request: Request, code: str = Query(...)):
    _s, err = require_employee_json(request)
    if err:
        return err

    u = _get_employee_user_from_session(request)
    if not u:
        return Response(status_code=403)

    my_code = (u.get("person_code") or "").strip()
    want_code = (code or "").strip()
    if not my_code or want_code != my_code:
        return Response(status_code=403)

    # 1) memory cache first
    with LAST_FACE_LOCK:
        jpg = LAST_FACE_JPEG.get(want_code)
    if jpg:
        return Response(content=jpg, media_type="image/jpeg")

    # 2) fallback to last saved capture file from DB
    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT image_path FROM person_captures WHERE person_code=? ORDER BY id DESC LIMIT 1",
        (want_code,),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=204)

    path = row["image_path"] if isinstance(row, sqlite3.Row) else (row[0] if row else "")
    if not path or not os.path.exists(path):
        return Response(status_code=204)

    try:
        with open(path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except Exception:
        return Response(status_code=500)


# ---------------- Security APIs ----------------

# SECURITY: recent captures (employee/visitor only) with IN OUT collapse per person
@app.get("/api/security/captures_recent")
async def api_security_captures_recent(request: Request, limit: int = Query(120, ge=1, le=500)):
    _s, err = require_security_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, person_code, person_name, role, person_type, event_type, camera, ts
        FROM person_captures
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    # IMPORTANT: filter in ASC time order, then reverse back
    rows_asc = list(reversed(rows))  # oldest -> newest
    filtered = []
    last_event_by_code = {}

    for r in rows_asc:
        code = (r.get("person_code") or "").strip()
        event = (r.get("event_type") or "").upper().strip()

        if code:
            prev = last_event_by_code.get(code)
            if prev == event:
                # skip repeated IN IN IN or OUT OUT OUT
                continue
            last_event_by_code[code] = event

        filtered.append(r)

    rows = list(reversed(filtered))  # newest -> oldest (for UI)

    out = []
    for r in rows:
        iid = int(r.get("id") or 0)
        out.append(
            {
                "person": r.get("person_name") or "",
                "person_code": (r.get("person_code") or "").strip(),
                "role": (r.get("role") or "").lower(),
                "person_type": (r.get("person_type") or "").lower(),
                "event": (r.get("event_type") or "").upper(),
                "time": _fmt_time_iso(r.get("ts") or ""),
                "date": _fmt_date_iso(r.get("ts") or ""),
                "camera": (r.get("camera") or ""),
                "capture_url": f"/api/security/capture_image_by_id?id={iid}&ts={int(time.time())}" if iid else "",
            }
        )

    return {"ok": True, "rows": out}


# SECURITY: recent events (employee/visitor + unknown) with IN OUT collapse per person
@app.get("/api/security/recent_events")
async def api_security_recent_events(request: Request, limit: int = Query(120, ge=1, le=400)):
    _s, err = require_security_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()

    out: List[Dict] = []

    # 1) Employee and visitor (collapse repeated same event per person_code)
    cur.execute(
        """
        SELECT id, person_code, person_name, person_type, event_type, camera, ts
        FROM person_captures
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    prows = [dict(r) for r in cur.fetchall()]

    # IMPORTANT: filter in ASC time order, then reverse back
    prows_asc = list(reversed(prows))  # oldest -> newest
    filtered = []
    last_event_by_code = {}

    for r in prows_asc:
        person_code = (r.get("person_code") or "").strip()
        event = (r.get("event_type") or "").upper().strip()

        if person_code:
            prev = last_event_by_code.get(person_code)
            if prev == event:
                continue
            last_event_by_code[person_code] = event

        filtered.append(r)

    prows = list(reversed(filtered))  # newest -> oldest (for UI)

    for r in prows:
        pid = int(r.get("id") or 0)
        ptype = (r.get("person_type") or "employee").lower()
        event = (r.get("event_type") or "").upper().strip()
        person_code = (r.get("person_code") or "").strip()

        out.append(
            {
                "person": r.get("person_name") or "",
                "person_code": person_code,
                "person_type": ptype,
                "event": event,
                "time": _fmt_time_iso(r.get("ts") or ""),
                "date": _fmt_date_iso(r.get("ts") or ""),
                "camera": r.get("camera") or "",
                "capture_url": f"/api/security/capture_image_by_id?id={pid}&ts={int(time.time())}" if pid else "",
                "_ts": r.get("ts") or "",
            }
        )

    # 2) Unknown with capture image (no collapse needed)
    cur.execute(
        """
        SELECT id, camera, ts
        FROM unknown_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    urows = [dict(r) for r in cur.fetchall()]

    for r in urows:
        iid = int(r.get("id") or 0)
        out.append(
            {
                "person": "Unknown",
                "person_code": "",
                "person_type": "unknown",
                "event": "SEEN",
                "time": _fmt_time_iso(r.get("ts") or ""),
                "date": _fmt_date_iso(r.get("ts") or ""),
                "camera": r.get("camera") or "",
                "capture_url": f"/api/security/unknown_image?id={iid}&ts={int(time.time())}" if iid else "",
                "_ts": r.get("ts") or "",
            }
        )

    conn.close()

    # Sort latest first using raw ts (employee/visitor + unknown together)
    out.sort(key=lambda x: x.get("_ts") or "", reverse=True)

    # Remove private sort key
    for x in out:
        x.pop("_ts", None)

    return {"ok": True, "rows": out[:limit]}




@app.get("/api/security/visitor_daily_summary")
async def api_security_visitor_daily_summary(request: Request, limit: int = Query(200, ge=1, le=600)):
    _s, err = require_security_json(request)
    if err:
        return err
    rows = get_daily_summary_by_type("visitor", limit=limit)
    return {"ok": True, "rows": rows}


@app.get("/api/security/unknown_recent")
async def api_security_unknown_recent(request: Request, limit: int = Query(120, ge=1, le=500)):
    _s, err = require_security_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, camera, ts FROM unknown_logs ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    out = []
    for r in rows:
        iid = int(r["id"])
        out.append(
            {
                "time": _fmt_time_iso(r.get("ts") or ""),
                "date": _fmt_date_iso(r.get("ts") or ""),
                "camera": (r.get("camera") or "").capitalize() + " area" if r.get("camera") else "",
                "capture_url": f"/api/security/unknown_image?id={iid}&ts={int(time.time())}",
            }
        )
    return {"ok": True, "rows": out}

from fastapi.responses import FileResponse
from fastapi import Query
import os
from fastapi.responses import FileResponse

@app.get("/api/employee/capture_by_id")
async def api_employee_capture_by_id(request: Request, id: int = Query(..., ge=1), ts: int = Query(0)):
    _s, err = require_employee_json(request)
    if err:
        return err

    u = _get_employee_user_from_session(request)
    if not u:
        return Response(status_code=403)

    my_code = (u.get("person_code") or "").strip()
    if not my_code:
        return Response(status_code=403)

    conn = db_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT person_code, image_path FROM person_captures WHERE id=?",
        (id,),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=404)

    if row["person_code"] != my_code:
        return Response(status_code=403)

    p = os.path.abspath((row["image_path"] or "").strip())
    if not p or not os.path.exists(p):
        return Response(status_code=404)

    return FileResponse(
        p,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"},
    )


@app.get("/api/security/unknown_image")
async def api_security_unknown_image(request: Request, id: int = Query(..., ge=1)):
    _s, err = require_security_json(request)
    if err:
        return err

    conn = db_conn()
    cur = conn.cursor()
    cur.execute("SELECT image_path FROM unknown_logs WHERE id=?", (id,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return Response(status_code=404)

    path = row["image_path"]
    if not os.path.exists(path):
        return Response(status_code=404)

    try:
        with open(path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="image/jpeg")
    except Exception:
        return Response(status_code=500)


# ---------------- Admin APIs ----------------

@app.post("/api/admin/create_user")
async def api_admin_create_user(
    request: Request,
    role: str = Form(...),
    person_name: str = Form(...),
    person_code: str = Form(...),
    mobile: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
):
    _s, err = require_admin_json(request)
    if err:
        return err

    role = (role or "").strip().lower()
    person_name = (person_name or "").strip()
    person_code = (person_code or "").strip()
    mobile = (mobile or "").strip()
    username = (username or "").strip()
    password = (password or "").strip()

    allowed_roles = {"hr", "security", "employee", "visitor"}
    if role not in allowed_roles:
        return JSONResponse({"ok": False, "message": "Invalid role"}, status_code=400)

    if not person_name or not person_code or not mobile or not username or not password:
        return JSONResponse({"ok": False, "message": "All fields are required"}, status_code=400)

    conn = db_conn()
    cur = conn.cursor()

    cur.execute("SELECT id FROM users WHERE username = ?", (username,))
    if cur.fetchone():
        conn.close()
        return JSONResponse({"ok": False, "message": "Username already exists"}, status_code=409)

    cur.execute("SELECT id FROM users WHERE person_code = ?", (person_code,))
    if cur.fetchone():
        conn.close()
        return JSONResponse({"ok": False, "message": "ID already exists"}, status_code=409)

    pw_hash = hash_password(password)
    cur.execute(
        "INSERT INTO users (role, person_name, person_code, mobile, username, password_hash, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (role, person_name, person_code, mobile, username, pw_hash, datetime.datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()

    # NEW: ensure Faces tab shows this user with samples 0
    try:
        with FACE_DB_LOCK:
            face_db.upsert_person_meta_only(
                person_code=person_code,
                name=person_name,
                person_type=role,
            )
    except Exception as e:
        # user created successfully, but face placeholder failed
        return JSONResponse(
            {"ok": True, "message": f"User created, but face db sync failed: {e}", "person_code": person_code},
            status_code=200,
        )

    return {"ok": True, "message": "User created", "person_code": person_code}


@app.get("/api/admin/users")
async def api_admin_users(request: Request):
    _s, err = require_admin_json(request)
    if err:
        return err
    return {"ok": True, "users": list_users()}

@app.post("/api/admin/user_update")
@app.post("/api/admin/user_update/")
async def api_admin_user_update(
    request: Request,
    user_id: Optional[int] = Form(None),
    role: Optional[str] = Form(None),
    person_name: Optional[str] = Form(None),
    person_code: Optional[str] = Form(None),
    mobile: Optional[str] = Form(None),
    username: Optional[str] = Form(None),
):
    _s, err = require_admin_json(request)
    if err:
        return err

    if user_id is None or role is None or person_name is None or person_code is None or mobile is None or username is None:
        payload = await _read_payload_any(request)
        user_id = user_id if user_id is not None else payload.get("user_id")
        role = role if role is not None else payload.get("role")
        person_name = person_name if person_name is not None else payload.get("person_name")
        person_code = person_code if person_code is not None else payload.get("person_code")
        mobile = mobile if mobile is not None else payload.get("mobile")
        username = username if username is not None else payload.get("username")

    try:
        user_id = int(user_id)
    except Exception:
        return JSONResponse({"ok": False, "message": "user_id required"}, status_code=400)

    role = (role or "").strip().lower()
    person_name = (person_name or "").strip()
    person_code = (person_code or "").strip()
    mobile = (mobile or "").strip()
    username = (username or "").strip()

    allowed_roles = {"hr", "security", "employee", "visitor"}
    if role not in allowed_roles:
        return JSONResponse({"ok": False, "message": "Invalid role"}, status_code=400)

    if not person_name or not person_code or not mobile or not username:
        return JSONResponse({"ok": False, "message": "All fields are required"}, status_code=400)

    # ✅ Get old code before update
    old_code = ""
    try:
        conn = db_conn()
        cur = conn.cursor()
        cur.execute("SELECT person_code FROM users WHERE id = ?", (user_id,))
        row = cur.fetchone()
        conn.close()
        if row and row[0]:
            old_code = str(row[0]).strip()
    except Exception:
        old_code = ""

    ok, msg = update_user(user_id, role, person_name, person_code, mobile, username)

    # ✅ Sync Face DB after user update
    if ok:
        try:
            with FACE_DB_LOCK:
                if old_code and old_code != person_code:
                    face_db.rename_person_code(old_code, person_code)

                face_db.upsert_person_meta_only(
                    person_code=person_code,
                    name=person_name,
                    person_type=role,
                )
        except Exception as e:
            return JSONResponse({"ok": True, "message": f"{msg} (face db sync failed: {e})"}, status_code=200)

    return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 400)




@app.post("/api/admin/user_delete")
@app.post("/api/admin/user_delete/")
async def api_admin_user_delete(request: Request, user_id: Optional[int] = Form(None)):
    _s, err = require_admin_json(request)
    if err:
        return err

    if user_id is None:
        payload = await _read_payload_any(request)
        user_id = payload.get("user_id")

    try:
        user_id = int(user_id)
    except Exception:
        return JSONResponse({"ok": False, "message": "user_id required"}, status_code=400)

    ok, msg = delete_user(user_id)
    return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 404)


@app.post("/api/admin/user_reset_password")
@app.post("/api/admin/user_reset_password/")
async def api_admin_user_reset_password(request: Request, user_id: Optional[int] = Form(None)):
    _s, err = require_admin_json(request)
    if err:
        return err

    if user_id is None:
        payload = await _read_payload_any(request)
        user_id = payload.get("user_id")

    try:
        user_id = int(user_id)
    except Exception:
        return JSONResponse({"ok": False, "message": "user_id required"}, status_code=400)

    ok, msg = reset_user_password(user_id, new_password="123456")
    return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 404)

@app.post("/api/rtsp_test")
async def api_rtsp_test(request: Request):
    _s, err = require_admin_json(request)
    if err:
        return err

    payload = await request.json()
    inside = (payload.get("inside") or "").strip()
    outside = (payload.get("outside") or "").strip()

    if not inside or not outside:
        return {"ok": False, "message": "Missing RTSP URLs"}

    def try_open_and_read(url: str):
        # also try swapping s1 and s2 because many NVRs differ
        candidates = [url]
        if "/s1/" in url:
            candidates.append(url.replace("/s1/", "/s2/"))
        if "/s2/" in url:
            candidates.append(url.replace("/s2/", "/s1/"))

        for u in candidates:
            cap = cv2.VideoCapture(u, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            if not cap.isOpened():
                cap.release()
                continue

            ok_read = False
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    ok_read = True
                    break

            cap.release()

            if ok_read:
                return True, u

        return False, ""

    ok_in, used_in = try_open_and_read(inside)
    if not ok_in:
        return {"ok": False, "message": "Inside camera failed. Check channel and stream type (s1 or s2)."}

    ok_out, used_out = try_open_and_read(outside)
    if not ok_out:
        return {"ok": False, "message": "Outside camera failed. Check channel and stream type (s1 or s2)."}

    return {
        "ok": True,
        "message": "Both RTSP streams are working",
        "inside_used": used_in,
        "outside_used": used_out,
    }

@app.post("/api/rtsp_config")
async def api_rtsp_config(request: Request):
    _s, err = require_admin_json(request)
    if err:
        return err

    payload = await request.json()
    inside = (payload.get("inside") or "").strip()
    outside = (payload.get("outside") or "").strip()

    if not inside or not outside:
        return {"ok": False, "message": "RTSP URLs required"}

    set_camera_config(inside, outside)

    CAMERA_RTSP["inside"] = inside
    CAMERA_RTSP["outside"] = outside

    # apply to workers
    for name, w in workers.items():
        with w._url_lock:
            w._url = CAMERA_RTSP[name]
            w._need_reconnect = True

    return {"ok": True, "message": "RTSP saved and connected", "redirect": "/register"}

# @app.get("/setup", response_class=HTMLResponse)
# async def setup_page(request: Request):
#     _s, redir = require_admin(request)
#     if redir:
#         return redir

#     if has_camera_config():
#         return RedirectResponse(url="/register", status_code=302)

#     return _read_html("static/login.html")

@app.get("/setup", response_class=HTMLResponse)
async def setup_page(request: Request):
    _s, redir = require_admin(request)
    if redir:
        return redir
    return _read_html("static/login.html")

# ---------------- Registration quality gates ----------------

REG_MAX_FACES = 1

REG_BLUR_LAPLACIAN_MIN = 30   # blur threshold
REG_BRIGHTNESS_MIN = 40.0
REG_BRIGHTNESS_MAX = 220.0

REG_DUPLICATE_SIM_MAX = 0.995
REG_CAPTURE_COOLDOWN = 0.12

def _laplacian_blur_score(bgr):
    if bgr is None or bgr.size == 0:
        return 0.0
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())

def _brightness_score(bgr):
    if bgr is None or bgr.size == 0:
        return 0.0
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(g.mean())

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return float(np.dot(a, b) / ((np.linalg.norm(a)+1e-9)*(np.linalg.norm(b)+1e-9)))

# ---------------- Registration APIs ----------------

# ---------------- Registration APIs ----------------

registrations: Dict[str, List[np.ndarray]] = {}
registration_similarity: Dict[str, List[Dict]] = {}

_last_reg_ts: Dict[str, float] = {}
_last_reg_emb: Dict[str, np.ndarray] = {}

def _registration_hint(frame_w: int, frame_h: int, x1: int, y1: int, x2: int, y2: int, det_score: float) -> str:
    face_w = x2 - x1
    face_h = y2 - y1
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    if det_score < MIN_DET_SCORE_REG:
        return "Face not clear. Improve light and look at camera"
    if min(face_w, face_h) < MIN_FACE_SIZE_REG:
        return "Move closer to camera"

    margin_x = int(frame_w * 0.15)
    margin_y = int(frame_h * 0.18)
    if cx < margin_x:
        return "Move face to right"
    if cx > frame_w - margin_x:
        return "Move face to left"
    if cy < margin_y:
        return "Move face down"
    if cy > frame_h - margin_y:
        return "Move face up"

    return "Good. Turn head left and right slowly"


def _compute_registration_similarity(person_code: str, mean_emb: np.ndarray) -> List[Dict]:
    u = get_user_by_code(person_code)
    exclude_name = (u.get("person_name") or "").strip() if u else None

    with FACE_DB_LOCK:
        sims = face_db.top_similar_people(mean_emb, top_k=5, exclude_name=exclude_name)

    out = []
    for s in sims:
        nm = (s.get("name") or "").strip()
        if not nm:
            continue
        out.append(
            {
                "name": nm,
                "code": str(s.get("code", "")),
                "percent": float(s.get("percent", 0.0)),
                "score": float(s.get("score", 0.0)),
            }
        )
    return out

def _final_similarity_result(similar_people: List[Dict]) -> Dict:
    """
    Returns final decision after 240 samples:
    - If top percent is very low, treat as new face
    - Else show best match with percent
    """
    if not similar_people:
        return {
            "is_new": True,
            "message": "Final result: New face. No similar person found",
            "best_name": "",
            "best_code": "",
            "best_percent": 0.0,
        }

    top = similar_people[0]
    best_name = (top.get("name") or "").strip()
    best_code = (top.get("code") or "").strip()
    best_percent = float(top.get("percent") or 0.0)

    # You can tune this threshold for your project
    # Example: if below 30 percent, treat as new face
    NEW_FACE_PERCENT_THRESHOLD = 30.0

    if best_percent < NEW_FACE_PERCENT_THRESHOLD:
        return {
            "is_new": True,
            "message": f"Final result: New face. Closest is {best_name} at {best_percent:.1f} percent",
            "best_name": best_name,
            "best_code": best_code,
            "best_percent": best_percent,
        }

    return {
        "is_new": False,
        "message": f"Final result: This face is similar to {best_name} at {best_percent:.1f} percent",
        "best_name": best_name,
        "best_code": best_code,
        "best_percent": best_percent,
    }


def _fail_payload(person_code: str, message: str, hint: str, reason_code: str, metrics: Optional[Dict] = None):
    captured_now = len(registrations.get(person_code, []))
    needed = REG_TOTAL_SAMPLES
    remaining = max(0, needed - captured_now)
    phase = _phase_info(captured_now)

    return {
        "ok": False,
        "message": message,
        "hint": hint,
        "reason_code": reason_code,
        "metrics": metrics or {},
        "captured": captured_now,
        "needed": needed,
        "remaining": remaining,
        "phase": phase,
        "similar_people": registration_similarity.get(person_code, []),
    }



@app.post("/api/register_frame")
@app.post("/api/register_frame/")
@app.post("/register_frame")
@app.post("/register_frame/")
async def register_frame(
    request: Request,
    person_code: str = Form(...),
    image: UploadFile = File(...),
):
    _s, err = require_admin_json(request)
    if err:
        return err

    person_code = (person_code or "").strip()
    if not person_code:
        return JSONResponse({"ok": False, "message": "ID is required"}, status_code=400)

    u = get_user_by_code(person_code)
    if not u:
        return JSONResponse({"ok": False, "message": "ID not found. Create user first"}, status_code=404)

    now = time.time()
    last_ts = _last_reg_ts.get(person_code, 0.0)
    if (now - last_ts) < REG_CAPTURE_COOLDOWN:
        return _fail_payload(
            person_code,
            "Hold steady",
            "Keep your face steady for a moment",
            "COOLDOWN",
            metrics={"cooldown": REG_CAPTURE_COOLDOWN, "delta": now - last_ts},
        )

    contents = await image.read()
    frame = decode_image_to_frame(contents)
    if frame is None:
        return JSONResponse({"ok": False, "message": "Could not decode image"}, status_code=400)

    h, w = frame.shape[:2]

    # 1) MULTIPLE FACE CHECK
    with FACE_ENGINE_LOCK:
        faces_all = face_engine_reg.detect_faces(frame)
        if not faces_all:
            return _fail_payload(
                person_code,
                "No face detected",
                "Look at camera and improve light",
                "NO_FACE",
                metrics={"faces_count": 0},
            )

    if len(faces_all) > REG_MAX_FACES:
        return _fail_payload(
            person_code,
            "Multiple faces detected",
            "Only one person should be visible inside the frame",
            "MULTI_FACE",
            metrics={"faces_count": len(faces_all)},
        )

    face = faces_all[0]

    # bbox and det_score
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    ww, hh = x2 - x1, y2 - y1
    det_score = float(getattr(face, "det_score", 1.0))

    # 0) ROI CHECK (inside camera only)
    if not face_inside_roi("inside", x1, y1, x2, y2, w, h):
        return _fail_payload(
            person_code,
            "Face outside region",
            "Bring your face inside the selected region",
            "OUTSIDE_ROI",
            metrics={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        )

    hint = _registration_hint(w, h, x1, y1, x2, y2, det_score)

    # 2) SMALL FACE
    if min(ww, hh) < MIN_FACE_SIZE_REG:
        return _fail_payload(
            person_code,
            "Face too small",
            "Move closer to camera",
            "SMALL_FACE",
            metrics={"face_w": ww, "face_h": hh, "det_score": det_score},
        )

    # 3) LOW DET SCORE
    if det_score < MIN_DET_SCORE_REG:
        return _fail_payload(
            person_code,
            "Face not clear",
            "Improve light and keep face steady",
            "LOW_DET_SCORE",
            metrics={"det_score": det_score, "face_w": ww, "face_h": hh},
        )

    # crop for blur, brightness
    pad = 8
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    crop = frame[cy1:cy2, cx1:cx2]

    blur = _laplacian_blur_score(crop)
    if blur < REG_BLUR_LAPLACIAN_MIN:
        return _fail_payload(
            person_code,
            "Face blurry",
            "Hold still and avoid quick movement",
            "BLUR",
            metrics={"blur": blur, "det_score": det_score, "face_w": ww, "face_h": hh},
        )

    bright = _brightness_score(crop)
    if bright < REG_BRIGHTNESS_MIN:
        return _fail_payload(
            person_code,
            "Too dark",
            "Turn on light or face the light source",
            "DARK",
            metrics={"brightness": bright, "blur": blur},
        )

    if bright > REG_BRIGHTNESS_MAX:
        return _fail_payload(
            person_code,
            "Too bright",
            "Avoid direct light. Reduce glare",
            "BRIGHT",
            metrics={"brightness": bright, "blur": blur},
        )

    # embedding
    emb = face_engine_reg.get_normalized_embedding(face)
        # 5) LIVE SIMILARITY FOR REGISTER PAGE
    with FACE_DB_LOCK:
        live_rec, live_score = face_db.match_best(emb)

    live_score_val = float(live_score) if live_score is not None else 0.0

    if live_rec is not None and live_score_val >= MATCH_THRESHOLD:
        live_name = (live_rec.get("name") or "").strip()
        live_code = (live_rec.get("code") or "").strip() or get_user_code_by_name(live_name) or ""

        # Update status store so /api/recognition_status shows correct info
        _set_latest_match("inside", "match", live_name, live_code, live_score_val)

        live_match = {
            "status": "match",
            "name": live_name,
            "code": live_code,
            "similarity": live_score_val,
        }
    else:
        # If face exists but not matching anyone, show unknown (not no_face)
        _set_latest_match("inside", "unknown", "", "", live_score_val)

        live_match = {
            "status": "unknown",
            "name": "",
            "code": "",
            "similarity": live_score_val,
        }

    if emb is None:
        return _fail_payload(
            person_code,
            "Face embedding failed",
            "Try again with better light",
            "EMB_FAIL",
            metrics={"det_score": det_score},
        )

    # 4) DUPLICATE POSE CHECK
    last_emb = _last_reg_emb.get(person_code)
    if last_emb is not None:
        sim = _cosine_sim(emb, last_emb)
        if sim >= REG_DUPLICATE_SIM_MAX:
            phase_now = _phase_info(len(registrations.get(person_code, [])))
            dup_hint = phase_now.get("hint") or "Change head pose slightly"
            return _fail_payload(
                person_code,
                "Same pose detected",
                dup_hint,
                "DUPLICATE",
                metrics={"dup_sim": sim},
            )

    # save sample
    registrations.setdefault(person_code, []).append(emb)
    _last_reg_emb[person_code] = emb
    _last_reg_ts[person_code] = now

    captured = len(registrations[person_code])

    # hard cap at 240 only
    if captured > REG_TOTAL_SAMPLES:
        registrations[person_code] = registrations[person_code][-REG_TOTAL_SAMPLES:]
        captured = REG_TOTAL_SAMPLES

    phase = _phase_info(captured)
    phase_hint = (phase.get("hint") or "").strip()
    final_hint = phase_hint if phase_hint else hint

    # compute similarity only once at exactly 240
    if captured == REG_TOTAL_SAMPLES:
        try:
            stack = np.stack(registrations[person_code], axis=0).astype(np.float32)
            mean_emb = stack.mean(axis=0).astype(np.float32)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)

            similar_people = _compute_registration_similarity(person_code, mean_emb)
            registration_similarity[person_code] = similar_people

            final_result = _final_similarity_result(similar_people)
        except Exception:
            similar_people = []
            final_result = {
                "is_new": True,
                "message": "Final result: New face. Similarity check failed",
                "best_name": "",
                "best_code": "",
                "best_percent": 0.0,
            }
    else:
        similar_people = registration_similarity.get(person_code, [])
        final_result = None

    return {
        "ok": True,
        "message": f"Captured {captured} of {REG_TOTAL_SAMPLES}",
        "hint": final_hint,
        "reason_code": "OK",
        "metrics": {
            "det_score": det_score,
            "face_w": ww,
            "face_h": hh,
            "blur": blur,
            "brightness": bright,
            "faces_count": 1,
        },
        "captured": captured,
        "needed": REG_TOTAL_SAMPLES,
        "remaining": max(0, REG_TOTAL_SAMPLES - captured),

        # keep keys for UI compatibility
        "max_total": REG_TOTAL_SAMPLES,
        "extra_captured": 0,
        "extra_remaining": 0,

        "phase": phase,

        # popup trigger at 240
        "show_popup": bool(captured == REG_TOTAL_SAMPLES),
        "popup_title": "Registration completed",
        "popup_message": "240 samples captured. Please review similarity and click Save Registration.",

        # only save, no add more
        "can_save": bool(captured >= REG_TOTAL_SAMPLES),
        "can_add_more": False,

        # show similarity below
        "similar_people": similar_people,
        "final_result": final_result,
    }


# -------- Person management APIs --------

def _safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def _person_samples_count(rec: Dict) -> int:
    embs = rec.get("embeddings", []) or []
    return len(embs)


def _serialize_person(rec: Dict) -> Dict:
    return {
        "db_id": rec.get("id"),
        "code": rec.get("code", "") or "",
        "name": rec.get("name", "") or "",
        "person_type": (rec.get("person_type") or "employee").lower(),
        "samples": _person_samples_count(rec),
    }


def _find_person_by_id(person_id: int) -> Optional[Dict]:
    try:
        for rec in (face_db.records or []):
            if _safe_int(rec.get("id")) == int(person_id):
                return rec
    except Exception:
        return None
    return None


@app.get("/api/persons")
async def api_persons(request: Request):
    _s, err = require_admin_json(request)
    if err:
        return err

    try:
        persons = []
        for rec in (face_db.records or []):
            persons.append(_serialize_person(rec))
        persons.sort(key=lambda x: str(x.get("code", "")))
        return {"ok": True, "persons": persons}
    except Exception as e:
        return JSONResponse({"ok": False, "message": f"Cannot load: {e}"}, status_code=500)


@app.post("/api/person_update")
async def api_person_update(
    request: Request,
    person_id: int = Form(...),
    name: str = Form(...),
    person_type: str = Form(...),
    person_code: str = Form(...),
):
    _s, err = require_admin_json(request)
    if err:
        return err

    pid = int(person_id)
    name = (name or "").strip()
    person_type = (person_type or "").strip().lower()
    person_code = (person_code or "").strip()

    if not name or not person_code:
        return JSONResponse({"ok": False, "message": "Name and ID required"}, status_code=400)

    if person_type not in {"employee", "visitor"}:
        return JSONResponse({"ok": False, "message": "Invalid type"}, status_code=400)

    rec = _find_person_by_id(pid)
    if not rec:
        return JSONResponse({"ok": False, "message": "Person not found"}, status_code=404)

    for r in (face_db.records or []):
        if r is rec:
            continue
        if (r.get("code") or "").strip() == person_code:
            return JSONResponse({"ok": False, "message": "ID already exists in face database"}, status_code=409)

    with FACE_DB_LOCK:
        rec["name"] = name
        rec["person_type"] = person_type
        rec["code"] = person_code

    persist_face_db_and_refresh()
    return {"ok": True, "message": "Updated"}

@app.post("/api/person_reset")
@app.post("/api/person_reset/")
async def api_person_reset(request: Request, person_id: Optional[int] = Form(None)):
    _s, err = require_admin_json(request)
    if err:
        return err

    if person_id is None:
        payload = await _read_payload_any(request)
        person_id = payload.get("person_id")

    try:
        pid = int(person_id)
    except Exception:
        return JSONResponse({"ok": False, "message": "person_id required"}, status_code=400)

    rec = _find_person_by_id(pid)
    if not rec:
        return JSONResponse({"ok": False, "message": "Person not found"}, status_code=404)

    with FACE_DB_LOCK:
        rec["embeddings"] = []
        rec["mean_embedding"] = None
    persist_face_db_and_refresh()
    return {"ok": True, "message": "Reset done"}


@app.post("/api/person_delete")
@app.post("/api/person_delete/")
async def api_person_delete(request: Request, person_id: Optional[int] = Form(None)):
    _s, err = require_admin_json(request)
    if err:
        return err

    if person_id is None:
        payload = await _read_payload_any(request)
        person_id = payload.get("person_id")

    try:
        pid = int(person_id)
    except Exception:
        return JSONResponse({"ok": False, "message": "person_id required"}, status_code=400)

    try:
        with FACE_DB_LOCK:
            new_records = []
            found = False
            for rec in (face_db.records or []):
                if _safe_int(rec.get("id")) == pid:
                    found = True
                    continue
                new_records.append(rec)

            if not found:
                return JSONResponse({"ok": False, "message": "Person not found"}, status_code=404)

            face_db.records = new_records

        persist_face_db_and_refresh()
        return {"ok": True, "message": "Deleted"}
    except Exception as e:
        return JSONResponse({"ok": False, "message": f"Delete failed: {e}"}, status_code=500)

    
@app.get("/api/admin/user_exists_by_code")
async def api_admin_user_exists_by_code(request: Request, person_code: str = Query(...)):
    _s, err = require_admin_json(request)
    if err:
        return err
    u = get_user_by_code((person_code or "").strip())
    return {"ok": True, "exists": bool(u)}

@app.post("/api/register_reset")
async def api_register_reset(request: Request, person_code: str = Form(...)):
    _s, err = require_admin_json(request)
    if err:
        return err

    person_code = (person_code or "").strip()
    if not person_code:
        return {"ok": False, "message": "person_code required"}

    registrations.pop(person_code, None)
    registration_similarity.pop(person_code, None)
    _last_reg_ts.pop(person_code, None)
    _last_reg_emb.pop(person_code, None)

    return {"ok": True, "message": "Registration reset"}

@app.post("/api/register_commit")
@app.post("/api/register_commit/")
async def api_register_commit(request: Request, person_code: str = Form(...)):
    _s, err = require_admin_json(request)
    if err:
        return err

    person_code = (person_code or "").strip()
    if not person_code:
        return JSONResponse({"ok": False, "message": "person_code required"}, status_code=400)

    u = get_user_by_code(person_code)
    if not u:
        return JSONResponse({"ok": False, "message": "User not found. Create user first"}, status_code=404)

    # must have registration frames
    embs = registrations.get(person_code, [])
    if not embs:
        return JSONResponse({"ok": False, "message": "No captured samples to save"}, status_code=400)

    if len(embs) < REG_TOTAL_SAMPLES:
        return JSONResponse(
            {"ok": False, "message": f"Not enough samples. Captured {len(embs)} of {REG_TOTAL_SAMPLES}"},
            status_code=400,
        )

    person_name = (u.get("person_name") or "").strip()
    role = (u.get("role") or "employee").strip().lower()
    person_type = "visitor" if role == "visitor" else "employee"

    # normalize embeddings
    try:
        new_embs = [np.asarray(e, dtype=np.float32).reshape(-1) for e in embs]
    except Exception as e:
        return JSONResponse({"ok": False, "message": f"Bad embeddings: {e}"}, status_code=500)

    with FACE_DB_LOCK:
        # find existing record by code first
        target = None
        for rec in (face_db.records or []):
            if (rec.get("code") or "").strip() == person_code:
                target = rec
                break

        # fallback: match by name if code is empty in db
        if target is None and person_name:
            for rec in (face_db.records or []):
                if not (rec.get("code") or "").strip():
                    if (rec.get("name") or "").strip().lower() == person_name.lower():
                        target = rec
                        break

        # create if missing
        if target is None:
            # choose next numeric id safely
            max_id = 0
            for rec in (face_db.records or []):
                try:
                    max_id = max(max_id, int(rec.get("id") or 0))
                except Exception:
                    pass
            target = {
                "id": max_id + 1,
                "code": person_code,
                "name": person_name,
                "person_type": person_type,
                "embeddings": [],
            }
            face_db.records.append(target)

        # update metadata
        target["code"] = person_code
        target["name"] = person_name
        target["person_type"] = person_type

        # append embeddings with cap
        existing = target.get("embeddings", []) or []
        merged = existing + new_embs
        if len(merged) > MAX_SAMPLES_PER_PERSON:
            merged = merged[-MAX_SAMPLES_PER_PERSON:]
        target["embeddings"] = merged
        target["mean_embedding"] = None


    # persist and refresh caches
    persist_face_db_and_refresh()

    # clear registration buffer after commit
    registrations.pop(person_code, None)
    registration_similarity.pop(person_code, None)
    _last_reg_ts.pop(person_code, None)
    _last_reg_emb.pop(person_code, None)

    return {
        "ok": True,
        "message": f"Saved. Total samples in face DB for {person_code}: {len(target['embeddings'])}",
        "person_code": person_code,
        "person_name": person_name,
        "person_type": person_type,
    }
    
@app.get("/table_view", response_class=HTMLResponse)
async def table_view_page(request: Request):
    _s, redir = require_admin(request)
    if redir:
        return redir
    return _read_html("static/table_view.html")
# 6. New backend routes for Set Region page
@app.get("/set_region", response_class=HTMLResponse)
async def set_region_page(request: Request):
    _s, redir = require_admin(request)
    if redir:
        return redir
    return _read_html("static/set_region.html")
@app.get("/api/roi_get")
async def api_roi_get(request: Request):
    _s, err = require_admin_json(request)
    if err:
        return err
    with ROI_LOCK:
        return {"ok": True, "inside": CAMERA_ROI.get("inside"), "outside": CAMERA_ROI.get("outside")}
@app.post("/api/roi_set")
async def api_roi_set(request: Request):
    _s, err = require_admin_json(request)
    if err:
        return err

    payload = await request.json()
    inside = payload.get("inside")
    outside = payload.get("outside")

    def norm(poly):
        if poly is None:
            return None
        if not isinstance(poly, list) or len(poly) < 3:
            return None
        out = []
        for p in poly:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                return None
            out.append([int(p[0]), int(p[1])])
        return out

    inside_poly = norm(inside)
    outside_poly = norm(outside)

    set_camera_roi(inside_poly, outside_poly)

    with ROI_LOCK:
        CAMERA_ROI["inside"] = inside_poly
        CAMERA_ROI["outside"] = outside_poly

    return {"ok": True, "message": "Region saved"}