# Shared core for the face-attendance system (attendance/ folder).
#
# Used by:
#   * app.py       — the Streamlit check-in / check-out + registration UI
#   * face_api.py  — the Flask API that receives face registrations from the CRM
#
# Environment variables (copy .env.example to .env):
#   MONGO_URI             MongoDB connection string
#   DB_NAME               Database (shared with the CRM — must match the
#                         database the backend uses, so the CRM can read
#                         registered faces directly)
#   CRM_API_URL           URL of the Node.js backend (default http://localhost:5000)
#   CRM_FACE_API_KEY      Shared secret — must match FACE_ATTENDANCE_API_KEY
#                         in backend/.env
#   FACE_API_PORT         Port for the Flask API (default 5001)

import os
import re
import uuid
import datetime

import cv2
import numpy as np
import requests
from bson import Binary
from dotenv import load_dotenv
from pymongo import MongoClient
from PIL import Image
import torch

from facenet_pytorch import MTCNN, InceptionResnetV1

load_dotenv()

# --------------------------- CONFIG ---------------------------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "attendance_system")

CRM_API_URL = os.getenv("CRM_API_URL", "http://localhost:5000").rstrip("/")
CRM_FACE_API_KEY = os.getenv("CRM_FACE_API_KEY", "")
FACE_API_PORT = int(os.getenv("FACE_API_PORT", "5001"))

SIMILARITY_THRESHOLD = 0.6

# --------------------------- DATABASE ---------------------------
_client = None
_migrated = False


def migrate_legacy(db):
    """Copy any legacy "student"-named data into the "employee" naming so faces
    and attendance recorded before the rename keep working.

    Uses a copy (insert_many) instead of renameCollection because the rename
    command needs the dbAdmin privilege, which many hosted MongoDB instances
    (e.g. Atlas free tier) do not grant.
    """
    names = db.list_collection_names()
    # students collection -> employees (only when employees is still empty)
    if "students" in names and db["employees"].count_documents({}) == 0:
        docs = list(db["students"].find({}))
        if docs:
            db["employees"].insert_many(docs)
        db["students"].drop()
    # student_* fields -> employee_* in the attendance history
    db["attendance_history"].update_many(
        {"student_id": {"$exists": True}},
        {"$rename": {"student_id": "employee_id", "student_name": "employee_name"}},
    )


def _migrate_once():
    """Run the legacy migration once per process (best-effort)."""
    global _migrated
    if _migrated:
        return
    try:
        migrate_legacy(_client[DB_NAME])
        _migrated = True
    except Exception:
        pass  # migration is best-effort; fresh installs have nothing to migrate


def get_db():
    """Lazy MongoDB client + database (shared with the CRM)."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI)
        _migrate_once()
    return _client[DB_NAME]


def employees_col():
    return get_db()["employees"]


def crm_user_by_email(email: str):
    """Look up an employee in the CRM's users collection (the same shared
    database). Used by the Streamlit app to fetch the employee's name and id
    when registering their face. Returns the raw Mongo document or None."""
    email = (email or "").strip().lower()
    if not email:
        return None
    return get_db()["users"].find_one({"email": email})


# --------------------------- MODELS (loaded lazily) ---------------------------
_models = None


def get_models():
    """Lazy singleton for the face-detection / embedding models."""
    global _models
    if _models is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        mtcnn = MTCNN(
            image_size=160, margin=0, min_face_size=20,
            thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True,
            device=device, keep_all=True,
        )
        resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        _models = (device, mtcnn, resnet)
    return _models


# --------------------------- FACE HELPERS ---------------------------
def pil_from_bgr(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def get_face_tensors_from_pil(pil_img):
    try:
        _, mtcnn, _ = get_models()
        return mtcnn(pil_img)
    except Exception:
        return None


def get_embeddings_from_faces(face_tensors):
    if face_tensors is None:
        return []
    device, _, resnet = get_models()
    with torch.no_grad():
        if face_tensors.ndim == 3:
            face_tensors = face_tensors.unsqueeze(0)
        face_tensors = face_tensors.to(device)
        embeds = resnet(face_tensors)
        return [emb.detach().cpu().numpy().astype(np.float32).reshape(-1) for emb in embeds]


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 1 - (np.dot(a, b) / denom) if denom > 0 else 1.0


# --------------------------- DB HELPERS (Python side) ---------------------------
def valid_email(email: str) -> bool:
    """Loose check that an email looks like ``x@y.zz``."""
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email or ""))


def employee_image_bytes(email: str):
    """The registration photo stored inside the employee's MongoDB document
    (BSON binary), or None when the employee has no registered face. The image
    lives in the same database as the CRM, so nothing is kept on disk."""
    doc = employees_col().find_one({"email": (email or "").lower()}, {"Image": 1})
    img = doc.get("Image") if doc else None
    return bytes(img) if img else None


def crm_image_changed(image_url: str, stored_bytes: bytes) -> bool:
    """Best-effort check: does the CRM copy differ from the copy stored in the
    database?

    Compares the HTTP Content-Length reported by the CRM with the size of the
    stored image bytes. Returns True ("changed") when the comparison can't be
    made, so callers fall back to downloading — that keeps things safe rather
    than reusing a stale photo.
    """
    try:
        if not stored_bytes:
            return True
        r = requests.head(image_url, timeout=15)
        if r.status_code == 200:
            remote_size = r.headers.get("Content-Length")
            if remote_size:
                return int(remote_size) != len(stored_bytes)
        return True
    except Exception:
        return True


def registered_emails():
    """Emails that have a registered face (used by the CRM to show status)."""
    return [
        d.get("email")
        for d in employees_col().find({"email": {"$ne": ""}}, {"email": 1})
        if d.get("email")
    ]


def load_all_employees():
    docs = list(employees_col().find({}))
    employees = []
    for d in docs:
        try:
            emb = np.array(d.get("Embedding", []), dtype=np.float32)
            if emb.shape[0] == 512:
                employees.append({
                    "_id": d["_id"],
                    "email": d.get("email", ""),
                    "Name": d.get("Name", ""),
                    "Embedding": emb,
                })
        except Exception:
            continue
    return employees


def register_employee(
    email: str,
    name: str,
    embedding: np.ndarray,
    image_bytes: bytes,
    company_id: str = "",
    user_id: str = "",
    employee_id: str = "",
    created_by_id: str = "",
    admin_id: str = "",
) -> str:
    """Save the employee's photo + embedding in the shared CRM database.
    Re-registering an email (e.g. with a better photo) simply replaces the old
    face. The photo itself is stored as BSON binary inside the employee
    document — the same database the CRM uses. The company / employee /
    creator / admin ids come from the CRM so every face record links back to
    its workspace. Empty id values are ignored so a re-registration never
    wipes ids that were already stored (e.g. legacy direct uploads without CRM
    context)."""
    set_fields = {
        "Name": name or email.split("@")[0],
        "Embedding": embedding.tolist(),
        "Image": Binary(image_bytes),
        "UpdatedAt": datetime.datetime.now(datetime.timezone.utc),
    }
    for key, value in (
        ("CompanyId", company_id),
        ("UserId", user_id),
        ("EmployeeId", employee_id),
        ("CreatedById", created_by_id),
        ("AdminId", admin_id),
    ):
        if value:
            set_fields[key] = value
    employees_col().update_one(
        {"email": email.lower()},
        {"$set": set_fields, "$setOnInsert": {"_id": str(uuid.uuid4())}},
        upsert=True,
    )
    return email.lower()


# --------------------------- CRM HELPERS (Node.js backend) ---------------------------
def crm_headers():
    return {"x-face-api-key": CRM_FACE_API_KEY, "Content-Type": "application/json"}


def crm_face_status(email: str):
    """Today's attendance record for this employee from the CRM, or None."""
    try:
        r = requests.get(
            f"{CRM_API_URL}/api/attendance/face-status",
            params={"email": email},
            headers=crm_headers(),
            timeout=10,
        )
        if r.status_code == 200:
            return r.json().get("record")
        return {"error": r.json().get("message", "Could not load CRM status")}
    except Exception as e:
        return {"error": f"CRM unreachable: {e}"}


def crm_check_in(email: str, photo_hash: str = ""):
    """Ask the CRM to check the employee in.

    photo_hash is the md5 of the captured photo. The CRM remembers it on the
    attendance record so the SAME photo can never be used to check out — this
    stops a single capture from marking both check-in and check-out when the
    Streamlit app re-processes the photo after a session reconnect.
    """
    try:
        r = requests.post(
            f"{CRM_API_URL}/api/attendance/face-check-in",
            json={"email": email, "photoHash": photo_hash},
            headers=crm_headers(),
            timeout=10,
        )
        return r.status_code, r.json().get("message", r.text)
    except Exception as e:
        return 0, f"CRM unreachable: {e}"


def crm_check_out(email: str, photo_hash: str = ""):
    """Ask the CRM to check the employee out.

    The CRM refuses when photo_hash matches the photo that checked the
    employee in, so a new photo capture is required to check out.
    """
    try:
        r = requests.post(
            f"{CRM_API_URL}/api/attendance/face-check-out",
            json={"email": email, "photoHash": photo_hash},
            headers=crm_headers(),
            timeout=10,
        )
        return r.status_code, r.json().get("message", r.text)
    except Exception as e:
        return 0, f"CRM unreachable: {e}"
