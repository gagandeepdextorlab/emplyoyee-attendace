
# app.py
import os
import hashlib
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import base64
import json
from pymongo import MongoClient
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import torch
import datetime
from test import test  
from dotenv import load_dotenv

import face_core as fc  # noqa: E402  (shared helpers: migration, models, etc.)
from autocapture import auto_capture  # noqa: E402  (auto-capture webcam component)

load_dotenv()

# --------------------------- PAGE CONFIG ---------------------------
st.set_page_config(page_title="Mark Attendance", layout="centered", initial_sidebar_state="collapsed")

# --------------------------- CONFIG ---------------------------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "attendance_system")

SIMILARITY_THRESHOLD = 0.6
# Brand red — matches the CRM frontend's red theme (Tailwind red-600)
COLOR_PRIMARY = "#DC2626"
COLOR_PRIMARY_HOVER = "#B91C1C"

# --------------------------- CUSTOM CSS (light theme) ---------------------------
st.markdown(f"""
    <style>
    *{{
        padding: 0px;
        margin: 0px;
    }}
    .stApp {{
        background-color: #F8FAFC;
        color: #1F2937;
    }}
    
    .main-header {{
        background-color: {COLOR_PRIMARY};
        padding: 1.8rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 6px 20px rgba(220,38,38,0.2);
    }}
    .main-header h1 {{
        color: white;
        margin: 0;
        font-size: 2.4rem;
        font-weight: 700;
    }}
    
    .card {{
        background-color: #FFFFFF;
        color: #1F2937;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.08);
        margin: 0 auto;
        max-width: 500px;
        border: 1px solid #E2E8F0;
    }}
    
    .status-box {{
        padding: 1rem;
        border-radius: 12px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.1rem;
        font-weight: 500;
    }}
    
    .stButton>button {{
        background-color: {COLOR_PRIMARY};
        color: white;
        border-radius: 12px;
        height: 3.5em;
        width: 100%;
        font-weight: 600;
        font-size: 1.2rem;
        border: none;
        box-shadow: 0 4px 15px rgba(220,38,38,0.3);
    }}
    
    .stButton>button:hover {{
        background-color: {COLOR_PRIMARY_HOVER};
        transform: translateY(-2px);
    }}    /* Light input/expander accents */
    .stTextInput input, .stSelectbox div[data-baseweb="select"] > div, .stTextArea textarea {{
        background-color: #FFFFFF !important;
        color: #1F2937 !important;
    }}
    /* Visible black border on text inputs (e.g. the CRM email field) */
    .stTextInput div[data-baseweb="input"],
    .stTextInput input {{
        border: 1.5px solid #000000 !important;
        border-radius: 8px;
    }}
    .stTextInput div[data-baseweb="input"]:focus-within,
    .stTextInput input:focus {{
        border-color: {COLOR_PRIMARY} !important;
        box-shadow: 0 0 0 2px rgba(220,38,38,0.15);
    }}
    .stExpander {{
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        background-color: #FFFFFF;
    }}
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {{
        color: #111827;
    }}
    .stRadio label, .stTextInput label, .stFileUploader label, .stCameraInput label {{
        color: #374151;
    }}
    
    /* Mobile optimizations */
    @media (max-width: 768px) {{
        .main-header h1 {{
            font-size: 2rem;
        }}
        .card {{
            padding: 1.5rem;
            margin: 0 1rem;
        }}
    }}
    
    @media (max-width: 480px) {{
        .main-header {{
            padding: 1.5rem;
        }}
        .main-header h1 {{
            font-size: 1.7rem;
        }}
        .card {{
            padding: 1.2rem;
            margin: 0 0.8rem;
        }}
        .stCameraInput {{
            width: 100% !important;
        }}
    }}
    </style>
""", unsafe_allow_html=True)

# --------------------------- HEADER ---------------------------
# st.markdown(f"""
#     <div class="main-header">
#         <h1>Mark Your Attendance</h1>
#     </div>
# """, unsafe_allow_html=True)

# --------------------------- MODELS & DB ---------------------------
if not MONGO_URI:
    # Friendly setup screen for deployed Spaces (Hugging Face, Docker, ...)
    # instead of a raw MongoClient(None) crash.
    st.markdown(
        '<div class="status-box" style="background:#FEE2E2; color:#991B1B;">'
        "❌ <b>MONGO_URI is not set.</b><br>"
        "Set the <code>MONGO_URI</code>, <code>CRM_API_URL</code> and "
        "<code>CRM_FACE_API_KEY</code> secrets in your deployment "
        "(Hugging Face Spaces → Settings → Variables and secrets) and restart "
        "the app.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# Soft warning for deployments (Hugging Face, Docker, ...): if CRM_API_URL was
# left at the localhost default the app runs but every check-in / check-out
# fails with "CRM unreachable". Warn early instead of letting users debug that.
if "localhost" in fc.CRM_API_URL:
    st.markdown(
        '<div class="status-box" style="background:#FEF3C7; color:#92400E;">'
        "⚠️ <b>CRM_API_URL points to localhost.</b><br>"
        "Check-in / check-out will fail from a deployed Space unless you set the "
        "<code>CRM_API_URL</code> secret to your publicly reachable CRM backend "
        "and restart.</div>",
        unsafe_allow_html=True,
    )

@st.cache_resource
def get_mongo_client(uri: str):
    return MongoClient(uri)

client = get_mongo_client(MONGO_URI)
db = client[DB_NAME]
# One-time migration from the old "student" naming, so faces/attendance
# recorded before the rename keep working in this app too.
try:
    fc.migrate_legacy(db)
except Exception:
    pass

@st.cache_resource
def get_face_models():
    """Load MTCNN + FaceNet once per session (they are heavy and re-creating
    them on every Streamlit rerun is very slow on CPU-only Spaces)."""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20,
                  thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True,
                  device=device, keep_all=True)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
    return device, mtcnn, resnet

device, mtcnn, resnet = get_face_models()

def pil_from_bgr(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def get_face_tensors_from_pil(pil_img):
    try:
        return mtcnn(pil_img)
    except:
        return None

def get_embeddings_from_faces(face_tensors):
    if face_tensors is None:
        return []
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



# --------------------------- FACE REGISTRATION ---------------------------
# Registration happens HERE, inside the Streamlit app: the models are already
# loaded, so the photo is processed locally (face detect -> embedding) and the
# face is saved straight into the SHARED CRM database (employees collection).
# No separate Python API is involved — the CRM backend reads the same DB.
#
# When the app is opened from the CRM's "Check in/out with face" buttons, the
# current user's email + userId arrive as query params. We then look the user up
# in the shared DB: if their face is already registered the registration section
# is hidden (they just check in/out below); otherwise it is shown (pre-filled).
query = st.query_params
crm_email = (query.get("email") or "").strip().lower()
crm_user_id = str(query.get("userId") or "").strip()


# --------------------------- PENDING REGISTRATIONS ---------------------------
# Faces uploaded from the CRM dashboard (Attendance tab / Users tab) are saved
# by the backend into the shared `employees` collection WITHOUT an embedding
# (the face models live here). When this app opens for that employee, we pick
# up the pending photo, compute its embedding and finalize the registration —
# so the registration form never has to be shown in the Streamlit app itself.

def finalize_pending_registration(doc):
    """Compute the embedding for a pending face photo and save it. Returns
    (ok: bool, message: str)."""
    try:
        image_bytes = bytes(doc.get("Image") or b"")
        if not image_bytes:
            return False, "The saved photo is empty."
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return False, "Could not read the saved photo."
        pil_img = pil_from_bgr(frame_bgr)
        faces_tensor = get_face_tensors_from_pil(pil_img)
        embeddings = get_embeddings_from_faces(faces_tensor)
        if not embeddings:
            return False, "No face detected in the saved photo — please register again."
        fc.employees_col().update_one(
            {"_id": doc["_id"]},
            {
                "$set": {
                    "Embedding": embeddings[0].tolist(),
                    "Pending": False,
                    "UpdatedAt": datetime.datetime.now(datetime.timezone.utc),
                }
            },
        )
        return True, "Face registration completed."
    except Exception as e:
        return False, f"Could not finish registration: {e}"


# Find + finalize any pending registration for the employee opening this app.
_pending_query = None
if crm_email:
    _pending_query = {"email": crm_email, "Pending": True}
elif crm_user_id:
    _pending_query = {"UserId": crm_user_id, "Pending": True}

if _pending_query:
    _pending_docs = list(fc.employees_col().find(_pending_query))
    for _doc in _pending_docs:
        _ok, _msg = finalize_pending_registration(_doc)
        if not _ok:
            st.markdown(
                f'<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ {_msg}</div>',
                unsafe_allow_html=True,
            )


# A face counts as registered once its embedding exists.
def _has_embedding(doc):
    return bool(doc and doc.get("Embedding") is not None)

crm_registered = False
if crm_email:
    crm_registered = _has_embedding(fc.employees_col().find_one({"email": crm_email}))
elif crm_user_id:
    crm_registered = _has_embedding(fc.employees_col().find_one({"UserId": crm_user_id}))

if crm_registered:
    # Face already saved for this user — no registration form needed.
    st.markdown(
        f'<div class="status-box" style="background:#DCFCE7; color:#166534;">✅ Your face is already registered — capture a new photo below to check in / check out.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown("### Register Your Face")
    with st.expander("First time? Register your face (or update your photo)", expanded=True):
        reg_email = st.text_input("Your CRM email", key="reg_email", value=crm_email or None)
        reg_source = st.radio(
            "How do you want to add your photo?",
            ["Take a photo", "Upload image"],
            horizontal=True,
            key="reg_source",
        )

        # Camera input or file upload — whichever the user picked.
        reg_photo = None
        if reg_source == "Take a photo":
            reg_photo = st.camera_input("Take a clear frontal photo", key="reg_camera")
        else:
            reg_photo = st.file_uploader("Upload a clear frontal photo", type=["jpg", "jpeg", "png"], key="reg_photo")

        if st.button("Register my face", key="reg_btn", type="primary", use_container_width=True):
            if not reg_email or reg_photo is None:
                st.error("Please provide your CRM email and take or choose a photo.")
            else:
                try:
                    # The photo is processed right here: decode -> detect the face
                    # -> compute the embedding with the already-loaded models.
                    file_bytes = reg_photo.getvalue()
                    nparr = np.frombuffer(file_bytes, np.uint8)
                    frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame_bgr is None:
                        st.error("❌ Could not read the image. Please try another photo.")
                    else:
                        pil_img = pil_from_bgr(frame_bgr)
                        boxes, _ = mtcnn.detect(pil_img)
                        if boxes is None or len(boxes) == 0:
                            st.error("❌ No face detected in the photo. Please use a clear frontal photo.")
                        else:
                            faces_tensor = get_face_tensors_from_pil(pil_img)
                            embeddings = get_embeddings_from_faces(faces_tensor)
                            if not embeddings:
                                st.error("❌ Could not compute a face embedding from this photo.")
                            else:
                                # The employee must already exist in the CRM (same email).
                                # We read the CRM users collection from the shared DB to
                                # get their name + ids for the face record.
                                user_doc = fc.crm_user_by_email(reg_email)
                                if user_doc is None:
                                    st.error(
                                        f"❌ No CRM employee found with email {reg_email}. "
                                        "Ask your admin to create your account first."
                                    )
                                else:
                                    # Best-effort workspace context (company doc) so the
                                    # face record links back to the right workspace.
                                    company_id = ""
                                    try:
                                        company = fc.get_db()["companies"].find_one(
                                            {"createdBy": user_doc.get("createdBy")}
                                        )
                                        if company:
                                            company_id = str(company["_id"])
                                    except Exception:
                                        pass
                                    fc.register_employee(
                                        reg_email,
                                        user_doc.get("name") or "",
                                        embeddings[0],
                                        file_bytes,
                                        company_id=company_id,
                                        user_id=str(user_doc.get("_id") or ""),
                                        employee_id=user_doc.get("employeeId") or "",
                                        created_by_id=str(user_doc.get("createdBy") or ""),
                                        admin_id=str(user_doc.get("createdBy") or ""),
                                    )
                                    # Re-run the script so this user is now found as
                                    # registered: the form collapses and the green
                                    # "already registered" box appears immediately.
                                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Registration failed: {e}")

st.divider()

# --------------------------- AUTO-CAPTURE CHECK-IN / CHECK-OUT ---------------------------
# Instead of a manual camera capture button, a tiny custom component
# (autocapture/) opens the webcam and automatically captures ONE photo once
# the camera is actually streaming (2-second countdown). The photo comes back
# to Python as a base64 data URL and flows through the same pipeline as
# before: face detect -> anti-spoof -> match -> check in / out.
#
# Captures run in "rounds": after a photo is processed we either mark
# attendance as done (so the camera never re-captures and accidentally
# checks the employee back out) or bump the round to retry / re-capture.
if "cap_round" not in st.session_state:
    st.session_state["cap_round"] = 0
if "attendance_done" not in st.session_state:
    st.session_state["attendance_done"] = False

# When the app is opened from the CRM's "Check in/out with face" button the
# frontend passes ?redirect= — bounce the employee back there after success.
redirect_url = (query.get("redirect") or "").strip()
if not redirect_url.startswith(("http://", "https://")):
    redirect_url = ""

if st.session_state["attendance_done"]:
    # Attendance was marked — show the result and DO NOT re-open the camera
    # (a fresh capture would check the employee right back out).
    if not st.session_state.get("balloon_shown"):
        st.balloons()
        st.session_state["balloon_shown"] = True
    st.markdown(st.session_state.get("attendance_msg", ""), unsafe_allow_html=True)
    if redirect_url:
        # Return the employee to the CRM dashboard after a few seconds (with a
        # plain link as a guaranteed fallback in case the script is blocked).
        st.caption("↩️ Returning you to the dashboard…")
        st.markdown(f"[← Return to dashboard now]({redirect_url})")
        components.html(
            f"<script>setTimeout(function(){{ window.parent.location.href = {json.dumps(redirect_url)}; }}, 3500);</script>",
            height=0,
        )
    else:
        if st.button("📸 Capture again to check out", key="recapture_btn", type="primary", use_container_width=True):
            st.session_state["attendance_done"] = False
            st.session_state["balloon_shown"] = False
            st.session_state["cap_round"] += 1
            st.rerun()
else:
    if redirect_url:
        # Opened from the CRM dashboard in the same tab — always offer a way
        # back (the auto-return link only appears once attendance is complete).
        st.markdown(f"[← Back to dashboard]({redirect_url})")
    # A fresh widget key per round guarantees a fresh component value, and
    # capture_round tells the component when to open the camera again.
    data_url = auto_capture(
        capture_round=st.session_state["cap_round"],
        height=320,
        key=f"attendance_auto_cam_{st.session_state['cap_round']}",
    )

    if data_url is None:
        st.info("🧍 Look at the camera — your photo is captured automatically once the camera is ready.")
    elif data_url.startswith("__CAMERA_ERROR__:"):
        st.error("❌ " + data_url[len("__CAMERA_ERROR__:"):])
        if st.button("🔄 Try again", key=f"retry_cam_{st.session_state['cap_round']}", use_container_width=True):
            st.session_state["cap_round"] += 1
            st.rerun()
    else:
        file_bytes = base64.b64decode(data_url.split(",", 1)[-1])

        # Each capture round uses a fresh widget key, so a photo is only ever
        # read once by Python (a rerun can never re-process the same capture).
        # The md5 hash is still passed to the CRM so it can refuse to check
        # out with the exact photo that checked the employee in.
        photo_hash = hashlib.md5(file_bytes).hexdigest()
    
        nparr = np.frombuffer(file_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        pil_img = pil_from_bgr(frame_bgr)
    
        # Face detection
        boxes, _ = mtcnn.detect(pil_img)
        
        if boxes is None or len(boxes) == 0:
            st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ No face detected. Please try again.</div>', unsafe_allow_html=True)
            if st.button("🔄 Try again", key=f"retry_face_{st.session_state['cap_round']}", use_container_width=True):
                st.session_state["cap_round"] += 1
                st.rerun()
        
        else:
            # Anti-spoofing check on first detected face
            x1, y1, x2, y2 = map(int, boxes[0])
            crop = frame_bgr[y1:y2, x1:x2]
            
            if crop.size == 0:
                st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ Invalid face crop. Try again.</div>', unsafe_allow_html=True)
                if st.button("🔄 Try again", key=f"retry_crop_{st.session_state['cap_round']}", use_container_width=True):
                    st.session_state["cap_round"] += 1
                    st.rerun()
            else:
                try:
                    # test() returns a class LABEL, not a score:
                    #   0 = fake/spoof, 1 = real face, 2 = unknown (can't decide)
                    spoof_label = test(crop, "./resources/anti_spoof_models", device)
    
                    if spoof_label == 0:
                        st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">⚠️ Potential spoof detected — please use a real face photo.</div>', unsafe_allow_html=True)
                        if st.button("🔄 Try again", key=f"retry_spoof_{st.session_state['cap_round']}", use_container_width=True):
                            st.session_state["cap_round"] += 1
                            st.rerun()
                    else:
                        if spoof_label == 2:
                            # The model couldn't decide (common when its face detector
                            # gets a small/tight crop) — don't block the employee.
                            st.markdown('<div class="status-box" style="background:#FEF3C7; color:#92400E;">ℹ️ Anti-spoof could not fully verify the face — continuing.</div>', unsafe_allow_html=True)
                        else:
                            st.markdown('<div class="status-box" style="background:#DCFCE7; color:#166534;">✅ Genuine face verified!</div>', unsafe_allow_html=True)
    
                        # Get embedding
                        faces_tensor = get_face_tensors_from_pil(pil_img)
                        embeddings = get_embeddings_from_faces(faces_tensor)
                        
                        if len(embeddings) > 0:
                            face_emb = embeddings[0]
                            employees = fc.load_all_employees()
                            
                            if len(employees) == 0:
                                st.markdown('<div class="status-box" style="background:#FEF3C7; color:#92400E;">No employees registered yet.</div>', unsafe_allow_html=True)
                            else:
                                best_match = None
                                best_dist = 1.0
                                for s in employees:
                                    dist = cosine_distance(face_emb, s["Embedding"])
                                    if dist < best_dist:
                                        best_dist = dist
                                        best_match = s
                                
                                if best_match and best_dist < SIMILARITY_THRESHOLD:
                                    # Attendance lives in the CRM only — no photo is
                                    # stored for marking. The captured face drives
                                    # BOTH check-in and check-out automatically (no
                                    # buttons): not checked in -> check in, checked
                                    # in but not out -> check out.
                                    emp_email = best_match.get("email", "")
                                    emp_name = best_match.get("Name", "")
                                    status = fc.crm_face_status(emp_email)
                                    record = status if isinstance(status, dict) and "error" not in status else None
                                    checked_in = bool(record and record.get("checkIn"))
                                    checked_out = bool(record and record.get("checkOut"))
    
                                    if checked_in and checked_out:
                                        st.session_state["attendance_done"] = True
                                        st.session_state["attendance_msg"] = f'<div class="status-box" style="background:#DBEAFE; color:#1E40AF;">✅ Attendance complete today for <strong>{emp_name}</strong>.</div>'
                                        st.rerun()
                                    elif checked_in:
                                        code, msg = fc.crm_check_out(emp_email, photo_hash)
                                        if code in (200, 201):
                                            st.session_state["attendance_done"] = True
                                            st.session_state["attendance_msg"] = f'<div class="status-box" style="background:#DCFCE7; color:#166534; font-size:1.3rem;">✅ {msg}<br><strong>{emp_name}</strong><br>{datetime.datetime.now().strftime("%I:%M %p")}</div>'
                                            st.rerun()
                                        else:
                                            st.markdown(f'<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ {msg}</div>', unsafe_allow_html=True)
                                            if st.button("🔄 Try again", key=f"retry_crm_{st.session_state['cap_round']}", use_container_width=True):
                                                st.session_state["cap_round"] += 1
                                                st.rerun()
                                    else:
                                        code, msg = fc.crm_check_in(emp_email, photo_hash)
                                        if code in (200, 201):
                                            st.session_state["attendance_done"] = True
                                            st.session_state["attendance_msg"] = f'<div class="status-box" style="background:#DCFCE7; color:#166534; font-size:1.3rem;">✅ {msg}<br><strong>{emp_name}</strong><br>{datetime.datetime.now().strftime("%I:%M %p")}</div>'
                                            st.rerun()
                                        else:
                                            st.markdown(f'<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ {msg}</div>', unsafe_allow_html=True)
                                            if st.button("🔄 Try again", key=f"retry_crm_{st.session_state['cap_round']}", use_container_width=True):
                                                st.session_state["cap_round"] += 1
                                                st.rerun()
                                else:
                                    st.markdown('<div class="status-box" style="background:#FEF3C7; color:#92400E;">❓ Face recognized but no matching registered employee found.</div>', unsafe_allow_html=True)
                                    if st.button("🔄 Try again", key=f"retry_match_{st.session_state['cap_round']}", use_container_width=True):
                                        st.session_state["cap_round"] += 1
                                        st.rerun()
                        else:
                            st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ Failed to process face embedding.</div>', unsafe_allow_html=True)
                            if st.button("🔄 Try again", key=f"retry_emb_{st.session_state['cap_round']}", use_container_width=True):
                                st.session_state["cap_round"] += 1
                                st.rerun()
                except Exception as e:
                    st.markdown(f'<div class="status-box" style="background:#FEE2E2; color:#991B1B;">⚠️ Verification error: {str(e)}</div>', unsafe_allow_html=True)
                    if st.button("🔄 Try again", key=f"retry_err_{st.session_state['cap_round']}", use_container_width=True):
                        st.session_state["cap_round"] += 1
                        st.rerun()
    