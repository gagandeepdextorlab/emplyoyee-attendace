# app.py
# Gradio UI for the face-attendance system (check in / check out +
# registration fallback).
#
# All business logic (CRM calls, mongo, face matching, anti-spoof) is reused
# via `import face_core as fc` and `from test import test`.

import os
import hashlib
import datetime

import cv2
import numpy as np
import gradio as gr
from pymongo import MongoClient
from dotenv import load_dotenv

import face_core as fc          # shared helpers: migration, models, CRM calls, etc.
from test import test           # anti-spoof classifier

load_dotenv()

# --------------------------- CONFIG ---------------------------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "attendance_system")
SIMILARITY_THRESHOLD = 0.6

COLOR_PRIMARY = "#DC2626"
COLOR_PRIMARY_HOVER = "#B91C1C"

CUSTOM_CSS = f"""
.gradio-container {{ background-color: #F8FAFC !important; }}
#main-header {{
    background-color: {COLOR_PRIMARY};
    padding: 1.4rem; border-radius: 16px; text-align: center;
    margin-bottom: 1.2rem; box-shadow: 0 6px 20px rgba(220,38,38,0.2);
}}
#main-header h1 {{ color: white; margin: 0; font-weight: 700; }}
.status-box {{
    padding: 1rem; border-radius: 12px; margin: 1rem 0;
    text-align: center; font-size: 1.1rem; font-weight: 500;
}}
.status-ok {{ background:#DCFCE7; color:#166534; }}
.status-err {{ background:#FEE2E2; color:#991B1B; }}
.status-warn {{ background:#FEF3C7; color:#92400E; }}
.status-info {{ background:#DBEAFE; color:#1E40AF; }}
#register-btn button, #capture-btn button {{
    background-color: {COLOR_PRIMARY} !important; color: white !important;
    border-radius: 12px !important; font-weight: 600 !important;
}}
#register-btn button:hover, #capture-btn button:hover {{
    background-color: {COLOR_PRIMARY_HOVER} !important;
}}
"""

# --------------------------- DB / MODELS (loaded once) ---------------------------
if not MONGO_URI:
    raise RuntimeError(
        "MONGO_URI is not set. Set MONGO_URI, CRM_API_URL and CRM_FACE_API_KEY "
        "as environment variables/secrets before starting the app."
    )

_client = MongoClient(MONGO_URI)
db = _client[DB_NAME]
try:
    fc.migrate_legacy(db)
except Exception:
    pass

# The face models live in face_core (lazy singleton) — reuse them so the
# models are only ever loaded once per process.
_device, _mtcnn, _resnet = fc.get_models()


def status_html(msg, kind="info"):
    cls = {"ok": "status-ok", "err": "status-err", "warn": "status-warn", "info": "status-info"}[kind]
    return f'<div class="status-box {cls}">{msg}</div>'


# --------------------------- REGISTRATION ---------------------------
def finalize_pending_registration(doc):
    """If a face photo was uploaded from the CRM dashboard (pending
    registration, no embedding yet), compute the embedding here and mark the
    registration complete. Returns (ok: bool, message: str)."""
    try:
        image_bytes = bytes(doc.get("Image") or b"")
        if not image_bytes:
            return False, "The saved photo is empty."
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return False, "Could not read the saved photo."
        pil_img = fc.pil_from_bgr(frame_bgr)
        faces_tensor = fc.get_face_tensors_from_pil(pil_img)
        embeddings = fc.get_embeddings_from_faces(faces_tensor)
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


def check_registration(email: str, user_id: str):
    """Finalize any pending registration for this user (photo uploaded from
    the CRM dashboard), then return whether their face is registered."""
    email = (email or "").strip().lower()
    user_id = str(user_id or "").strip()
    query = {"email": email} if email else ({"UserId": user_id} if user_id else None)
    if query:
        for doc in fc.employees_col().find({**query, "Pending": True}):
            finalize_pending_registration(doc)
        doc = fc.employees_col().find_one(query)
        return bool(doc and doc.get("Embedding") is not None)
    return False


def do_register(email, image, redirect_url):
    """Fallback self-service registration: the photo is processed right here
    (face detect -> embedding) and saved into the shared database."""
    if not email or image is None:
        return status_html("Please provide your CRM email and take or choose a photo.", "err"), gr.update()

    try:
        # `image` from gr.Image(type="filepath") is a path to a temp file.
        with open(image, "rb") as f:
            img_bytes = f.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return status_html("❌ Could not read the image. Please try another photo.", "err"), gr.update()

        pil_img = fc.pil_from_bgr(frame_bgr)
        faces_tensor = fc.get_face_tensors_from_pil(pil_img)
        embeddings = fc.get_embeddings_from_faces(faces_tensor)
        if not embeddings:
            return status_html("❌ No face detected. Please use a clear frontal photo.", "err"), gr.update()

        # The employee must already exist in the CRM (same email). We read the
        # shared users collection to get their name + ids for the face record.
        email_l = email.strip().lower()
        user_doc = fc.crm_user_by_email(email_l)
        if user_doc is None:
            return (
                status_html(
                    f"❌ No CRM employee found with email {email_l}. Ask your admin to create your account first.",
                    "err",
                ),
                gr.update(),
            )

        # Best-effort workspace context (company doc) so the face record links
        # back to the right workspace.
        company_id = ""
        try:
            company = fc.get_db()["companies"].find_one({"createdBy": user_doc.get("createdBy")})
            if company:
                company_id = str(company["_id"])
        except Exception:
            pass

        fc.register_employee(
            email_l,
            user_doc.get("name") or "",
            embeddings[0],
            img_bytes,
            company_id=company_id,
            user_id=str(user_doc.get("_id") or ""),
            employee_id=user_doc.get("employeeId") or "",
            created_by_id=str(user_doc.get("createdBy") or ""),
            admin_id=str(user_doc.get("createdBy") or ""),
        )
        return (
            status_html("✅ Registered! You can now check in / check out below.", "ok"),
            gr.update(visible=False),  # hide registration accordion
        )
    except Exception as e:
        return status_html(f"❌ Registration failed: {e}", "err"), gr.update()


# --------------------------- CHECK-IN / CHECK-OUT PIPELINE ---------------------------
def process_capture(image_path, attendance_done):
    """
    Runs face detect -> anti-spoof -> match -> CRM check-in/out.
    `image_path` is a filepath from gr.Image(sources=["webcam"], type="filepath").
    `attendance_done` is a gr.State bool guarding against double-processing
    once attendance has already been marked for this session.
    Returns (status_html, attendance_done, show_retry_button)
    """
    if attendance_done:
        # Already completed this round — ignore further frames so we don't
        # accidentally check the employee back out on the next auto-frame.
        return gr.update(), attendance_done, gr.update(visible=False)

    if image_path is None:
        return status_html("🧍 Look at the camera — capturing…", "info"), attendance_done, gr.update(visible=False)

    with open(image_path, "rb") as f:
        file_bytes = f.read()
    photo_hash = hashlib.md5(file_bytes).hexdigest()

    nparr = np.frombuffer(file_bytes, np.uint8)
    frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return status_html("❌ Invalid image captured.", "err"), attendance_done, gr.update(visible=True)
    pil_img = fc.pil_from_bgr(frame_bgr)

    boxes, _ = _mtcnn.detect(pil_img)
    if boxes is None or len(boxes) == 0:
        return status_html("❌ No face detected. Please try again.", "err"), attendance_done, gr.update(visible=True)

    x1, y1, x2, y2 = map(int, boxes[0])
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return status_html("❌ Invalid face crop. Try again.", "err"), attendance_done, gr.update(visible=True)

    try:
        # 0 = fake/spoof, 1 = real, 2 = unknown
        spoof_label = test(crop, "./resources/anti_spoof_models", _device)
    except Exception as e:
        return status_html(f"⚠️ Verification error: {e}", "err"), attendance_done, gr.update(visible=True)

    if spoof_label == 0:
        return status_html("⚠️ Potential spoof detected — please use a real face photo.", "err"), attendance_done, gr.update(visible=True)

    prefix = ""
    if spoof_label == 2:
        prefix = status_html("ℹ️ Anti-spoof could not fully verify the face — continuing.", "warn")
    else:
        prefix = status_html("✅ Genuine face verified!", "ok")

    faces_tensor = fc.get_face_tensors_from_pil(pil_img)
    embeddings = fc.get_embeddings_from_faces(faces_tensor)
    if not embeddings:
        return prefix + status_html("❌ Failed to process face embedding.", "err"), attendance_done, gr.update(visible=True)

    face_emb = embeddings[0]
    employees = fc.load_all_employees()
    if not employees:
        return prefix + status_html("No employees registered yet.", "warn"), attendance_done, gr.update(visible=True)

    best_match, best_dist = None, 1.0
    for s in employees:
        dist = fc.cosine_distance(face_emb, s["Embedding"])
        if dist < best_dist:
            best_dist, best_match = dist, s

    if not (best_match and best_dist < SIMILARITY_THRESHOLD):
        return prefix + status_html("❓ Face recognized but no matching registered employee found.", "warn"), attendance_done, gr.update(visible=True)

    emp_email = best_match.get("email", "")
    emp_name = best_match.get("Name", "")
    status = fc.crm_face_status(emp_email)
    record = status if isinstance(status, dict) and "error" not in status else None
    checked_in = bool(record and record.get("checkIn"))
    checked_out = bool(record and record.get("checkOut"))

    if checked_in and checked_out:
        msg = prefix + status_html(f"✅ Attendance complete today for <strong>{emp_name}</strong>.", "info")
        return msg, True, gr.update(visible=False)

    action = fc.crm_check_out if checked_in else fc.crm_check_in
    code, msg = action(emp_email, photo_hash)
    ts = datetime.datetime.now().strftime("%I:%M %p")
    if code in (200, 201):
        out = prefix + status_html(f"✅ {msg}<br><strong>{emp_name}</strong><br>{ts}", "ok")
        return out, True, gr.update(visible=False)
    else:
        out = prefix + status_html(f"❌ {msg}", "err")
        return out, attendance_done, gr.update(visible=True)


def reset_capture():
    """Used by the 'Try again / Capture again' button to clear state."""
    return None, status_html("🧍 Ready — look at the camera.", "info"), False, gr.update(visible=False)


# --------------------------- APP LAYOUT ---------------------------
with gr.Blocks(css=CUSTOM_CSS, title="Mark Attendance") as demo:
    attendance_done_state = gr.State(False)
    redirect_url_state = gr.State("")

    gr.HTML('<div id="main-header"><h1>Mark Your Attendance</h1></div>')

    with gr.Accordion("First time? Register your face (or update your photo)", open=True, visible=True) as reg_accordion:
        reg_email = gr.Textbox(label="Your CRM email")
        reg_image = gr.Image(label="Take or upload a clear frontal photo", sources=["webcam", "upload"], type="filepath")
        reg_btn = gr.Button("Register my face", elem_id="register-btn")
        reg_status = gr.HTML()

    gr.HTML("<hr/>")

    back_link = gr.HTML(visible=False)
    cam_image = gr.Image(
        label="Look at the camera",
        sources=["webcam"],
        streaming=True,
        type="filepath",
    )
    capture_status = gr.HTML(
        status_html(
            "📷 When the browser asks for camera access, click <strong>Allow</strong>. "
            "Once the camera feed appears, your photo is captured automatically — no button needed.",
            "info",
        )
    )
    retry_btn = gr.Button("🔄 Try again / Capture again", elem_id="capture-btn", visible=False)

    # --- Registration wiring ---
    reg_btn.click(
        fn=do_register,
        inputs=[reg_email, reg_image, redirect_url_state],
        outputs=[reg_status, reg_accordion],
    )

    # --- Auto check-in/out wiring ---
    # `streaming=True` fires `.stream()` on every webcam frame; we throttle
    # inside process_capture via attendance_done_state so a match is only
    # acted on once per round.
    cam_image.stream(
        fn=process_capture,
        inputs=[cam_image, attendance_done_state],
        outputs=[capture_status, attendance_done_state, retry_btn],
        show_progress="hidden",
        stream_every=1.0,  # one frame per second is plenty for MTCNN + anti-spoof
    )

    retry_btn.click(
        fn=reset_capture,
        inputs=[],
        outputs=[cam_image, capture_status, attendance_done_state, retry_btn],
    )

    # --- Read query params (email / userId / redirect) on load ---
    def on_load(request: gr.Request):
        params = dict(request.query_params) if request else {}
        email = (params.get("email") or "").strip().lower()
        user_id = str(params.get("userId") or "").strip()
        redirect = (params.get("redirect") or "").strip()
        if not redirect.startswith(("http://", "https://")):
            redirect = ""

        registered = check_registration(email, user_id)
        back_html = f'<a href="{redirect}">← Back to dashboard</a>' if redirect else ""

        if registered:
            reg_html = status_html(
                "✅ Your face is already registered — capture a new photo below to check in / check out.", "ok"
            )
            return (
                gr.update(visible=False),   # reg_accordion hidden
                email,                       # reg_email prefill (harmless even if hidden)
                gr.update(value=back_html, visible=bool(redirect)),
                redirect,
            )
        else:
            return (
                gr.update(visible=True),
                email,
                gr.update(value=back_html, visible=bool(redirect)),
                redirect,
            )

    demo.load(
        fn=on_load,
        inputs=[],
        outputs=[reg_accordion, reg_email, back_link, redirect_url_state],
    )


if __name__ == "__main__":
    # 0.0.0.0 so other machines on the network can open the app too. Note:
    # browsers only allow webcam access on https:// (or localhost) — so if
    # employees open it from another PC, serve this app over HTTPS (e.g. a
    # reverse proxy / tunnel) or tell them to open http://localhost:7860 on
    # the machine that runs it.
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))