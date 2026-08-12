# Face-registration API for the face-attendance system.
#
# The CRM (Node.js backend) calls this API when an admin registers an
# employee's face from the web app. The CRM saves the uploaded photo itself
# (backend/uploads/) and sends this API a public link to it; we download the
# image, compute the face embedding and store both the embedding and the photo
# in the SHARED CRM database (complete_crm.employees), so the employee can then
# check in / check out from the Streamlit app (app.py).
#
# Run:  python face_api.py   (default port 5001, set FACE_API_PORT to change)
#
# Endpoints (all protected by x-face-api-key = CRM_FACE_API_KEY):
#   POST /api/face/register     JSON: imageUrl + email + name (+ optional
#                               companyId / userId / employeeId / adminId)
#   GET  /api/face/registered   -> {"emails": [...]}
#   GET  /api/face/status       ?email=... -> {"registered": true|false}

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, request

import face_core as fc

app = Flask(__name__)
# Mirror the backend's 5 MB upload cap (rejects oversized bodies with 413)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"message": "Image is too large (max 5 MB)"}), 413


def check_key():
    return bool(fc.CRM_FACE_API_KEY) and request.headers.get("x-face-api-key", "") == fc.CRM_FACE_API_KEY


@app.post("/api/face/register")
def register():
    if not check_key():
        return jsonify({"message": "Invalid face attendance API key"}), 401

    # The CRM posts JSON now (it keeps the photo and sends us the link). The
    # legacy multipart form (image file) is still accepted as a fallback.
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or request.form.get("email") or "").strip().lower()
    name = (data.get("name") or request.form.get("name") or "").strip()
    image_url = (data.get("imageUrl") or "").strip()

    # CRM context stored alongside the face: company / employee / creator /
    # admin ids. These are optional metadata (legacy direct uploads may not
    # have them).
    company_id = (data.get("companyId") or request.form.get("companyId") or "").strip()
    user_id = (data.get("userId") or request.form.get("userId") or "").strip()
    employee_id = (data.get("employeeId") or request.form.get("employeeId") or "").strip()
    created_by_id = (data.get("createdById") or request.form.get("createdById") or "").strip()
    admin_id = (data.get("adminId") or request.form.get("adminId") or "").strip()

    if not email or not fc.valid_email(email):
        return jsonify({"message": "A valid employee email is required"}), 400

    # The CRM keeps the photo itself and only shares the link. We download the
    # image only when we don't already have a matching copy stored in the shared
    # database — a re-registration with the same photo reuses the saved copy
    # instead of re-downloading it. "Same" is decided by file size (HEAD request
    # vs the stored image bytes), so a genuinely new photo is still picked up.
    stored_bytes = fc.employee_image_bytes(email)
    image_bytes = None
    reused = False
    if image_url:
        if stored_bytes and not fc.crm_image_changed(image_url, stored_bytes):
            # Already stored this photo — reuse it (no download needed).
            image_bytes = stored_bytes
            reused = True
        else:
            try:
                r = requests.get(image_url, timeout=60)
                if r.status_code != 200:
                    return jsonify({
                        "message": f"Could not download the face image from the CRM (HTTP {r.status_code})"
                    }), 502
                image_bytes = r.content
            except Exception as e:
                return jsonify({"message": f"Could not download the face image from the CRM: {e}"}), 502
    else:
        # Legacy fallback: direct multipart upload.
        file = request.files.get("image")
        if file is None or not file.filename:
            return jsonify({"message": "A face image URL (imageUrl) is required"}), 400
        image_bytes = file.read()

    if not image_bytes:
        return jsonify({"message": "The face image is empty"}), 400

    nparr = np.frombuffer(image_bytes, np.uint8)
    frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return jsonify({"message": "Could not read the downloaded image"}), 400

    embeddings = fc.get_embeddings_from_faces(
        fc.get_face_tensors_from_pil(fc.pil_from_bgr(frame_bgr))
    )
    if not embeddings:
        return jsonify({
            "message": "No face detected in the image. Please upload a clear frontal photo."
        }), 400

    fc.register_employee(
        email, name, embeddings[0], image_bytes,
        company_id=company_id, user_id=user_id,
        employee_id=employee_id, created_by_id=created_by_id,
        admin_id=admin_id,
    )
    return jsonify({
        "ok": True,
        "email": email,
        "name": name or email.split("@")[0],
        "storedInDb": True,
        "reused": reused,
    })


@app.get("/api/face/registered")
def registered():
    if not check_key():
        return jsonify({"message": "Invalid face attendance API key"}), 401
    return jsonify({"emails": fc.registered_emails()})


@app.get("/api/face/status")
def status():
    """Whether a specific email has a registered face (used by the CRM
    dashboard to require registration before check-in)."""
    if not check_key():
        return jsonify({"message": "Invalid face attendance API key"}), 401
    email = (request.args.get("email") or "").strip().lower()
    if not email:
        return jsonify({"message": "Please provide the employee email"}), 400
    # A face only counts as registered once its embedding exists (a pending
    # photo uploaded from the dashboard is not registered until finalized).
    doc = fc.employees_col().find_one({"email": email, "Embedding": {"$exists": True}})
    return jsonify({"registered": doc is not None})


if __name__ == "__main__":
    if not fc.MONGO_URI:
        print("MONGO_URI is not set. Copy .env.example to .env first.")
        raise SystemExit(1)
    print(f"Face API listening on http://localhost:{fc.FACE_API_PORT}")
    app.run(host="0.0.0.0", port=fc.FACE_API_PORT)
