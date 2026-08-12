---
title: Face Attendance
short_description: Face-based check-in / check-out attendance for the CRM. Capture your face with the camera to mark attendance.
emoji: 👤
colorFrom: red
colorTo: red
sdk: streamlit
sdk_version: "1.52.1"
app_file: app.py
python_version: "3.11"
pinned: false
---

# Face Attendance System (Streamlit)

This folder holds the face-attendance side of the CRM. It runs two small
Python services:

| Service          | File            | Port  | Purpose                                              |
|------------------|-----------------|-------|------------------------------------------------------|
| Streamlit app    | `app.py`        | 8501  | Webcam check-in / check-out + self-service registration |
| Flask API        | `face_api.py`   | 5001  | Receives face registrations from the CRM backend (admin / dashboard uploads) |

Both share `face_core.py`, which holds the face models, MongoDB access and the
CRM API calls. Registered faces are saved straight into the **shared MongoDB
database** that the CRM uses, so no photo ever has to be transferred through
the backend to be matched.

## Components

| File            | Purpose                                                        |
|-----------------|----------------------------------------------------------------|
| `app.py`        | Streamlit UI — Register face, check in / out with your face    |
| `face_api.py`   | Flask API used by the Node.js backend (`/api/face/*`)          |
| `face_core.py`  | Shared helpers (models, DB, CRM calls)                         |
| `autocapture/`  | Tiny build-free Streamlit component that auto-captures a photo from the webcam |
| `test.py`       | Anti-spoof classifier used before matching the face            |

## How it works

1. **Registration happens in the CRM dashboard.** The employee opens the
   **Attendance** tab and takes / uploads a clear frontal photo right there
   (camera or file upload). The admin can also do it from the **Users tab**.
   The backend forwards the photo to `face_api.py` (running on port 5001),
   which computes the face embedding and stores the face in the shared
   `employees` collection.
2. **This app finalizes pending registrations.** Photos uploaded via the
   backend are saved as *pending* (no embedding yet). The first time the
   employee opens the Streamlit app, it picks up their pending photo, computes
   the embedding and marks the face as registered — so the registration form
   is rarely needed. (A self-service form is still available here as a
   fallback for direct visits.)
3. **Check-in / check-out happens here too.** The app opens the webcam and
   automatically captures a photo (2-second countdown once the camera is
   streaming). The face drives both actions: not checked in yet → a capture
   checks you in; already checked in → tap **"Capture again to check out"**.
   Attendance is recorded **in the CRM only** via the backend API — no face
   photo is stored when marking attendance.
4. **The CRM reads the same database.** The Node.js backend queries the shared
   `employees` collection (through `face_api.py`), so the "Registered" badges
   in the Users tab and the face-status check in the Attendance tab work with
   `face_api.py` running.

## Setup

1. **Shared secret** — both sides must use the same key:
   - `backend/.env`: `FACE_ATTENDANCE_API_KEY=<secret>` (already added for you)
   - this folder's `.env`: `CRM_FACE_API_KEY=<same secret>` (already added)
   - this folder's `.env`: `MONGO_URI`, `CRM_API_URL=http://localhost:5000`

2. **Database name must match the backend.** The backend reads the shared
   `employees` collection from its own MongoDB connection, so this app's
   `DB_NAME` must be the same database the backend's `MONGO_URI` points to
   (e.g. `complete_crm`). If they differ, the CRM won't see registered faces.

3. **Install dependencies** (in this folder):
   ```
   pip install -r requirements.txt
   ```

4. **Start the backend** (already how you run the CRM):
   ```
   cd ../backend && npm start
   ```

5. **Start the two Python services** (each in its own terminal):
   ```
   cd attendance
   python face_api.py        # port 5001 — the CRM backend talks to this
   streamlit run app.py      # port 8501 — employees open this to check in
   ```
   Open http://localhost:8501.

## Usage

1. **Employees must register their face before checking in.** The first time
   they open the CRM dashboard → **Attendance** tab, they see a **"Register
   your face to check in"** panel right there: take a photo with the webcam or
   upload one, then click **Register my face**.
2. Admins can also register a face for any employee from the CRM → **Users
   tab** → click **Face** next to the employee → upload a photo. A green
   "Registered" badge appears once the face is saved.
3. Once registered, the employee opens this app (via **Check in with face**)
   and the photo is **captured automatically** from the webcam stream — no
   button click needed for check-in.
4. The **Attendance History** shown in the CRM dashboard comes from the CRM's
   own attendance records.

## Notes

- Registered face photos live **inside the shared MongoDB database**
  (`employees` collection in the same database the CRM uses) as BSON binary —
  nothing is kept on disk in this folder.
- Face registrations are tied to the employee's **email**. If an employee's
  CRM email ever changes, re-register their face from the Users tab.
- The first registration can take a minute or two (the app loads the face
  models once); subsequent ones are instant.
- On the Next.js Attendance tab there is a **"Check in with face"** button that
  opens the Streamlit app (URL configurable via `NEXT_PUBLIC_FACE_ATTENDANCE_URL`,
  default `http://localhost:8501`).
- **Camera permission is asked by the browser, not by this app.** Browsers
  only *remember* the "Allow" choice for `https://` origins (or `localhost`);
  on plain `http://` they re-prompt on every page load, and they **block** the
  webcam entirely on non-localhost IPs. So employees should open
  `http://localhost:8501` on the machine running the app, or the app should be
  served over **HTTPS**.
- The Streamlit app listens on `0.0.0.0`, so other machines on the LAN can
  open it too — but remember the webcam will only work there if it is served
  over HTTPS.

## Deploy to Hugging Face Spaces

This app is ready to run as a **Streamlit Space** on Hugging Face (see the
`README.md` frontmatter above).

1. Create a Space with **SDK: Streamlit**, then push this `attendance/` folder:
   ```
   cd attendance
   git remote add hf https://huggingface.co/spaces/<your-username>/<space-name>
   git push hf main
   ```
2. Set the secrets: Space → **Settings** → **Variables and secrets**:
   `MONGO_URI`, `DB_NAME` (must match the backend's database), `CRM_API_URL`
   (must be publicly reachable) and `CRM_FACE_API_KEY`.
3. Point the frontend at the Space with `NEXT_PUBLIC_FACE_ATTENDANCE_URL`.

> **Note:** a Hugging Face Space exposes one port, so the Flask API
> (`face_api.py`, port 5001) can't run inside the same Space. For a hosted
> deployment, run `face_api.py` on a second service (Render / Railway / a VPS)
> and set the backend's `FACE_ATTENDANCE_URL` to it — the Streamlit UI and the
> backend then both work over HTTPS.
