# Face Attendance System (Python)

This folder holds the face-attendance side of the CRM:

- **Registration happens in the CRM** — an admin opens the **Users tab** in the web app,
  clicks **Face** next to an employee and uploads their photo. The backend saves the
  photo in `backend/uploads/` and sends this folder's Flask API (`face_api.py`) a link to
  it. The API downloads the image, detects the face, and stores **both the photo and the
  face embedding in the shared CRM database** (`complete_crm.employees`) — nothing is kept
  on disk in this folder.
- **Check-in / check-out happens here** — the employee runs the Streamlit app
  (`app.py`), captures their face and checks in / out. Attendance is saved **only in
  the CRM** via the backend API (so it shows in the dashboard) — the face photo is
  **not stored** when marking attendance.

## Components

| File            | Purpose                                                        |
|-----------------|----------------------------------------------------------------|
| `app.py`        | Streamlit UI — Mark Attendance + Attendance History            |
| `face_api.py`   | Flask API — receives face registrations from the CRM (port 5001) |
| `face_core.py`  | Shared helpers (models, DB, CRM calls) used by both            |

## Setup

1. **Shared secret** — both sides must use the same key:
   - `backend/.env`: `FACE_ATTENDANCE_API_KEY=<secret>` (already added for you)
   - `backend/.env`: `FACE_ATTENDANCE_URL=http://localhost:5001` (already added)
   - `backend/.env`: `BACKEND_URL=http://localhost:5000` — the public URL of the CRM
     backend. The CRM hands Python a link to the saved photo using this URL, so it must
     be reachable from the machine running `face_api.py`.
   - this folder's `.env`: `CRM_FACE_API_KEY=<same secret>` (already added)
   - this folder's `.env`: `MONGO_URI`, `CRM_API_URL=http://localhost:5000`

2. **Install dependencies** (in this folder):
   ```
   pip install -r requirements.txt
   ```

3. **Start the backend** (already how you run the CRM):
   ```
   cd ../backend && npm start
   ```

4. **Start the Flask face API** (needed for registrations from the CRM):
   ```
   python face_api.py
   ```

5. **Start the Streamlit check-in app**:
   ```
   streamlit run app.py
   ```
   Open http://localhost:8501.

## Usage

1. **Employees must register their face before checking in.** The first time they open
   the CRM dashboard → **Attendance** tab, they see a **"Register your face to check in"**
   panel (take a photo with their webcam or upload one). Check-in stays blocked until
   the face is saved.
2. Admins can also register a face for any employee from the CRM → **Users** tab →
   click **Face** next to the employee → upload a photo. A green "Registered" badge
   appears once the face is saved.
3. **Registration is also possible from the Streamlit app** (`streamlit run app.py`):
   open **"First time? Register your face"**, type your CRM email, then **take a photo
   with your camera** or **upload an image**, and click **Register my face**. The photo
   is uploaded to the CRM backend (which keeps the image), and the CRM shares only a
   link with Python.
4. **Python downloads the image only if it doesn't already have it** — the CRM is the
   source of truth for the photo; re-registering the same photo reuses the copy already
   stored in the database (same photo is decided by file size, so a genuinely new photo
   is still downloaded).
5. Once registered, the employee captures their face on **Mark Attendance** in the
   Streamlit app. **The face itself drives both check-in and check-out** — there are no
   manual buttons: not checked in yet → the capture checks them in; already checked in
   → capturing again checks them out. Attendance is recorded **in the CRM only** (shown
   in the CRM dashboard's Attendance tab) — no face photo is stored for marking.
6. The **Attendance History** shown in the CRM dashboard comes from the CRM's own
   attendance records.

## Notes

- Registered face photos live **inside the shared MongoDB database** (`employees`
  collection in the same `complete_crm` database the CRM uses) as BSON binary — no
  `employee_images/` folder on disk. The CRM additionally keeps its own copy of the
  registered photo in `backend/uploads/`.
- Registration checks use the **same database as the CRM** — the Streamlit check-in app
  and the CRM's "Registered" badge both read the `employees` collection in
  `complete_crm`.
- If `face_api.py` isn't running, the Users tab shows "App offline" and registrations
  fail with a clear message.
- Face registrations are tied to the employee's **email** and are stored in the
  `employees` collection (existing `students`-named data is migrated automatically). If
  an employee's CRM email ever changes, re-register their face from the Users tab.
- The first registration can take a minute or two (the Python app loads the face
  models once); subsequent ones are instant.
- On the Next.js Attendance tab there is a **"Check in with face"** button that opens
  the Streamlit app (URL configurable via `NEXT_PUBLIC_FACE_ATTENDANCE_URL`).
