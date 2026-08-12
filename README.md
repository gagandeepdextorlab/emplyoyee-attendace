---
title: Face Attendance
short_description: Face-based check-in / check-out attendance for the CRM. Capture your face with the camera to mark attendance.
emoji: 👤
colorFrom: red
colorTo: red
sdk: gradio
sdk_version: "6.23.1"
app_file: app.py
python_version: "3.11"
pinned: false
---

# Face Attendance System (Gradio)

This folder holds the face-attendance side of the CRM. Everything runs in a single
**Gradio app** (`app.py`) — registration, face check-in and check-out are all
handled here, and registered faces are saved straight into the shared MongoDB
database that the CRM uses.

## Components

| File            | Purpose                                                        |
|-----------------|----------------------------------------------------------------|
| `app.py`        | Gradio UI — Register face, check in / out with your face       |
| `face_core.py`  | Shared helpers (models, DB, CRM calls)                         |
| `test.py`       | Anti-spoof classifier used before matching the face            |

## How it works

1. **Registration happens in the CRM dashboard.** The employee opens the **Attendance**
   tab and takes / uploads a clear frontal photo right there (camera or file upload).
   The admin can also do it from the **Users tab**. The backend saves the photo into
   the shared `employees` collection marked as **pending** (no embedding yet — the
   face models live here).
2. **This app finalizes the registration.** The first time the employee opens this
   app to check in, it finds their pending photo, computes the embedding with its
   built-in models and marks the face as registered — so the registration form is
   never needed in the Gradio app itself. (A self-service form is still available
   here as a fallback for direct visits.)
3. **Check-in / check-out happens here too.** The app opens the webcam and
   automatically captures photos (streaming). The face itself drives both actions:
   not checked in yet → a capture checks you in; already checked in → tap
   **"Try again / Capture again"** for a fresh capture to check out. Attendance is
   recorded **in the CRM only** (shown in the CRM dashboard's Attendance tab) via the
   backend API — no face photo is stored when marking attendance.
4. **The CRM reads the same database.** The Node.js backend queries the shared
   `employees` collection directly, so the "Registered" badges in the Users tab and
   the face-status check in the Attendance tab work with no extra service running.

There is **no separate Flask API** anymore — just this Gradio app.

## Setup

1. **Shared secret** — both sides must use the same key:
   - `backend/.env`: `FACE_ATTENDANCE_API_KEY=<secret>` (already added for you)
   - this folder's `.env`: `CRM_FACE_API_KEY=<same secret>` (already added)
   - this folder's `.env`: `MONGO_URI`, `CRM_API_URL=http://localhost:5000`

2. **Database name must match the backend.** The backend reads the shared `employees`
   collection from its own MongoDB connection, so this app's `DB_NAME` must be the
   same database the backend's `MONGO_URI` points to (e.g. `complete_crm`). If they
   differ, the CRM won't see registered faces.

3. **Install dependencies** (in this folder):
   ```
   pip install -r requirements.txt
   ```

4. **Start the backend** (already how you run the CRM):
   ```
   cd ../backend && npm start
   ```

5. **Start the Gradio check-in app**:
   ```
   python app.py
   ```
   Open http://localhost:7860.

## Usage

1. **Employees must register their face before checking in.** The first time they
   open the CRM dashboard → **Attendance** tab, they see a **"Register your face to
   check in"** panel right there: take a photo with the webcam or upload one, then
   click **Register my face**. Check-in stays blocked until the face is saved.
2. Admins can also register a face for any employee from the CRM → **Users tab** →
   click **Face** next to the employee → upload a photo. A green "Registered" badge
   appears once the face is saved (the photo is finalized by this app on the
   employee's first check-in).
3. Once registered, the employee opens this app (via **Check in with face**) and the
   photo is **captured automatically** from the webcam stream — no button click
   needed for check-in.
4. The **Attendance History** shown in the CRM dashboard comes from the CRM's own
   attendance records.

## Notes

- Registered face photos live **inside the shared MongoDB database** (`employees`
  collection in the same database the CRM uses) as BSON binary — nothing is kept on
  disk in this folder.
- Registration checks use the **same database as the CRM**, so the Gradio check-in
  app and the CRM's "Registered" badge always agree.
- Face registrations are tied to the employee's **email**. If an employee's CRM email
  ever changes, re-register their face from the Users tab.
- The first registration can take a minute or two (the app loads the face models
  once); subsequent ones are instant.
- On the Next.js Attendance tab there is a **"Check in with face"** button that opens
  the Gradio app (URL configurable via `NEXT_PUBLIC_FACE_ATTENDANCE_URL`, default
  `http://localhost:7860`).
- **Camera permission is asked by the browser, not by this app.** Browsers only
  *remember* the "Allow" choice for `https://` origins (or `localhost`); on plain
  `http://` they re-prompt on every page load, and they **block** the webcam
  entirely on non-localhost IPs. So: employees should open `http://localhost:7860`
  on the machine running the app, or the app should be served over **HTTPS**
  (Hugging Face Spaces already is). Clicking **Allow** on the browser prompt is
  required once — the camera feed then starts and photos are captured
  automatically.
- The app listens on `0.0.0.0`, so other machines on the LAN can open it too —
  but remember the webcam will only work there if it is served over HTTPS.

## Deploy to Hugging Face Spaces

This app is ready to run as a **Gradio Space** on Hugging Face. The `README.md`
frontmatter above already configures the Space (SDK, entry file, theme colors).

### 1. Create the Space

1. Go to <https://huggingface.co/new-space> and pick:
   - **Space name**: e.g. `face-attendance`
   - **License**: whatever fits your project
   - **SDK**: Gradio
2. Create the Space, then push this `attendance/` folder to it:
   ```
   cd attendance
   git remote add hf https://huggingface.co/spaces/<your-username>/<space-name>
   git push hf main
   ```
   The `.pth`/`.caffemodel` anti-spoof model files in `resources/` are already
   tracked in git and will be uploaded with the code.

### 2. Set the secrets (required)

The app reads its configuration from **environment variables** — on Hugging Face
set them as **secrets**: Space → **Settings** → **Variables and secrets** →
**New secret** (or via `huggingface-cli`):

| Secret           | Example                          | Purpose                                        |
|------------------|----------------------------------|------------------------------------------------|
| `MONGO_URI`      | `mongodb+srv://...`              | MongoDB connection string (required)          |
| `DB_NAME`        | *copy from your local `.env`*    | Database holding the `employees` collection. **Must be the same database the CRM backend uses** — a different name means the CRM can't see registered faces. |
| `CRM_API_URL`    | `https://your-crm-backend.com`   | Public URL of the Node.js CRM backend         |
| `CRM_FACE_API_KEY` | (long random string)           | Must match `FACE_ATTENDANCE_API_KEY` in the backend's `.env` |

> **Important**: for the face check-in / check-out calls to work from the Space,
> the CRM backend (`CRM_API_URL`) must be **publicly reachable** (deployed on
> Render/Railway/etc.), not `http://localhost:5000`.
>
> `MONGO_URI` should be a **publicly reachable** MongoDB (e.g. MongoDB Atlas)
> with your network IP allow-list opened to the internet, since the Space can't
> see your home network.

If a secret is missing, the app shows a friendly "configure secrets" message
instead of crashing — no code change needed.

### 3. Point the CRM / frontend at the Space

Once the Space is live at `https://<your-username>-<space-name>.hf.space`, set
`NEXT_PUBLIC_FACE_ATTENDANCE_URL` in the Next.js frontend to that URL so the
"Check in with face" buttons open the hosted app.

### Notes for Hugging Face

- **Cold start**: the first page load after the Space sleeps takes a while —
  Gradio downloads the MTCNN + FaceNet weights (cached under `~/.cache/torch`)
  and loads them on CPU. The Space then keeps them warm while it is running.
- **CPU only**: the Space hardware has no GPU; recognition is slightly slower
  than on your machine but perfectly usable.
