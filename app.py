# # app.py
# import os
# import uuid
# import cv2
# import numpy as np
# import pandas as pd
# import streamlit as st
# from streamlit_option_menu import option_menu
# from pymongo import MongoClient
# from facenet_pytorch import MTCNN, InceptionResnetV1
# from PIL import Image
# import torch
# import datetime
# from test import test  
# from dotenv import load_dotenv
# import base64

# load_dotenv()

# # --------------------------- PAGE CONFIG ---------------------------
# st.set_page_config(page_title="Face Attendance System", layout="wide", initial_sidebar_state="collapsed")

# # --------------------------- CONFIG ---------------------------
# MONGO_URI = os.getenv("MONGO_URI")
# DB_NAME = os.getenv("DB_NAME", "attendance_system")
# STUDENTS_COLLECTION = "students"
# ATTENDANCE_COLLECTION = "attendance_history"

# ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
# STUDENT_IMG_DIR = os.path.join(ROOT_DIR, "student_images")
# ATTENDANCE_IMG_DIR = os.path.join(ROOT_DIR, "attendance_images")
# os.makedirs(STUDENT_IMG_DIR, exist_ok=True)
# os.makedirs(ATTENDANCE_IMG_DIR, exist_ok=True)

# ALLOWED_IMAGE_EXT = ['png', 'jpg', 'jpeg']
# SIMILARITY_THRESHOLD = 0.6

# COLOR_PRIMARY = "#1E3A8A"  # Deep blue
# COLOR_LIGHT_BG = "#FFFFFF"  # White for cards
# COLOR_CARD_BORDER = "#E2E8F0"

# # --------------------------- CUSTOM CSS ---------------------------
# st.markdown(f"""
#     <style>
#     /* Main container background */
#     .stApp {{
#         background-color: #0E1117;
#         color: #FAFAFA;
#     }}
    
#     /* Header */
#     .main-header {{
#         background-color: {COLOR_PRIMARY};
#         padding: 1.5rem;
#         border-radius: 12px;
#         text-align: center;
#         margin-bottom: 2.5rem;
#         box-shadow: 0 6px 16px rgba(0,0,0,0.2);
#     }}
#     .main-header h1 {{
#         color: white;
#         margin: 0;
#         font-size: 2.8rem;
#         font-weight: 700;
#     }}
    
#     /* Section cards - white background */
#     .section-card {{
#         background-color: {COLOR_LIGHT_BG};
#         color: #1F2937;
#         padding: 2rem;
#         border-radius: 16px;
#         box-shadow: 0 8px 24px rgba(0,0,0,0.15);
#         margin-bottom: 2rem;
#         border: 1px solid {COLOR_CARD_BORDER};
#     }}
    
#     /* Subheaders in cards */
#     .section-card h2, .section-card h3 {{
#         color: {COLOR_PRIMARY};
#         margin-top: 0;
#     }}
    
#     /* Buttons */
#     .stButton>button {{
#         background-color: {COLOR_PRIMARY};
#         color: white;
#         border-radius: 12px;
#         height: 3.5em;
#         width: 100%;
#         font-weight: 600;
#         font-size: 1.1rem;
#         border: none;
#         transition: all 0.3s ease;
#         box-shadow: 0 4px 12px rgba(30,58,138,0.3);
#     }}
#     .stButton>button:hover {{
#         background-color: #1e40af;
#         transform: translateY(-3px);
#         box-shadow: 0 8px 20px rgba(30,58,138,0.4);
#     }}
    
#     /* Info/Warning/Error in cards */
#     .section-card .stInfo, .section-card .stWarning, .section-card .stError, .section-card .stSuccess {{
#         border-left: 5px solid {COLOR_PRIMARY};
#         background-color: #EFF6FF;
#     }}
    
#     /* Option menu adjustment for dark theme */
#     [data-testid="stHorizontalBlock"] .st-bq {{
#         background-color: #1E293B !important;
#     }}
    
#     /* Text inputs and radio in cards */
#     .section-card .stTextInput > div > div > input {{
#         background-color: #F8FAFC;
#     }}
    
#     /* Dataframe */
#     .stDataFrame {{
#         background-color: {COLOR_LIGHT_BG};
#     }}
#     </style>
# """, unsafe_allow_html=True)

# # --------------------------- HEADER ---------------------------
# st.markdown(f"""
#     <div class="main-header">
#         <h1>Student Attendance System</h1>
#     </div>
# """, unsafe_allow_html=True)

# # --------------------------- MENU ---------------------------
# selected_menu = option_menu(
#     menu_title=None,
#     options=['Student Validation', 'View Attendance History', 'Add Student'],
#     icons=['camera-fill', 'clock-history', 'person-plus-fill'],
#     menu_icon="cast",
#     default_index=0,
#     orientation="horizontal",
#     styles={
#         "container": {"padding": "0!important", "background-color": "#1E293B", "border-radius": "12px", "margin-bottom": "2rem"},
#         "icon": {"color": COLOR_PRIMARY, "font-size": "20px"},
#         "nav-link": {
#             "font-size": "17px",
#             "text-align": "center",
#             "margin": "0px",
#             "--hover-color": "#334155",
#             "padding": "16px",
#             "color": "#E2E8F0"
#         },
#         "nav-link-selected": {"background-color": COLOR_PRIMARY, "color": "white", "border-radius": "12px"},
#     }
# )

# # --------------------------- MODELS & UTILITIES ---------------------------
# # (All unchanged - same as before)
# @st.cache_resource
# def get_mongo_client(uri: str):
#     return MongoClient(uri)

# client = get_mongo_client(MONGO_URI)
# db = client[DB_NAME]
# students_col = db[STUDENTS_COLLECTION]
# attendance_col = db[ATTENDANCE_COLLECTION]

# device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20,
#               thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True,
#               device=device, keep_all=True)
# resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# def pil_from_bgr(frame_bgr):
#     rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
#     return Image.fromarray(rgb)

# def get_face_tensors_from_pil(pil_img):
#     try:
#         faces = mtcnn(pil_img)
#         return faces
#     except Exception as e:
#         st.error(f"Face detection error: {e}")
#         return None

# def get_embeddings_from_faces(face_tensors):
#     if face_tensors is None:
#         return []
#     with torch.no_grad():
#         if face_tensors.ndim == 3:
#             face_tensors = face_tensors.unsqueeze(0)
#         face_tensors = face_tensors.to(device)
#         embeds = resnet(face_tensors)
#         return [emb.detach().cpu().numpy().astype(np.float32).reshape(-1) for emb in embeds]

# def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
#     a = a.astype(np.float32)
#     b = b.astype(np.float32)
#     denom = (np.linalg.norm(a) * np.linalg.norm(b))
#     if denom == 0:
#         return 1.0
#     return 1 - (np.dot(a, b) / denom)

# # --------------------------- DB HELPERS ---------------------------
# # (Unchanged)
# def student_exists_by_name(name: str) -> bool:
#     return students_col.find_one({"Name": name}) is not None

# def save_student_to_db(student_id: str, name: str, embedding: np.ndarray, image_path: str):
#     students_col.insert_one({
#         "_id": student_id,
#         "Name": name,
#         "Embedding": embedding.tolist(),
#         "Image_Path": image_path,
#         "CreatedAt": datetime.datetime.utcnow()
#     })

# def load_all_students():
#     docs = list(students_col.find({}))
#     students = []
#     for d in docs:
#         try:
#             emb = np.array(d.get("Embedding", []), dtype=np.float32)
#             if emb.shape[0] == 512:
#                 students.append({
#                     "_id": d["_id"],
#                     "Name": d["Name"],
#                     "Embedding": emb,
#                     "Image_Path": d.get("Image_Path", "")
#                 })
#         except Exception:
#             continue
#     return students

# def attendance_already_marked(student_id: str, date_str: str) -> bool:
#     return attendance_col.find_one({"student_id": student_id, "date": date_str}) is not None

# def save_attendance_record(student_id: str, student_name: str, image_path: str):
#     now = datetime.datetime.now()
#     dt_string = now.strftime('%Y-%m-%d %H:%M:%S')
#     date_today = now.strftime('%Y-%m-%d')
#     attendance_col.insert_one({
#         "student_id": student_id,
#         "student_name": student_name,
#         "Timing": dt_string,
#         "date": date_today,
#         "Image_Path": image_path
#     })

# # --------------------------- MAIN PAGES ---------------------------

# if selected_menu == 'Student Validation':
#     st.markdown("### Mark Student Attendance", unsafe_allow_html=True)
    
#     col_left, col_right = st.columns([2, 1.8])
    
#     with col_left:
#         st.subheader("Capture Face")
#         img_file_buffer = st.camera_input("Take a clear photo of the student's face", key="validation_cam")
#         st.markdown('</div>', unsafe_allow_html=True)
    
#     with col_right:
#         st.subheader("Status & Actions")
        
#         if img_file_buffer is not None:
#             file_bytes = img_file_buffer.getvalue()
#             nparr = np.frombuffer(file_bytes, np.uint8)
#             frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#             pil_img = pil_from_bgr(frame_bgr)

#             boxes, _ = mtcnn.detect(pil_img)
#             display_img = frame_bgr.copy()
#             if boxes is not None:
#                 boxes = boxes.astype(int)
#                 for (x1, y1, x2, y2) in boxes:
#                     cv2.rectangle(display_img, (x1, y1), (x2, y2), (30, 58, 138), 4)  # Thicker, matching primary
            
#             st.image(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB), 
#                      caption="Detected Faces", width=600)

#             faces_tensor = get_face_tensors_from_pil(pil_img)
#             embeddings = get_embeddings_from_faces(faces_tensor)

#             real_face_indices = []
#             if boxes is not None:
#                 for i, (x1, y1, x2, y2) in enumerate(boxes):
#                     crop = frame_bgr[y1:y2, x1:x2].copy()
#                     if crop.size == 0:
#                         continue
#                     try:
#                         spoof_score = test(crop, "./resources/anti_spoof_models", device)
#                         if spoof_score <= 1:
#                             real_face_indices.append(i)
#                         else:
#                             st.warning(f"Face {i+1}: Potential spoof detected (score: {spoof_score:.2f})")
#                     except Exception as e:
#                         st.error(f"Anti-spoof check failed for Face {i+1}")

#             if len(real_face_indices) > 0 and embeddings:
#                 if st.button("Mark Attendance", type="primary", use_container_width=True):
#                     students = load_all_students()
#                     if len(students) == 0:
#                         st.error("No registered students found. Please add students first.")
#                     else:
#                         marked = False
#                         for idx in real_face_indices:
#                             face_emb = embeddings[idx]
#                             best_match = None
#                             best_dist = 1.0
#                             for s in students:
#                                 dist = cosine_distance(face_emb, s["Embedding"])
#                                 if dist < best_dist:
#                                     best_dist = dist
#                                     best_match = s
                            
#                             if best_match and best_dist < SIMILARITY_THRESHOLD:
#                                 sid = best_match["_id"]
#                                 sname = best_match["Name"]
#                                 today = datetime.datetime.now().strftime('%Y-%m-%d')
#                                 if attendance_already_marked(sid, today):
#                                     st.info(f"Attendance already recorded today for **{sname}**")
#                                 else:
#                                     att_path = os.path.join(ATTENDANCE_IMG_DIR, 
#                                                            f"{sid}_{sname}_{today}_{uuid.uuid4().hex[:6]}.jpg")
#                                     with open(att_path, "wb") as f:
#                                         f.write(file_bytes)
#                                     save_attendance_record(sid, sname, att_path)
#                                     st.success(f"Attendance successfully marked for **{sname}**")
#                                     marked = True
#                             else:
#                                 st.warning("No matching student found in database.")
                       
#             elif len(real_face_indices) == 0:
#                 st.error("No genuine face detected. Please try again.")
#             else:
#                 st.error("Face detection failed. Ensure good lighting and frontal pose.")
        
#         else:
#             st.info("Capture a photo to start the attendance process.")
        
#         st.markdown('</div>', unsafe_allow_html=True)


# elif selected_menu == 'View Attendance History':
#     st.markdown("### Attendance Records")
    
#     records = list(attendance_col.find({}).sort("Timing", -1))
    
#     if len(records) == 0:
#         st.info("No attendance records found yet.")
#     else:
#         # Prepare data for DataFrame
#         data = []
#         for idx, rec in enumerate(records, start=1):
#             # Load image as base64
#             img_path = rec.get("Image_Path", "")
#             if img_path and os.path.exists(img_path):
#                 with open(img_path, "rb") as f:
#                     img_bytes = f.read()
#                     encoded = base64.b64encode(img_bytes).decode()
#                     img_html = f'<img src="data:image/jpeg;base64,{encoded}" width="50" height="50">'
#             else:
#                 img_html = "No Image"
            
#             data.append({
#                 "S.No": idx,
#                 "Image": img_html,
#                 "Student Name": rec.get("student_name", "-"),
#                 "Timestamp": rec.get("Timing", "-"),
#                 "Date": rec.get("date", "-")
#             })
        
#         df_display = pd.DataFrame(data)
        
#         # Render as HTML table to show images
#         def render_html_table(df):
#             html = df.to_html(escape=False, index=False)
#             return html
        
#         st.markdown(render_html_table(df_display), unsafe_allow_html=True)

# elif selected_menu == 'Add Student':
#     st.markdown("### Register New Student")
    
#     col1, col2 = st.columns(2)
    
#     with col1:
#         st.subheader("Student Details")
#         student_name = st.text_input("Full Name (must be unique)", placeholder="Enter full name")
        
#         pic_option = st.radio("Image Source", ["Capture with Camera", "Upload Image"], horizontal=True)
        
#         if pic_option == "Upload Image":
#             uploaded_file = st.file_uploader("Upload clear frontal face photo", 
#                                              type=ALLOWED_IMAGE_EXT)
#             image_bytes = uploaded_file.getvalue() if uploaded_file else None
#         else:
#             camera_input = st.camera_input("Capture student photo")
#             image_bytes = camera_input.getvalue() if camera_input else None
        
#         st.markdown('</div>', unsafe_allow_html=True)
    
#     with col2:
#         st.subheader("Preview")
        
#         if image_bytes:
#             nparr = np.frombuffer(image_bytes, np.uint8)
#             img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#             img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
#             st.image(img_rgb, caption="Image Preview", use_column_width=True)
            
#             pil_img = Image.fromarray(img_rgb)
#             faces = mtcnn(pil_img)
#             if faces is None or len(faces) == 0:
#                 st.warning("No face detected.")
#             else:
#                 st.success(f"{len(faces)} face(s) detected – ready to register.")
#         else:
#             st.info("Provide an image to preview.")
        
#         st.markdown('</div>', unsafe_allow_html=True)
    
#     if st.button("Register Student", type="primary", use_container_width=True):
#         if not student_name.strip():
#             st.error("Please enter a valid student name.")
#         elif image_bytes is None:
#             st.error("Please provide a photo.")
#         elif student_exists_by_name(student_name.strip()):
#             st.error("Student name already exists.")
#         else:
#             nparr = np.frombuffer(image_bytes, np.uint8)
#             frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#             pil_img = pil_from_bgr(frame_bgr)
            
#             faces_tensor = get_face_tensors_from_pil(pil_img)
#             embeddings = get_embeddings_from_faces(faces_tensor)
            
#             if len(embeddings) == 0:
#                 st.error("No face detected in image.")
#             else:
#                 emb = embeddings[0]
#                 student_id = str(uuid.uuid4())
#                 safe_name = "".join(c for c in student_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
#                 image_path = os.path.join(STUDENT_IMG_DIR, f"{student_id}_{safe_name}.jpg")
                
#                 with open(image_path, "wb") as f:
#                     f.write(image_bytes)
                
#                 save_student_to_db(student_id, student_name.strip(), emb, image_path)
                
#                 st.success(f"Student **{student_name.strip()}** registered successfully!")
#                 st.info(f"Student ID: `{student_id}`")
#                 st.image(image_path, caption="Saved Profile Image", width=400)


# app.py
import os
import uuid
import cv2
import numpy as np
import streamlit as st
from pymongo import MongoClient
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import torch
import datetime
from test import test  
from dotenv import load_dotenv

load_dotenv()

# --------------------------- PAGE CONFIG ---------------------------
st.set_page_config(page_title="Mark Attendance", layout="centered", initial_sidebar_state="collapsed")

# --------------------------- CONFIG ---------------------------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "attendance_system")
STUDENTS_COLLECTION = "students"
ATTENDANCE_COLLECTION = "attendance_history"

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ATTENDANCE_IMG_DIR = os.path.join(ROOT_DIR, "attendance_images")
os.makedirs(ATTENDANCE_IMG_DIR, exist_ok=True)

SIMILARITY_THRESHOLD = 0.6
COLOR_PRIMARY = "#1E3A8A"

# --------------------------- CUSTOM CSS ---------------------------
st.markdown(f"""
    <style>
    *{{
        padding: 0px;
        margin: 0px;
    }}
    .stApp {{
        background-color: #0E1117;
        color: #FAFAFA;
    }}
    
    .main-header {{
        background-color: {COLOR_PRIMARY};
        padding: 1.8rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }}
    .main-header h1 {{
        color: white;
        margin: 0;
        font-size: 2.4rem;
        font-weight: 700;
    }}
    
    .card {{
        background-color: white;
        color: #1F2937;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        margin: 0 auto;
        max-width: 500px;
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
        box-shadow: 0 4px 15px rgba(30,58,138,0.4);
    }}
    
    .stButton>button:hover {{
        background-color: #1e40af;
        transform: translateY(-2px);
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
@st.cache_resource
def get_mongo_client(uri: str):
    return MongoClient(uri)

client = get_mongo_client(MONGO_URI)
db = client[DB_NAME]
students_col = db[STUDENTS_COLLECTION]
attendance_col = db[ATTENDANCE_COLLECTION]

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20,
              thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True,
              device=device, keep_all=True)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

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

def load_all_students():
    docs = list(students_col.find({}))
    students = []
    for d in docs:
        try:
            emb = np.array(d.get("Embedding", []), dtype=np.float32)
            if emb.shape[0] == 512:
                students.append({
                    "_id": d["_id"],
                    "Name": d["Name"],
                    "Embedding": emb
                })
        except:
            continue
    return students

def attendance_already_marked(student_id: str, date_str: str) -> bool:
    return attendance_col.find_one({"student_id": student_id, "date": date_str}) is not None

def save_attendance_record(student_id: str, student_name: str, image_bytes: bytes):
    now = datetime.datetime.now()
    dt_string = now.strftime('%Y-%m-%d %H:%M:%S')
    date_today = now.strftime('%Y-%m-%d')
    att_path = os.path.join(ATTENDANCE_IMG_DIR, 
                            f"{student_id}_{student_name}_{date_today}_{uuid.uuid4().hex[:8]}.jpg")
    with open(att_path, "wb") as f:
        f.write(image_bytes)
    attendance_col.insert_one({
        "student_id": student_id,
        "student_name": student_name,
        "Timing": dt_string,
        "date": date_today,
        "Image_Path": att_path
    })

# --------------------------- MAIN UI ---------------------------
# st.markdown('<div class="card">', unsafe_allow_html=True)

# st.subheader("📸 Capture Your Face")

img_file_buffer = st.camera_input("Take a clear frontal photo", key="attendance_cam")

if img_file_buffer is not None:
    file_bytes = img_file_buffer.getvalue()
    nparr = np.frombuffer(file_bytes, np.uint8)
    frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    pil_img = pil_from_bgr(frame_bgr)

    # Face detection
    boxes, _ = mtcnn.detect(pil_img)
    
    if boxes is None or len(boxes) == 0:
        st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ No face detected. Please try again.</div>', unsafe_allow_html=True)
    
    else:
        # Anti-spoofing check on first detected face
        x1, y1, x2, y2 = map(int, boxes[0])
        crop = frame_bgr[y1:y2, x1:x2]
        
        if crop.size == 0:
            st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ Invalid face crop. Try again.</div>', unsafe_allow_html=True)
        else:
            try:
                spoof_score = test(crop, "./resources/anti_spoof_models", device)
                
                if spoof_score > 1:
                    st.markdown(f'<div class="status-box" style="background:#FEE2E2; color:#991B1B;">⚠️ Potential spoof detected (score: {spoof_score:.2f})</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="status-box" style="background:#DCFCE7; color:#166534;">✅ Genuine face verified!</div>', unsafe_allow_html=True)
                    
                    # Get embedding
                    faces_tensor = get_face_tensors_from_pil(pil_img)
                    embeddings = get_embeddings_from_faces(faces_tensor)
                    
                    if len(embeddings) > 0:
                        face_emb = embeddings[0]
                        students = load_all_students()
                        
                        if len(students) == 0:
                            st.markdown('<div class="status-box" style="background:#FEF3C7; color:#92400E;">No students registered yet.</div>', unsafe_allow_html=True)
                        else:
                            best_match = None
                            best_dist = 1.0
                            for s in students:
                                dist = cosine_distance(face_emb, s["Embedding"])
                                if dist < best_dist:
                                    best_dist = dist
                                    best_match = s
                            
                            if best_match and best_dist < SIMILARITY_THRESHOLD:
                                today = datetime.datetime.now().strftime('%Y-%m-%d')
                                if attendance_already_marked(best_match["_id"], today):
                                    st.markdown(f'<div class="status-box" style="background:#DBEAFE; color:#1E40AF;">✅ Attendance already marked today for <strong>{best_match["Name"]}</strong></div>', unsafe_allow_html=True)
                                else:
                                    if st.button("🔔 Mark Attendance Now", type="primary", use_container_width=True):
                                        save_attendance_record(best_match["_id"], best_match["Name"], file_bytes)
                                        st.markdown(f'<div class="status-box" style="background:#DCFCE7; color:#166534; font-size:1.3rem;">🎉 Attendance successfully marked!<br><strong>{best_match["Name"]}</strong><br>{datetime.datetime.now().strftime("%I:%M %p")}</strong></div>', unsafe_allow_html=True)
                                        st.balloons()
                            else:
                                st.markdown('<div class="status-box" style="background:#FEF3C7; color:#92400E;">❓ Face recognized but no matching registered student found.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="status-box" style="background:#FEE2E2; color:#991B1B;">❌ Failed to process face embedding.</div>', unsafe_allow_html=True)
            except Exception as e:
                st.markdown(f'<div class="status-box" style="background:#FEE2E2; color:#991B1B;">⚠️ Verification error: {str(e)}</div>', unsafe_allow_html=True)
else:
    st.info("👆 Take a clear photo of your face to mark attendance.")

st.markdown('</div>', unsafe_allow_html=True)