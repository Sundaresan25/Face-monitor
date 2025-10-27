
import cv2
import mediapipe as mp
import time
from ultralytics import YOLO
import numpy as np
import math
import winsound

import threading
import pyttsx3
import time

# initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 170)  # speed of speech
engine.setProperty('volume', 1.0)  # volume (0.0 to 1.0)




# ---------- Helper: dynamic resource path ----------
def resource_path(relative_path):
    """Get absolute path to resource (works for .exe and .py both)."""
    try:
        base_path = sys._MEIPASS  # when running from PyInstaller
    except Exception:
        base_path = os.path.abspath(".")  # when running as script
    return os.path.join(base_path, relative_path)



alert_active = False  # global flag

def continuous_voice_alert(message):
    global alert_active
    if alert_active:
        return  # already running

    alert_active = True
    def speak_loop():
        while alert_active:
            engine.say(message)
            engine.runAndWait()
            time.sleep(2)  # wait 2 seconds between repeats

    t = threading.Thread(target=speak_loop, daemon=True)
    t.start()

def stop_voice_alert():
    global alert_active
    alert_active = False


# ---------- Setup ----------
# MediaPipe face detection + face mesh
mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(min_detection_confidence=0.6)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.6, min_tracking_confidence=0.6)

# YOLO for phone detection
yolo_model = YOLO(resource_path("yolov8n.pt")) # path to your YOLO model

# Webcam
cap = cv2.VideoCapture(0)

# Alert timers
no_face_start = None
phone_start = None
eyes_closed_start = None
head_down_start = None

alert_face_triggered = False
alert_phone_triggered = False
alert_eyes_triggered = False
alert_head_down_triggered = False

# Eye landmarks for EAR calculation
RIGHT_EYE = [33, 159, 145, 133, 153, 154]
LEFT_EYE = [362, 386, 374, 263, 380, 381]

EAR_THRESHOLD = 0.2        # Eyes closed threshold
EYES_CLOSED_TIME = 300     # 5 minutes
FACE_AWAY_TIME = 600       # 10 minutes
PHONE_TIME = 3           # 5 minutes
HEAD_DOWN_TIME = 300       # 5 minutes

def calculate_EAR(landmarks, eye_indices):
    eye = [landmarks[i] for i in eye_indices]
    vertical = (abs(eye[1].y - eye[2].y) + abs(eye[4].y - eye[5].y)) / 2
    horizontal = abs(eye[0].x - eye[3].x)
    return vertical / horizontal

def get_head_pose(landmarks, img_shape):
    # 2D image points
    image_points = np.array([
        (landmarks[1].x * img_shape[1], landmarks[1].y * img_shape[0]),   # Nose tip
        (landmarks[152].x * img_shape[1], landmarks[152].y * img_shape[0]), # Chin
        (landmarks[263].x * img_shape[1], landmarks[263].y * img_shape[0]), # Left eye corner
        (landmarks[33].x * img_shape[1], landmarks[33].y * img_shape[0]),   # Right eye corner
        (landmarks[287].x * img_shape[1], landmarks[287].y * img_shape[0]), # Left mouth corner
        (landmarks[57].x * img_shape[1], landmarks[57].y * img_shape[0])    # Right mouth corner
    ], dtype=np.float64)

    # 3D model points
    model_points = np.array([
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.6, -12.5),      # Chin
        (-43.3, 32.7, -26.0),     # Left eye corner
        (43.3, 32.7, -26.0),      # Right eye corner
        (-28.9, -28.9, -24.1),    # Left mouth corner
        (28.9, -28.9, -24.1)      # Right mouth corner
    ])

    # Camera matrix
    focal_length = img_shape[1]
    center = (img_shape[1] / 2, img_shape[0] / 2)
    camera_matrix = np.array([[focal_length, 0, center[0]],
                              [0, focal_length, center[1]],
                              [0, 0, 1]], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, translation_vector = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles = cv2.decomposeProjectionMatrix(np.hstack((rmat, translation_vector)))[6]  # pitch, yaw, roll
    pitch = angles[0][0]
    yaw = angles[1][0]
    roll = angles[2][0]

    return pitch, yaw, roll

print("👀 Monitoring started... Press ESC to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_shape = frame.shape

    # ---------- FACE DETECTION ----------
    face_results = face_detector.process(rgb_frame)
    face_detected = bool(face_results.detections)

    # ---------- FACE MESH ----------
    face_mesh_results = face_mesh.process(rgb_frame)
    eyes_closed = False
    looking_straight = True
    head_down = False

    if face_mesh_results.multi_face_landmarks:
        landmarks = face_mesh_results.multi_face_landmarks[0].landmark
        EAR_right = calculate_EAR(landmarks, RIGHT_EYE)
        EAR_left = calculate_EAR(landmarks, LEFT_EYE)
        EAR = (EAR_right + EAR_left) / 2
        if EAR < EAR_THRESHOLD:
            eyes_closed = True

        # Head pose
        pitch, yaw, roll = get_head_pose(landmarks, img_shape)
        if pitch > 15:  # looking down threshold
            head_down = True

        # Optional: gaze detection can be added here

    # ---------- PHONE DETECTION ----------
    yolo_results = yolo_model.predict(source=frame, verbose=False)
    phone_detected = False

    for r in yolo_results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            if label.lower() in ["cell phone", "mobile phone", "phone"]:
                phone_detected = True
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "MOBILE", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # ---------- ALERT LOGIC ----------

    # Face away
    if face_detected:
        no_face_start = None
        alert_face_triggered = False
        stop_voice_alert()
        cv2.putText(frame, "FACE DETECTED ✅", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        if no_face_start is None:
            no_face_start = time.time()
        elif not alert_face_triggered and time.time() - no_face_start > FACE_AWAY_TIME:
            print("⚠️ ALERT: User not looking at laptop for 10 minutes!")
            winsound.Beep(1000, 1000)  # (frequency=1000Hz, duration=1s)
            continuous_voice_alert("User not looking at laptop for 10 minutes!")
            alert_face_triggered = True
        cv2.putText(frame, "NO FACE DETECTED ❌", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Phone alert
    if face_detected and phone_detected:
        if phone_start is None:
            phone_start = time.time()
        elif not alert_phone_triggered and time.time() - phone_start > PHONE_TIME:
            print("⚠️ ALERT: User using phone while working!")
            winsound.Beep(1000, 1000)  # (frequency=1000Hz, duration=1s)
            continuous_voice_alert("User using phone while working!")
            alert_phone_triggered = True
        cv2.putText(frame, "⚠️ MOBILE DETECTED WHILE WORKING!", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    else:
        phone_start = None
        alert_phone_triggered = False
        stop_voice_alert()

    # Eyes closed
    if eyes_closed:
        if eyes_closed_start is None:
            eyes_closed_start = time.time()
        elif not alert_eyes_triggered and time.time() - eyes_closed_start > EYES_CLOSED_TIME:
            print("⚠️ ALERT: Eyes closed for 5 minutes!")
            winsound.Beep(1000, 1000)  # (frequency=1000Hz, duration=1s)
            continuous_voice_alert("Eyes closed for 5 minutes")
            alert_eyes_triggered = True
    else:
        eyes_closed_start = None
        alert_eyes_triggered = False
        stop_voice_alert()

    # Head down
    if head_down:
        if head_down_start is None:
            head_down_start = time.time()
        elif not alert_head_down_triggered and time.time() - head_down_start > HEAD_DOWN_TIME:
            print("⚠️ ALERT: Head down (distracted) for 5 minutes!")
            winsound.Beep(1000, 1000)  # (frequency=1000Hz, duration=1s)
            continuous_voice_alert("Head down (distracted) for 5 minutes")
            alert_head_down_triggered = True
    else:
        head_down_start = None
        alert_head_down_triggered = False
        stop_voice_alert()

    # ---------- Display ----------
    cv2.imshow("Focus Monitor", frame)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Monitoring stopped.")
