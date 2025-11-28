"""
Perfected Eye/Iris Mouse Control + Blink Click + Iris Up/Down Scrolling
Dependencies:
pip install mediapipe opencv-python pyautogui numpy
"""

import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np
from collections import deque

# ------------------- CONFIG -------------------
CAM_ID = 0
MAX_FACES = 1

# Cursor mapping & smoothing
SMOOTHING = 0.25
MOVEMENT_SPEED = 1.0
CURSOR_MARGIN = 10

# Blink / click tuning
BLINK_RATIO_THRESHOLD = 0.020
BLINK_CONSEC_FRAMES = 2
DOUBLE_BLINK_GAP = 0.50
CLICK_COOLDOWN = 0.7

# Scroll tuning
SCROLL_COOLDOWN = 0.35
SCROLL_SENSITIVITY = 0.035   # smaller = more sensitive
SCROLL_AMOUNT = 80           # number of scroll units per gesture

# Keys
TOGGLE_KEY = 't'
EXIT_KEY = 'q'

# Drawing colors
IRIS_COLOR = (0, 255, 0)
EYE_CONTOUR_COLOR = (255, 150, 0)

# Iris landmarks (468..477)
IRIS_RANGE = list(range(468, 478))

# Eye contours
LEFT_EYE_IDX = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_IDX = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]

# eyelid points
LEFT_TOP, LEFT_BOTTOM = 159, 145
RIGHT_TOP, RIGHT_BOTTOM = 386, 374

# outer corners for normalization
LEFT_OUTER = 33
RIGHT_OUTER = 263

# ------------------------------------------------

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = True

cam = cv2.VideoCapture(CAM_ID)
if not cam.isOpened():
    raise RuntimeError(f"Cannot open camera ID {CAM_ID}")

prev_x, prev_y = pyautogui.position()
control_enabled = True

# Blink state
blink_frames_left = 0
blink_frames_right = 0
last_single_blink = 0
last_gesture = 0

# Scroll state
last_scroll_time = 0

# FPS smoothing
prev_frame_time = 0
fps_q = deque(maxlen=10)

# Iris calibration (baseline)
iris_baseline = None


def normalized_dist(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


print("Starting. Press 't' to toggle tracking, 'q' to quit.")

try:
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Camera error.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        face = None
        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0].landmark

        # ---------------------- PROCESS FACE ----------------------
        if face and control_enabled:
            # --------------- IRIS POINTS + CENTER ----------------
            iris_px = []
            for i in IRIS_RANGE:
                lm = face[i]
                iris_px.append((int(lm.x * w), int(lm.y * h)))

            if len(iris_px) >= 3:
                pts = np.array(iris_px)
                (cx, cy), radius = cv2.minEnclosingCircle(pts)
                cx, cy, radius = int(cx), int(cy), int(radius)
                cv2.circle(frame, (cx, cy), max(radius, 2), IRIS_COLOR, 2)

                avg_nx = np.mean([face[i].x for i in IRIS_RANGE])
                avg_ny = np.mean([face[i].y for i in IRIS_RANGE])

                # Cursor position
                target_x = np.clip(avg_nx * screen_w, CURSOR_MARGIN, screen_w - CURSOR_MARGIN)
                target_y = np.clip(avg_ny * screen_h, CURSOR_MARGIN, screen_h - CURSOR_MARGIN)

                # Exponential smoothing
                smooth_x = prev_x + (target_x - prev_x) * (1 - SMOOTHING)
                smooth_y = prev_y + (target_y - prev_y) * (1 - SMOOTHING)

                pyautogui.moveTo(smooth_x, smooth_y)
                prev_x, prev_y = smooth_x, smooth_y

                # ------------------ IRIS UP/DOWN SCROLLING ------------------
                if iris_baseline is None:
                    iris_baseline = avg_ny  # calibrate first stable frame

                vertical_diff = avg_ny - iris_baseline

                now = time.time()
                if abs(vertical_diff) > SCROLL_SENSITIVITY and (now - last_scroll_time) > SCROLL_COOLDOWN:
                    if vertical_diff < 0:
                        pyautogui.scroll(+SCROLL_AMOUNT)
                        cv2.putText(frame, "SCROLL UP", (w//2 - 60, h//2 - 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 3)
                    else:
                        pyautogui.scroll(-SCROLL_AMOUNT)
                        cv2.putText(frame, "SCROLL DOWN", (w//2 - 80, h//2 - 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                    last_scroll_time = now

            # ------------------ EYE CONTOURS ------------------
            for pts_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
                pts = [(int(face[i].x * w), int(face[i].y * h)) for i in pts_idx]
                cv2.polylines(frame, [np.array(pts)], True, EYE_CONTOUR_COLOR, 1)

            # ------------------ BLINK DETECTION ------------------
            L_open = abs(face[LEFT_TOP].y - face[LEFT_BOTTOM].y)
            R_open = abs(face[RIGHT_TOP].y - face[RIGHT_BOTTOM].y)

            inter = normalized_dist((face[LEFT_OUTER].x, face[LEFT_OUTER].y),
                                    (face[RIGHT_OUTER].x, face[RIGHT_OUTER].y))

            L_ratio = L_open / inter
            R_ratio = R_open / inter

            cv2.putText(frame, f"L:{L_ratio:.3f} R:{R_ratio:.3f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 0), 2)

            current = time.time()

            # Left blink?
            if L_ratio < BLINK_RATIO_THRESHOLD:
                blink_frames_left += 1
            else:
                blink_frames_left = 0

            # Right blink?
            if R_ratio < BLINK_RATIO_THRESHOLD:
                blink_frames_right += 1
            else:
                blink_frames_right = 0

            click = False
            dbl_click = False

            # left-only blink = click
            if blink_frames_left >= BLINK_CONSEC_FRAMES and blink_frames_right < BLINK_CONSEC_FRAMES:
                if current - last_gesture > CLICK_COOLDOWN:
                    if current - last_single_blink <= DOUBLE_BLINK_GAP:
                        pyautogui.doubleClick()
                        dbl_click = True
                        last_single_blink = 0
                    else:
                        pyautogui.click()
                        click = True
                        last_single_blink = current

                    last_gesture = current
                    blink_frames_left = 0

            # both-eye blink = double
            if blink_frames_left >= BLINK_CONSEC_FRAMES and blink_frames_right >= BLINK_CONSEC_FRAMES:
                if current - last_gesture > CLICK_COOLDOWN:
                    pyautogui.doubleClick()
                    dbl_click = True
                    last_gesture = current
                    last_single_blink = 0
                    blink_frames_left = blink_frames_right = 0

            if click:
                cv2.putText(frame, "CLICK", (w//2 - 50, h//2 + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 250, 100), 3)

            if dbl_click:
                cv2.putText(frame, "DOUBLE CLICK", (w//2 - 120, h//2 + 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # ------------------------ FPS ------------------------
        new_t = time.time()
        fps = 1 / (new_t - prev_frame_time + 1e-8)
        prev_frame_time = new_t
        fps_q.append(fps)
        avg_fps = int(sum(fps_q) / len(fps_q))
        cv2.putText(frame, f"FPS:{avg_fps}", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(frame, f"CTRL:{'ON' if control_enabled else 'OFF'}",
                    (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Eye-Control Mouse With Scrolling", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(EXIT_KEY):
            break
        elif key == ord(TOGGLE_KEY):
            control_enabled = not control_enabled
            print("Control:", "ENABLED" if control_enabled else "DISABLED")

finally:
    cam.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("Exited cleanly.")
