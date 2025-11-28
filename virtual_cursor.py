# hand_controller_final_fixed.py
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from collections import deque

# Optional Windows audio control (pycaw)
try:
    from comtypes import CLSCTX_ALL
    from ctypes import cast, POINTER
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    AUDIO_CONTROL_ENABLED = True
except (ImportError, OSError):
    AUDIO_CONTROL_ENABLED = False
    # print a short warning only once at import
    print("[WARN] pycaw not available — volume control disabled.")

# ---------------- CONFIG ----------------
pyautogui.FAILSAFE = True

# Cursor smoothing
EXP_SMOOTH_ALPHA = 0.22     # exponential smoothing factor (0-1). smaller = smoother/slower
CURSOR_MEDIAN_BUFFER = 5    # median stabilization window
CURSOR_PIX_PADDING = 0      # optional pixel padding

# Gesture thresholds (base values; adapted by calibration)
BASE_CLICK_DIST = 0.05
BASE_SCROLL_DIST = 0.06
BASE_VOLUME_DIST = 0.05
FIST_FINGERS_DOWN = 3

# Timing
GESTURE_CONFIRM_S = 0.18    # how long to hold a click gesture to confirm
GESTURE_COOLDOWN_S = 0.25
CLICK_DEBOUNCE_TIME = 0.12

# ------------ improved scroll constants ------------
# Use pixel-based accumulation for stable scrolling
SCROLL_DEADZONE_PIX = 8            # ignore movements smaller than this many camera pixels
SCROLL_PIXELS_PER_STEP = 20        # pixels of movement required to issue one wheel "step"
SCROLL_STEP_SCALE = 120            # wheel units per step (typical mouse wheel notch ~120)
SCROLL_LOW_PASS_ALPHA = 0.22       # smoothing for instantaneous pixel delta (0-1)
SCROLL_ARM_HOLD_S = 0.22           # require this many seconds to arm scroll
# ---------------------------------------------------

# Scrolling - fallback sensitivity tuning
SCROLL_SENSITIVITY = 260        # kept as reference for any fallback logic

# Visuals
COLOR_INFO = (255, 255, 255)
COLOR_MODE = (0, 255, 0)
COLOR_ACTION = (0, 0, 255)
COLOR_LANDMARKS = (255, 0, 128)
COLOR_ARMING = (0, 255, 255)
COLOR_PROGRESS = (0, 165, 255)

# Performance
MAX_FPS = 30   # avoid running full blast if you want lower CPU (set to None to disable)
# -------------------------------------

class SafePyAutoGUI:
    """Wrapper to call pyautogui safely (prevents exceptions from killing main loop)."""
    @staticmethod
    def click(*args, **kwargs):
        try:
            pyautogui.click(*args, **kwargs)
        except Exception as e:
            print("[WARN] pyautogui.click failed:", e)

    @staticmethod
    def doubleClick(*args, **kwargs):
        try:
            pyautogui.doubleClick(*args, **kwargs)
        except Exception as e:
            print("[WARN] pyautogui.doubleClick failed:", e)

    @staticmethod
    def rightClick(*args, **kwargs):
        try:
            pyautogui.rightClick(*args, **kwargs)
        except Exception as e:
            print("[WARN] pyautogui.rightClick failed:", e)

    @staticmethod
    def moveTo(x, y, *args, **kwargs):
        try:
            pyautogui.moveTo(x, y, *args, **kwargs)
        except Exception as e:
            print("[WARN] pyautogui.moveTo failed:", e)

    @staticmethod
    def mouseDown(*args, **kwargs):
        try:
            pyautogui.mouseDown(*args, **kwargs)
        except Exception as e:
            print("[WARN] pyautogui.mouseDown failed:", e)

    @staticmethod
    def mouseUp(*args, **kwargs):
        try:
            pyautogui.mouseUp(*args, **kwargs)
        except Exception as e:
            print("[WARN] pyautogui.mouseUp failed:", e)

    @staticmethod
    def scroll(amount):
        try:
            pyautogui.scroll(amount)
        except Exception as e:
            print("[WARN] pyautogui.scroll failed:", e)

class HandController:
    def __init__(self, cam_index=0, debug=False):
        self.debug = debug
        self.mode = "Cursor"
        self.arming_gesture = None
        self.gesture_start_time = 0.0
        self.arming_snapshot = None   # store value snapshot for stability
        self.last_action_time = 0.0
        self.last_click_time = 0.0
        self.last_action_info = "None"
        self.is_dragging = False

        # cursor state
        self.screen_w, self.screen_h = pyautogui.size()
        self.cursor_buffer = deque(maxlen=CURSOR_MEDIAN_BUFFER)
        self.smooth_x = None
        self.smooth_y = None

        # scroll state
        self.is_scrolling = False
        self.scroll_armed = False
        self.prev_scroll_y = None
        self.scroll_accumulator = 0.0
        self.scroll_low_pass = 0.0

        # calibration
        self.hand_scale = 1.0
        self.click_dist = BASE_CLICK_DIST
        self.scroll_dist = BASE_SCROLL_DIST
        self.volume_dist = BASE_VOLUME_DIST
        self.calibrated = False
        self.calib_samples = []

        # video capture
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam")
        self.cam_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.cam_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # mediapipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.68,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # audio
        self.volume_ctrl = self._init_audio_control()

        # timing
        self.prev_frame_time = 0.0
        self.frame_interval = 1.0 / MAX_FPS if MAX_FPS else 0.0

        print("[INFO] Controller initialized. Debug =", self.debug)
        if self.debug:
            print(f"[INFO] camera resolution: {self.cam_w}x{self.cam_h}")

    def _init_audio_control(self):
        if not AUDIO_CONTROL_ENABLED:
            return None
        try:
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return cast(interface, POINTER(IAudioEndpointVolume))
        except Exception as e:
            print("[WARN] audio init error:", e)
            return None

    # -------------------- helpers --------------------
    def _distance(self, p1, p2):
        return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

    def _median_point(self, pts):
        if not pts:
            return None
        arr = np.array(pts)
        med = np.median(arr, axis=0)
        return float(med[0]), float(med[1])

    def _exp_smooth(self, cur, new):
        if cur is None:
            return new
        return cur + (new - cur) * EXP_SMOOTH_ALPHA

    def _get_landmarks(self, hand_landmarks):
        lm = hand_landmarks.landmark
        return {
            'wrist': lm[0],
            'thumb_tip': lm[4],
            'index_tip': lm[8],
            'index_pip': lm[6],
            'index_mcp': lm[5],
            'middle_tip': lm[12],
            'middle_mcp': lm[9],
            'ring_tip': lm[16],
            'ring_mcp': lm[13],
            'pinky_tip': lm[20],
            'pinky_mcp': lm[17],
        }

    def _is_finger_up(self, tip, pip_or_mcp):
        # use small margin for robustness; compare y-coordinates (camera coords)
        return tip.y < pip_or_mcp.y - 0.01

    def _is_fist(self, landmarks):
        fingers_down = 0
        if not self._is_finger_up(landmarks['index_tip'], landmarks['index_mcp']):
            fingers_down += 1
        if not self._is_finger_up(landmarks['middle_tip'], landmarks['middle_mcp']):
            fingers_down += 1
        if not self._is_finger_up(landmarks['ring_tip'], landmarks['ring_mcp']):
            fingers_down += 1
        if not self._is_finger_up(landmarks['pinky_tip'], landmarks['pinky_mcp']):
            fingers_down += 1
        return fingers_down >= FIST_FINGERS_DOWN

    # ---------------- calibration ----------------
    def _attempt_calibration(self, landmarks):
        # calibration: measure hand width ~ distance between index_mcp and pinky_mcp
        w = self._distance(landmarks['index_mcp'], landmarks['pinky_mcp'])
        self.calib_samples.append(w)
        if len(self.calib_samples) >= 12:
            avg = float(np.mean(self.calib_samples))
            # avoid tiny values
            self.hand_scale = max(avg, 0.01)
            # scale thresholds inversely (bigger hand in frame -> smaller normalized distance)
            self.click_dist = BASE_CLICK_DIST * (1.0 / self.hand_scale)
            self.scroll_dist = BASE_SCROLL_DIST * (1.0 / self.hand_scale)
            self.volume_dist = BASE_VOLUME_DIST * (1.0 / self.hand_scale)
            # clamp to reasonable ranges
            self.click_dist = np.clip(self.click_dist, 0.02, 0.18)
            self.scroll_dist = np.clip(self.scroll_dist, 0.03, 0.20)
            self.volume_dist = np.clip(self.volume_dist, 0.02, 0.20)
            self.calibrated = True
            if self.debug:
                print(f"[CALIB] hand_scale={self.hand_scale:.4f}, click_dist={self.click_dist:.4f}, scroll_dist={self.scroll_dist:.4f}")

    # ---------------- UI drawing ----------------
    def _draw_feedback(self, frame, landmarks, gesture_name=None):
        # draw small info box
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (420, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        mode_color = COLOR_ACTION if self.is_dragging else COLOR_MODE
        cv2.putText(frame, f"Mode: {self.mode}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
        status = f"Arming: {self.arming_gesture}" if self.arming_gesture else "Ready"
        cv2.putText(frame, status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_INFO, 2)
        cv2.putText(frame, f"Last: {self.last_action_info}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_INFO, 1)

        # draw small circles for the relevant tips if present
        if landmarks:
            for key in ('index_tip', 'thumb_tip', 'middle_tip', 'ring_tip', 'pinky_tip'):
                p = landmarks.get(key, None)
                if p is not None:
                    x, y = int(p.x * self.cam_w), int(p.y * self.cam_h)
                    cv2.circle(frame, (x, y), 6, COLOR_LANDMARKS, -1)

        # draw gesture progress
        if self.arming_gesture:
            progress = min((time.time() - self.gesture_start_time) / GESTURE_CONFIRM_S, 1.0)
            cx, cy = 380, 40
            radius = 18

            # background circle
            cv2.circle(frame, (cx, cy), radius, (128, 128, 128), 2)

            if progress > 0:
                end_angle = int(360 * progress)
                # Correct OpenCV positional arguments (no keywords)
                cv2.ellipse(frame, (cx, cy), (radius, radius), 0, 0, end_angle, COLOR_PROGRESS, 3)

    # ---------------- gesture action ----------------
    def _execute_action(self, action):
        self.last_action_info = f"{action} @ {time.strftime('%H:%M:%S')}"
        print("[ACTION]", action)
        self.last_action_time = time.time()
        try:
            if action == 'Single Click':
                SafePyAutoGUI.click()
            elif action == 'Double Click':
                SafePyAutoGUI.doubleClick()
            elif action == 'Right Click':
                SafePyAutoGUI.rightClick()
            elif action == 'Start Drag':
                SafePyAutoGUI.mouseDown()
                self.is_dragging = True
            elif action == 'Stop Drag':
                SafePyAutoGUI.mouseUp()
                self.is_dragging = False
        except Exception as e:
            print("[WARN] action error:", e)

    # ---------------- move cursor ----------------
    def _move_cursor(self, index_tip):
        # map normalized hand position to screen coordinates
        nx = np.interp(index_tip.x, [0.0, 1.0], [0 + CURSOR_PIX_PADDING, self.screen_w - CURSOR_PIX_PADDING])
        ny = np.interp(index_tip.y, [0.0, 1.0], [0 + CURSOR_PIX_PADDING, self.screen_h - CURSOR_PIX_PADDING])

        # median + exponential smoothing
        self.cursor_buffer.append((nx, ny))
        med = self._median_point(self.cursor_buffer)
        if med is None:
            med_x, med_y = nx, ny
        else:
            med_x, med_y = med

        self.smooth_x = self._exp_smooth(self.smooth_x, med_x)
        self.smooth_y = self._exp_smooth(self.smooth_y, med_y)

        SafePyAutoGUI.moveTo(int(self.smooth_x), int(self.smooth_y))

    # ---------------- improved pixel-based scrolling ----------------
    def _handle_scroll_while_armed(self, landmarks):
        """
        Called only when scroll_armed == True.
        Uses pixel-based deltas, low-pass filter, integer steps mapping to wheel notches.
        """
        # convert normalized y to pixel y for greater stability
        cur_y_px = landmarks['index_tip'].y * self.cam_h

        # initialize previous if needed
        if self.prev_scroll_y is None:
            self.prev_scroll_y = cur_y_px
            self.scroll_low_pass = 0.0
            return

        # raw pixel delta (positive = move hand up => scroll up)
        raw_delta = self.prev_scroll_y - cur_y_px

        # small deadzone to reject tiny jitter
        if abs(raw_delta) < SCROLL_DEADZONE_PIX:
            # small motion ignored; still update prev so we don't accumulate drift forever
            self.scroll_low_pass *= (1 - SCROLL_LOW_PASS_ALPHA)
            self.prev_scroll_y = cur_y_px
            return

        # low-pass filter the delta to remove spikes
        self.scroll_low_pass = SCROLL_LOW_PASS_ALPHA * raw_delta + (1 - SCROLL_LOW_PASS_ALPHA) * self.scroll_low_pass

        # accumulate the smoothed pixels
        self.scroll_accumulator += self.scroll_low_pass

        # commit integer steps when accumulator reaches threshold
        if abs(self.scroll_accumulator) >= SCROLL_PIXELS_PER_STEP:
            steps = int(self.scroll_accumulator / SCROLL_PIXELS_PER_STEP)  # can be positive or negative
            wheel_amount = steps * SCROLL_STEP_SCALE
            if self.debug:
                print(f"[SCROLL] raw={raw_delta:.1f}, lp={self.scroll_low_pass:.2f}, acc={self.scroll_accumulator:.1f}, steps={steps}, wheel={wheel_amount}")
            SafePyAutoGUI.scroll(wheel_amount)
            # subtract the committed pixels so remainder remains
            self.scroll_accumulator -= steps * SCROLL_PIXELS_PER_STEP

        # update previous pixel y for next frame
        self.prev_scroll_y = cur_y_px

    # ---------------- volume ----------------
    def _handle_volume(self, landmarks, frame):
        self.mode = "Volume Control"
        if not self.volume_ctrl:
            # draw the bar but do not change system volume if audio control unavailable
            distance = self._distance(landmarks['thumb_tip'], landmarks['index_tip'])
            vol = np.clip(np.interp(distance, [0.02, 0.18], [0.0, 1.0]), 0.0, 1.0)
            vol_percent = int(vol * 100)
            cv2.rectangle(frame, (30, 150), (60, self.cam_h - 150), (100, 100, 100), 3)
            fill_h = int(np.interp(vol_percent, [0, 100], [0, self.cam_h - 300]))
            if fill_h > 0:
                cv2.rectangle(frame, (30, self.cam_h - 150 - fill_h), (60, self.cam_h - 150), (255, 128, 0), -1)
            cv2.putText(frame, f"{vol_percent}%", (20, self.cam_h - 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_INFO, 2)
            return

        # set real volume
        distance = self._distance(landmarks['thumb_tip'], landmarks['index_tip'])
        volume = np.clip(np.interp(distance, [0.02, 0.18], [0.0, 1.0]), 0.0, 1.0)
        try:
            self.volume_ctrl.SetMasterVolumeLevelScalar(float(volume), None)
        except Exception:
            pass
        vol_percent = int(volume * 100)
        cv2.rectangle(frame, (30, 150), (60, self.cam_h - 150), (100, 100, 100), 3)
        fill_height = int(np.interp(vol_percent, [0, 100], [0, self.cam_h - 300]))
        if fill_height > 0:
            cv2.rectangle(frame, (30, self.cam_h - 150 - fill_height),
                          (60, self.cam_h - 150), (255, 128, 0), -1)
        cv2.putText(frame, f"{vol_percent}%", (20, self.cam_h - 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_INFO, 2)

    # ---------------- gesture check ----------------
    def _check_gestures(self, landmarks, frame):
        now = time.time()
        # debounce
        if now - self.last_click_time < CLICK_DEBOUNCE_TIME:
            return

        index_up = self._is_finger_up(landmarks['index_tip'], landmarks['index_mcp'])
        middle_up = self._is_finger_up(landmarks['middle_tip'], landmarks['middle_mcp'])
        ring_up = self._is_finger_up(landmarks['ring_tip'], landmarks['ring_mcp'])
        pinky_up = self._is_finger_up(landmarks['pinky_tip'], landmarks['pinky_mcp'])

        gesture = None

        # distances we care about
        d_thumb_index = self._distance(landmarks['thumb_tip'], landmarks['index_tip'])
        d_thumb_middle = self._distance(landmarks['thumb_tip'], landmarks['middle_tip'])
        d_thumb_ring = self._distance(landmarks['thumb_tip'], landmarks['ring_tip'])

        candidate = None
        candidate_val = None

        # candidate determination
        if (d_thumb_index < self.click_dist and middle_up and ring_up and pinky_up):
            candidate = 'Single Click'; candidate_val = d_thumb_index
        elif (d_thumb_middle < self.click_dist and index_up and ring_up and pinky_up):
            candidate = 'Double Click'; candidate_val = d_thumb_middle
        elif (d_thumb_ring < self.click_dist and index_up and middle_up and pinky_up):
            candidate = 'Right Click'; candidate_val = d_thumb_ring
        else:
            # no candidate -> reset arming
            self.arming_gesture = None
            self.arming_snapshot = None
            return

        # If new candidate, arm and snapshot distance
        if self.arming_gesture != candidate:
            self.arming_gesture = candidate
            self.gesture_start_time = now
            self.arming_snapshot = candidate_val
            if self.debug:
                print(f"[ARM] {candidate} snapshot={candidate_val:.4f}")
            return

        # If same candidate, require stability: current val close to snapshot while held
        stable = abs(candidate_val - (self.arming_snapshot or candidate_val)) < (self.click_dist * 0.55)
        elapsed = now - self.gesture_start_time

        # require both hold-time and relative stability
        if elapsed >= GESTURE_CONFIRM_S and stable and (now - self.last_action_time > GESTURE_COOLDOWN_S):
            self._execute_action(candidate)
            self.last_click_time = now
            self.arming_gesture = None
            self.arming_snapshot = None
        else:
            # draw progress if being armed
            self._draw_feedback(frame, landmarks, candidate)

    # ---------------- main frame processing ----------------
    def process_frame(self, frame):
        # throttle FPS if desired
        if self.frame_interval:
            tnow = time.time()
            dt = tnow - self.prev_frame_time
            if dt < self.frame_interval:
                time.sleep(max(0.0, self.frame_interval - dt))
            self.prev_frame_time = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
            landmarks = self._get_landmarks(hand)

            if not self.calibrated:
                self._attempt_calibration(landmarks)

            # distances
            index_middle_dist = self._distance(landmarks['index_tip'], landmarks['middle_tip'])
            thumb_pinky_dist = self._distance(landmarks['thumb_tip'], landmarks['pinky_tip'])

            # evaluate scroll candidate (index+middle close and ring/pinky down)
            scroll_candidate = (index_middle_dist < self.scroll_dist
                                and not self._is_finger_up(landmarks['ring_tip'], landmarks['ring_mcp'])
                                and not self._is_finger_up(landmarks['pinky_tip'], landmarks['pinky_mcp']))

            # Priority handling
            if self.is_dragging:
                self.mode = "Dragging"
                self._move_cursor(landmarks['index_tip'])
                if self._is_fist(landmarks):
                    self._execute_action('Stop Drag')

            elif thumb_pinky_dist < self.volume_dist:
                self.mode = "Volume Control"
                self._handle_volume(landmarks, frame)
                # cancel any scroll state
                if self.scroll_armed or self.is_scrolling:
                    self.scroll_armed = False
                    self.is_scrolling = False
                    self.scroll_accumulator = 0.0
                    self.prev_scroll_y = None

            elif scroll_candidate:
                # if not already armed, start arming for scroll (requires short hold)
                if not self.scroll_armed:
                    if self.arming_gesture != 'Scroll':
                        self.arming_gesture = 'Scroll'
                        self.gesture_start_time = time.time()
                        self.arming_snapshot = landmarks['index_tip'].y
                        if self.debug:
                            print("[ARM] scroll start")
                    else:
                        # check hold time & stability for arming
                        if (time.time() - self.gesture_start_time) >= SCROLL_ARM_HOLD_S:
                            # stable enough -> arm scroll mode
                            self.scroll_armed = True
                            self.is_scrolling = True
                            self.prev_scroll_y = landmarks['index_tip'].y * self.cam_h
                            self.scroll_accumulator = 0.0
                            self.scroll_low_pass = 0.0
                            self.mode = "Scrolling"
                            if self.debug:
                                print("[ARMED] scroll mode")
                else:
                    # already armed -> handle continuous scroll
                    self.mode = "Scrolling"
                    self._handle_scroll_while_armed(landmarks)

            else:
                # normal cursor/gesture handling
                if self.scroll_armed or self.is_scrolling:
                    # scroll ended
                    if self.debug:
                        print("[END] scroll")
                    self.scroll_armed = False
                    self.is_scrolling = False
                    self.scroll_accumulator = 0.0
                    self.prev_scroll_y = None
                    self.arming_gesture = None
                    self.arming_snapshot = None

                self.mode = "Cursor"
                # fist to start drag
                if self._is_fist(landmarks) and not self.is_dragging:
                    self._execute_action('Start Drag')

                # move & gestures only if index finger up (pointing)
                if self._is_finger_up(landmarks['index_tip'], landmarks['index_mcp']):
                    self._move_cursor(landmarks['index_tip'])
                    self._check_gestures(landmarks, frame)
                else:
                    self.arming_gesture = None

            # draw final UI
            self._draw_feedback(frame, landmarks, None)

        else:
            # no hand detected: reset transient states
            if self.is_dragging:
                self._execute_action('Stop Drag')
            if self.scroll_armed or self.is_scrolling:
                if self.debug:
                    print("[RESET] scroll/armed reset due to no hand")
            self.scroll_armed = False
            self.is_scrolling = False
            self.scroll_accumulator = 0.0
            self.prev_scroll_y = None
            self.arming_gesture = None
            self.arming_snapshot = None
            self._draw_feedback(frame, None, None)

        return frame

    def run(self):
        print("\n=== GESTURE CONTROLS READY ===")
        print("• Move cursor: point with index finger")
        print("• Single click: thumb + index touch (hold briefly)")
        print("• Double click: thumb + middle touch (hold briefly)")
        print("• Right click: thumb + ring touch (hold briefly)")
        print("• Drag: make fist (start), make fist again to stop or release depending on position")
        print("• Scroll: bring index+middle together (hold short) then move up/down")
        print("• Volume: bring thumb + pinky together")
        print("• Quit: press 'q'\n")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("[ERROR] camera frame not received.")
                    break

                frame = cv2.flip(frame, 1)
                frame = self.process_frame(frame)
                cv2.imshow("Hand Gesture Controller - final", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            pass
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("[INFO] Controller stopped.")

if __name__ == "__main__":
    # set debug True to see arm/scroll debug prints and tune constants
    controller = HandController(debug=False)
    controller.run()
