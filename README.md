# 👁️ Perfected Eye / Iris Mouse Control  
### Blink Click • Double Blink • Iris Up/Down Scrolling  
### Powered by Mediapipe + OpenCV + PyAutoGUI

This project turns your webcam into a fully functional **eye-controlled mouse**, featuring:
- ✔️ Iris-controlled cursor movement  
- ✔️ Blink-based left click & double click  
- ✔️ Iris-based vertical scrolling  
- ✔️ Smooth movement and FPS display  
- ✔️ Only needs a webcam — no special hardware

---

## 📦 Installation

Install dependencies:

```bash
pip install mediapipe opencv-python pyautogui numpy
```
# 🚀 Features
🖱️ Cursor Control

Tracks iris landmarks (468–477)

Maps gaze position to screen cursor

Smooth, stable movement

👁️ Blink Controls
Action	Gesture
Left Click	Left-eye blink
Double Click	Two quick blinks OR both eyes blink
Cooldown system	Prevents accidental clicks
🔼🔽 Scrolling

Look up → scroll up

Look down → scroll down

Auto-baseline calibration

Adjustable sensitivity

⌨️ Hotkeys
Key	Action
T	Toggle control ON/OFF
Q	Quit program
⚙️ Configuration (edit in code)
SMOOTHING = 0.25
BLINK_RATIO_THRESHOLD = 0.020
SCROLL_SENSITIVITY = 0.035
SCROLL_AMOUNT = 80
CLICK_COOLDOWN = 0.7
SCROLL_COOLDOWN = 0.35

🧪 Troubleshooting
Problem	Solution
Cursor shaky	Increase SMOOTHING
Scroll too sensitive	Lower SCROLL_SENSITIVITY
Wrong clicks	Raise BLINK_RATIO_THRESHOLD
Lag	Reduce camera resolution


# ✋ Advanced AI Hand Gesture Mouse & System Controller  
### Cursor Control • Clicks • Drag • Scrolling • Volume Control  
### Using MediaPipe + OpenCV + PyAutoGUI + (Optional) PyCAW

This project turns your webcam into a **full gesture-controlled computer interface**.  
Use your hand to control the mouse, click, drag, scroll, and even adjust volume.

✔️ Cursor moves with your index finger  
✔️ Thumb–finger gestures for clicks  
✔️ Fist drag mode  
✔️ Pixel-precise scrolling (index+middle)  
✔️ Thumb+pinky volume control  
✔️ Auto-calibration for hand size  
✔️ Noise-free smoothing + debounce protection  
✔️ Optional system volume control via PyCAW

---
_____________________________________________________________________________________________________________________________________________________________________________________________________________________

### 📦 Installation

Install required libraries:

```bash
pip install mediapipe opencv-python pyautogui numpy
```
Optional audio control (Windows only):
```
pip install pycaw comtypes
```

Run:
```
python hand_controller_final_fixed.py
```
🎮 Gesture Controls
🖱️ Cursor Movement

Raise index finger → cursor follows smoothly

Stable with exponential + median smoothing

✔️ Click Gestures
Action	Gesture
Single Click	Thumb + Index touch (hold briefly)
Double Click	Thumb + Middle touch
Right Click	Thumb + Ring touch
Debounce + hold time	Prevents accidental clicks
✊ Drag Mode

Make a fist → Start Drag

Make a fist again → Stop Drag

Perfect for repositioning windows or selecting text

🔽 Scrolling (Improved Pixel-Based)

Bring index + middle fingers together

Hold shortly to ARM scroll mode

Move hand up/down = scroll

Pixel smoothing + notch mapping (mouse-wheel accurate)

🔊 Volume Control (Optional)

Thumb + Pinky touch → enter Volume Mode

Move thumb closer/farther from index to adjust levels.
Works only if PyCAW is installed; otherwise shows visual slider only.

⚙️ Key Features
🧠 Auto Calibration

Automatically adapts gesture thresholds to your hand size.

🧹 Noise Filtering

Median filter

Exponential smoothing

Pixel-based scroll deadzone

Gesture stability validation

🖥️ Safe PyAutoGUI Wrapper

Prevents PyAutoGUI exceptions from crashing the program.

🕹️ Hotkeys
Key	Action
Q	Quit program
