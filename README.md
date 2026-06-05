# Table Tennis Hand Gesture Controller

A real-time hand gesture recognition system designed for controlling a table tennis launcher from a distance of 3 meters. Built using **OpenCV** and **MediaPipe Hands**, this application provides a sleek HUD overlay, responsive tracking, and a digital zoom/ROI window feature to handle distance constraints.

---

## Gesture Commands

The application listens for the following hand gestures and triggers the corresponding action:

| Gesture | Action | Color Alert |
| :--- | :--- | :--- |
| **Open Palm** | 🛑 Stop Launcher | Red |
| **Thumbs Up** | ▶️ Start Launcher | Green |
| **1 Finger** | 💧 Soft Mode | Cyan |
| **2 Fingers** | ⚡ Fast Mode | Yellow |
| **3 Fingers** | 🌀 Spin Mode | Magenta |

---

## 3-Meter Distance Tracking (Digital Zoom / ROI)

At 3 meters away, standard webcams capture the hand as a very small, low-resolution patch. To solve this, this program features a **Digital Zoom / Region of Interest (ROI)** window:

- The green bounding box shown on the camera feed marks the **Active Detection Zone**.
- The program crops this region and resizes it internally before passing it to MediaPipe. This magnifies the hand, making tracking reliable even at a distance of 3 meters.
- You can position your webcam, stand 3 meters away, and adjust the crop box to frame your hand area.

### Controls for Detection Zone (ROI):
- **Arrow Keys (or W, A, S, D)**: Move the detection box around the screen.
- **`+` / `-` keys**: Resize the detection box (grow or shrink).
- **`R` key**: Reset the detection box to the default size and center position.
- **`Q` key**: Quit the program.

---

## Prerequisites & Installation

### 1. Python
Ensure you have **Python 3.8+** installed. (Tested on Python 3.14).

### 2. Install Dependencies
Run the following command to install the required libraries:
```bash
pip install -r requirements.txt
```

*(This installs `opencv-python`, `mediapipe`, and `numpy`).*

---

## How to Run

1. Open your terminal or Command Prompt in this folder.
2. Run the controller:
   ```bash
   python gesture_controller.py
   ```
3. A window titled **"Table Tennis Hand Gesture Controller"** will open.
4. Position yourself 3 meters away.
5. Use the arrow keys or `WASD` to align the green box with your hand/body.
6. Perform the gestures clearly inside the box.
7. Observe the status panel on the left sidebar and the large overlay alerts at the bottom of the screen.

---

## Adjusting Code Configuration

If you need to change settings, open [gesture_controller.py](file:///C:/Users/Dul/.gemini/antigravity/scratch/table_tennis_gestures/gesture_controller.py) and modify:
- **Camera Index**: In `__init__`, modify `camera_index=0` (change to `1`, `2`, etc. if you have multiple cameras).
- **Resolution**: Modify `width=1280` and `height=720` for higher/lower resolutions.
- **Debounce Threshold**: In the `run` loop, the program requires a gesture to be detected `9` out of `12` frames to fire. You can change these numbers to adjust responsiveness vs. noise filtering.
