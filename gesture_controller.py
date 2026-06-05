import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

class TableTennisGestureController:
    def __init__(self, camera_index=0, width=1280, height=720):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        
        # Region of Interest (ROI) / Digital Zoom parameters
        # Default: Center box of 450x450 pixels
        self.roi_w = 450
        self.roi_h = 450
        self.roi_x = (self.width - self.roi_w) // 2
        self.roi_y = (self.height - self.roi_h) // 2
        
        # State machine
        self.launcher_running = False
        self.launcher_mode = "SOFT"  # Options: SOFT, FAST, SPIN
        self.active_message = "LAUNCHER STOPPED"
        self.message_color = (0, 0, 255)  # Red for stopped
        self.message_time = time.time()
        self.message_duration = 3.0  # seconds to display new command alert
        self.detected_gesture = "None"
        
        # Debouncing queue for smoothing gestures
        # size 12, requires 9 identical frames to change command state
        self.gesture_history = deque(maxlen=12)
        
        # Performance monitoring
        self.prev_time = time.time()
        self.fps = 0
        
    def start_camera(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        
        # Set high resolution for better distance tracking
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        # Read a frame to verify resolution
        ret, frame = self.cap.read()
        if ret:
            self.height, self.width = frame.shape[:2]
            # Adjust ROI if it goes out of bounds
            self.roi_x = max(0, min(self.roi_x, self.width - self.roi_w))
            self.roi_y = max(0, min(self.roi_y, self.height - self.roi_h))
            print(f"Webcam initialized successfully: {self.width}x{self.height}")
        else:
            print("Warning: Could not read from webcam. Using defaults.")

    def get_distance_2d(self, p1, p2):
        return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5

    def is_finger_open(self, landmarks, tip_idx, pip_idx, mcp_idx, wrist_idx=0):
        # Calculate distances from wrist to tip, pip, and mcp
        dist_wrist_tip = self.get_distance_2d(landmarks[tip_idx], landmarks[wrist_idx])
        dist_wrist_pip = self.get_distance_2d(landmarks[pip_idx], landmarks[wrist_idx])
        dist_wrist_mcp = self.get_distance_2d(landmarks[mcp_idx], landmarks[wrist_idx])
        
        # A finger is open if it's extended away from the wrist (tip further than PIP and MCP)
        is_extended = dist_wrist_tip > dist_wrist_pip and dist_wrist_tip > dist_wrist_mcp
        return is_extended

    def classify_gesture(self, landmarks):
        # 1. Calculate base measurements
        wrist = landmarks[0]
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]
        
        # Palm width as scale reference
        palm_width = self.get_distance_2d(index_mcp, pinky_mcp)
        if palm_width == 0:
            palm_width = 0.001
            
        # 2. Check individual fingers
        index_open = self.is_finger_open(landmarks, 8, 6, 5)
        middle_open = self.is_finger_open(landmarks, 12, 10, 9)
        ring_open = self.is_finger_open(landmarks, 16, 14, 13)
        pinky_open = self.is_finger_open(landmarks, 20, 18, 17)
        
        # For thumb: when open, distance to index MCP is large
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        thumb_to_index = self.get_distance_2d(thumb_tip, index_mcp)
        
        # Thumb is open if it extends away from the index finger
        thumb_open = thumb_to_index > 0.75 * palm_width
        
        # Check if thumb points upwards (for thumbs up gesture)
        thumb_pointing_up = thumb_tip.y < thumb_ip.y and thumb_ip.y < thumb_mcp.y
        
        # 3. Classify gestures based on finger states
        # Thumbs Up: Thumb open and pointing up, other 4 fingers closed
        if thumb_open and thumb_pointing_up and not (index_open or middle_open or ring_open or pinky_open):
            return "Thumbs Up"
            
        # 1 Finger: Index finger open, middle/ring/pinky closed
        if index_open and not (middle_open or ring_open or pinky_open):
            return "1 Finger"
            
        # 2 Fingers: Index and Middle open, ring/pinky closed
        if index_open and middle_open and not (ring_open or pinky_open):
            return "2 Fingers"
            
        # 3 Fingers: Index, Middle, and Ring open, pinky closed
        if index_open and middle_open and ring_open and not pinky_open:
            return "3 Fingers"
            
        # Open Palm: Index, Middle, Ring, Pinky are all open (at least 4 fingers open)
        if index_open and middle_open and ring_open and pinky_open:
            return "Open Palm"
            
        return "None"

    def execute_command(self, gesture):
        if gesture == "Open Palm":
            if self.launcher_running:
                self.launcher_running = False
                self.active_message = "STOP LAUNCHER"
                self.message_color = (0, 0, 255)  # Red
                self.message_time = time.time()
                print("[CMD] Stop Launcher")
                
        elif gesture == "Thumbs Up":
            if not self.launcher_running:
                self.launcher_running = True
                self.active_message = "START LAUNCHER"
                self.message_color = (0, 255, 0)  # Green
                self.message_time = time.time()
                print("[CMD] Start Launcher")
                
        elif gesture == "1 Finger":
            if self.launcher_mode != "SOFT":
                self.launcher_mode = "SOFT"
                self.active_message = "MODE: SOFT"
                self.message_color = (255, 255, 0)  # Cyan (BGR: 255, 255, 0)
                self.message_time = time.time()
                print("[CMD] Set Mode: SOFT")
                
        elif gesture == "2 Fingers":
            if self.launcher_mode != "FAST":
                self.launcher_mode = "FAST"
                self.active_message = "MODE: FAST"
                self.message_color = (0, 255, 255)  # Yellow (BGR: 0, 255, 255)
                self.message_time = time.time()
                print("[CMD] Set Mode: FAST")
                
        elif gesture == "3 Fingers":
            if self.launcher_mode != "SPIN":
                self.launcher_mode = "SPIN"
                self.active_message = "MODE: SPIN"
                self.message_color = (255, 0, 255)  # Magenta (BGR: 255, 0, 255)
                self.message_time = time.time()
                print("[CMD] Set Mode: SPIN")

    def draw_hud(self, frame):
        # 1. Draw Region of Interest (ROI) box
        # Green if running, Red if stopped
        roi_color = (0, 255, 0) if self.launcher_running else (0, 0, 255)
        
        # Draw bounding corners of ROI to make it look premium/futuristic
        l_len = 25  # Corner line length
        t_thick = 3  # Corner line thickness
        
        # Top-Left corner
        cv2.line(frame, (self.roi_x, self.roi_y), (self.roi_x + l_len, self.roi_y), roi_color, t_thick)
        cv2.line(frame, (self.roi_x, self.roi_y), (self.roi_x, self.roi_y + l_len), roi_color, t_thick)
        
        # Top-Right corner
        cv2.line(frame, (self.roi_x + self.roi_w, self.roi_y), (self.roi_x + self.roi_w - l_len, self.roi_y), roi_color, t_thick)
        cv2.line(frame, (self.roi_x + self.roi_w, self.roi_y), (self.roi_x + self.roi_w, self.roi_y + l_len), roi_color, t_thick)
        
        # Bottom-Left corner
        cv2.line(frame, (self.roi_x, self.roi_y + self.roi_h), (self.roi_x + l_len, self.roi_y + self.roi_h), roi_color, t_thick)
        cv2.line(frame, (self.roi_x, self.roi_y + self.roi_h), (self.roi_x, self.roi_y + self.roi_h - l_len), roi_color, t_thick)
        
        # Bottom-Right corner
        cv2.line(frame, (self.roi_x + self.roi_w, self.roi_y + self.roi_h), (self.roi_x + self.roi_w - l_len, self.roi_y + self.roi_h), roi_color, t_thick)
        cv2.line(frame, (self.roi_x + self.roi_w, self.roi_y + self.roi_h), (self.roi_x + self.roi_w, self.roi_y + self.roi_h - l_len), roi_color, t_thick)
        
        # Thin border connecting the corners
        overlay = frame.copy()
        cv2.rectangle(overlay, (self.roi_x, self.roi_y), (self.roi_x + self.roi_w, self.roi_y + self.roi_h), roi_color, 1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        
        # ROI Label (Distance Zoom Indicator)
        cv2.putText(frame, "3M DETECT ZONE", (self.roi_x + 5, self.roi_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, roi_color, 1, cv2.LINE_AA)

        # 2. Draw Sleek Left Sidebar for Launcher Status Dashboard
        sb_width = 300
        sidebar_bg = frame.copy()
        cv2.rectangle(sidebar_bg, (0, 0), (sb_width, self.height), (20, 20, 20), -1)
        # Blend sidebar with background for a nice transparency effect
        cv2.addWeighted(sidebar_bg, 0.85, frame, 0.15, 0, frame)
        
        # Sidebar Border Line
        cv2.line(frame, (sb_width, 0), (sb_width, self.height), (60, 60, 60), 1)

        # Title / Branding
        cv2.putText(frame, "TT LAUNCHER HUD", (20, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(frame, (20, 48), (sb_width - 20, 48), (100, 100, 100), 1)

        # Launcher State Block
        cv2.putText(frame, "LAUNCHER STATE", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        state_text = "RUNNING" if self.launcher_running else "STOPPED"
        state_color = (0, 255, 0) if self.launcher_running else (0, 0, 255)
        cv2.putText(frame, state_text, (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, state_color, 2, cv2.LINE_AA)

        # Active Mode Block
        cv2.putText(frame, "ACTIVE MODE", (20, 165),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        mode_colors = {
            "SOFT": (255, 255, 0),    # Cyan
            "FAST": (0, 255, 255),    # Yellow
            "SPIN": (255, 0, 255)     # Magenta
        }
        mode_color = mode_colors.get(self.launcher_mode, (255, 255, 255))
        cv2.putText(frame, self.launcher_mode, (20, 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, mode_color, 2, cv2.LINE_AA)

        # Detected Gesture Block
        cv2.putText(frame, "RAW GESTURE", (20, 245),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        gest_color = (0, 255, 255) if self.detected_gesture != "None" else (120, 120, 120)
        cv2.putText(frame, self.detected_gesture, (20, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, gest_color, 2, cv2.LINE_AA)

        # Instructions / Help Legend
        cv2.line(frame, (20, 310), (sb_width - 20, 310), (60, 60, 60), 1)
        cv2.putText(frame, "ROI / CAMERA CONTROLS:", (20, 335),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
        
        controls = [
            ("Arrows", "Move Zone"),
            ("+ / -", "Resize Zone"),
            ("R key", "Reset Zone"),
            ("Q key", "Quit Program")
        ]
        
        y_pos = 365
        for key, action in controls:
            cv2.putText(frame, f"{key}:", (20, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(frame, action, (120, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
            y_pos += 25

        # Show Gesture Reference Map
        cv2.line(frame, (20, y_pos), (sb_width - 20, y_pos), (60, 60, 60), 1)
        y_pos += 25
        cv2.putText(frame, "GESTURE MAPPING:", (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
        
        y_pos += 25
        mappings = [
            ("Open Palm", "Stop Launcher", (0, 0, 255)),
            ("Thumbs Up", "Start Launcher", (0, 255, 0)),
            ("1 Finger", "Soft Mode", (255, 255, 0)),
            ("2 Fingers", "Fast Mode", (0, 255, 255)),
            ("3 Fingers", "Spin Mode", (255, 0, 255))
        ]
        
        for gesture, command, color in mappings:
            cv2.circle(frame, (25, y_pos - 4), 3, color, -1)
            cv2.putText(frame, f"{gesture}", (35, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"-> {command}", (125, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1, cv2.LINE_AA)
            y_pos += 20

        # Performance (FPS) indicator
        cv2.putText(frame, f"FPS: {int(self.fps)}", (20, self.height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # 3. Draw Large Floating Command Notification (Smooth Alert Box)
        current_time = time.time()
        elapsed = current_time - self.message_time
        if elapsed < self.message_duration:
            box_w, box_h = 600, 60
            box_x = sb_width + (self.width - sb_width - box_w) // 2
            box_y = self.height - 90
            
            # Fade out calculation
            alpha = 1.0
            if elapsed > (self.message_duration - 1.0):
                alpha = self.message_duration - elapsed
                
            overlay = frame.copy()
            cv2.rectangle(overlay, (box_x, box_y), (box_x + box_w, box_y + box_h), (10, 10, 10), -1)
            cv2.rectangle(overlay, (box_x, box_y), (box_x + 8, box_y + box_h), self.message_color, -1)
            
            cv2.addWeighted(overlay, 0.8 * alpha, frame, 1.0 - (0.8 * alpha), 0, frame)
            
            text = f"ACTION TRIGGERED: {self.active_message}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = box_x + 20
            text_y = box_y + (box_h + text_size[1]) // 2
            
            cv2.putText(frame, text, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
    def run(self):
        self.start_camera()
        
        # Configure MediaPipe hand detector
        # model_complexity=1 offers better tracking at a distance
        with mp_hands.Hands(
            model_complexity=1,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
            max_num_hands=1
        ) as hands:
            
            print("\n" + "="*50)
            print("Table Tennis Gesture Controller is running!")
            print("Stand approximately 3 meters from the camera.")
            print("Use ARROW KEYS (or WASD) to move the detection zone (green box) onto your hand.")
            print("Use + or - to resize the detection zone.")
            print("Press 'q' in the camera window to exit.")
            print("="*50 + "\n")
            
            while self.cap.isOpened():
                success, frame = self.cap.read()
                if not success:
                    print("Error: Empty camera frame.")
                    time.sleep(0.01)
                    continue

                # Mirror frame for intuitive user interaction
                frame = cv2.flip(frame, 1)
                
                # Performance calculation
                curr_time = time.time()
                self.fps = 1.0 / (curr_time - self.prev_time)
                self.prev_time = curr_time
                
                # --- Region of Interest (ROI) Crop Processing ---
                # Crop the frame around our detection zone (digital zoom)
                cropped = frame[self.roi_y:self.roi_y+self.roi_h, self.roi_x:self.roi_x+self.roi_w]
                
                # Convert BGR to RGB for MediaPipe
                cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                cropped_rgb.flags.writeable = False
                results = hands.process(cropped_rgb)
                
                # Process landmarks if a hand is detected in the ROI
                self.detected_gesture = "None"
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw hand skeleton overlay mapped back to the main frame
                        for connection in mp_hands.HAND_CONNECTIONS:
                            start_idx = connection[0]
                            end_idx = connection[1]
                            
                            p1_norm = hand_landmarks.landmark[start_idx]
                            p2_norm = hand_landmarks.landmark[end_idx]
                            
                            x1 = int(self.roi_x + p1_norm.x * self.roi_w)
                            y1 = int(self.roi_y + p1_norm.y * self.roi_h)
                            x2 = int(self.roi_x + p2_norm.x * self.roi_w)
                            y2 = int(self.roi_y + p2_norm.y * self.roi_h)
                            
                            # Neon blue connections
                            cv2.line(frame, (x1, y1), (x2, y2), (255, 180, 0), 2, cv2.LINE_AA)
                            
                        # Draw landmark circles
                        for lm in hand_landmarks.landmark:
                            cx = int(self.roi_x + lm.x * self.roi_w)
                            cy = int(self.roi_y + lm.y * self.roi_h)
                            cv2.circle(frame, (cx, cy), 4, (0, 128, 255), -1, cv2.LINE_AA)
                            cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)
                            
                        # Classify gesture using normalized coordinates inside the cropped region
                        raw_gesture = self.classify_gesture(hand_landmarks.landmark)
                        self.detected_gesture = raw_gesture
                        
                        # Add detected gesture to historical buffer
                        self.gesture_history.append(raw_gesture)
                else:
                    self.gesture_history.append("None")
                    
                # --- Gesture Debounce / Smoothing ---
                if len(self.gesture_history) == self.gesture_history.maxlen:
                    counts = {}
                    for g in self.gesture_history:
                        counts[g] = counts.get(g, 0) + 1
                        
                    most_frequent_gesture = max(counts, key=counts.get)
                    frequency = counts[most_frequent_gesture]
                    
                    if frequency >= 9 and most_frequent_gesture != "None":
                        self.execute_command(most_frequent_gesture)
                        
                # Draw the visual HUD dashboard on top of the webcam feed
                self.draw_hud(frame)
                
                # Render output image
                cv2.imshow("Table Tennis Hand Gesture Controller", frame)
                
                # Keyboard interaction
                key = cv2.waitKey(1) & 0xFF
                
                # Arrow keys/WASD to move the ROI box
                step = 25
                if key == ord('a') or key == 81:  # Left arrow or 'a'
                    self.roi_x = max(0, self.roi_x - step)
                elif key == ord('d') or key == 83:  # Right arrow or 'd'
                    self.roi_x = min(self.width - self.roi_w, self.roi_x + step)
                elif key == ord('w') or key == 82:  # Up arrow or 'w'
                    self.roi_y = max(0, self.roi_y - step)
                elif key == ord('s') or key == 84:  # Down arrow or 's'
                    self.roi_y = min(self.height - self.roi_h, self.roi_y + step)
                
                # Plus / Minus to resize ROI
                elif key == ord('+') or key == ord('='):
                    new_w = min(self.width, self.roi_w + step)
                    new_h = min(self.height, self.roi_h + step)
                    self.roi_x = max(0, self.roi_x - (new_w - self.roi_w) // 2)
                    self.roi_y = max(0, self.roi_y - (new_h - self.roi_h) // 2)
                    self.roi_w = new_w
                    self.roi_h = new_h
                elif key == ord('-') or key == ord('_'):
                    new_w = max(100, self.roi_w - step)
                    new_h = max(100, self.roi_h - step)
                    self.roi_x = min(self.width - new_w, self.roi_x + (self.roi_w - new_w) // 2)
                    self.roi_y = min(self.height - new_h, self.roi_y + (self.roi_h - new_h) // 2)
                    self.roi_w = new_w
                    self.roi_h = new_h
                
                # Reset ROI
                elif key == ord('r') or key == ord('R'):
                    self.roi_w = 450
                    self.roi_h = 450
                    self.roi_x = (self.width - self.roi_w) // 2
                    self.roi_y = (self.height - self.roi_h) // 2
                    
                # Exit
                elif key == ord('q') or key == ord('Q'):
                    break
                    
        # Clean up
        self.cap.release()
        cv2.destroyAllWindows()
        print("Program closed successfully.")

if __name__ == "__main__":
    controller = TableTennisGestureController(camera_index=0, width=1280, height=720)
    controller.run()
