import cv2
import mediapipe as mp
import pyautogui
import math
import time
import tkinter as tk
from PIL import Image, ImageTk

# --- Main Application Class ---
class HandTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Tracker")
        self.root.attributes("-transparentcolor", "white")
        self.root.attributes("-topmost", True)
        self.root.overrideredirect(True) # Borderless window

        # --- Make window draggable ---
        self._offsetx = 0
        self._offsety = 0
        self.root.bind('<Button-1>',self.clickwin)
        self.root.bind('<B1-Motion>',self.dragwin)

        # --- Camera Feed Label ---
        self.camera_label = tk.Label(root, bg='white')
        self.camera_label.pack()

        # --- Hand Tracking Initialization ---
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
        self.mp_draw = mp.solutions.drawing_utils
        self.cap = cv2.VideoCapture(0)
        self.screen_width, self.screen_height = pyautogui.size()

        # --- State and Control Variables ---
        self.smoothing = 0.2
        self.prev_x, self.prev_y = 0, 0
        self.is_pinching = False
        self.is_dragging = False
        self.is_scrolling = False
        self.pinch_start_time = 0
        self.last_click_time = 0
        self.pinch_start_y = 0
        self.last_scroll_y = 0

        # --- Thresholds and Timers ---
        self.click_threshold = 0.04
        self.right_click_threshold = 0.04
        self.scroll_initiation_threshold = 0.05
        self.click_debounce = 0.5
        self.drag_delay = 0.3

        self.update_frame()

    def dragwin(self,event):
        x = self.root.winfo_pointerx() - self._offsetx
        y = self.root.winfo_pointery() - self._offsety
        self.root.geometry(f'+{x}+{y}')

    def clickwin(self,event):
        self._offsetx = event.x
        self._offsety = event.y

    def get_distance(self, p1, p2):
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

    def update_frame(self):
        success, frame = self.cap.read()
        if not success:
            self.root.after(10, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.process_gestures(hand_landmarks)
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

        # --- Display camera feed ---
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.camera_label.imgtk = imgtk
        self.camera_label.configure(image=imgtk)

        self.root.after(10, self.update_frame)

    def process_gestures(self, hand_landmarks):
        # --- Landmarks ---
        index_finger_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        thumb_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.THUMB_TIP]
        middle_finger_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]

        # --- Pointer Control ---
        x = int(index_finger_tip.x * self.screen_width)
        y = int(index_finger_tip.y * self.screen_height)
        curr_x = self.prev_x + (x - self.prev_x) * self.smoothing
        curr_y = self.prev_y + (y - self.prev_y) * self.smoothing
        if not self.is_dragging:
             pyautogui.moveTo(curr_x, curr_y)
        self.prev_x, self.prev_y = curr_x, curr_y

        # --- Gesture Recognition ---
        click_distance = self.get_distance(thumb_tip, index_finger_tip)
        right_click_distance = self.get_distance(thumb_tip, middle_finger_tip)
        current_time = time.time()

        # --- Right Click ---
        if right_click_distance < self.right_click_threshold and (current_time - self.last_click_time) > self.click_debounce:
            pyautogui.rightClick()
            self.last_click_time = current_time

        # --- Combined Pinch Gesture ---
        if click_distance < self.click_threshold:
            if not self.is_pinching:
                self.is_pinching = True
                self.pinch_start_time = current_time
                self.pinch_start_y = wrist.y
                self.last_scroll_y = wrist.y

            # Scrolling
            vertical_move = abs(wrist.y - self.pinch_start_y)
            if vertical_move > self.scroll_initiation_threshold and not self.is_dragging:
                self.is_scrolling = True
                scroll_delta = (wrist.y - self.last_scroll_y) * -50
                pyautogui.scroll(int(scroll_delta))
                self.last_scroll_y = wrist.y

            # Dragging
            elif (current_time - self.pinch_start_time) > self.drag_delay and not self.is_scrolling:
                if not self.is_dragging:
                    self.is_dragging = True
                    pyautogui.mouseDown(button='left')
        else:
            if self.is_pinching:
                if self.is_dragging:
                    pyautogui.mouseUp(button='left')
                    self.is_dragging = False
                elif self.is_scrolling:
                    self.is_scrolling = False
                elif (current_time - self.pinch_start_time) < self.drag_delay:
                    pyautogui.click()
            self.is_pinching = False


    def on_close(self):
        self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = HandTrackerApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
