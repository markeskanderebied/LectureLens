import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist

class SleepDetector:
    def __init__(self, predictor_path="shape_predictor_68_face_landmarks.dat", ear_threshold=0.25):
        try:
            self.predictor = dlib.shape_predictor(predictor_path)
        except RuntimeError:
            print(f"❌ ERROR: Could not find '{predictor_path}'.")
            exit()
            
        # 0.25 is standard. If you want it MORE sensitive (triggers easier), increase to 0.30
        # If it triggers too much (even when awake), decrease to 0.20
        self.ear_threshold = ear_threshold 
        
        # Dlib indices
        self.LEFT_EYE_IDX = slice(36, 42)
        self.RIGHT_EYE_IDX = slice(42, 48)

    def calculate_ear(self, eye):
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        C = dist.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def analyze(self, frame, box):
        """
        Simple check: Is EAR < Threshold?
        """
        # 1. Convert box to dlib rect
        (x1, y1, x2, y2) = map(int, box)
        rect = dlib.rectangle(x1, y1, x2, y2)

        # 2. Landmarks
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            shape = self.predictor(gray, rect)
            shape = np.array([[p.x, p.y] for p in shape.parts()])
        except Exception:
            # If face is too small or off-screen
            return False, 0.0, "Error", (np.array([]), np.array([]))

        # 3. Calculate EAR
        left_eye = shape[self.LEFT_EYE_IDX]
        right_eye = shape[self.RIGHT_EYE_IDX]
        
        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        # 4. INSTANT DECISION
        if avg_ear < self.ear_threshold:
            return True, avg_ear, "SLEEPING", (left_eye, right_eye)
        else:
            return False, avg_ear, "Awake", (left_eye, right_eye)