camSrc = 0
earThreshold = 0.20

import cv2
import numpy as np
import pickle
import torch
import time
from threading import Thread
from collections import defaultdict, deque, Counter
from face_engine import FaceSystem
from sleep_detector import SleepDetector 
from emotion_detector import EmotionDetector


import requests
import json
from datetime import datetime
from threading import Thread

# --- SERVER CONFIGURATION ---
SERVER_URL = "http://127.0.0.1:8081"  # Note the 8081 port
CURRENT_LECTURE_ID = 1  # In a real app, you'd fetch this from the dashboard
ASSIGNED_ROOM = "Room_101"

# live_demo.py

class DataSender:
    def __init__(self):
        self.current_lecture_id = None
        
    def _get_active_lecture(self):
        """Ask the server which lecture is running"""
        try:
            res = requests.get(f"{SERVER_URL}/lectures/active?room_id={ASSIGNED_ROOM}", timeout=1)
            if res.status_code == 200:
                data = res.json()
                return data.get("id") # Returns ID or None
        except:
            return None
        return None

    def send_async(self, voters):
        Thread(target=self._send_payload, args=(voters,)).start()

    def _send_payload(self, voters):
        if not voters: return
        
        # 1. GET DYNAMIC ID
        self.current_lecture_id = self._get_active_lecture()
        
        if self.current_lecture_id is None:
            print("⚠️ No Active Lecture on Server. Data skipped.")
            return

        # 2. Prepare Logs
        logs = []
        for v in voters:
            if v.current_winner == "Unknown": continue
            logs.append({
                "student_id": v.current_winner,
                "status": "SLEEPING" if v.is_sleeping else "Present",
                "emotion": v.emotion,
                "confidence": 0.95,
                "ear_value": v.ear_value
            })
            
        if not logs: return

        payload = {
            "lecture_id": self.current_lecture_id, # <--- USING DYNAMIC ID
            "logs": logs
        }

        # 3. Send
        try:
            requests.post(f"{SERVER_URL}/attendance/batch", json=payload, timeout=2)
            print(f"📡 Sent {len(logs)} logs to Lecture #{self.current_lecture_id}")
        except Exception as e:
            print(f"⚠️ Error: {e}")

sender = DataSender()

# ==========================================
# CONFIGURATION
# ==========================================
DB_PATH = "face_database.pkl"
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth"
ARCFACE_WEIGHTS = "arcface_casia_50_epoch_90/best_model.pth"
EMOTION_WEIGHTS = "H:\\Graduation Project\\jana emotions\\efficientnet_b2_fer2013_final.pth"
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat" 

# TUNING FOR DEMO
SIMILARITY_THRESHOLD = 0.45 
TRACKING_DISTANCE = 100 
SKIP_FRAMES = 2 # Lowered this to 2 so Sleep updates faster (snappier demo)

# ==========================================
# CAMERA THREAD (Keeps video smooth)
# ==========================================
class CamStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.ret, self.frame = self.stream.read()
        self.stopped = False
    def start(self):
        Thread(target=self.update, args=()).start()
        return self
    def update(self):
        while True:
            if self.stopped: return
            self.ret, self.frame = self.stream.read()
    def read(self):
        return self.ret, self.frame
    def stop(self):
        self.stopped = True
        self.stream.release()

# ==========================================
# FACE VOTER (DISPLAY LOGIC)
# ==========================================
class FaceVoter:
    def __init__(self, face_id):
        self.face_id = face_id
        self.votes = defaultdict(float)
        self.display_color = (0, 255, 0) 
        
        self.current_winner = "Analyzing..."
        
        # Sleep & Emotion State
        self.is_sleeping = False
        self.ear_value = 0.0
        self.emotion = "Neutral"

    def update(self, name, score, sleep_data, emotion_label):
        # 1. Update Sleep (INSTANT TRIGGER)
        if sleep_data:
            is_sleeping_now, ear_val = sleep_data
            self.ear_value = ear_val
            
            # Direct Assignment: No counters, no waiting.
            # If the detector says sleep, we sleep.
            self.is_sleeping = is_sleeping_now

        # 2. Update Emotion
        if emotion_label:
            self.emotion = emotion_label

        # 3. Update Identity
        if name:
            vote_weight = score ** 2
            if name == "Unknown":
                self.votes["Unknown"] += 0.5 
            else:
                self.votes[name] += vote_weight

            best_name = max(self.votes, key=self.votes.get)
            if best_name == "Unknown":
                self.current_winner = "Unknown"
            else:
                self.current_winner = best_name

# ==========================================
# TRACKER
# ==========================================
class MultiFaceTracker:
    def __init__(self):
        self.active_voters = [] 
        self.voter_centers = [] 
        self.next_id = 0

    def update(self, detected_centers, names=None, scores=None, sleep_data=None, emotions=None):
        used_voters = set()
        matches = {} 

        # Distance Matching
        for i, center in enumerate(detected_centers):
            best_dist = 9999
            best_idx = -1
            for j, v_center in enumerate(self.voter_centers):
                if j in used_voters: continue
                dist = np.linalg.norm(np.array(center) - np.array(v_center))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j
            if best_dist < TRACKING_DISTANCE and best_idx != -1:
                matches[i] = best_idx
                used_voters.add(best_idx)

        new_active_voters = []
        new_voter_centers = []

        for i, center in enumerate(detected_centers):
            name = names[i] if names else None
            score = scores[i] if scores else 0
            s_data = sleep_data[i] if sleep_data else None
            emo = emotions[i] if emotions else None

            if i in matches:
                voter = self.active_voters[matches[i]]
                voter.update(name, score, s_data, emo)
                new_active_voters.append(voter)
                new_voter_centers.append(center)
            else:
                if name: 
                    new_voter = FaceVoter(self.next_id)
                    self.next_id += 1
                    new_voter.update(name, score, s_data, emo)
                    new_active_voters.append(new_voter)
                    new_voter_centers.append(center)

        self.active_voters = new_active_voters
        self.voter_centers = new_voter_centers
        return self.active_voters

# ==========================================
# MAIN LOOP
# ==========================================
print("🚀 Loading Models...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device=device)

# --- CRITICAL: SENSITIVITY SETTING ---
# 0.25 is standard. 
# If it doesn't trigger, change to 0.28 or 0.30
# If it triggers when eyes are open, change to 0.20
sleep_detector = SleepDetector(PREDICTOR_PATH, ear_threshold=earThreshold) 

emotion_detector = EmotionDetector(EMOTION_WEIGHTS, device=device)

try:
    with open(DB_PATH, 'rb') as f:
        known_faces = pickle.load(f)
    print(f"✅ Database loaded: {len(known_faces)} people.")
except:
    known_faces = {}

tracker = MultiFaceTracker()
video_stream = CamStream(src=camSrc).start() 
time.sleep(1.0)

print("🎥 DEMO READY. Press 'q' to quit.")

frame_count = 0

while True:
    ret, frame = video_stream.read()
    if not ret: break
    frame_count += 1
    
    detections, landmarks = system.detect_face(frame, conf_thresh=0.6)
    
    current_centers = []
    current_boxes = []
    
    ai_names = []
    ai_scores = []
    ai_sleep = []
    ai_emotions = []

    # Run AI more often for the demo (every 3rd frame)
    run_ai_inference = (frame_count % (SKIP_FRAMES + 1) == 0)

    for i in range(len(detections)):
        box = detections[i][:4]
        x1, y1, x2, y2 = map(int, box)
        center = ((x1+x2)//2, (y1+y2)//2)
        current_centers.append(center)
        current_boxes.append((x1, y1, x2, y2))

    if run_ai_inference and len(detections) > 0:
        # A. Batch Emotion
        emotion_results = emotion_detector.detect_batch(frame, current_boxes)
        ai_emotions = [r[0] for r in emotion_results]

        for i in range(len(detections)):
            try:
                # B. SLEEP CHECK (Crucial part)
                is_sleeping, ear, status_txt, eyes = sleep_detector.analyze(frame, current_boxes[i])
                ai_sleep.append((is_sleeping, ear))
                
                # Draw Eyes for "Tech Factor"
                if len(eyes[0]) > 0:
                    cv2.polylines(frame, [eyes[0].astype(int)], True, (255, 255, 0), 1)
                    cv2.polylines(frame, [eyes[1].astype(int)], True, (255, 255, 0), 1)

                # C. Recognition
                landmark = landmarks[i]
                aligned_face = system.align_face(frame, landmarks=landmark, box=current_boxes[i])
                unknown_emb = system.predict_embedding_from_aligned(aligned_face)
                
                max_score = 0
                best_name = "Unknown"
                for name, db_emb in known_faces.items():
                    score = np.dot(unknown_emb, db_emb)
                    if score > max_score: max_score = score; best_name = name
                
                if max_score < SIMILARITY_THRESHOLD: best_name = "Unknown"
                ai_names.append(best_name)
                ai_scores.append(max_score)

            except Exception as e:
                ai_names.append("Unknown")
                ai_scores.append(0)
                ai_sleep.append((False, 0.3))

    # Update Tracker
    if run_ai_inference:
        active_voters = tracker.update(current_centers, ai_names, ai_scores, ai_sleep, ai_emotions)
    else:
        active_voters = tracker.update(current_centers, names=None)

    # DRAWING
    for i, voter in enumerate(active_voters):
        if i >= len(current_boxes): break
        (x1, y1, x2, y2) = current_boxes[i]
        
        # --- DEMO DISPLAY LOGIC ---
        # 1. SLEEP IS PRIORITY #1
        if voter.is_sleeping:
            color = (0, 0, 255) # RED
            info_text = f"⚠SLEEPING | {voter.current_winner}"
        else:
            # Normal State
            color = (0, 255, 0) # GREEN
            info_text = f"{voter.current_winner} | {voter.emotion}"
            
            if voter.current_winner == "Unknown":
                color = (200, 200, 200) # GRAY

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Text Background
        text_size, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1-35), (x1 + text_size[0] + 10, y1), color, -1)
        cv2.putText(frame, info_text, (x1+5, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show EAR Value (For Dr verification)
        ear_color = (0, 0, 255) if voter.ear_value < 0.25 else (0, 255, 0)
        cv2.putText(frame, f"EAR: {voter.ear_value:.2f}", (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 2)

        # ... inside while loop ...
    
    # Update Tracker
    if run_ai_inference:
        active_voters = tracker.update(current_centers, ai_names, ai_scores, ai_sleep, ai_emotions)
        
        # --- NEW CODE START ---
        # Send data every 30 frames (approx 1 second)
        if frame_count % 30 == 0:
            sender.send_async(active_voters)
        # --- NEW CODE END ---
            
    else:
        active_voters = tracker.update(current_centers, names=None)

    cv2.imshow('Graduation Project Demo', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

video_stream.stop()
cv2.destroyAllWindows()