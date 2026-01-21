from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import cv2
import numpy as np
import pickle
import torch
import time
import json
import base64
from collections import defaultdict
from datetime import datetime
from typing import List, Dict
import asyncio

# Import your existing modules
from face_engine import FaceSystem
from sleep_detector import SleepDetector
from emotion_detector import EmotionDetector

# ==========================================
# CONFIGURATION
# ==========================================
DB_PATH = "face_database.pkl"
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth"
ARCFACE_WEIGHTS = "arcface_casia_50_epoch_90/best_model.pth"
EMOTION_WEIGHTS = "H:\\Graduation Project\\jana emotions\\efficientnet_b2_fer2013_final.pth"
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

SIMILARITY_THRESHOLD = 0.45 
TRACKING_DISTANCE = 100
SKIP_FRAMES = 2

# ==========================================
# FASTAPI APP
# ==========================================
app = FastAPI(title="Smart Classroom Monitoring System")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# GLOBAL STATE
# ==========================================
class SystemState:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.face_system = None
        self.sleep_detector = None
        self.emotion_detector = None
        self.known_faces = {}
        self.tracker = None
        self.is_running = False
        self.current_frame = None
        self.frame_count = 0
        self.statistics = {
            "total_students": 0,
            "present_students": 0,
            "sleeping_students": 0,
            "unknown_faces": 0,
            "attention_rate": 100.0,
            "emotions": {
                "Happy": 0,
                "Sad": 0,
                "Angry": 0,
                "Neutral": 0,
                "Surprise": 0,
                "Fear": 0,
                "Disgust": 0
            }
        }
        self.student_logs = []

state = SystemState()

# ==========================================
# FACE VOTER (Your updated logic)
# ==========================================
class FaceVoter:
    def __init__(self, face_id):
        self.face_id = face_id
        self.votes = defaultdict(float)
        self.display_color = (0, 255, 0)
        self.current_winner = "Analyzing..."
        self.is_sleeping = False
        self.ear_value = 0.0
        self.emotion = "Neutral"

    def update(self, name, score, sleep_data, emotion_label):
        if sleep_data:
            is_sleeping_now, ear_val = sleep_data
            self.ear_value = ear_val
            self.is_sleeping = is_sleeping_now

        if emotion_label:
            self.emotion = emotion_label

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

class MultiFaceTracker:
    def __init__(self):
        self.active_voters = []
        self.voter_centers = []
        self.next_id = 0

    def update(self, detected_centers, names=None, scores=None, sleep_data=None, emotions=None):
        used_voters = set()
        matches = {}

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
# STARTUP & SHUTDOWN
# ==========================================
@app.on_event("startup")
async def startup_event():
    print("🚀 Initializing Smart Classroom System...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    state.face_system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device=device)
    state.sleep_detector = SleepDetector(PREDICTOR_PATH, ear_threshold=0.10)
    state.emotion_detector = EmotionDetector(EMOTION_WEIGHTS, device=device)
    
    try:
        with open(DB_PATH, 'rb') as f:
            state.known_faces = pickle.load(f)
        print(f"✅ Database loaded: {len(state.known_faces)} people.")
        state.statistics["total_students"] = len(state.known_faces)
    except FileNotFoundError:
        print("⚠️ Warning: face_database.pkl not found!")
        state.known_faces = {}
    
    state.tracker = MultiFaceTracker()
    print("✅ System Ready!")

# ==========================================
# API ENDPOINTS
# ==========================================
@app.get("/")
async def root():
    return {"message": "Smart Classroom Monitoring API", "status": "running"}

@app.get("/api/statistics")
async def get_statistics():
    return state.statistics

@app.get("/api/students")
async def get_students():
    students = [{"id": i, "name": name} for i, name in enumerate(state.known_faces.keys())]
    return {"students": students, "total": len(students)}

@app.get("/api/logs")
async def get_logs():
    return {"logs": state.student_logs[-50:]}

@app.post("/api/start")
async def start_monitoring():
    if not state.is_running:
        state.is_running = True
        asyncio.create_task(process_video_stream())
        return {"status": "started", "message": "Monitoring system started"}
    return {"status": "already_running"}

@app.post("/api/stop")
async def stop_monitoring():
    state.is_running = False
    return {"status": "stopped", "message": "Monitoring system stopped"}

# ==========================================
# WEBSOCKET FOR REAL-TIME UPDATES
# ==========================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state.active_connections.append(websocket)
    
    try:
        while True:
            data = {
                "statistics": state.statistics,
                "timestamp": datetime.now().isoformat(),
                "frame": encode_frame(state.current_frame) if state.current_frame is not None else None
            }
            await websocket.send_json(data)
            await asyncio.sleep(0.1)
            
    except WebSocketDisconnect:
        state.active_connections.remove(websocket)

# ==========================================
# VIDEO PROCESSING (Updated with Emotions)
# ==========================================
def encode_frame(frame):
    if frame is None:
        return None
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode('utf-8')

async def process_video_stream():
    cap = cv2.VideoCapture(2)  # Change to your camera index
    
    while state.is_running:
        ret, frame = cap.read()
        if not ret:
            await asyncio.sleep(0.1)
            continue
        
        state.frame_count += 1
        
        detections, landmarks = state.face_system.detect_face(frame, conf_thresh=0.6)
        
        current_centers = []
        current_boxes = []
        ai_names = []
        ai_scores = []
        ai_sleep = []
        ai_emotions = []

        sleeping_count = 0
        unknown_count = 0
        emotion_counts = defaultdict(int)

        # Collect all face boxes
        for i in range(len(detections)):
            box = detections[i][:4]
            x1, y1, x2, y2 = map(int, box)
            center = ((x1+x2)//2, (y1+y2)//2)
            current_centers.append(center)
            current_boxes.append((x1, y1, x2, y2))

        run_ai_inference = (state.frame_count % (SKIP_FRAMES + 1) == 0)

        if run_ai_inference and len(detections) > 0:
            # Batch emotion detection
            emotion_results = state.emotion_detector.detect_batch(frame, current_boxes)
            ai_emotions = [r[0] for r in emotion_results]

            for i in range(len(detections)):
                try:
                    # Sleep detection
                    is_sleeping, ear, status_txt, eyes = state.sleep_detector.analyze(
                        frame, current_boxes[i]
                    )
                    ai_sleep.append((is_sleeping, ear))
                    
                    if is_sleeping:
                        sleeping_count += 1
                    
                    # Draw eyes
                    if len(eyes[0]) > 0:
                        cv2.polylines(frame, [eyes[0].astype(int)], True, (255, 255, 0), 1)
                        cv2.polylines(frame, [eyes[1].astype(int)], True, (255, 255, 0), 1)

                    # Face recognition
                    landmark = landmarks[i]
                    aligned_face = state.face_system.align_face(
                        frame, landmarks=landmark, box=current_boxes[i]
                    )
                    unknown_emb = state.face_system.predict_embedding_from_aligned(aligned_face)
                    
                    max_score = 0
                    best_name = "Unknown"
                    for name, db_emb in state.known_faces.items():
                        score = np.dot(unknown_emb, db_emb)
                        if score > max_score:
                            max_score = score
                            best_name = name
                    
                    if max_score < SIMILARITY_THRESHOLD:
                        best_name = "Unknown"
                        unknown_count += 1
                    
                    ai_names.append(best_name)
                    ai_scores.append(max_score)
                    
                    # Count emotions
                    if i < len(ai_emotions):
                        emotion_counts[ai_emotions[i]] += 1
                    
                except Exception as e:
                    ai_names.append("Unknown")
                    ai_scores.append(0)
                    ai_sleep.append((False, 0.3))
                    unknown_count += 1

        # Update tracker
        if run_ai_inference:
            active_voters = state.tracker.update(
                current_centers, ai_names, ai_scores, ai_sleep, ai_emotions
            )
        else:
            active_voters = state.tracker.update(current_centers, names=None)

        # Draw on frame
        for i, voter in enumerate(active_voters):
            if i >= len(current_boxes): break
            (x1, y1, x2, y2) = current_boxes[i]
            
            if voter.is_sleeping:
                color = (0, 0, 255)
                info_text = f"⚠️ SLEEPING | {voter.current_winner}"
            else:
                color = (0, 255, 0)
                info_text = f"{voter.current_winner} | {voter.emotion}"
                if voter.current_winner == "Unknown":
                    color = (200, 200, 200)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            text_size, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1-35), (x1 + text_size[0] + 10, y1), color, -1)
            cv2.putText(frame, info_text, (x1+5, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            ear_color = (0, 0, 255) if voter.ear_value < 0.25 else (0, 255, 0)
            cv2.putText(frame, f"EAR: {voter.ear_value:.2f}", (x1, y2+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 2)

        # Update statistics
        state.statistics.update({
            "present_students": len(active_voters),
            "sleeping_students": sleeping_count,
            "unknown_faces": unknown_count,
            "attention_rate": round(
                ((len(active_voters) - sleeping_count) / max(len(active_voters), 1)) * 100, 1
            ),
            "emotions": dict(emotion_counts)
        })
        
        state.current_frame = frame
        await asyncio.sleep(0.03)
    
    cap.release()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)