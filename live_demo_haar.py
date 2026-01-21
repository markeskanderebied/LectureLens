import cv2
import numpy as np
import pickle
import torch
import time
from collections import defaultdict
from face_engine import FaceSystem

# --- CONFIGURATION ---
DB_PATH = "face_database.pkl"
ARCFACE_WEIGHTS = "arcface_weights/best_model.pth"
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth" # Dummy

SIMILARITY_THRESHOLD = 0.45 
# How close (in pixels) a face must be to the previous frame to be considered the "same person"
TRACKING_DISTANCE = 100 

# --- CLASS: PER-FACE VOTER ---
class FaceVoter:
    def __init__(self, face_id):
        self.face_id = face_id
        self.votes = defaultdict(float) # {Name: Score}
        self.last_seen = time.time()
        self.current_winner = "Analyzing..."
        self.display_color = (255, 255, 0) # Default Yellow
        self.frames_tracked = 0

    def update(self, name, score):
        self.last_seen = time.time()
        self.frames_tracked += 1
        
        # Weighted Vote (Score^2)
        # If score is low (Unknown), we vote for "Unknown"
        if name == "Unknown":
            self.votes["Unknown"] += 1.0 
        else:
            self.votes[name] += (score ** 2)

        # Every 5 frames, update the "Winner" label
        # (We don't wait 10 seconds because moving boxes need faster feedback)
        if self.frames_tracked % 5 == 0:
            best_name = max(self.votes, key=self.votes.get)
            
            if best_name == "Unknown":
                self.current_winner = "Unknown"
                self.display_color = (0, 0, 255) # Red
            else:
                self.current_winner = best_name
                self.display_color = (0, 255, 0) # Green

# --- CLASS: TRACKER ---
class MultiFaceTracker:
    def __init__(self):
        self.active_voters = [] # List of FaceVoter objects
        self.voter_centers = [] # List of (x, y) tuples
        self.next_id = 0

    def update(self, detected_centers, names, scores):
        """
        detected_centers: [(x,y), (x,y)...] of faces in current frame
        names/scores: The recognition result for each face
        """
        # 1. Match current faces to existing voters
        # We create a mapping: current_index -> existing_voter_index
        used_voters = set()
        matches = {} # {current_idx: voter_idx}

        for i, center in enumerate(detected_centers):
            # Find closest existing voter
            best_dist = 9999
            best_idx = -1
            
            for j, v_center in enumerate(self.voter_centers):
                if j in used_voters: continue
                
                # Simple Euclidean distance
                dist = np.linalg.norm(np.array(center) - np.array(v_center))
                
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j
            
            # If closest voter is within range, it's a match!
            if best_dist < TRACKING_DISTANCE and best_idx != -1:
                matches[i] = best_idx
                used_voters.add(best_idx)

        # 2. Update Voters (or create new ones)
        new_active_voters = []
        new_voter_centers = []

        for i, center in enumerate(detected_centers):
            name = names[i]
            score = scores[i]
            
            if i in matches:
                # Existing person -> Update their specific voter
                voter_idx = matches[i]
                voter = self.active_voters[voter_idx]
                voter.update(name, score)
                
                new_active_voters.append(voter)
                new_voter_centers.append(center)
            else:
                # New person -> Create new voter
                new_voter = FaceVoter(self.next_id)
                self.next_id += 1
                new_voter.update(name, score)
                
                new_active_voters.append(new_voter)
                new_voter_centers.append(center)

        # 3. Replace old lists with updated ones (removes lost faces)
        self.active_voters = new_active_voters
        self.voter_centers = new_voter_centers
        
        return self.active_voters

# --- SETUP ---
print("Loading System...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device=device)

with open(DB_PATH, 'rb') as f:
    known_faces = pickle.load(f)

# Detectors & Trackers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
tracker = MultiFaceTracker()
cap = cv2.VideoCapture(2)

print("🚀 Starting Multi-Face Voting Demo...")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Detect
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    
    current_centers = []
    current_names = []
    current_scores = []
    current_boxes = []

    # 2. Recognize Every Face found
    for (x, y, w, h) in faces:
        try:
            # Center of the face (for tracking)
            center = (x + w//2, y + h//2)
            current_centers.append(center)
            current_boxes.append((x, y, w, h))

            # Preprocess (Haar Style)
            pad = int(w * 0.1)
            y1, y2 = max(0, y-pad), min(frame.shape[0], y+h+pad)
            x1, x2 = max(0, x-pad), min(frame.shape[1], x+w+pad)
            
            face_img = cv2.resize(frame[y1:y2, x1:x2], (112, 112))
            
            # Embed & Match
            unknown_emb = system.predict_embedding_from_aligned(face_img)
            
            max_score = 0
            best_name = "Unknown"
            
            for name, db_emb in known_faces.items():
                score = np.dot(unknown_emb, db_emb)
                if score > max_score:
                    max_score = score
                    best_name = name
            
            # Threshold Check
            if max_score < SIMILARITY_THRESHOLD:
                best_name = "Unknown"

            current_names.append(best_name)
            current_scores.append(max_score)

        except Exception as e:
            # Skip bad crops
            if len(current_centers) > len(current_names):
                current_centers.pop()
                current_boxes.pop()
            continue

    # 3. Update Tracker (The Magic Step)
    # This links the boxes to the correct "Voter" memory
    active_voters = tracker.update(current_centers, current_names, current_scores)

    # 4. Draw Results
    for i, voter in enumerate(active_voters):
        (x, y, w, h) = current_boxes[i] # The boxes align with active_voters order
        
        label = voter.current_winner
        color = voter.display_color
        
        # Fancy Box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        
        # Background for text
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (x, y-25), (x + text_size[0], y), color, -1)
        
        cv2.putText(frame, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('Multi-Face Voting', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()