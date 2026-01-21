
import cv2
import os
import torch
import numpy as np
from tqdm import tqdm
from face_engine import FaceSystem
import pickle

# ==========================================
# CONFIGURATION
# ==========================================
# Use the PINS dataset or your enrolled dataset
TEST_DATA_DIR = "cleaned_dataset" 
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth"
ARCFACE_WEIGHTS = "arcface_weights/best_model.pth"
DB_PATH = "face_database.pkl"

# Initialize System with RetinaFace (NOT Haar)
system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device='cuda')

# Load Database for verification
with open(DB_PATH, 'rb') as f:
    face_db = pickle.load(f)

print("🚀 Starting RetinaFace Compatibility Test...")

total_images = 0
faces_detected = 0
correct_recognitions = 0
low_confidence_matches = 0

# Get list of people
people = sorted(os.listdir(TEST_DATA_DIR))

# We will test 5 images per person to save time
IMAGES_PER_PERSON = 50 

for person_name in tqdm(people):
    person_dir = os.path.join(TEST_DATA_DIR, person_name)
    if not os.path.isdir(person_dir): continue
    
    # Get first N images
    images = [f for f in os.listdir(person_dir) if f.endswith('.jpg')][:IMAGES_PER_PERSON]
    
    for img_name in images:
        img_path = os.path.join(person_dir, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
        
        total_images += 1
        
        # 1. TEST DETECTION
        # using RetinaFace
        detections, landmarks = system.detect_face(img, conf_thresh=0.5)
        
        if len(detections) > 0:
            faces_detected += 1
            
            # Take best face
            box = detections[0][:4]
            landmark = landmarks[0]
            
            # 2. TEST ALIGNMENT/RECOGNITION
            # We use the current alignment logic to see if it works
            aligned_face = system.align_face(img, landmarks=landmark, box=box)
            
            # Get embedding
            emb = system.predict_embedding_from_aligned(aligned_face)
            
            # Check against DB
            # We specifically check if it matches the CORRECT person
            if person_name in face_db:
                target_emb = face_db[person_name]
                score = np.dot(emb, target_emb)
                
                if score > 0.45: # Similarity Threshold
                    correct_recognitions += 1
                else:
                    low_confidence_matches += 1
            else:
                # If person isn't in DB yet, we can't measure recognition, only detection
                pass

# ==========================================
# 📊 FINAL REPORT
# ==========================================
det_rate = (faces_detected / total_images) * 100
rec_rate = (correct_recognitions / faces_detected) * 100 if faces_detected > 0 else 0

print("\n" + "="*40)
print("       RETINA-FACE DIAGNOSTIC REPORT")
print("="*40)
print(f"📂 Total Images Tested:      {total_images}")
print(f"👁️  Faces Detected:           {faces_detected} ({det_rate:.2f}%)")
print(f"✅ Correctly Recognized:     {correct_recognitions} ({rec_rate:.2f}%)")
print(f"⚠️  Low Confidence/Fail:      {low_confidence_matches}")
print("-" * 40)

if det_rate < 95:
    print("❌ PROBLEM: RetinaFace is failing to see the faces.")
    print("   -> Check if weights are loaded or confidence threshold is too high.")
elif rec_rate < 80:
    print("❌ PROBLEM: Alignment Mismatch.")
    print("   -> RetinaFace sees the face, but crops it differently than training.")
    print("   -> SOLUTION: We must adjust the 'align_face' padding logic.")
else:
    print("🎉 SUCCESS: RetinaFace is compatible with your model!")