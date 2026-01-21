import cv2
import torch
import numpy as np
from face_engine import FaceSystem

# --- CONFIGURATION ---
IMG_PATH = "H:\Graduation Project\RetinaFace and ArdFace inference\cleaned_dataset\mark_droid\mark_droid_1766679910384.jpg" 
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth"
ARCFACE_WEIGHTS = "arcface_weights/best_model.pth"

# Initialize
system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device='cuda') # Use 'cpu' if no GPU

# Read Image
img = cv2.imread(IMG_PATH)
if img is None:
    print("❌ Image not found!")
    exit()

# Detect
detections, landmarks = system.detect_face(img, conf_thresh=0.6)

if len(detections) > 0:
    # Get Best Face
    box = detections[0][:4].astype(int)
    raw_landms = landmarks[0].astype(int)
    
    # --- FIX IS HERE: Reshape (10,) -> (5, 2) ---
    landms = raw_landms.reshape(5, 2)
    
    # --- 1. CURRENT "BAD" CROP (Red) ---
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    pad = int(w * 0.1) 
    
    bad_x1 = max(0, x1 - pad)
    bad_y1 = max(0, y1 - pad)
    bad_x2 = min(img.shape[1], x2 + pad)
    bad_y2 = min(img.shape[0], y2 + pad)
    
    cv2.rectangle(img, (bad_x1, bad_y1), (bad_x2, bad_y2), (0, 0, 255), 3) 
    cv2.putText(img, "Current (Wide)", (bad_x1, bad_y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # --- 2. PROPOSED "SQUARE" CROP (Green) ---
    nose_x, nose_y = landms[2] # Nose is index 2, now valid
    
    face_width = x2 - x1
    crop_size = int(face_width * 1.1) 
    half_size = crop_size // 2
    
    good_x1 = max(0, nose_x - half_size)
    good_y1 = max(0, nose_y - half_size) 
    good_x2 = min(img.shape[1], good_x1 + crop_size)
    good_y2 = min(img.shape[0], good_y1 + crop_size)
    
    cv2.rectangle(img, (good_x1, good_y1), (good_x2, good_y2), (0, 255, 0), 3) 
    cv2.putText(img, "Proposed (Square)", (good_x1, good_y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Save
    cv2.imwrite("crop_comparison.jpg", img)
    print("✅ Saved 'crop_comparison.jpg'. Open it to see the difference!")
else:
    print("❌ No face detected.")