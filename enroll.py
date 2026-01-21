import cv2
import os
import time
import numpy as np
import torch
from face_engine import FaceSystem

# ==========================================
# CONFIGURATION
# ==========================================
SAVE_DIR = "H:\\DATASETS\\cleaned_dataset_aligned"  
IMGS_TO_CAPTURE = 50          
# Paths to your weights (Update if needed)
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth" 
ARCFACE_WEIGHTS = "arcface_weights/best_model.pth" # Can be dummy if just enrolling

# Initialize the System (Load once)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Initializing Face Engine on {device}...")
try:
    system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device=device)
except Exception as e:
    print(f"⚠️ Error loading system: {e}")
    print("Check your weights paths!")
    exit()

def enroll_new_user():
    print("\n📸 --- NEW USER ENROLLMENT (RetinaFace + Affine) ---")
    name = input("Enter the name of the person (e.g. Ahmed_Ali): ").strip().replace(" ", "_")
    
    # Create folder
    person_dir = os.path.join(SAVE_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    
    print(f"📂 Saving images to: {person_dir}")
    print("1. Look at the camera.")
    print("2. Move head slightly (Left, Right, Up, Down).")
    print("3. Press 's' to START capturing.")
    print("4. Press 'q' to QUIT.")

    cap = cv2.VideoCapture(2) # Try 0 or 1 if 2 doesn't work
    
    count = 0
    capturing = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
            
        # 1. Detect using RetinaFace (Robust!)
        # conf_thresh=0.5 to filter out noise
        dets, landmarks = system.detect_face(frame, conf_thresh=0.5)
        
        display_frame = frame.copy()
        
        # Determine the "best" face (Largest Area)
        best_idx = -1
        max_area = 0
        
        if len(dets) > 0:
            for i, box in enumerate(dets):
                x1, y1, x2, y2 = map(int, box[:4])
                area = (x2 - x1) * (y2 - y1)
                
                # Draw "Scanning" Box (Blue)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 1)
                
                if area > max_area:
                    max_area = area
                    best_idx = i

        # If we found a main face
        if best_idx != -1:
            box = dets[best_idx]
            lms = landmarks[best_idx]
            x1, y1, x2, y2 = map(int, box[:4])
            
            # Draw "Target" Box (Green if capturing, Orange if waiting)
            color = (0, 255, 0) if capturing else (0, 165, 255)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw Landmarks (for visual confirmation of alignment)
            # lms shape is (5, 2) or (10,)
            lms_np = lms.reshape(5, 2).astype(int)
            for (lx, ly) in lms_np:
                cv2.circle(display_frame, (lx, ly), 2, (0, 255, 255), -1)

            if capturing:
                try:
                    # --- THE NEW WAY: AFFINE ALIGNMENT ---
                    # This uses the exact same function as your training/inference
                    aligned_face = system.align_face(frame, landmarks=lms, box=box)
                    
                    if aligned_face is not None:
                        # Save
                        filename = f"{name}_{int(time.time()*1000)}.jpg"
                        save_path = os.path.join(person_dir, filename)
                        cv2.imwrite(save_path, aligned_face)
                        
                        count += 1
                        cv2.putText(display_frame, f"Captured: {count}/{IMGS_TO_CAPTURE}", (50, 50), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        
                        # Small delay to prevent duplicates
                        time.sleep(0.1)
                        
                        if count >= IMGS_TO_CAPTURE:
                            print(f"✅ Successfully captured {count} images.")
                            break
                except Exception as e:
                    print(f"⚠️ Alignment error: {e}")

        cv2.imshow("Enrollment Booth (RetinaFace)", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            capturing = True
            print("🚀 Capturing started...")

    cap.release()
    cv2.destroyAllWindows()
    
    print("\n🎉 Enrollment Complete!")
    print(f"Images saved to {person_dir}")
    print("⚠️  NEXT STEP: Run 'build_database.py' to update embeddings.")

if __name__ == "__main__":
    enroll_new_user()