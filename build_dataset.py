import os
import cv2
import pickle
import numpy as np
from tqdm import tqdm
from face_engine import FaceSystem

# --- CONFIGURATION ---
DATASET_DIR = "H:\\DATASETS\\cleaned_dataset_aligned"  # Path to your local downloaded dataset
OUTPUT_PATH = "face_database.pkl"
RETINA_WEIGHTS = "weights/mobilenet0.25_Final.pth"
#ARCFACE_WEIGHTS = "arcface_weights/best_model.pth"
#ARCFACE_WEIGHTS = "arcfacewithretina/best_model.pth"
ARCFACE_WEIGHTS = "arcface_casia_50_epoch_90/best_model.pth"

# Initialize System
system = FaceSystem(RETINA_WEIGHTS, ARCFACE_WEIGHTS, device='cuda')

database = {}
print(f"\n📂 Scanning dataset at: {DATASET_DIR}")

# Iterate over every person folder
classes = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
classes.sort()

print(f"found {len(classes)} people. Generating embeddings...")

for person_name in tqdm(classes):
    person_dir = os.path.join(DATASET_DIR, person_name)
    embeddings = []
    
    # Process up to 10 images per person to create a robust average
    images = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.png'))][:10]
    
    for img_name in images:
        img_path = os.path.join(person_dir, img_name)
        
        # Read image (They are already 112x112 crops from training)
        img = cv2.imread(img_path)
        if img is None: continue
        
        # Since these are ALREADY cropped/aligned training images, 
        # we don't need detection. We feed them straight to embedding.
        emb = system.predict_embedding_from_aligned(img)
        embeddings.append(emb)
    
    if len(embeddings) > 0:
        # Calculate Average Embedding
        avg_emb = np.mean(embeddings, axis=0)
        # Normalize again (average vector might lose unit length)
        avg_emb = avg_emb / np.linalg.norm(avg_emb)
        database[person_name] = avg_emb

# Save
with open(OUTPUT_PATH, 'wb') as f:
    pickle.dump(database, f)

print(f"\n✅ Database built successfully! Saved to {OUTPUT_PATH}")
print(f"Total people enrolled: {len(database)}")
