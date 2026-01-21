import pickle
import numpy as np

DB_PATH = "face_database.pkl"

with open(DB_PATH, 'rb') as f:
    db = pickle.load(f)

names = list(db.keys())
print(f"People in database: {names}")

if len(names) < 2:
    print("Need at least 2 people to compare!")
    exit()

# Compare everyone against everyone
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        name_a = names[i]
        name_b = names[j]
        
        emb_a = db[name_a]
        emb_b = db[name_b]
        
        # Calculate Similarity
        score = np.dot(emb_a, emb_b)
        
        print(f"\nSimilarity between '{name_a}' and '{name_b}': {score:.4f}")
        
        if score > 0.30:
            print("⚠️ WARNING: These two are VERY similar! One might be enrolled incorrectly.")
        else:
            print("✅ distinct identities.")
