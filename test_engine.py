import torch
import os

print("1. Testing Imports...")
try:
    from face_engine import FaceSystem, RetinaFace, ArcFaceModel
    print("? Imports successful! face_engine.py logic is valid.")
except ImportError as e:
    print(f"? Import Error: {e}")
    print("Make sure face_engine.py is in this same folder.")
    exit()
except Exception as e:
    print(f"? Syntax Error in face_engine.py: {e}")
    exit()

# 2. Setup Dummy Paths (Change these to your real paths if you have them!)
retina_weights = "weights/mobilenet0.25_Final.pth" 
arcface_weights = "arcface_weights/best_model.pth"

# Check if files exist to give a helpful warning
if not os.path.exists(retina_weights):
    print(f"\n??  Warning: Could not find {retina_weights}")
    print("   The initialization step below WILL fail, but that's expected if you haven't downloaded weights yet.")
else:
    print(f"\n? Found RetinaFace weights.")

if not os.path.exists(arcface_weights):
    print(f"??  Warning: Could not find {arcface_weights}")
else:
    print(f"? Found ArcFace weights.")

print("\n3. Attempting to Initialize System...")
try:
    # We use 'cpu' for the test so it works on any laptop
    system = FaceSystem(retina_path=retina_weights, arcface_path=arcface_weights, device='cpu')
    print("\n?? SUCCESS! The Face Engine is loaded and ready.")
except FileNotFoundError:
    print("\n? Failed to load weights (FileNotFound). Download them first!")
except RuntimeError as e:
    if "size mismatch" in str(e) or "key mismatch" in str(e):
        print(f"\n? Key Mismatch Error: {e}")
        print("This usually means the RetinaFace class definition doesn't match the weights.")
        print("Since you are using the Biubug6 weights + the Biubug6 class I gave you, this should NOT happen.")
    else:
        print(f"\n? Runtime Error: {e}")
except Exception as e:
    print(f"\n? Unexpected Error: {e}")
