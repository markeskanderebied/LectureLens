import torch
import numpy as np
from face_engine import FaceSystem

# 1. Path to your trained weights
#WEIGHTS_PATH = "arcface with retina/best_model.pth" # Update this if needed
WEIGHTS_PATH  = "arcface_casia_50_epoch_90/best_model.pth"
print(f"🔍 Inspecting: {WEIGHTS_PATH}")

# 2. Load the File content
try:
    checkpoint = torch.load(WEIGHTS_PATH, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        file_state = checkpoint['model_state_dict']
    else:
        file_state = checkpoint
    
    # Get the first 5 keys from the file
    file_keys = list(file_state.keys())
    print(f"\n📂 [FILE] Keys found in .pth file (First 5):")
    for k in file_keys[:5]:
        print(f"   - {k}")

except Exception as e:
    print(f"❌ Could not load file: {e}")
    exit()

# 3. Load the Code structure
print(f"\n💻 [CODE] Keys expected by FaceSystem (First 5):")
# We initialize the system (ignoring weights for a second just to see structure)
try:
    # Use dummy paths just to initialize the class structure
    system = FaceSystem("weights/mobilenet0.25_Final.pth", "arcface_weights/best_model.pth", device='cpu')
    model_keys = list(system.recognizer.state_dict().keys())
    
    for k in model_keys[:5]:
        print(f"   - {k}")
        
    # 4. The Verdict
    print("\n⚖️  VERDICT:")
    first_file_key = file_keys[0].replace('module.', '')
    first_model_key = model_keys[0]
    
    if first_file_key == first_model_key:
        print("✅ Keys MATCH! The problem is NOT the layer names.")
        print("   -> Issue might be: RGB vs BGR mismatch, or Normalization.")
    else:
        print("❌ Keys MISMATCH!")
        print(f"   File has: '{first_file_key}'")
        print(f"   Code needs: '{first_model_key}'")
        print("   -> FIX: You MUST use the code fix I sent previously.")

except Exception as e:
    print(e)
