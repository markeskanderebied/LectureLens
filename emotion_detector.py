import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np

class EmotionDetector:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.class_names = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
        print(f"🎭 Initializing Emotion Detector on {self.device}...")

        # 1. Define Model Architecture
        self.model = models.efficientnet_b2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, len(self.class_names))

        # 2. Load Weights
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            self.model.to(self.device)
            self.model.eval()
            print("✅ Emotion Model Loaded Successfully.")
        except Exception as e:
            print(f"❌ Error loading emotion model: {e}")
            self.model = None

        # 3. Preprocessing
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def detect_batch(self, full_frame, boxes):
        """
        OPTIMIZED: Processes multiple faces at once (Batch Inference).
        Returns a list of (label, score) for each box.
        """
        if self.model is None or len(boxes) == 0:
            return [("Neutral", 0.0)] * len(boxes)

        batch_tensors = []
        valid_indices = []
        
        h, w, c = full_frame.shape

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            face_img = full_frame[y1:y2, x1:x2]
            
            if face_img.size != 0:
                face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
                batch_tensors.append(self.transform(face_pil))
                valid_indices.append(i)

        if not batch_tensors:
            return [("Neutral", 0.0)] * len(boxes)

        # Stack into one big tensor (Batch Size, 3, 224, 224)
        input_batch = torch.stack(batch_tensors).to(self.device)

        results = [("Neutral", 0.0)] * len(boxes)

        with torch.no_grad():
            outputs = self.model(input_batch)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidences, predicted_idxs = torch.max(probs, 1)

        # Map back to original indices
        for idx, conf, pred_idx in zip(valid_indices, confidences, predicted_idxs):
            label = self.class_names[pred_idx.item()]
            results[idx] = (label, conf.item())

        return results