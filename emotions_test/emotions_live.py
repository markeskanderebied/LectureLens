import cv2
import torch
from torchvision import models, transforms
from PIL import Image

# ----------------------------
# CONFIGURATION
# ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
num_classes = 7
class_names = ["angry","disgust","fear","happy","neutral","sad","surprise"]
emotion_labels = {i: cls for i, cls in enumerate(class_names)}

# Load your trained EfficientNet-B2
model = models.efficientnet_b2(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
model.load_state_dict(torch.load("H:\\Graduation Project\\jana emotions\\efficientnet_b2_fer2013_final.pth", map_location=device))
model.eval()
model.to(device)

# Test-Time Augmentation (TTA)
tta_transforms = [
    transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ]),
    transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
]

# Load OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ----------------------------
# START REAL-TIME CAMERA
# ----------------------------
cap = cv2.VideoCapture(2)  # 0 = default webcam
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Crop the face
        face_img = frame[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

        # TTA prediction
        with torch.no_grad():
            tta_logits = torch.zeros((num_classes,), device=device)
            for tform in tta_transforms:
                tta_img = tform(face_pil).unsqueeze(0).to(device)
                tta_logits += model(tta_img).squeeze(0)
            pred_class = tta_logits.argmax().item()
            pred_label = emotion_labels[pred_class]

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, pred_label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Real-Time Emotion Recognition", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
