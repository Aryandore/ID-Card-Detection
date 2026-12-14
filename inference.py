import cv2
import torch
from ultralytics import YOLO

# Project settings
MODEL_PATH = "runs/yolo26n_obb_augmented/weights/best.pt"

# Phone IP Webcam settings
PHONE_IP = "192.168.0.182"  # Replace with your phone's IP
PORT = 8080
STREAM_URL = f"http://{PHONE_IP}:{PORT}/video"

# Camera resolution
CAM_WIDTH = 640
CAM_HEIGHT = 480

# Detection settings
CONFIDENCE = 0.25
IMG_SIZE = 640

DEVICE = 0 if torch.cuda.is_available() else "cpu"

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("Error: Cannot connect to IP Webcam.")
    print("Check your phone IP, Wi-Fi connection, and server status.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to receive camera frame.")
        break

    frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))

    results = model.predict(
        source=frame,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        device=DEVICE,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO26n-OBB - ID Card Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()