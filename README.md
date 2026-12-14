# ID Card Detection using YOLO26n-OBB

A real-time ID card detection system built using **YOLO26n-OBB** and **OpenCV**. The project uses an Android phone as an IP Webcam camera to capture video and perform real-time object detection.

## Features

- Real-time ID card detection
- YOLO26n-OBB object detection
- Android phone camera integration using IP Webcam
- Adjustable camera resolution
- GPU acceleration with CUDA (if available)

## Classes

| Class ID | Class Name |
|---|---|
| 0 | id |
| 1 | not_id |

## Technologies Used

- Python
- YOLO26n-OBB
- Ultralytics
- OpenCV
- PyTorch

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd ID_Card_Detection
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Camera Setup

1. Install **IP Webcam** on your Android phone.
2. Connect your phone and computer to the same Wi-Fi network.
3. Open the app and start the server.
4. Copy the IP address displayed by the app.
5. Update the phone IP address in `ip_camera_detection.py`.

## Model Setup

Place your trained model (`best.pt`) in the appropriate model directory and update the model path in the detection script.

## Run the Project

```bash
python ip_camera_detection.py
```

Press **Q** to close the camera window.

## Project Structure

```text
ID_Card_Detection/
│
├── dataset/
├── models/
├── runs/
├── scripts/
├── ip_camera_detection.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Note

- The trained model and dataset may need to be downloaded separately.
- Camera resolution and confidence threshold can be adjusted in the Python script.
- A CUDA-compatible GPU is recommended for faster inference.

## Author

Developed as an object detection project using YOLO26n-OBB.