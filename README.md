# ObjectVision

**A Custom-Trained YOLO-Based Object Detection System**

## Overview

ObjectVision is a computer vision application developed using Python, Flask, OpenCV, and a custom-trained YOLO model. It detects and classifies objects from live webcam input and uploaded images.

The application provides a web-based dashboard to visualize detection results, including bounding boxes, class labels, confidence scores, and object statistics.

## Features

- **Live Object Detection:** Detects objects in real time using a connected webcam.
- **Image-Based Detection:** Supports uploading images for object detection.
- **Bounding Box Visualization:** Highlights detected objects in the input.
- **Confidence Scores:** Displays confidence values for detected objects.
- **Detection Statistics:** Provides object counts and detection results.
- **Web Dashboard:** Provides an interface to interact with the detection system.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Flask | Backend web framework |
| YOLO26s | Object detection model |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| NumPy | Numerical computation |
| HTML | Frontend structure |
| CSS | Interface styling |
| JavaScript | Frontend functionality |

## Project Structure

```text
ObjectVision/
│
├── main.py
├── yolo_detect.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── my_model/
│   └── best.pt
│
├── templates/
│   └── index.html
│
└── static/
    ├── style.css
    └── script.js
```

## Model Information

| Parameter | Details |
|---|---|
| Model Architecture | YOLO26s |
| Training Framework | Ultralytics |
| Training Platform | Google Colab |
| Training Epochs | 60 |
| Input Image Size | 640 × 640 |
| Batch Size | 16 |
| Trained Weights | `my_model/best.pt` |

## Dataset

The custom object detection dataset consists of 5,821 images belonging to eight object classes:

1. Apple
2. Cup
3. Mobile Phone
4. Plastic Bottle
5. Fork
6. Knife
7. Spoon
8. Sports Ball

## Model Evaluation

The trained model achieved the following evaluation metrics:

| Metric | Result |
|---|---:|
| Precision | 94.1% |
| Recall | 89.0% |
| mAP@50 | 92.8% |
| mAP@50-95 | 80.5% |

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip package manager
- Webcam (for live object detection)

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

For Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Flask application:

```bash
python main.py
```

Open the following URL in your web browser:

```text
http://127.0.0.1:5000
```

## Usage

1. Launch the application.
2. Open the ObjectVision dashboard.
3. Select the live webcam detection option or image upload option.
4. View detected objects and their corresponding bounding boxes.
5. Review confidence scores and detection statistics.

## Implementation Status

| Component | Status |
|---|---|
| Custom Model Training | Completed |
| Live Webcam Detection | Implemented |
| Image Upload and Detection | Implemented |
| Web Dashboard | Implemented |
| Video Detection | Under Development |
