
from flask import Flask, render_template, request, jsonify, Response, send_from_directory
from ultralytics import YOLO
import cv2
import numpy as np
import threading
import time
import os

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Load custom-trained model once
model = YOLO("my_model/best.pt")

CONFIDENCE = 0.25
IMAGE_SIZE = 320

# Webcam configuration
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Browser streaming target
STREAM_INTERVAL = 1 / 20
JPEG_QUALITY = 65

camera = None
camera_active = False

capture_thread = None
inference_thread = None

camera_lock = threading.Lock()
model_lock = threading.Lock()
frame_lock = threading.Lock()

latest_frame = None
latest_detections = []
frame_sequence = 0

latest_stats = {
    "count": 0,
    "confidence": 0,
    "fps": 0,
    "detections": []
}


# -----------------------------------
# YOLO PREDICTION
# -----------------------------------

def predict_frame(frame):
    with model_lock:
        results = model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

    result = results[0]
    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append({
            "class_id": class_id,
            "label": model.names[class_id],
            "confidence": round(confidence, 3),
            "box": box.xyxy[0].tolist()
        })

    return result, detections


def run_detection(frame):
    result, detections = predict_frame(frame)
    return result.plot(), detections


def calculate_stats(detections, fps):
    confidences = [d["confidence"] for d in detections]

    return {
        "count": len(detections),
        "confidence": round(
            sum(confidences) / len(confidences) * 100, 1
        ) if confidences else 0,
        "fps": round(fps, 1),
        "detections": detections
    }


# -----------------------------------
# THREAD 1: CAMERA CAPTURE
# -----------------------------------

def capture_camera_frames():
    global latest_frame, frame_sequence, camera_active

    while camera_active:
        if camera is None:
            break

        success, frame = camera.read()

        if not success:
            time.sleep(0.01)
            continue

        with frame_lock:
            latest_frame = frame
            frame_sequence += 1


# -----------------------------------
# THREAD 2: YOLO INFERENCE
# -----------------------------------

def inference_worker():
    global latest_detections, latest_stats, camera_active

    last_processed_sequence = -1

    while camera_active:

        with frame_lock:
            if latest_frame is None:
                frame = None
                current_sequence = -1
            else:
                frame = latest_frame.copy()
                current_sequence = frame_sequence

        if frame is None:
            time.sleep(0.01)
            continue

        # Do not process the same frame repeatedly
        if current_sequence == last_processed_sequence:
            time.sleep(0.005)
            continue

        last_processed_sequence = current_sequence

        try:
            start_time = time.perf_counter()

            _, detections = predict_frame(frame)

            elapsed = time.perf_counter() - start_time
            print(f"Inference time: {elapsed * 1000:.0f} ms")
            inference_fps = 1 / max(elapsed, 0.001)

            latest_detections = detections
            latest_stats = calculate_stats(
                detections, inference_fps
            )

        except Exception as error:
            print("Inference error:", error)
            time.sleep(0.05)


# -----------------------------------
# DRAW DETECTIONS
# -----------------------------------

def draw_detections(frame, detections):

    for detection in detections:

        xmin, ymin, xmax, ymax = map(
            int, detection["box"]
        )

        label = detection["label"]
        confidence = detection["confidence"]

        color = (80, 200, 120)

        cv2.rectangle(
            frame,
            (xmin, ymin),
            (xmax, ymax),
            color,
            2
        )

        text = f"{label}: {confidence * 100:.1f}%"

        cv2.putText(
            frame,
            text,
            (xmin, max(ymin - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return frame


# -----------------------------------
# HOME
# -----------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------
# IMAGE DETECTION
# -----------------------------------

@app.route("/detect", methods=["POST"])
def detect():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = request.files["image"]

    try:
        image_bytes = np.frombuffer(
            image.read(), np.uint8
        )

        frame = cv2.imdecode(
            image_bytes, cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        _, detections = run_detection(frame)

        return jsonify({
            "success": True,
            "count": len(detections),
            "detections": detections
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


# -----------------------------------
# START CAMERA
# -----------------------------------

@app.route("/start-camera", methods=["POST"])
def start_camera():

    global camera, camera_active
    global capture_thread, inference_thread
    global latest_frame, latest_detections
    global frame_sequence, latest_stats

    with camera_lock:

        if camera_active and camera is not None:
            if camera.isOpened():
                return jsonify({"success": True})

        if camera is not None:
            camera.release()
            camera = None

        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not camera.isOpened():
            camera.release()
            camera = None

            return jsonify({
                "error": "Cannot access webcam"
            }), 500

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH
        )
        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT
        )

        with frame_lock:
            latest_frame = None
            latest_detections = []
            frame_sequence = 0

        latest_stats = {
            "count": 0,
            "confidence": 0,
            "fps": 0,
            "detections": []
        }

        camera_active = True

        capture_thread = threading.Thread(
            target=capture_camera_frames,
            daemon=True
        )

        inference_thread = threading.Thread(
            target=inference_worker,
            daemon=True
        )

        capture_thread.start()
        inference_thread.start()

    return jsonify({"success": True})


# -----------------------------------
# THREAD 3: BROWSER VIDEO STREAM
# -----------------------------------

def generate_frames():

    while camera_active:

        start_time = time.perf_counter()

        with frame_lock:
            if latest_frame is None:
                frame = None
            else:
                frame = latest_frame.copy()

        if frame is None:
            time.sleep(0.01)
            continue

        detections = list(latest_detections)
        stats = dict(latest_stats)

        annotated = draw_detections(
            frame, detections
        )

        cv2.putText(
            annotated,
            f"Inference FPS: {stats['fps']:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        success, buffer = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        if success:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

        elapsed = time.perf_counter() - start_time
        sleep_time = STREAM_INTERVAL - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)


@app.route("/video-feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# -----------------------------------
# CAMERA STATISTICS
# -----------------------------------

@app.route("/camera-stats")
def camera_stats():

    return jsonify(dict(latest_stats))


# -----------------------------------
# STOP CAMERA
# -----------------------------------

@app.route("/stop-camera", methods=["POST"])
def stop_camera():

    global camera, camera_active
    global capture_thread, inference_thread
    global latest_frame, latest_detections

    camera_active = False

    # Allow capture and inference threads to finish
    if capture_thread is not None:
        capture_thread.join(timeout=1.5)

    if inference_thread is not None:
        inference_thread.join(timeout=1.5)

    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None

    with frame_lock:
        latest_frame = None
        latest_detections = []

    capture_thread = None
    inference_thread = None

    return jsonify({"success": True})


# -----------------------------------
# VIDEO DETECTION
# -----------------------------------

@app.route("/detect-video", methods=["POST"])
def detect_video():

    if "video" not in request.files:
        return jsonify({"error": "No video uploaded"}), 400

    video = request.files["video"]

    if not video.filename:
        return jsonify({"error": "No file selected"}), 400

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        f"video_{time.time_ns()}.mp4"
    )

    try:
        video.save(filepath)

        cap = cv2.VideoCapture(filepath)

        if not cap.isOpened():
            return jsonify({"error": "Cannot open video"}), 400

        fps_original = cap.get(cv2.CAP_PROP_FPS)

        if not fps_original or fps_original <= 0:
            fps_original = 25

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_path = filepath.rsplit(".", 1)[0] + "_detected.mp4"

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_original,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            return jsonify({
                "error": "Cannot create output video"
            }), 500

        frame_count = 0
        total_detections = 0
        all_classes = {}

        start_time = time.time()

        while True:

            success, frame = cap.read()

            if not success:
                break

            annotated, detections = run_detection(frame)

            writer.write(annotated)

            frame_count += 1
            total_detections += len(detections)

            for detection in detections:
                label = detection["label"]

                all_classes[label] = (
                    all_classes.get(label, 0) + 1
                )

        cap.release()
        writer.release()

        processing_time = time.time() - start_time

        processing_fps = (
            frame_count / max(processing_time, 0.001)
        )

        return jsonify({
            "success": True,
            "output": "/" + output_path.replace("\\", "/"),
            "total_frames": frame_count,
            "total_detections": total_detections,
            "processing_fps": round(processing_fps, 2),
            "objects": all_classes
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


# -----------------------------------
# SERVE UPLOADED VIDEOS
# -----------------------------------

@app.route("/uploads/<path:filename>")
def uploaded_video(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# -----------------------------------
# RUN FLASK
# -----------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
