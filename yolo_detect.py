
import cv2
import time
from ultralytics import YOLO

# Load trained model
model = YOLO("my_model/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("Webcam detection started. Press Q to quit.")

while True:
    start_time = time.time()

    # Capture frame
    ret, frame = cap.read()

    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Run YOLO detection
    results = model.predict(
        source=frame,
        imgsz=416,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    # Draw bounding boxes and labels
    annotated_frame = results[0].plot()

    # Calculate FPS
    elapsed_time = time.time() - start_time
    fps = 1 / elapsed_time if elapsed_time > 0 else 0

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display output
    cv2.imshow("YOLO Object Detection", annotated_frame)

    # Quit on Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
