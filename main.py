from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    # Read frame
    ret, frame = cap.read()

    if not ret:
        break

    # Run object detection
    results = model(frame)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show webcam
    cv2.imshow("YOLOv8 Real-Time Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Close everything
cap.release()
cv2.destroyAllWindows()