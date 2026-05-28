from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    annotated_frame = results[0].plot()

    cv2.imshow("Detection", annotated_frame)

    key = cv2.waitKey(1)

    # Press S to save screenshot
    if key == ord('s'):
        filename = f"screenshot_{count}.png"
        cv2.imwrite(filename, annotated_frame)
        print(f"Saved {filename}")
        count += 1

    # Press Q to quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()