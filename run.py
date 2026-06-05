
import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train3/weights/best.pt")

cap = cv2.VideoCapture("video.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break 

    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Video Detection", annotated_frame)

cap.release()
cv2.destroyAllWindows()

