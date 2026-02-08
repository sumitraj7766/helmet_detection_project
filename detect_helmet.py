import cv2
import torch
import numpy as np

# Load YOLOv5 model
model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path='yolov5/yolov5s.pt',
    force_reload=False
)

# Classes (YOLO default)
# person = 0
# helmet = custom (assumed trained or pretrained helmet model)

####################################
# CHANGE MODE HERE 👇
####################################
MODE = "video"   # options: video | image | webcam
####################################

VIDEO_PATH = "videos/test.mp4"
IMAGE_PATH = "images/test.jpg"

# Webcam / Video
if MODE in ["video", "webcam"]:
    cap = cv2.VideoCapture(0 if MODE == "webcam" else VIDEO_PATH)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        detections = results.xyxy[0]

        persons = []
        helmets = []

        for *box, conf, cls in detections:
            x1, y1, x2, y2 = map(int, box)
            label = int(cls)

            if label == 0:  # person
                persons.append((x1, y1, x2, y2))
            else:
                helmets.append((x1, y1, x2, y2))

        # Draw persons
        for (px1, py1, px2, py2) in persons:
            helmet_found = False

            for (hx1, hy1, hx2, hy2) in helmets:
                if hx1 > px1 and hx2 < px2 and hy1 > py1 and hy2 < py2:
                    helmet_found = True
                    break

            if helmet_found:
                color = (0, 255, 0)
                text = "Helmet"
            else:
                color = (0, 0, 255)
                text = "NO HELMET"

            cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
            cv2.putText(frame, text, (px1, py1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Helmet Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# Image Mode
if MODE == "image":
    img = cv2.imread(IMAGE_PATH)
    results = model(img)
    img = results.render()[0]

    cv2.imshow("Helmet Detection - Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
