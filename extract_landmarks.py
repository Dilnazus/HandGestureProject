
import cv2
import mediapipe as mp
import csv
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

video_path = Path("data/raw_videos/videos/1CM1_4_R_#229.avi")
model_path = "models/hand_landmarker.task"

cap = cv2.VideoCapture(str(video_path))
fps = cap.get(cv2.CAP_PROP_FPS) or 30

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

Path("data/processed").mkdir(parents=True, exist_ok=True)

with open("data/processed/test_landmarks.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["frame", "hand", *[
        f"{axis}{i}" for i in range(21)
        for axis in ("x", "y", "z")
    ]])

    with vision.HandLandmarker.create_from_options(options) as detector:
        frame_no = 0

        while frame_no < 100:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = detector.detect_for_video(
                image, int(frame_no * 1000 / fps)
            )

            if result.hand_landmarks:
                for hand_no, hand in enumerate(result.hand_landmarks):
                    values = [
                        coord
                        for point in hand
                        for coord in (point.x, point.y, point.z)
                    ]
                    writer.writerow([frame_no, hand_no, *values])

            frame_no += 1

cap.release()
print("Готово! Координаты:", "data/processed/test_landmarks.csv")
