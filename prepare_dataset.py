
import cv2
import csv
import mediapipe as mp

from pathlib import Path
from collections import defaultdict
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Пути к папкам
VIDEO_DIR = Path("data/raw_videos/videos")
ANNOTATION_DIR = Path("ipn_hand")
MODEL_PATH = Path("models/hand_landmarker.task")
OUTPUT_DIR = Path("data/processed")

# Новые файлы, чтобы сохранить старые результаты
TRAIN_OUTPUT = OUTPUT_DIR / "train_landmarks_full.csv"
TEST_OUTPUT = OUTPUT_DIR / "test_landmarks_full.csv"

columns = ["video", "frame", "hand", "label"]

for i in range(21):
    columns.extend([f"x{i}", f"y{i}", f"z{i}"])

timestamp_ms = 0


def read_annotations(file_path):
    videos = defaultdict(list)

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 6 or row[0].lower() == "video":
                continue

            video_name = row[0]
            label = row[1]
            start_frame = int(row[3])
            end_frame = int(row[4])

            videos[video_name].append(
                (start_frame, end_frame, label)
            )

    return videos


def process_dataset(annotation_file, output_file, landmarker):
    global timestamp_ms

    annotations = read_annotations(annotation_file)

    total_rows = 0
    processed_videos = 0
    missing_videos = 0

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)

        for video_name, segments in annotations.items():

            video_path = VIDEO_DIR / f"{video_name}.avi"

            if not video_path.exists():
                print("Видео не найдено:", video_name)
                missing_videos += 1
                continue

            frame_labels = {}

            for start, end, label in segments:
                for frame in range(start, end + 1):
                    frame_labels[frame] = label

            if not frame_labels:
                continue

            cap = cv2.VideoCapture(str(video_path))

            if not cap.isOpened():
                print("Не удалось открыть:", video_name)
                missing_videos += 1
                continue

            frame_number = 0
            max_frame = max(frame_labels)

            while frame_number < max_frame:
                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                if frame_number not in frame_labels:
                    continue

                label = frame_labels[frame_number]

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms += 33

                result = landmarker.detect_for_video(
                    mp_image, timestamp_ms
                )

                if result.hand_landmarks:
                    for hand_index, hand in enumerate(
                        result.hand_landmarks
                    ):

                        coordinates = []

                        for point in hand:
                            coordinates.extend([
                                point.x,
                                point.y,
                                point.z
                            ])

                        writer.writerow([
                            video_name,
                            frame_number,
                            hand_index,
                            label,
                            *coordinates
                        ])

                        total_rows += 1

            cap.release()
            processed_videos += 1

            print(
                f"Обработано видео: {video_name} | "
                f"Строк: {total_rows}"
            )

    print("\nРезультат:", output_file)
    print("Обработано видео:", processed_videos)
    print("Пропущено видео:", missing_videos)
    print("Сохранено строк:", total_rows)


base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with vision.HandLandmarker.create_from_options(options) as landmarker:

    print("\n========== TRAIN ==========\n")

    process_dataset(
        ANNOTATION_DIR / "Annot_TrainList.txt",
        TRAIN_OUTPUT,
        landmarker
    )

    print("\n========== TEST ==========\n")

    process_dataset(
        ANNOTATION_DIR / "Annot_TestList.txt",
        TEST_OUTPUT,
        landmarker
    )

print("\nВся обработка завершена!")
