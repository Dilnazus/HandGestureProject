
import csv
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict

# Настройки
SEQUENCE_LENGTH = 30
STRIDE = 15

FEATURES = []
for i in range(21):
    FEATURES.extend([f"x{i}", f"y{i}", f"z{i}"])

OUTPUT_DIR = Path("data/processed")

# Чтение аннотаций
def read_annotations(file_path):
    videos = defaultdict(list)

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 6 or row[0].lower() == "video":
                continue

            videos[row[0]].append({
                "start": int(row[3]),
                "end": int(row[4]),
                "label": row[1]
            })

    return videos


# Подготовка одной последовательности
def resample_sequence(values):
    old_positions = np.linspace(0, 1, len(values))
    new_positions = np.linspace(0, 1, SEQUENCE_LENGTH)

    result = np.zeros(
        (SEQUENCE_LENGTH, values.shape[1]),
        dtype=np.float32
    )

    for column in range(values.shape[1]):
        result[:, column] = np.interp(
            new_positions,
            old_positions,
            values[:, column]
        )

    return result


# Формирование последовательностей одного сегмента
def make_sequences(segment_data, label, X, y):
    if segment_data.empty:
        return

    # Выбираем руку с наибольшим количеством кадров
    hand_counts = segment_data["hand"].value_counts()

    if hand_counts.empty:
        return

    selected_hand = hand_counts.index[0]

    hand_data = segment_data[
        segment_data["hand"] == selected_hand
    ].sort_values("frame")

    hand_data = hand_data.drop_duplicates(
        subset=["frame"],
        keep="first"
    )

    frames = hand_data["frame"].to_numpy()
    coordinates = hand_data[FEATURES].to_numpy(
        dtype=np.float32
    )

    if len(frames) == 0:
        return

    # Разделяем данные при пропусках кадров
    split_positions = np.where(np.diff(frames) != 1)[0] + 1

    frame_groups = np.split(
        np.arange(len(frames)),
        split_positions
    )

    for indices in frame_groups:
        values = coordinates[indices]

        if len(values) == 0:
            continue

        # Короткий сегмент растягиваем до 30 кадров
        if len(values) < SEQUENCE_LENGTH:
            sequence = resample_sequence(values)

            X.append(sequence)
            y.append(label)

        else:
            # Длинный сегмент делим на окна
            starts = list(
                range(
                    0,
                    len(values) - SEQUENCE_LENGTH + 1,
                    STRIDE
                )
            )

            last_start = len(values) - SEQUENCE_LENGTH

            if last_start not in starts:
                starts.append(last_start)

            for start in starts:
                sequence = values[
                    start:start + SEQUENCE_LENGTH
                ]

                X.append(sequence)
                y.append(label)


# Обработка одного набора данных
def prepare_dataset(csv_file, annotation_file, output_file):
    print("\nЗагрузка:", csv_file)

    data = pd.read_csv(
        csv_file,
        usecols=["video", "frame", "hand", "label"] + FEATURES
    )

    print("Количество строк:", len(data))

    annotations = read_annotations(annotation_file)

    video_groups = {
        name: group
        for name, group in data.groupby("video", sort=False)
    }

    X = []
    y = []

    missing_segments = 0

    for video_name, segments in annotations.items():
        video_data = video_groups.get(video_name)

        if video_data is None:
            missing_segments += len(segments)
            continue

        for segment in segments:
            segment_data = video_data[
                (video_data["frame"] >= segment["start"]) &
                (video_data["frame"] <= segment["end"]) &
                (video_data["label"] == segment["label"])
            ]

            if segment_data.empty:
                missing_segments += 1
                continue

            make_sequences(
                segment_data,
                segment["label"],
                X,
                y
            )

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    np.savez_compressed(
        output_file,
        X=X,
        y=y
    )

    print("\nРезультат:", output_file)
    print("Последовательностей:", len(X))
    print("Размер X:", X.shape)
    print("Пропущенных сегментов:", missing_segments)

    print("\nКоличество последовательностей по классам:")

    for label in sorted(set(y)):
        print(label, ":", np.sum(y == label))


# Запуск
if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prepare_dataset(
        "data/processed/train_landmarks_full.csv",
        "ipn_hand/Annot_TrainList.txt",
        OUTPUT_DIR / "sequences_v3_train.npz"
    )

    prepare_dataset(
        "data/processed/test_landmarks_full.csv",
        "ipn_hand/Annot_TestList.txt",
        OUTPUT_DIR / "sequences_v3_test.npz"
    )

    print("\nПодготовка V3 завершена!")
