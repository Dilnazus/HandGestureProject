
import csv
from collections import defaultdict
from pathlib import Path

files = [
    Path("ipn_hand/Annot_TrainList.txt"),
    Path("ipn_hand/Annot_TestList.txt")
]

overlaps = []
adjacent_same = []

for file_path in files:
    videos = defaultdict(list)

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.reader(file)

        for row in reader:
            if len(row) < 6 or row[0].lower() == "video":
                continue

            video = row[0]
            label = row[1]
            start = int(row[3])
            end = int(row[4])

            videos[video].append((start, end, label))

    for video, segments in videos.items():
        segments.sort(key=lambda x: x[0])

        for i in range(1, len(segments)):
            prev = segments[i - 1]
            curr = segments[i]

            if curr[0] <= prev[1]:
                overlaps.append((video, prev, curr))

            if curr[0] == prev[1] + 1 and curr[2] == prev[2]:
                adjacent_same.append((video, prev, curr))

print("Перекрытия сегментов:", len(overlaps))
print("Соседние сегменты с одинаковым классом:", len(adjacent_same))

print("\nПримеры соседних одинаковых сегментов:")
for item in adjacent_same[:10]:
    print(item)
