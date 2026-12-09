
import csv
from pathlib import Path

video_dir = Path("data/raw_videos/videos")
annotation_file = Path("ipn_hand/Annot_List.txt")

videos = {p.stem for p in video_dir.glob("*.avi")}

with open(annotation_file, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

annotated = {row["video"] for row in rows}
missing = annotated - videos

print("Видео найдено:", len(videos))
print("Отрезков в разметке:", len(rows))
print("Разных видео в разметке:", len(annotated))
print("Видео без файла:", len(missing))

if missing:
    print("Примеры отсутствующих:", list(missing)[:5])
else:
    print("Все видео из разметки найдены!")

print("Классы жестов:", sorted({r["label"] for r in rows}))
