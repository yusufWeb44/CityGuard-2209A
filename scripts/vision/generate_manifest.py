import csv
from pathlib import Path
from PIL import Image
import imagehash

PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = Path("manifests/image_manifest.csv")

SPLITS = ["train", "val", "test"]
CLASSES = [
    "Pothole",
    "Urban_Trash",
    "Water_Leakage",
    "Streetlight_Fault",
    "Spam_Irrelevant"
]

rows = []

for split in SPLITS:
    for cls in CLASSES:
        folder = PROCESSED_DIR / split / cls
        if not folder.exists():
            continue
        files = sorted(folder.glob("*.jpg"))
        # إعادة تسمية مؤقتة لتجنب تعارض الأسماء أثناء الترتيب
        temp_files = []
        for idx, f in enumerate(files, start=1):
            tmp = folder / f"__tmp_{idx:05d}.jpg"
            f.rename(tmp)
            temp_files.append(tmp)

        for idx, tmp in enumerate(temp_files, start=1):
            final_name = f"{cls}_{split}_{idx:04d}.jpg"
            final_path = folder / final_name
            tmp.rename(final_path)

            with Image.open(final_path) as img:
                ph = str(imagehash.phash(img))
                w, h = img.size
                mode = img.mode

            rel_path = f"data/processed/{split}/{cls}/{final_name}"
            rows.append({
                "image_id": f"{cls}_{split}_{idx:04d}",
                "split": split,
                "class_label": cls,
                "file_path": rel_path,
                "resolution": f"{w}x{h}",
                "color_mode": mode,
                "phash": ph
            })

with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["image_id", "split", "class_label", "file_path", "resolution", "color_mode", "phash"]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"DONE! Generated {MANIFEST_PATH} with {len(rows)} clean records.")