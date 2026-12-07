from pathlib import Path
from PIL import Image

PROCESSED_DIR = Path("data/processed")
TARGET_SIZE = (224, 224)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

processed_count = 0

for img_path in sorted(PROCESSED_DIR.rglob("*")):
    if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
        continue
    try:
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            resized = rgb_img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            out_path = img_path.with_suffix(".jpg")
            resized.save(out_path, "JPEG", quality=95)
            if out_path != img_path:
                img_path.unlink()
            processed_count += 1
            if processed_count % 1000 == 0:
                print(f"Normalized {processed_count} images to 224x224 RGB...")
    except Exception as e:
        print(f"Error processing {img_path}: {e}")

print(f"DONE! Total normalized images (224x224 RGB): {processed_count}")