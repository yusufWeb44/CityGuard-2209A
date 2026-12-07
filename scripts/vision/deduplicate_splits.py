from pathlib import Path
from PIL import Image
import imagehash

BASE_DIR = Path("data/processed")
SPLITS = ["test", "val", "train"]  # الأولوية لحماية test ثم val ثم train
CATEGORIES = ["Pothole", "Urban_Trash", "Water_Leakage", "Streetlight_Fault", "Spam_Irrelevant"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HASH_THRESHOLD = 4  # العتبة الصارمة الموثقة (Hamming Distance <= 4)

def get_phash(img_path):
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        return imagehash.phash(img)

def clean_all_splits():
    # قائمة موحدة لكل البصمات المقبولة لمنع التكرار والتسرب بين المجموعات والفئات معاً
    all_accepted_hashes = []
    
    stats = {split: {cat: {"kept": 0, "removed": 0} for cat in CATEGORIES} for split in SPLITS}

    print("=========================================================================")
    print("CITYGUARD STRICT GLOBAL pHASH DEDUPLICATION (INTRA / CROSS-SPLIT / CLASS)")
    print("=========================================================================\n")

    for split in SPLITS:
        print(f"--- Scanning [{split.upper()}] ---")
        for cat in CATEGORIES:
            folder = BASE_DIR / split / cat
            if not folder.exists():
                continue
            
            files = sorted([
                f for f in folder.iterdir() 
                if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
            ])
            
            for file_path in files:
                try:
                    current_hash = get_phash(file_path)
                    is_duplicate = False
                    
                    for existing_hash, existing_split, existing_cat, existing_name in all_accepted_hashes:
                        if (current_hash - existing_hash) <= HASH_THRESHOLD:
                            is_duplicate = True
                            break
                    
                    if is_duplicate:
                        file_path.unlink()
                        stats[split][cat]["removed"] += 1
                    else:
                        all_accepted_hashes.append((current_hash, split, cat, file_path.name))
                        stats[split][cat]["kept"] += 1
                        
                except Exception as e:
                    print(f"[ERROR] Corrupted file removed: {file_path} ({e})")
                    file_path.unlink()
                    stats[split][cat]["removed"] += 1

            print(f"  {cat:<20} -> Kept: {stats[split][cat]['kept']:<5} | Removed (Dups/Leaks): {stats[split][cat]['removed']}")
        print()

    print("=========================================================================")
    print("FINAL CLEAN COUNTS SUMMARY (100% UNIQUE & LEAK-FREE ACROSS ENTIRE DATASET):")
    print("=========================================================================")
    for cat in CATEGORIES:
        t_k = stats["train"][cat]["kept"]
        v_k = stats["val"][cat]["kept"]
        ts_k = stats["test"][cat]["kept"]
        print(f"{cat:<20} | Train: {t_k:<5} | Val: {v_k:<5} | Test: {ts_k:<5} | Total: {t_k+v_k+ts_k}")

if __name__ == "__main__":
    clean_all_splits()