import csv
import os
import random

random.seed(42)

RAW_POC_IN = "data/tabular/processed/nyc_311_poc_raw.csv"
MANIFEST_PATH = "manifests/image_manifest.csv"
FINAL_POC_OUT = "data/tabular/processed/cityguard_poc_dataset.csv"

print("=" * 84)
print("CITYGUARD (IP-1.2 FINALIZATION): 1,125 PoC DATASET & 1-TO-1 IMAGE MERGE")
print("=" * 84)

if not os.path.exists(RAW_POC_IN):
    raise FileNotFoundError(f"Missing {RAW_POC_IN}")
if not os.path.exists(MANIFEST_PATH):
    raise FileNotFoundError(f"Missing {MANIFEST_PATH}")

with open(RAW_POC_IN, "r", encoding="utf-8-sig") as f:
    tabular_rows = list(csv.DictReader(f))

with open(MANIFEST_PATH, "r", encoding="utf-8-sig") as f:
    manifest_rows = [r for r in csv.DictReader(f) if r.get("split") == "test"]

print(f"[INFO] Loaded {len(tabular_rows)} tabular PoC rows and {len(manifest_rows)} test images.")

categories = ["Pothole", "Urban_Trash", "Water_Leakage", "Streetlight_Fault", "Spam_Irrelevant"]
merged_rows = []

print("\n--- FINAL CITYGUARD POC DATASET SUMMARY (1-TO-1 MULTIMODAL MERGE) ---")
print(f"{'Category':<20} | {'Total_Records':<14} | {'Unique_Incidents':<17} | {'Sample_Image'}")
print("-" * 84)

for cat in categories:
    t_sub = [r for r in tabular_rows if r["Category"] == cat]
    i_sub = [r for r in manifest_rows if r["class_label"] == cat]
    i_sub.sort(key=lambda x: x["image_id"])

    assert len(t_sub) == len(i_sub) == 225, f"Count mismatch for {cat}: {len(t_sub)} vs {len(i_sub)}"

    for t_row, i_row in zip(t_sub, i_sub):
        combined = dict(t_row)
        combined["image_id"] = i_row["image_id"]
        combined["file_path"] = i_row["file_path"]
        merged_rows.append(combined)

    unique_gt = len({r["True_Incident_ID"] for r in t_sub})
    sample_img = i_sub[0]["file_path"]
    print(f"{cat:<20} | {len(t_sub):<14} | {unique_gt:<17} | {sample_img}")

# خلط عشوائي مطابق لـ sample(frac=1.0, random_state=42)
random.shuffle(merged_rows)

fieldnames = [
    "Complaint_ID",
    "Category",
    "Latitude",
    "Longitude",
    "Created_Date",
    "True_Incident_ID",
    "image_id",
    "file_path",
]

with open(FINAL_POC_OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(merged_rows)

print("-" * 84)
print(f"[SUCCESS] IP-1.2 100% COMPLETED! Saved {len(merged_rows)} records to: {FINAL_POC_OUT}")
print("=" * 84)