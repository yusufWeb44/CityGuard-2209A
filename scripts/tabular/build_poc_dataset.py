import os
import numpy as np
import pandas as pd

np.random.seed(42)

CANDIDATES_PATH = "data/tabular/processed/nyc311_cleaned_candidates.csv"
MANIFEST_PATH = "manifests/image_manifest.csv"
RAW_POC_OUT = "data/tabular/processed/nyc_311_poc_raw.csv"
FINAL_POC_OUT = "data/tabular/processed/cityguard_poc_dataset.csv"

print("=" * 84)
print("CITYGUARD (IP-1.2 FINALIZATION): 1,125 PoC DATASET & 1-TO-1 IMAGE MERGE")
print("=" * 84)

df = pd.read_csv(CANDIDATES_PATH)
print(f"[INFO] Loaded {len(df)} cleaned NYC 311 candidate records.")

categories = ["Pothole", "Urban_Trash", "Water_Leakage", "Streetlight_Fault"]
sampled_parts = []

for cat in categories:
    cat_df = df[df["category"] == cat].copy()
    cluster_sizes = cat_df["True_Incident_ID"].value_counts()
    dup_ids = cluster_sizes[cluster_sizes >= 2].index.tolist()
    
    selected_rows = []
    used_indices = set()
    total_cluster_rows = 0
    
    for inc_id in dup_ids:
        cluster_rows = cat_df[cat_df["True_Incident_ID"] == inc_id]
        if total_cluster_rows + len(cluster_rows) <= 135:
            selected_rows.append(cluster_rows)
            used_indices.update(cluster_rows.index)
            total_cluster_rows += len(cluster_rows)
            
    current_selected = pd.concat(selected_rows) if selected_rows else pd.DataFrame(columns=cat_df.columns)
    needed = 225 - len(current_selected)
    
    remaining_pool = cat_df.drop(index=list(used_indices))
    filler = remaining_pool.sample(n=needed, random_state=42)
    
    final_cat = pd.concat([current_selected, filler], ignore_index=True)
    sampled_parts.append(final_cat)

real_900 = pd.concat(sampled_parts, ignore_index=True)
real_900["Complaint_ID"] = real_900["unique_key"].astype(str)
real_900["Category"] = real_900["category"]
real_900["Latitude"] = real_900["latitude"]
real_900["Longitude"] = real_900["longitude"]
real_900["Created_Date"] = real_900["created_date"]

noise_lats = np.random.uniform(40.55, 40.90, size=225)
noise_lons = np.random.uniform(-74.15, -73.75, size=225)
base_ts = pd.Timestamp("2023-01-01T00:00:00")
noise_dates = [(base_ts + pd.Timedelta(seconds=int(s))).strftime("%Y-%m-%dT%H:%M:%S.000")
               for s in np.random.uniform(0, 63072000, size=225)]

noise_225 = pd.DataFrame({
    "Complaint_ID": [f"NOISE_{i:04d}" for i in range(1, 226)],
    "Category": "Spam_Irrelevant",
    "Latitude": np.round(noise_lats, 6),
    "Longitude": np.round(noise_lons, 6),
    "Created_Date": noise_dates,
    "True_Incident_ID": "NOISE"
})

allowed_cols = ["Complaint_ID", "Category", "Latitude", "Longitude", "Created_Date", "True_Incident_ID"]
poc_1125 = pd.concat([real_900[allowed_cols], noise_225[allowed_cols]], ignore_index=True)
poc_1125.to_csv(RAW_POC_OUT, index=False)
print(f"[INFO] Created leak-free tabular PoC set ({len(poc_1125)} rows) -> {RAW_POC_OUT}")

if os.path.exists(MANIFEST_PATH):
    manifest = pd.read_csv(MANIFEST_PATH)
    test_imgs = manifest[manifest["split"] == "test"].copy()
    
    label_map = {
        "Pothole": "Pothole",
        "Urban_Trash": "Urban_Trash",
        "Water_Leakage": "Water_Leakage",
        "Streetlight_Fault": "Streetlight_Fault",
        "Spam_Irrelevant": "Spam_Irrelevant"
    }
    test_imgs["Category"] = test_imgs["class_label"].map(label_map).fillna(test_imgs["class_label"])
    
    merged_parts = []
    for cat in ["Pothole", "Urban_Trash", "Water_Leakage", "Streetlight_Fault", "Spam_Irrelevant"]:
        t_sub = poc_1125[poc_1125["Category"] == cat].reset_index(drop=True)
        i_sub = test_imgs[test_imgs["Category"] == cat].reset_index(drop=True)
        
        assert len(t_sub) == len(i_sub) == 225, f"Count mismatch for {cat}: {len(t_sub)} vs {len(i_sub)}"
        t_sub["image_id"] = i_sub["image_id"] if "image_id" in i_sub.columns else [f"{cat}_{idx:03d}" for idx in range(225)]
        t_sub["file_path"] = i_sub["file_path"] if "file_path" in i_sub.columns else i_sub.iloc[:, 0]
        merged_parts.append(t_sub)
        
    final_cityguard = pd.concat(merged_parts, ignore_index=True)
    final_cityguard = final_cityguard.sample(frac=1.0, random_state=42).reset_index(drop=True)
    final_cityguard.to_csv(FINAL_POC_OUT, index=False)
    
    print("\n--- FINAL CITYGUARD POC DATASET SUMMARY (1-TO-1 MULTIMODAL MERGE) ---")
    summary = final_cityguard.groupby("Category").agg(
        Total_Records=("Complaint_ID", "count"),
        Unique_Ground_Truth=("True_Incident_ID", "nunique"),
        Sample_Image=("file_path", "first")
    ).reset_index()
    print(summary.to_string(index=False))
    print(f"\n[SUCCESS] IP-1.2 100% COMPLETED! Saved final dataset to: {FINAL_POC_OUT}")
else:
    print(f"[WARNING] {MANIFEST_PATH} not found! Check manifests folder.")
print("=" * 84)
