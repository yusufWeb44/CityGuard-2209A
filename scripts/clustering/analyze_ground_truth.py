import os
import pandas as pd
import numpy as np

INPUT_PATH = os.path.join("data", "tabular", "processed", "nyc_311_poc_raw.csv")
REPORT_DIR = os.path.join("reports", "clustering")
os.makedirs(REPORT_DIR, exist_ok=True)

def main():
    print("=" * 75)
    print("CITYGUARD (IP-3 PREP): PROXY GROUND-TRUTH AUDIT & DISTRIBUTION REPORT")
    print("=" * 75)

    df = pd.read_csv(INPUT_PATH)
    print(f"[INFO] Loaded tabular-only PoC dataset: {INPUT_PATH} ({len(df)} rows)")
    print(f"[INFO] Columns: {list(df.columns)}\n")

    # فصل السجلات الحقيقية (900) عن الضوضاء الاصطناعية (NOISE - 225)
    real_df = df[df["True_Incident_ID"] != "NOISE"].copy()
    noise_df = df[df["True_Incident_ID"] == "NOISE"].copy()

    print(f"--- [1/3] OVERALL DATASET COMPOSITION ---")
    print(f"Total Records               : {len(df)}")
    print(f"Real Incident Records       : {len(real_df)} (across {real_df['True_Incident_ID'].nunique()} unique proxy incidents)")
    print(f"Synthetic Noise (NOISE)     : {len(noise_df)} records\n")

    # حساب حجم كل عنقود (Incident) في البيانات الحقيقية
    cluster_sizes = (
        real_df.groupby(["Category", "True_Incident_ID"])
        .size()
        .reset_index(name="cluster_size")
    )

    print("--- [2/3] SINGLE vs. DUPLICATE INCIDENT & CLUSTER SIZE DISTRIBUTION ---")
    summary_rows = []
    for cat, grp in cluster_sizes.groupby("Category"):
        total_records = grp["cluster_size"].sum()
        total_incidents = len(grp)
        single_incidents = (grp["cluster_size"] == 1).sum()
        dup_incidents = (grp["cluster_size"] >= 2).sum()
        dup_records = grp.loc[grp["cluster_size"] >= 2, "cluster_size"].sum()
        max_size = grp["cluster_size"].max()
        mean_dup_size = grp.loc[grp["cluster_size"] >= 2, "cluster_size"].mean() if dup_incidents > 0 else 0.0

        summary_rows.append({
            "Category": cat,
            "Records": total_records,
            "Unique_Incidents": total_incidents,
            "Single_Incidents(size=1)": single_incidents,
            "Dup_Incidents(size>=2)": dup_incidents,
            "Records_in_Dup_Clusters": dup_records,
            "Max_Cluster_Size": max_size,
            "Avg_Dup_Size": round(mean_dup_size, 2)
        })

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    # توزيع أحجام العناقيد بالتفصيل (1, 2, 3, 4, 5+)
    def size_bucket(s):
        return f"{s}" if s <= 4 else "5+"

    cluster_sizes["size_bucket"] = cluster_sizes["cluster_size"].apply(size_bucket)
    dist_table = pd.crosstab(
        cluster_sizes["Category"],
        cluster_sizes["size_bucket"],
        margins=True,
        margins_name="Total"
    )
    print("\n--- CLUSTER SIZE BUCKET DISTRIBUTION (Number of Incidents) ---")
    print(dist_table.to_string())

    # حفظ التقرير الإحصائي
    summary_csv_path = os.path.join(REPORT_DIR, "gt_distribution_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    # سحب عينة للتدقيق اليدوي (Manual Audit Sample) كما طلب الدكتور
    print("\n--- [3/3] GENERATING MANUAL AUDIT SAMPLE (PROXY LABEL VERIFICATION) ---")
    dup_ids = cluster_sizes[cluster_sizes["cluster_size"] >= 2]["True_Incident_ID"]
    single_ids = cluster_sizes[cluster_sizes["cluster_size"] == 1]["True_Incident_ID"]

    sampled_dup_ids = dup_ids.sample(n=min(15, len(dup_ids)), random_state=42)
    sampled_single_ids = single_ids.sample(n=min(10, len(single_ids)), random_state=42)

    audit_df = real_df[
        real_df["True_Incident_ID"].isin(pd.concat([sampled_dup_ids, sampled_single_ids]))
    ].sort_values(["Category", "True_Incident_ID", "Created_Date"])

    audit_path = os.path.join(REPORT_DIR, "ground_truth_audit_sample.csv")
    audit_df.to_csv(audit_path, index=False)

    print(f"[SUCCESS] Saved distribution summary to : {summary_csv_path}")
    print(f"[SUCCESS] Saved manual audit sample to  : {audit_path} ({len(audit_df)} records across 25 sampled incidents)")
    print("=" * 75)

if __name__ == "__main__":
    main()
