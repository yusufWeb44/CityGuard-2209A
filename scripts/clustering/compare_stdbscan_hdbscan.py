import os
import warnings
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from st_dbscan_prototype import (
    split_tuning_test_by_incident,
    baseline_threshold_cluster,
    st_dbscan_cluster,
    evaluate_pairwise_metrics,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

POC_PATH = os.path.join("data", "tabular", "processed", "cityguard_poc_dataset.csv")
REPORT_DIR = os.path.join("reports", "clustering")
os.makedirs(REPORT_DIR, exist_ok=True)


def hdbscan_spatiotemporal_cluster(
    df,
    eps_space_m=50.0,
    eps_time_h=24.0,
    min_cluster_size=2,
    min_samples=2,
    category_col="Category",
):
    """
    HDBSCAN للتجميع المكاني-الزماني:
    1. عزل تام حسب الفئة (Category / verified_category).
    2. توحيد المقياسين المكاني والزماني عبر مصفوفة مسافة مشتركة:
       d_combined(i, j) = max(d_space_m / eps_space_m, d_time_h / eps_time_h)
    3. معالجة الضجيج (label == -1) وأي نقاط تتجاوز عتبة 1.0 كحوادث مستقلة (Singleton)
       حتى لا تُجمع نقاط الضجيج معاً كحادثة واحدة.
    """
    n = len(df)
    cluster_labels = np.full(n, -1, dtype=int)
    next_cluster_id = 0

    lat_rad = np.radians(df["Latitude"].to_numpy(dtype=float))
    lon_rad = np.radians(df["Longitude"].to_numpy(dtype=float))
    times_ns = pd.to_datetime(df["Created_Date"]).astype("int64").to_numpy()
    categories = df[category_col].to_numpy()

    for cat in np.unique(categories):
        idx = np.where(categories == cat)[0]
        m = len(idx)
        if m == 0:
            continue
        if m < min_cluster_size:
            for i in idx:
                cluster_labels[i] = next_cluster_id
                next_cluster_id += 1
            continue

        dlat = lat_rad[idx, None] - lat_rad[None, idx]
        dlon = lon_rad[idx, None] - lon_rad[None, idx]
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lat_rad[idx, None]) * np.cos(lat_rad[None, idx]) * (np.sin(dlon / 2.0) ** 2)
        )
        dist_m = 2.0 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        dist_h = np.abs(times_ns[idx, None] - times_ns[None, idx]) / (3600.0 * 1e9)

        combined_dist = np.maximum(dist_m / eps_space_m, dist_h / eps_time_h)
        np.fill_diagonal(combined_dist, 0.0)

        model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="precomputed",
            cluster_selection_epsilon=0.0,
            allow_single_cluster=False,
        )
        sub_labels = model.fit_predict(combined_dist)

        # التحقق من أن النقاط داخل كل عنقود متصلة ضمن سقف المسافة-الزمن (<= 1.0)
        valid_sub_labels = np.full(m, -1, dtype=int)
        for lbl in np.unique(sub_labels):
            if lbl == -1:
                continue
            members = np.where(sub_labels == lbl)[0]
            if len(members) < min_cluster_size:
                continue
            sub_mat = combined_dist[np.ix_(members, members)].copy()
            np.fill_diagonal(sub_mat, np.inf)
            # إبقاء الأعضاء الذين لديهم جار واحد على الأقل ضمن (eps_space_m, eps_time_h)
            has_close_neighbor = np.min(sub_mat, axis=1) <= 1.0
            kept = members[has_close_neighbor]
            if len(kept) >= min_cluster_size:
                valid_sub_labels[kept] = lbl

        label_map = {}
        for local_i, global_i in enumerate(idx):
            lbl = int(valid_sub_labels[local_i])
            if lbl == -1:
                cluster_labels[global_i] = next_cluster_id
                next_cluster_id += 1
            else:
                if lbl not in label_map:
                    label_map[lbl] = next_cluster_id
                    next_cluster_id += 1
                cluster_labels[global_i] = label_map[lbl]

    return cluster_labels


def verify_toy_examples():
    print("\n" + "=" * 95)
    print("1. TOY EXAMPLE VERIFICATION (TP/FP/FN & NOISE SINGLETON HANDLING)")
    print("=" * 95)

    toy_df = pd.DataFrame([
        {"Complaint_ID": 1, "Category": "Pothole", "Latitude": 40.75000, "Longitude": -73.99000, "Created_Date": "2024-05-01 10:00:00", "True_Incident_ID": "INC_A"},
        {"Complaint_ID": 2, "Category": "Pothole", "Latitude": 40.75005, "Longitude": -73.99005, "Created_Date": "2024-05-01 11:00:00", "True_Incident_ID": "INC_A"},
        {"Complaint_ID": 3, "Category": "Pothole", "Latitude": 40.76000, "Longitude": -73.98000, "Created_Date": "2024-05-01 10:00:00", "True_Incident_ID": "INC_B"},
        {"Complaint_ID": 4, "Category": "Pothole", "Latitude": 40.76000, "Longitude": -73.98000, "Created_Date": "2024-05-01 10:30:00", "True_Incident_ID": "INC_C"},
        {"Complaint_ID": 5, "Category": "Pothole", "Latitude": 40.82000, "Longitude": -73.91000, "Created_Date": "2024-05-10 10:00:00", "True_Incident_ID": "INC_D"},
    ])

    pred_clusters = hdbscan_spatiotemporal_cluster(toy_df, eps_space_m=50.0, eps_time_h=24.0)
    toy_df["Assigned_Cluster"] = pred_clusters
    metrics = evaluate_pairwise_metrics(toy_df, pred_clusters)

    print(toy_df[["Complaint_ID", "True_Incident_ID", "Assigned_Cluster"]].to_string(index=False))
    print("\nVerified Pairwise Metrics on Toy Set:")
    print(f"  Expected: TP_pair=1, FP_pair=1, FN_pair=0, Work_Orders=3, FMR_pair=50.0%, FSR_pair=0.0%")
    print(f"  Actual  : TP_pair={metrics['TP_pair']}, FP_pair={metrics['FP_pair']}, FN_pair={metrics['FN_pair']}, "
          f"Work_Orders={metrics['Work_Orders']}, FMR_pair={metrics['FMR_pair(%)']}%, FSR_pair={metrics['FSR_pair(%)']}%")

    assert metrics["TP_pair"] == 1 and metrics["FP_pair"] == 1 and metrics["FN_pair"] == 0, "Toy verification mismatch!"
    print("  [PASS] Exact mathematical match verified (Noise points treated strictly as singletons).")


def main():
    verify_toy_examples()

    print("\n" + "=" * 95)
    print("2. ST-DBSCAN vs HDBSCAN COMPARISON ON UNSEEN TEST SET")
    print("=" * 95)

    df = pd.read_csv(POC_PATH)
    _, test_df = split_tuning_test_by_incident(df, tuning_ratio=0.30, seed=42)

    configs = [
        ("1. Baseline Threshold Rule (50m, 24h)", baseline_threshold_cluster(test_df, 50.0, 24.0)),
        ("2. ST-DBSCAN (50m, 24h, min_samples=2)", st_dbscan_cluster(test_df, 50.0, 24.0, min_samples=2)),
        ("3. ST-DBSCAN (100m, 48h, min_samples=2)", st_dbscan_cluster(test_df, 100.0, 48.0, min_samples=2)),
        ("4. HDBSCAN (50m, 24h, min_cluster=2)", hdbscan_spatiotemporal_cluster(test_df, 50.0, 24.0, min_cluster_size=2)),
        ("5. HDBSCAN (100m, 48h, min_cluster=2)", hdbscan_spatiotemporal_cluster(test_df, 100.0, 48.0, min_cluster_size=2)),
    ]

    rows = []
    for name, labels in configs:
        m = evaluate_pairwise_metrics(test_df, labels)
        rows.append({"Method": name, **m})

    comp_df = pd.DataFrame(rows)
    print(comp_df.to_string(index=False))

    out_path = os.path.join(REPORT_DIR, "stdbscan_vs_hdbscan_comparison.csv")
    comp_df.to_csv(out_path, index=False)
    print(f"\n[SAVED] {out_path}")
    print("=" * 95)


if __name__ == "__main__":
    main()
