import os
import itertools
import numpy as np
import pandas as pd

INPUT_PATH = os.path.join("data", "tabular", "processed", "nyc_311_poc_raw.csv")
REPORT_DIR = os.path.join("reports", "clustering")
os.makedirs(REPORT_DIR, exist_ok=True)

EARTH_RADIUS_M = 6371000.0


def haversine_matrix_meters(lats, lons):
    """حساب مصفوفة المسافات الجغرافية بالأمتار باستخدام معادلة Haversine."""
    lat_rad = np.radians(lats)[:, None]
    lon_rad = np.radians(lons)[:, None]
    dlat = lat_rad - lat_rad.T
    dlon = lon_rad - lon_rad.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(lat_rad.T) * (np.sin(dlon / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return EARTH_RADIUS_M * c


def time_diff_matrix_hours(timestamps):
    """حساب مصفوفة الفروقات الزمنية بالساعات."""
    ts_sec = timestamps.astype("int64") // 10**9
    diff_sec = np.abs(ts_sec[:, None] - ts_sec[None, :])
    return diff_sec / 3600.0


def find_connected_components(adj):
    """استخراج المكونات المتصلة (Connected Components) باستخدام NumPy النقي."""
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=int)
    cid = 0
    for i in range(n):
        if not visited[i]:
            stack = [i]
            visited[i] = True
            while stack:
                node = stack.pop()
                labels[node] = cid
                nbrs = np.where(adj[node] & (~visited))[0]
                if len(nbrs) > 0:
                    visited[nbrs] = True
                    stack.extend(nbrs.tolist())
            cid += 1
    return cid, labels


def split_tuning_test_by_incident(df, tuning_ratio=0.30, seed=42):
    """
    فصل بيانات الضبط (Tuning) عن الاختبار (Test) بناءً على مجموعات الحوادث (True_Incident_ID)
    لمنع انقسام أي حادثة مكررة بين المجموعتين (Zero Group Leakage).
    """
    rng = np.random.default_rng(seed)
    tuning_indices = []
    test_indices = []

    for cat, cat_df in df.groupby("Category"):
        real_sub = cat_df[cat_df["True_Incident_ID"] != "NOISE"]
        noise_sub = cat_df[cat_df["True_Incident_ID"] == "NOISE"]

        unique_incidents = real_sub["True_Incident_ID"].unique()
        shuffled_inc = rng.permutation(unique_incidents)
        n_tune_inc = max(1, int(round(len(shuffled_inc) * tuning_ratio)))
        tune_inc_set = set(shuffled_inc[:n_tune_inc])

        tune_real_idx = real_sub[real_sub["True_Incident_ID"].isin(tune_inc_set)].index.tolist()
        test_real_idx = real_sub[~real_sub["True_Incident_ID"].isin(tune_inc_set)].index.tolist()

        shuffled_noise_idx = rng.permutation(np.array(noise_sub.index, copy=True))
        n_tune_noise = int(round(len(shuffled_noise_idx) * tuning_ratio))
        tune_noise_idx = shuffled_noise_idx[:n_tune_noise].tolist()
        test_noise_idx = shuffled_noise_idx[n_tune_noise:].tolist()

        tuning_indices.extend(tune_real_idx + tune_noise_idx)
        test_indices.extend(test_real_idx + test_noise_idx)

    tuning_df = df.loc[tuning_indices].sort_index().reset_index(drop=True)
    test_df = df.loc[test_indices].sort_index().reset_index(drop=True)
    return tuning_df, test_df


def baseline_threshold_cluster(df, eps_space_m=50.0, eps_time_h=24.0):
    """
    قاعدة المقارنة البسيطة (Baseline Rule):
    دمج أي بلاغين من نفس الفئة يقعان ضمن (eps_space_m) و (eps_time_h) عبر المكونات المتصلة.
    """
    pred_labels = np.empty(len(df), dtype=object)
    cluster_counter = 0

    for cat, grp in df.groupby("Category"):
        idx = grp.index.to_numpy()
        dist_m = haversine_matrix_meters(grp["Latitude"].to_numpy(), grp["Longitude"].to_numpy())
        dt_h = time_diff_matrix_hours(pd.to_datetime(grp["Created_Date"]).to_numpy())

        adj = (dist_m <= eps_space_m) & (dt_h <= eps_time_h)
        n_comp, comp_labels = find_connected_components(adj)

        for c in range(n_comp):
            members = idx[comp_labels == c]
            pred_labels[members] = f"BASE_{cluster_counter:05d}"
            cluster_counter += 1

    return pred_labels


def st_dbscan_cluster(df, eps_space_m=50.0, eps_time_h=24.0, min_samples=2):
    """
    النسخة الأولية العاملة من خوارزمية ST-DBSCAN (Birant & Kut, 2007):
    تجميع قائم على الكثافة المكانية-الزمانية داخل كل فئة. النقاط المعزولة تُعامل كبلاغات فردية مستقلة.
    """
    pred_labels = np.empty(len(df), dtype=object)
    cluster_counter = 0

    for cat, grp in df.groupby("Category"):
        idx = grp.index.to_numpy()
        n = len(idx)
        dist_m = haversine_matrix_meters(grp["Latitude"].to_numpy(), grp["Longitude"].to_numpy())
        dt_h = time_diff_matrix_hours(pd.to_datetime(grp["Created_Date"]).to_numpy())

        neighbors = [
            np.where((dist_m[i] <= eps_space_m) & (dt_h[i] <= eps_time_h))[0]
            for i in range(n)
        ]

        visited = np.zeros(n, dtype=bool)
        local_cluster = np.full(n, -1, dtype=int)
        cid = 0

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            nbrs = neighbors[i]
            if len(nbrs) < min_samples:
                continue

            local_cluster[i] = cid
            queue = list(nbrs)
            head = 0
            while head < len(queue):
                q = queue[head]
                head += 1
                if not visited[q]:
                    visited[q] = True
                    q_nbrs = neighbors[q]
                    if len(q_nbrs) >= min_samples:
                        queue.extend(q_nbrs)
                if local_cluster[q] == -1:
                    local_cluster[q] = cid
            cid += 1

        for c in range(cid):
            members = idx[local_cluster == c]
            pred_labels[members] = f"STDB_{cluster_counter:05d}"
            cluster_counter += 1

        noise_positions = np.where(local_cluster == -1)[0]
        for pos in noise_positions:
            pred_labels[idx[pos]] = f"STDB_SINGLE_{cluster_counter:05d}"
            cluster_counter += 1

    return pred_labels


def evaluate_pairwise_metrics(df, pred_labels):
    """
    حساب مقاييس التقييم الزوجية (FMR_pair و FSR_pair) وعدد أوامر العمل الناتجة.
    """
    tp_pair = 0
    fp_pair = 0
    fn_pair = 0

    df_eval = df.copy()
    df_eval["pred_cluster"] = pred_labels

    for cat, grp in df_eval.groupby("Category"):
        gt = grp["True_Incident_ID"].to_numpy()
        pr = grp["pred_cluster"].to_numpy()
        n = len(grp)
        if n < 2:
            continue

        iu = np.triu_indices(n, k=1)
        gt_i, gt_j = gt[iu[0]], gt[iu[1]]
        pr_i, pr_j = pr[iu[0]], pr[iu[1]]

        same_true = (gt_i == gt_j) & (gt_i != "NOISE")
        same_pred = (pr_i == pr_j)

        tp_pair += int(np.sum(same_true & same_pred))
        fp_pair += int(np.sum((~same_true) & same_pred))
        fn_pair += int(np.sum(same_true & (~same_pred)))

    fmr_pair = (fp_pair / (tp_pair + fp_pair) * 100.0) if (tp_pair + fp_pair) > 0 else 0.0
    fsr_pair = (fn_pair / (tp_pair + fn_pair) * 100.0) if (tp_pair + fn_pair) > 0 else 0.0
    work_orders = df_eval["pred_cluster"].nunique()
    kpi_pass = (fmr_pair <= 5.0) and (fsr_pair <= 15.0)

    return {
        "TP_pair": tp_pair,
        "FP_pair": fp_pair,
        "FN_pair": fn_pair,
        "FMR_pair(%)": round(fmr_pair, 2),
        "FSR_pair(%)": round(fsr_pair, 2),
        "Work_Orders": work_orders,
        "KPI_Pass": kpi_pass
    }


def main():
    print("=" * 92)
    print("CITYGUARD (IP-3 PROTOTYPE): TUNING/TEST SPLIT, BASELINE RULE & ST-DBSCAN EVALUATION")
    print("=" * 92)

    df = pd.read_csv(INPUT_PATH)
    tuning_df, test_df = split_tuning_test_by_incident(df, tuning_ratio=0.30, seed=42)

    tune_real_ids = set(tuning_df.loc[tuning_df["True_Incident_ID"] != "NOISE", "True_Incident_ID"])
    test_real_ids = set(test_df.loc[test_df["True_Incident_ID"] != "NOISE", "True_Incident_ID"])
    assert len(tune_real_ids.intersection(test_real_ids)) == 0, "LEAKAGE DETECTED!"

    print(f"[1/3] DISJOINT EVENT-GROUP SPLIT (ZERO INCIDENT LEAKAGE):")
    print(f"  - Tuning Set : {len(tuning_df)} records ({len(tune_real_ids)} unique real incidents + {sum(tuning_df['True_Incident_ID']=='NOISE')} NOISE)")
    print(f"  - Test Set   : {len(test_df)} records ({len(test_real_ids)} unique real incidents + {sum(test_df['True_Incident_ID']=='NOISE')} NOISE)")
    print(f"  - Overlapping True_Incident_IDs between Tuning & Test: 0 (Verified)\n")

    # 2. ضبط معاملات ST-DBSCAN على مجموعة Tuning فقط (Clean Real Incidents لضبط الكثافة الحقيقية)
    tuning_clean_df = tuning_df[tuning_df["True_Incident_ID"] != "NOISE"].reset_index(drop=True)
    print("[2/3] ST-DBSCAN PARAMETER TUNING ON DISJOINT TUNING SET (CLEAN INCIDENTS):")
    grid_rows = []
    for eps_s, eps_t, min_s in itertools.product([10.0, 25.0, 50.0, 100.0], [12.0, 24.0, 48.0], [2, 3]):
        preds = st_dbscan_cluster(tuning_clean_df, eps_space_m=eps_s, eps_time_h=eps_t, min_samples=min_s)
        metrics = evaluate_pairwise_metrics(tuning_clean_df, preds)
        grid_rows.append({
            "eps_space(m)": eps_s,
            "eps_time(h)": eps_t,
            "min_samples": min_s,
            **metrics
        })

    grid_df = pd.DataFrame(grid_rows)
    # عرض ملخص لأبرز الإعدادات في التيرمينال وحفظ الجدول الكامل في CSV
    display_grid = grid_df[grid_df["eps_time(h)"].isin([24.0, 48.0]) & grid_df["eps_space(m)"].isin([25.0, 50.0, 100.0])]
    print(display_grid.to_string(index=False))
    grid_df.to_csv(os.path.join(REPORT_DIR, "st_dbscan_tuning_grid.csv"), index=False)

    valid_configs = grid_df[grid_df["KPI_Pass"]].copy()
    if len(valid_configs) > 0:
        valid_configs["err_sum"] = valid_configs["FMR_pair(%)"] + valid_configs["FSR_pair(%)"]
        best_cfg = valid_configs.sort_values(["err_sum", "eps_space(m)"]).iloc[0]
    else:
        grid_df["err_sum"] = grid_df["FMR_pair(%)"] + grid_df["FSR_pair(%)"]
        best_cfg = grid_df.sort_values("err_sum").iloc[0]

    best_s = float(best_cfg["eps_space(m)"])
    best_t = float(best_cfg["eps_time(h)"])
    best_m = int(best_cfg["min_samples"])
    print(f"\n[OPTIMAL PARAMS FROM TUNING]: eps_space={best_s}m, eps_time={best_t}h, min_samples={best_m}\n")

    # 3. التقييم النهائي المنظم على مجموعة الاختبار المنفصلة (Test Set)
    print("[3/3] UNSEEN TEST SET BENCHMARK (BASELINE vs. ST-DBSCAN & NOISE IMPACT):")
    test_clean_df = test_df[test_df["True_Incident_ID"] != "NOISE"].reset_index(drop=True)

    rows_test = [
        {
            "Scenario / Method": f"1. Baseline Threshold Rule ({best_s}m, {best_t}h) [Raw w/ Noise]",
            **evaluate_pairwise_metrics(test_df, baseline_threshold_cluster(test_df, best_s, best_t))
        },
        {
            "Scenario / Method": f"2. ST-DBSCAN Prototype ({best_s}m, {best_t}h, min=2) [Raw w/ Noise]",
            **evaluate_pairwise_metrics(test_df, st_dbscan_cluster(test_df, best_s, best_t, min_samples=2))
        },
        {
            "Scenario / Method": f"3. ST-DBSCAN Prototype ({best_s}m, {best_t}h, min=3) [Raw w/ Noise]",
            **evaluate_pairwise_metrics(test_df, st_dbscan_cluster(test_df, best_s, best_t, min_samples=3))
        },
        {
            "Scenario / Method": f"4. ST-DBSCAN Prototype ({best_s}m, {best_t}h, min={best_m}) [Post-Visual Filter]",
            **evaluate_pairwise_metrics(test_clean_df, st_dbscan_cluster(test_clean_df, best_s, best_t, min_samples=best_m))
        }
    ]

    comp_df = pd.DataFrame(rows_test)
    print(comp_df.to_string(index=False))

    comp_csv_path = os.path.join(REPORT_DIR, "test_baseline_vs_stdbscan.csv")
    comp_df.to_csv(comp_csv_path, index=False)
    print(f"\n[SUCCESS] Full tuning grid & benchmark tables saved to: {REPORT_DIR}")
    print("=" * 92)


if __name__ == "__main__":
    main()
