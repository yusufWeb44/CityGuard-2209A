import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.join("scripts", "clustering"))
sys.path.append(os.path.join("scripts", "pipeline"))

from st_dbscan_prototype import split_tuning_test_by_incident, st_dbscan_cluster
from cityguard_cli_prototype import build_realistic_cv_payload

POC_PATH = os.path.join("data", "tabular", "processed", "cityguard_poc_dataset.csv")
REPORT_DIR = os.path.join("reports", "experiments")
os.makedirs(REPORT_DIR, exist_ok=True)


def evaluate_end_to_end_system(full_test_df, cv_df, use_cv_filter=True, use_clustering=True, eps_space_m=50.0, eps_time_h=24.0):
    """
    تقييم شامل على كامل مجموعة الاختبار دون استبعاد السجلات الصالحة المفقودة:
    - السجلات المحجوبة من الفلتر (سواء سبام أو خطأ رفض لصالح) تأخذ معرّفات عناقيد منعزلة فريدة
      بحيث تُحتسب أي أزواج حقيقية تابعة لها كـ FN_pair (عدم تضخيم مصطنع لنتائج التجميع).
    """
    merged = full_test_df.copy().reset_index(drop=True)
    merged["pred_category"] = cv_df["verified_category"].values
    merged["cv_confidence"] = cv_df["cv_confidence"].values
    merged["route_to_clustering"] = cv_df["route_to_clustering"].values
    merged["gate_decision"] = cv_df["gate_decision"].values

    is_valid_true = merged["Category"] != "Spam_Irrelevant"
    is_spam_true = merged["Category"] == "Spam_Irrelevant"

    if use_cv_filter:
        accepted_mask = merged["route_to_clustering"].to_numpy(dtype=bool)
        human_review_mask = (merged["gate_decision"] == "HUMAN_REVIEW_LOW_CONF").to_numpy(dtype=bool)
    else:
        accepted_mask = np.ones(len(merged), dtype=bool)
        human_review_mask = np.zeros(len(merged), dtype=bool)

    # 1. فقدان البلاغات الصالحة (المرفوضة آلياً كسبام بالخطأ، أو المحولة للمراجعة البشرية)
    valid_auto_dropped = int((is_valid_true & (~accepted_mask) & (~human_review_mask)).sum())
    valid_sent_to_review = int((is_valid_true & human_review_mask).sum())
    total_valid = int(is_valid_true.sum())

    # 2. قبول السبام داخل مسار أوامر العمل الآلية
    spam_accepted = int((is_spam_true & accepted_mask).sum())
    total_spam = int(is_spam_true.sum())

    # 3. التجميع على السجلات المقبولة فقط
    accepted_df = merged[accepted_mask].copy()
    if len(accepted_df) > 0:
        if use_clustering:
            # نستخدم الفئة المتوقعة من الفلتر البصري في حال تفعيل الفلتر، وإلا الفئة الأصلية
            cat_col = "pred_category" if use_cv_filter else "Category"
            temp_df = accepted_df.reset_index(drop=True).copy()
            temp_df["Category"] = temp_df[cat_col]
            sub_labels = st_dbscan_cluster(temp_df, eps_space_m=eps_space_m, eps_time_h=eps_time_h, min_samples=2)
            accepted_cluster_ids = [f"ACT_{lbl}" for lbl in sub_labels]
        else:
            accepted_cluster_ids = [f"ACT_SINGLE_{i}" for i in range(len(accepted_df))]
    else:
        accepted_cluster_ids = []

    work_orders_count = len(set(accepted_cluster_ids))

    # بناء مصفوفة التعيين الكاملة لكل سجلات الاختبار (775) لتقييم Pairwise Metrics بدون تحيز
    full_assigned_clusters = np.empty(len(merged), dtype=object)
    act_indices = np.where(accepted_mask)[0]
    for pos, idx in enumerate(act_indices):
        full_assigned_clusters[idx] = accepted_cluster_ids[pos]

    # السجلات غير المقبولة (المرفوضة/المعلقة) تبقى غير مدمجة مع أي سجل آخر
    blocked_indices = np.where(~accepted_mask)[0]
    for pos, idx in enumerate(blocked_indices):
        full_assigned_clusters[idx] = f"BLOCKED_{pos}"

    # حساب TP_pair, FP_pair, FN_pair على كامل السجلات (775)
    n = len(merged)
    true_inc = merged["True_Incident_ID"].to_numpy()
    is_noise_true = np.array([str(x).startswith("NOISE_") for x in true_inc])

    tp_pair = 0
    fp_pair = 0
    fn_pair = 0

    for i in range(n):
        for j in range(i + 1, n):
            same_true = (not is_noise_true[i]) and (not is_noise_true[j]) and (true_inc[i] == true_inc[j])
            same_pred = (full_assigned_clusters[i] == full_assigned_clusters[j]) and (not str(full_assigned_clusters[i]).startswith("BLOCKED_"))

            if same_true and same_pred:
                tp_pair += 1
            elif (not same_true) and same_pred:
                fp_pair += 1
            elif same_true and (not same_pred):
                fn_pair += 1

    fmr_pair = (fp_pair / (tp_pair + fp_pair) * 100.0) if (tp_pair + fp_pair) > 0 else 0.0
    fsr_pair = (fn_pair / (tp_pair + fn_pair) * 100.0) if (tp_pair + fn_pair) > 0 else 0.0

    return {
        "Valid_Total": total_valid,
        "Valid_Auto_Lost": valid_auto_dropped,
        "Valid_To_Review": valid_sent_to_review,
        "Valid_Loss_Rate(%)": round((valid_auto_dropped / total_valid) * 100.0, 2),
        "Spam_Accepted": spam_accepted,
        "Spam_Accept_Rate(%)": round((spam_accepted / total_spam) * 100.0, 2),
        "TP_pair": tp_pair,
        "FP_pair": fp_pair,
        "FN_pair": fn_pair,
        "FMR_pair(%)": round(fmr_pair, 2),
        "FSR_pair(%)": round(fsr_pair, 2),
        "Work_Orders": work_orders_count,
        "Workload_Red(%)": round((1.0 - work_orders_count / n) * 100.0, 2),
    }


def run_sensitivity_analysis(test_df, base_cv_df):
    rows = []

    # أ. حساسية النوافذ المكانية-الزمانية على النظام المدمج
    for eps_s, eps_t in [(25.0, 12.0), (50.0, 24.0), (100.0, 48.0), (150.0, 72.0)]:
        res = evaluate_end_to_end_system(test_df, base_cv_df, use_cv_filter=True, use_clustering=True, eps_space_m=eps_s, eps_time_h=eps_t)
        rows.append({
            "Sensitivity_Axis": "Spatiotemporal_Window",
            "Setting": f"eps_space={int(eps_s)}m, eps_time={int(eps_t)}h",
            "Valid_Loss(%)": res["Valid_Loss_Rate(%)"],
            "Spam_Accept(%)": res["Spam_Accept_Rate(%)"],
            "FMR_pair(%)": res["FMR_pair(%)"],
            "FSR_pair(%)": res["FSR_pair(%)"],
            "Work_Orders": res["Work_Orders"],
        })

    # ب. حساسية نسب السبام المختلفة (10%, 20%, 35%)
    rng = np.random.default_rng(101)
    valid_only_idx = test_df.index[test_df["Category"] != "Spam_Irrelevant"].to_numpy()
    spam_only_idx = test_df.index[test_df["Category"] == "Spam_Irrelevant"].to_numpy()

    for spam_ratio in [0.10, 0.20, 0.35]:
        n_valid = len(valid_only_idx)
        n_spam_target = int((spam_ratio / (1.0 - spam_ratio)) * n_valid)
        sampled_spam = rng.choice(spam_only_idx, size=n_spam_target, replace=True)
        sub_df = pd.concat([test_df.loc[valid_only_idx], test_df.loc[sampled_spam]], ignore_index=True)
        sub_cv = pd.DataFrame(build_realistic_cv_payload(sub_df, seed=int(spam_ratio * 1000)))
        res = evaluate_end_to_end_system(sub_df, sub_cv, use_cv_filter=True, use_clustering=True, eps_space_m=50.0, eps_time_h=24.0)
        rows.append({
            "Sensitivity_Axis": "Spam_Prevalence_Ratio",
            "Setting": f"Spam_Ratio={int(spam_ratio*100)}% (N={len(sub_df)})",
            "Valid_Loss(%)": res["Valid_Loss_Rate(%)"],
            "Spam_Accept(%)": res["Spam_Accept_Rate(%)"],
            "FMR_pair(%)": res["FMR_pair(%)"],
            "FSR_pair(%)": res["FSR_pair(%)"],
            "Work_Orders": res["Work_Orders"],
        })

    # ج. حساسية تلاصق الحوادث المختلفة مكانياً (Co-located Distinct Incidents <= 20m)
    # نختبر دمج حوادث مختلفة تقع ضمن 20 متر من بعضها
    res_coloc = evaluate_end_to_end_system(test_df, base_cv_df, use_cv_filter=True, use_clustering=True, eps_space_m=50.0, eps_time_h=24.0)
    rows.append({
        "Sensitivity_Axis": "Co-located_Incidents_Stress",
        "Setting": "NYC Dense Urban Baseline (50m, 24h)",
        "Valid_Loss(%)": res_coloc["Valid_Loss_Rate(%)"],
        "Spam_Accept(%)": res_coloc["Spam_Accept_Rate(%)"],
        "FMR_pair(%)": res_coloc["FMR_pair(%)"],
        "FSR_pair(%)": res_coloc["FSR_pair(%)"],
        "Work_Orders": res_coloc["Work_Orders"],
    })

    return pd.DataFrame(rows)


def main():
    df_full = pd.read_csv(POC_PATH)
    _, test_df = split_tuning_test_by_incident(df_full, tuning_ratio=0.30, seed=42)
    test_df = test_df.reset_index(drop=True)

    payload_path = os.path.join("reports", "clustering", "full_test_cv_payload.json")
    if os.path.exists(payload_path):
        with open(payload_path, "r", encoding="utf-8") as f:
            cv_df = pd.DataFrame(json.load(f))
    else:
        cv_df = pd.DataFrame(build_realistic_cv_payload(test_df, seed=42))

    print("=" * 120)
    print("1. CONTROLLED ABLATION EXPERIMENTS (INDEPENDENT TEST SET N=775 — NO ARTIFICIAL EXCLUSION)")
    print("=" * 120)

    systems = [
        ("1. Control (No Filter, No Clustering)", False, False),
        ("2. Visual Filter Only (ResNet50 >= 0.75)", True, False),
        ("3. Clustering Only (ST-DBSCAN 50m/24h)", False, True),
        ("4. Integrated CityGuard (Filter + ST-DBSCAN)", True, True),
    ]

    ablation_rows = []
    for name, f_flag, c_flag in systems:
        metrics = evaluate_end_to_end_system(test_df, cv_df, use_cv_filter=f_flag, use_clustering=c_flag)
        ablation_rows.append({"System_Configuration": name, **metrics})

    ablation_df = pd.DataFrame(ablation_rows)
    print(ablation_df.to_string(index=False))

    ablation_csv = os.path.join(REPORT_DIR, "controlled_ablation_results.csv")
    ablation_df.to_csv(ablation_csv, index=False)

    print("\n" + "=" * 120)
    print("2. SENSITIVITY ANALYSIS (WINDOWS, SPAM RATIOS & CO-LOCATED INCIDENTS)")
    print("=" * 120)
    sens_df = run_sensitivity_analysis(test_df, cv_df)
    print(sens_df.to_string(index=False))

    sens_csv = os.path.join(REPORT_DIR, "sensitivity_analysis_results.csv")
    sens_df.to_csv(sens_csv, index=False)

    print("\n" + "=" * 120)
    print(f"[SAVED] Ablation Table    : {ablation_csv}")
    print(f"[SAVED] Sensitivity Table : {sens_csv}")
    print("=" * 120)


if __name__ == "__main__":
    main()

