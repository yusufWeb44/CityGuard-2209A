import os
import json
import pandas as pd
from st_dbscan_prototype import (
    split_tuning_test_by_incident,
    st_dbscan_cluster,
    evaluate_pairwise_metrics,
)

POC_PATH = os.path.join("data", "tabular", "processed", "cityguard_poc_dataset.csv")
V4_JSON_PATH = os.path.join("data", "tabular", "processed", "ip2_v4_dualgate_predictions_775.json")
REPORT_DIR = os.path.join("reports", "clustering")
os.makedirs(REPORT_DIR, exist_ok=True)


def load_and_merge_v4_predictions(df, json_path):
    """
    ربط مخرجات نموذج الرؤية الحاسوبية الفعلي (v4 Dual-Gate) مع بيانات البلاغات المكانية
    بعد توحيد صيغة المعرّف (إزالة بادئة RPT- من report_id لمطابقة Complaint_ID).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    pred_df = pd.DataFrame(preds)

    df = df.copy()
    df["clean_id"] = df["Complaint_ID"].astype(str).str.strip()
    pred_df["clean_id"] = pred_df["report_id"].astype(str).str.replace("RPT-", "", regex=False).str.strip()

    return pd.merge(df, pred_df, on="clean_id", how="inner")


def apply_v4_dualgate_filter(merged_df):
    """
    تطبيق قرارات بوابة v4 Dual-Gate:
    - الإبقاء فقط على السجلات المقبولة تلقائياً (route_to_clustering == True)
    - تحديث الفئة (Category) إلى الفئة المتحققة من النموذج (verified_category)
    """
    filtered_df = merged_df[merged_df["route_to_clustering"] == True].copy()
    filtered_df["Ground_Truth_Category"] = filtered_df["Category"]
    filtered_df["Category"] = filtered_df["verified_category"]
    return filtered_df.reset_index(drop=True)


def build_clean_progression_table(df_eval):
    """بناء جدول التطور التدريجي للنظام بدون أي صفوف مكررة"""
    df_filtered = apply_v4_dualgate_filter(df_eval)

    # 1. النظام التقليدي بدون تجميع (كل بلاغ = أمر عمل مستقل)
    no_cluster_labels = list(range(len(df_eval)))
    m_no_cluster = evaluate_pairwise_metrics(df_eval, no_cluster_labels)

    # 2. التجميع المكاني فقط على البيانات الخام (Raw Input + ST-DBSCAN)
    m_stdb_raw = evaluate_pairwise_metrics(
        df_eval, st_dbscan_cluster(df_eval, 50.0, 24.0, min_samples=2)
    )

    # 3. النظام المدمج النهائي (v4 Dual-Gate + ST-DBSCAN)
    m_stdb_v4 = evaluate_pairwise_metrics(
        df_filtered, st_dbscan_cluster(df_filtered, 50.0, 24.0, min_samples=2)
    )

    total_raw = len(df_eval)
    results = [
        {
            "Pipeline Stage": "1. Unclustered Raw Reports (Current Municipal Baseline)",
            "Input_Records": total_raw,
            **m_no_cluster,
            "Workload_Reduction(%)": 0.0,
        },
        {
            "Pipeline Stage": "2. Raw Input + ST-DBSCAN Only (50m, 24h, min=2)",
            "Input_Records": total_raw,
            **m_stdb_raw,
            "Workload_Reduction(%)": round((1.0 - m_stdb_raw["Work_Orders"] / total_raw) * 100.0, 2),
        },
        {
            "Pipeline Stage": "3. v4 Dual-Gate + ST-DBSCAN (Final Multimodal System)",
            "Input_Records": len(df_filtered),
            **m_stdb_v4,
            "Workload_Reduction(%)": round((1.0 - m_stdb_v4["Work_Orders"] / total_raw) * 100.0, 2),
        },
    ]
    return pd.DataFrame(results), df_filtered, m_stdb_v4


def main():
    print("=" * 115)
    print("CITYGUARD MULTIMODAL FINAL BENCHMARK: YOUSSEF v4 DUAL-GATE + AHMAD ST-DBSCAN")
    print("=" * 115)

    raw_df = pd.read_csv(POC_PATH)
    merged_df = load_and_merge_v4_predictions(raw_df, V4_JSON_PATH)

    print(f"Total Raw CSV Rows      : {len(raw_df)}")
    print(f"Matched Shared Records  : {len(merged_df)}")

    print("\n--- [1] v4 Dual-Gate Decision Breakdown (775 Shared Records) ---")
    for action, count in merged_df["decision_action"].value_counts().items():
        pct = (count / len(merged_df)) * 100.0
        print(f"  * {action:<15}: {count:>3} ({pct:.2f}%)")

    # بناء الجدول النظيف على كامل السجلات الـ 775 المشتركة
    full_res_df, full_filt_df, m_full_v4 = build_clean_progression_table(merged_df)

    print("\n--- [2] Clean End-to-End Progression Benchmark (775 Shared Records) ---")
    print(full_res_df.to_string(index=False))

    # حفظ تقييم مجموعة الاختبار المنفصلة (Test Set 70%) في ملف CSV احتياطي للتحقق العلمي
    _, test_df = split_tuning_test_by_incident(merged_df, tuning_ratio=0.30, seed=42)
    test_res_df, _, _ = build_clean_progression_table(test_df)

    total_raw = len(merged_df)
    total_kept = len(full_filt_df)
    total_rejected = total_raw - total_kept
    final_wo = m_full_v4["Work_Orders"]
    reduction_pct = (1.0 - final_wo / total_raw) * 100.0

    print("\n--- [3] Executive Summary for Presentation (Sunum) ---")
    print(f"  - Raw Citizen Reports Received     : {total_raw}")
    print(f"  - Blocked by v4 Dual-Gate          : {total_rejected} ({(total_rejected/total_raw)*100:.2f}% Spam / Needs Review)")
    print(f"  - Routed to Spatial Clustering     : {total_kept} ({(total_kept/total_raw)*100:.2f}% Auto-Accepted)")
    print(f"  - Final Municipal Work Orders      : {final_wo} (-{reduction_pct:.1f}% total field workload reduction)")
    print(f"  - False Split Rate / FSR_pair(%)   : {m_full_v4['FSR_pair(%)']}% (Target <= 15.0% -> {'PASS' if m_full_v4['FSR<=15%'] else 'FAIL'})")

    out_full_csv = os.path.join(REPORT_DIR, "multimodal_v4_dualgate_benchmark.csv")
    out_test_csv = os.path.join(REPORT_DIR, "multimodal_v4_dualgate_testset_70.csv")
    out_clustered_csv = os.path.join(REPORT_DIR, "v4_dualgate_accepted_556.csv")

    full_res_df.to_csv(out_full_csv, index=False)
    test_res_df.to_csv(out_test_csv, index=False)
    full_filt_df.to_csv(out_clustered_csv, index=False)

    print(f"\n[SAVED] Main Benchmark (775) : {out_full_csv}")
    print(f"[SAVED] Test Set Backup (70%): {out_test_csv}")
    print(f"[SAVED] Filtered Dataset     : {out_clustered_csv}")
    print("=" * 115)


if __name__ == "__main__":
    main()