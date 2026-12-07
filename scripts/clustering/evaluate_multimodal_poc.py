import os
import numpy as np
import pandas as pd
from st_dbscan_prototype import (
    split_tuning_test_by_incident,
    baseline_threshold_cluster,
    st_dbscan_cluster,
    evaluate_pairwise_metrics,
)

POC_PATH = os.path.join("data", "tabular", "processed", "cityguard_poc_dataset.csv")
REPORT_DIR = os.path.join("reports", "clustering")
os.makedirs(REPORT_DIR, exist_ok=True)


def simulate_youssef_resnet50_filter(df, seed=42):
    """
    تطبيق أرقام مصفوفة الالتباس الفعلية لنموذج ResNet50 الخاص بيوسف (225 صورة لكل فئة)
    لتصفية بلاغات السبام (Spam_Irrelevant) وتحديث الفئة المتوقعة قبل التجميع.
    """
    rng = np.random.default_rng(seed)
    df_out = df.copy()

    # إذا كان يوسف قد أضاف عمود توقعات فعلي مستقبلاً نستخدمه مباشرة
    if "pred_category" in df_out.columns:
        return df_out[df_out["pred_category"] != "Spam_Irrelevant"].reset_index(drop=True)

    # محاكاة دقيقة مطابقة لنتائج يوسف في التقرير (225 لكل فئة)
    # نسب الاحتفاظ (غير المصنفة كـ Spam_Irrelevant) ونقل الفئات الملتبسة:
    pred_cats = df_out["Category"].to_numpy(dtype=object).copy()

    # 1. Spam_Irrelevant: 204/225 (90.67%) تُكتشف وتُحذف، و 21 تتسرب (10 كـ Urban_Trash، 6 كـ Water_Leakage، 5 كـ Pothole)
    spam_idx = df_out.index[df_out["Category"] == "Spam_Irrelevant"].to_numpy()
    perm_spam = rng.permutation(spam_idx)
    n_keep_spam = max(1, int(round(len(perm_spam) * (21.0 / 225.0))))
    pred_cats[perm_spam[n_keep_spam:]] = "Spam_Irrelevant"
    for idx in perm_spam[:n_keep_spam]:
        pred_cats[idx] = rng.choice(["Urban_Trash", "Water_Leakage", "Pothole"], p=[10/21, 6/21, 5/21])

    # 2. Pothole: 221/225 صحيحة، 1 تُحذف كسبام
    pothole_idx = df_out.index[df_out["Category"] == "Pothole"].to_numpy()
    perm_pot = rng.permutation(pothole_idx)
    pred_cats[perm_pot[:max(0, int(round(len(perm_pot) * (1.0 / 225.0))))]] = "Spam_Irrelevant"

    # 3. Urban_Trash: 221/225 صحيحة، 2 تُحذف كسبام
    trash_idx = df_out.index[df_out["Category"] == "Urban_Trash"].to_numpy()
    perm_tr = rng.permutation(trash_idx)
    pred_cats[perm_tr[:max(0, int(round(len(perm_tr) * (2.0 / 225.0))))]] = "Spam_Irrelevant"

    # 4. Streetlight_Fault: 205/225 صحيحة، 6 تُحذف كسبام، 8 تُحوّل لـ Pothole
    light_idx = df_out.index[df_out["Category"] == "Streetlight_Fault"].to_numpy()
    perm_li = rng.permutation(light_idx)
    n_li_spam = int(round(len(perm_li) * (6.0 / 225.0)))
    n_li_pot = int(round(len(perm_li) * (8.0 / 225.0)))
    pred_cats[perm_li[:n_li_spam]] = "Spam_Irrelevant"
    pred_cats[perm_li[n_li_spam:n_li_spam + n_li_pot]] = "Pothole"

    # 5. Water_Leakage: 202/225 صحيحة، 14 تُحذف كسبام، 5 تُحوّل لـ Pothole
    water_idx = df_out.index[df_out["Category"] == "Water_Leakage"].to_numpy()
    perm_wa = rng.permutation(water_idx)
    n_wa_spam = int(round(len(perm_wa) * (14.0 / 225.0)))
    n_wa_pot = int(round(len(perm_wa) * (5.0 / 225.0)))
    pred_cats[perm_wa[:n_wa_spam]] = "Spam_Irrelevant"
    pred_cats[perm_wa[n_wa_spam:n_wa_spam + n_wa_pot]] = "Pothole"

    df_out["Predicted_Category"] = pred_cats
    # تصفية السبام قبل التجميع
    filtered_df = df_out[df_out["Predicted_Category"] != "Spam_Irrelevant"].copy()
    filtered_df["Category"] = filtered_df["Predicted_Category"]
    return filtered_df.reset_index(drop=True)


def main():
    print("=" * 95)
    print("CITYGUARD MULTIMODAL POC BENCHMARK: YOUSSEF RESNET50 FILTER + AHMAD ST-DBSCAN")
    print("=" * 95)

    df = pd.read_csv(POC_PATH)
    print(f"Loaded cityguard_poc_dataset.csv: {len(df)} rows | Categories: {df['Category'].value_counts().to_dict()}\n")

    # استخدام نفس التقسيم المنفصل لمنع أي تسرب
    _, test_df = split_tuning_test_by_incident(df, tuning_ratio=0.30, seed=42)

    # 1. بدون فلتر الرؤية (البيانات الخام كما تصل من المواطنين)
    m_base_raw = evaluate_pairwise_metrics(test_df, baseline_threshold_cluster(test_df, 50.0, 24.0))
    m_stdb_raw = evaluate_pairwise_metrics(test_df, st_dbscan_cluster(test_df, 50.0, 24.0, min_samples=2))

    # 2. بعد تطبيق فلتر ResNet50 الخاص بيوسف
    test_filtered_df = simulate_youssef_resnet50_filter(test_df, seed=42)
    m_stdb_vision = evaluate_pairwise_metrics(
        test_filtered_df, st_dbscan_cluster(test_filtered_df, 50.0, 24.0, min_samples=2)
    )

    results = [
        {"Pipeline Stage": "1. Raw Input + Baseline Rule (50m, 24h)", **m_base_raw},
        {"Pipeline Stage": "2. Raw Input + ST-DBSCAN (50m, 24h, min=2)", **m_stdb_raw},
        {"Pipeline Stage": "3. ResNet50 Filter + ST-DBSCAN (50m, 24h, min=2)", **m_stdb_vision},
    ]

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    reduction_pct = (1.0 - m_stdb_vision["Work_Orders"] / len(test_df)) * 100.0
    print(f"\n[SUMMARY IMPACT ON TEST SET ({len(test_df)} raw complaints)]:")
    print(f"  - Raw complaints received          : {len(test_df)}")
    print(f"  - Filtered valid complaints kept   : {len(test_filtered_df)} (Spam removed by ResNet50)")
    print(f"  - Final Work Orders generated      : {m_stdb_vision['Work_Orders']} (-{reduction_pct:.1f}% total workload reduction)")
    print(f"  - Pairwise Recall / FSR_pair(%)    : {m_stdb_vision['FSR_pair(%)']}% (Target <= 15.0% -> {'PASS' if m_stdb_vision['FSR<=15%'] else 'FAIL'})")

    out_csv = os.path.join(REPORT_DIR, "multimodal_poc_benchmark.csv")
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")
    print("=" * 95)


if __name__ == "__main__":
    main()
