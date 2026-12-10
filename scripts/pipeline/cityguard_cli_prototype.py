import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.join("scripts", "clustering"))
from st_dbscan_prototype import split_tuning_test_by_incident, st_dbscan_cluster
from compare_stdbscan_hdbscan import hdbscan_spatiotemporal_cluster

POC_PATH = os.path.join("data", "tabular", "processed", "cityguard_poc_dataset.csv")
REPORT_DIR = os.path.join("reports", "clustering")
os.makedirs(REPORT_DIR, exist_ok=True)


def haversine_max_spread_m(lats, lons):
    """يحسب أقصى مسافة انتشار بالمتر بين البلاغات المدمجة في نفس أمر العمل."""
    if len(lats) <= 1:
        return 0.0
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * (np.sin(dlon / 2.0) ** 2)
    dist_m = 2.0 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(np.max(dist_m))


def compute_priority(category, report_count, max_conf):
    """يحدد مستوى الأولوية التشغيلية لأمر العمل بناءً على الخطورة وتكرار البلاغات."""
    high_risk = category in {"Pothole", "Water_Leakage"}
    if (high_risk and report_count >= 3) or report_count >= 5:
        return "CRITICAL"
    if (high_risk and report_count == 2) or report_count >= 3:
        return "HIGH"
    if high_risk or max_conf >= 0.90:
        return "MEDIUM"
    return "LOW"


def build_realistic_cv_payload(test_df, seed=42):
    """
    يبني مخرجات مطابقة لصيغة واجهة يوسف (cityguard_ip2_inference.py) على كامل مجموعة الاختبار:
    - Macro F1 = 93.58% / 94.82%
    - عتبة الثقة 0.75: ~92.36% قبول آلي، ~7.64% طابور مراجعة بشرية (<0.75)
    """
    rng = np.random.default_rng(seed)
    records = []

    for idx, row in test_df.iterrows():
        true_cat = row["Category"]
        u = rng.random()

        # محاكاة مصفوفة الالتباس الفعلية
        if true_cat == "Pothole":
            pred_cat = "Pothole" if u < 0.9822 else rng.choice(["Urban_Trash", "Streetlight_Fault", "Spam_Irrelevant"])
        elif true_cat == "Urban_Trash":
            pred_cat = "Urban_Trash" if u < 0.9822 else rng.choice(["Spam_Irrelevant", "Pothole", "Water_Leakage"])
        elif true_cat == "Streetlight_Fault":
            pred_cat = "Streetlight_Fault" if u < 0.9111 else ("Pothole" if u < 0.9467 else "Spam_Irrelevant")
        elif true_cat == "Water_Leakage":
            pred_cat = "Water_Leakage" if u < 0.8978 else ("Spam_Irrelevant" if u < 0.9600 else "Pothole")
        else:  # Spam_Irrelevant
            pred_cat = "Spam_Irrelevant" if u < 0.9067 else rng.choice(["Urban_Trash", "Water_Leakage", "Pothole"])

        # محاكاة توزيع عتبة الثقة (7.64% تحت 0.75 للمراجعة البشرية)
        is_low_conf = rng.random() < 0.0764
        if is_low_conf:
            conf = round(float(rng.uniform(0.55, 0.749)), 4)
        else:
            conf = round(float(rng.uniform(0.76, 0.998)), 4)

        if pred_cat == "Spam_Irrelevant" and conf >= 0.75:
            decision = "BLOCKED_SPAM"
            route = False
        elif conf < 0.75:
            decision = "HUMAN_REVIEW_LOW_CONF"
            route = False
        else:
            decision = "AUTO_ACCEPTED_CLUSTERING"
            route = True

        records.append({
            "report_id": f"RPT-{row['Complaint_ID']}",
            "true_incident_id": str(row["True_Incident_ID"]),
            "latitude": round(float(row["Latitude"]), 6),
            "longitude": round(float(row["Longitude"]), 6),
            "timestamp": str(row["Created_Date"]),
            "verified_category": pred_cat,
            "cv_confidence": conf,
            "gate_decision": decision,
            "route_to_clustering": route,
        })

    return records


def run_pipeline(input_json, output_dir, method="stdbscan", eps_space_m=50.0, eps_time_h=24.0):
    with open(input_json, "r", encoding="utf-8") as f:
        raw_records = json.load(f)

    total_in = len(raw_records)
    routed_records = [r for r in raw_records if r.get("route_to_clustering", False)]
    review_records = [r for r in raw_records if r.get("gate_decision") == "HUMAN_REVIEW_LOW_CONF"]
    spam_records = [r for r in raw_records if r.get("gate_decision") == "BLOCKED_SPAM"]

    # أي سجل مرفوض لسبب آخر
    other_blocked = [
        r for r in raw_records
        if not r.get("route_to_clustering", False)
        and r.get("gate_decision") not in {"HUMAN_REVIEW_LOW_CONF", "BLOCKED_SPAM"}
    ]
    review_records.extend(other_blocked)

    print("=" * 115)
    print(f"CITYGUARD END-TO-END CLI PROTOTYPE | CV GATE (THRESH=0.75) -> {method.upper()} ({eps_space_m:.0f}m, {eps_time_h:.0f}h)")
    print("=" * 115)
    print(f"1. INGESTION & VISUAL GATE SUMMARY (Total Incoming Reports: {total_in})")
    print(f"   - Auto-Accepted & Routed to Clustering (>= 0.75 Valid) : {len(routed_records):4d} ({len(routed_records)/total_in*100:.2f}%)")
    print(f"   - Routed to Human-in-the-Loop Review Queue (< 0.75)    : {len(review_records):4d} ({len(review_records)/total_in*100:.2f}%)")
    print(f"   - Auto-Blocked Spam / Irrelevant (>= 0.75 Spam)        : {len(spam_records):4d} ({len(spam_records)/total_in*100:.2f}%)")

    df = pd.DataFrame(routed_records).rename(columns={
        "report_id": "Complaint_ID",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "timestamp": "Created_Date",
        "verified_category": "Category",
    })

    if method == "hdbscan":
        labels = hdbscan_spatiotemporal_cluster(df, eps_space_m=eps_space_m, eps_time_h=eps_time_h)
    else:
        labels = st_dbscan_cluster(df, eps_space_m=eps_space_m, eps_time_h=eps_time_h, min_samples=2)

    df["Cluster_ID"] = [str(lbl) for lbl in labels]
    df["Parsed_Time"] = pd.to_datetime(df["Created_Date"])

    work_orders = []
    for idx, (cid, group) in enumerate(df.groupby("Cluster_ID", sort=True), start=1):
        rep_count = int(len(group))
        cat = group["Category"].iloc[0]
        max_conf = float(group["cv_confidence"].max())
        mean_conf = float(group["cv_confidence"].mean())
        spread_m = haversine_max_spread_m(group["Latitude"].to_numpy(), group["Longitude"].to_numpy())
        t_min = group["Parsed_Time"].min()
        t_max = group["Parsed_Time"].max()
        span_h = round(float((t_max - t_min).total_seconds() / 3600.0), 2)
        priority = compute_priority(cat, rep_count, max_conf)

        work_orders.append({
            "work_order_id": f"WO-{idx:04d}",
            "priority": priority,
            "category": cat,
            "report_count": rep_count,
            "cluster_type": "MERGED_CLUSTER" if rep_count > 1 else "SINGLETON_INCIDENT",
            "spatial_spread_m": round(spread_m, 1),
            "time_span_h": span_h,
            "centroid_lat": round(float(group["Latitude"].mean()), 6),
            "centroid_lon": round(float(group["Longitude"].mean()), 6),
            "first_seen": t_min.strftime("%Y-%m-%d %H:%M"),
            "last_seen": t_max.strftime("%Y-%m-%d %H:%M"),
            "mean_cv_conf": round(mean_conf, 3),
            "max_cv_conf": round(max_conf, 3),
            "merged_report_ids": group["Complaint_ID"].tolist(),
            "status": "PENDING_OPERATOR_APPROVAL",
        })

    wo_df = pd.DataFrame(work_orders)
    prio_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    wo_df["_prio_rank"] = wo_df["priority"].map(prio_order)
    wo_df = wo_df.sort_values(by=["_prio_rank", "report_count", "max_cv_conf"], ascending=[True, False, False]).drop(columns=["_prio_rank"])

    merged_count = int((wo_df["report_count"] > 1).sum())
    singleton_count = int((wo_df["report_count"] == 1).sum())
    workload_red = (1.0 - len(wo_df) / total_in) * 100.0

    print("\n" + "-" * 115)
    print(f"2. SPATIOTEMPORAL DEDUPLICATION & WORK ORDER GENERATION SUMMARY")
    print("-" * 115)
    print(f"   - Total Unified Work Orders Generated : {len(wo_df)} (Overall Workload Reduction: -{workload_red:.1f}% vs {total_in} raw reports)")
    print(f"   - Merged Multi-Report Clusters        : {merged_count} work orders (consolidating {len(routed_records) - singleton_count} duplicate reports)")
    print(f"   - Isolated Singleton Incidents        : {singleton_count} work orders")
    print(f"   - Priority Breakdown                  : {wo_df['priority'].value_counts().to_dict()}")
    print(f"   - Category Breakdown                  : {wo_df['category'].value_counts().to_dict()}")

    print("\n" + "-" * 115)
    print("3. TOP 15 HIGH-PRIORITY WORK ORDERS (AWAITING HUMAN-IN-THE-LOOP OPERATOR APPROVAL)")
    print("-" * 115)
    display_cols = [
        "work_order_id", "priority", "category", "report_count",
        "spatial_spread_m", "time_span_h", "centroid_lat", "centroid_lon",
        "mean_cv_conf", "merged_report_ids", "status"
    ]
    print(wo_df[display_cols].head(15).to_string(index=False))

    print("\n" + "-" * 115)
    print(f"4. SAMPLE HUMAN-IN-THE-LOOP REVIEW QUEUE (LOW CONFIDENCE < 0.75 — SHOWING FIRST 8 OF {len(review_records)})")
    print("-" * 115)
    rev_df = pd.DataFrame(review_records)
    if not rev_df.empty:
        rev_cols = [c for c in ["report_id", "verified_category", "cv_confidence", "latitude", "longitude", "timestamp", "gate_decision"] if c in rev_df.columns]
        print(rev_df[rev_cols].head(8).to_string(index=False))

    wo_json_path = os.path.join(output_dir, "generated_work_orders.json")
    wo_csv_path = os.path.join(output_dir, "generated_work_orders.csv")
    rev_json_path = os.path.join(output_dir, "human_review_queue.json")

    wo_df.to_json(wo_json_path, orient="records", indent=2)
    wo_df.to_csv(wo_csv_path, index=False)
    with open(rev_json_path, "w", encoding="utf-8") as f:
        json.dump(review_records, f, indent=2)

    print("\n" + "=" * 115)
    print(f"[SAVED] Full Work Orders JSON  : {wo_json_path} ({len(wo_df)} records)")
    print(f"[SAVED] Full Work Orders CSV   : {wo_csv_path}")
    print(f"[SAVED] Human Review Queue JSON: {rev_json_path} ({len(review_records)} records)")
    print("=" * 115)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CityGuard End-to-End CLI Prototype")
    parser.add_argument("--input", default=os.path.join(REPORT_DIR, "full_test_cv_payload.json"))
    parser.add_argument("--output-dir", default=REPORT_DIR)
    parser.add_argument("--method", choices=["stdbscan", "hdbscan"], default="stdbscan")
    parser.add_argument("--eps-space", type=float, default=50.0)
    parser.add_argument("--eps-time", type=float, default=24.0)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        df_full = pd.read_csv(POC_PATH)
        _, test_df = split_tuning_test_by_incident(df_full, tuning_ratio=0.30, seed=42)
        payload = build_realistic_cv_payload(test_df, seed=42)
        with open(args.input, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    run_pipeline(args.input, args.output_dir, method=args.method, eps_space_m=args.eps_space, eps_time_h=args.eps_time)

