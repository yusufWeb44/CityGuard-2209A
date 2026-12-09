import argparse
import json
import os
import sys
import pandas as pd

sys.path.append(os.path.join("scripts", "clustering"))
from st_dbscan_prototype import st_dbscan_cluster
from compare_stdbscan_hdbscan import hdbscan_spatiotemporal_cluster


def generate_sample_youssef_payload(path):
    """ينشئ ملف JSON تجريبي مطابق تماماً لصيغة واجهة يوسف (cityguard_ip2_inference.py)."""
    sample_reports = [
        {"report_id": "RPT-101", "latitude": 40.75010, "longitude": -73.99010, "timestamp": "2026-12-09T09:15:00", "verified_category": "Pothole", "cv_confidence": 0.96, "route_to_clustering": True},
        {"report_id": "RPT-102", "latitude": 40.75018, "longitude": -73.99015, "timestamp": "2026-12-09T11:40:00", "verified_category": "Pothole", "cv_confidence": 0.89, "route_to_clustering": True},
        {"report_id": "RPT-103", "latitude": 40.75012, "longitude": -73.99012, "timestamp": "2026-12-09T10:05:00", "verified_category": "Urban_Trash", "cv_confidence": 0.93, "route_to_clustering": True},
        {"report_id": "RPT-104", "latitude": 40.78200, "longitude": -73.96500, "timestamp": "2026-12-09T14:20:00", "verified_category": "Water_Leakage", "cv_confidence": 0.84, "route_to_clustering": True},
        {"report_id": "RPT-105", "latitude": 40.75015, "longitude": -73.99011, "timestamp": "2026-12-09T12:00:00", "verified_category": "Spam_Irrelevant", "cv_confidence": 0.91, "route_to_clustering": False},
        {"report_id": "RPT-106", "latitude": 40.76100, "longitude": -73.98100, "timestamp": "2026-12-09T13:10:00", "verified_category": "Pothole", "cv_confidence": 0.68, "route_to_clustering": False},
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sample_reports, f, indent=2)


def run_pipeline(input_json, output_json, method="stdbscan", eps_space_m=50.0, eps_time_h=24.0):
    with open(input_json, "r", encoding="utf-8") as f:
        raw_records = json.load(f)

    total_in = len(raw_records)
    routed_records = [r for r in raw_records if r.get("route_to_clustering", False)]
    blocked_records = [r for r in raw_records if not r.get("route_to_clustering", False)]

    print("=" * 85)
    print(f"CITYGUARD INTEGRATED CLI PROTOTYPE (CV GATE -> {method.upper()} CLUSTERING)")
    print("=" * 85)
    print(f"Total Incoming Reports                : {total_in}")
    print(f"Blocked / Human-Review (<0.75 or Spam): {len(blocked_records)}")
    print(f"Routed to Clustering                  : {len(routed_records)}")

    if not routed_records:
        print("No valid records to cluster.")
        return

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

    work_orders = []
    for idx, (cid, group) in enumerate(df.groupby("Cluster_ID", sort=True), start=1):
        work_orders.append({
            "work_order_id": f"WO-{idx:04d}",
            "cluster_key": cid,
            "category": group["Category"].iloc[0],
            "report_count": int(len(group)),
            "merged_report_ids": group["Complaint_ID"].tolist(),
            "centroid_lat": round(float(group["Latitude"].mean()), 6),
            "centroid_lon": round(float(group["Longitude"].mean()), 6),
            "first_seen": str(group["Created_Date"].min()),
            "last_seen": str(group["Created_Date"].max()),
            "max_cv_confidence": round(float(group["cv_confidence"].max()), 4),
            "status": "PENDING_OPERATOR_APPROVAL",
        })

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(work_orders, f, indent=2)

    print(f"Generated Work Orders                 : {len(work_orders)}\n")
    print(pd.DataFrame(work_orders)[["work_order_id", "category", "report_count", "merged_report_ids", "status"]].to_string(index=False))
    print(f"\n[SAVED WORK ORDERS] {output_json}")
    print("=" * 85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CityGuard End-to-End CLI Prototype")
    parser.add_argument("--input", default=os.path.join("reports", "clustering", "sample_cv_input.json"))
    parser.add_argument("--output", default=os.path.join("reports", "clustering", "generated_work_orders.json"))
    parser.add_argument("--method", choices=["stdbscan", "hdbscan"], default="stdbscan")
    parser.add_argument("--eps-space", type=float, default=50.0)
    parser.add_argument("--eps-time", type=float, default=24.0)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        generate_sample_youssef_payload(args.input)

    run_pipeline(args.input, args.output, method=args.method, eps_space_m=args.eps_space, eps_time_h=args.eps_time)
