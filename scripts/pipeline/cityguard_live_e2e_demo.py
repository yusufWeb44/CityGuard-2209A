import os
import sys
import json
import zipfile
import random
from itertools import combinations
from datetime import datetime, timedelta
import pandas as pd
from sklearn.metrics import adjusted_rand_score

DRIVE_DIR = "/content/drive/MyDrive/CityGuard"
ZIP_PATH = os.path.join(DRIVE_DIR, "cityguard_vision_7500.zip")
TEST_EXTRACT_DIR = "/tmp/cityguard_test_images"

sys.path.insert(0, DRIVE_DIR)
sys.path.insert(0, os.path.join("scripts", "pipeline"))
sys.path.insert(0, os.path.join("scripts", "clustering"))

from cityguard_ip2_v4_dualgate import CityGuardDualGatePredictor
from st_dbscan_prototype import st_dbscan_cluster
from cityguard_cli_prototype import haversine_max_spread_m, compute_priority


def prepare_unseen_test_images():
    """يفك ضغط صور مجموعة الاختبار المعزولة (test) فقط من الأرشيف دون بيانات التدريب."""
    if not os.path.exists(TEST_EXTRACT_DIR) or len(os.listdir(TEST_EXTRACT_DIR)) == 0:
        os.makedirs(TEST_EXTRACT_DIR, exist_ok=True)
        print(f"[SETUP] Extracting unseen test split from {os.path.basename(ZIP_PATH)}...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            test_members = [
                m for m in zf.namelist()
                if ("/test/" in m.lower() or "_test_" in os.path.basename(m).lower())
                and m.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            for m in test_members:
                zf.extract(m, TEST_EXTRACT_DIR)
        print(f"[SETUP] Extracted {len(test_members)} unseen test images successfully.\n")

    images_by_class = {
        "Pothole": [],
        "Spam_Irrelevant": [],
        "Streetlight_Fault": [],
        "Urban_Trash": [],
        "Water_Leakage": [],
    }
    for root, _, files in os.walk(TEST_EXTRACT_DIR):
        for fname in files:
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            full_path = os.path.join(root, fname)
            for cls_name in images_by_class:
                if cls_name.lower() in full_path.lower():
                    images_by_class[cls_name].append(full_path)
                    break
    return images_by_class


def generate_live_citizen_stream(images_by_class, n_clusters=8, n_singletons=20, n_spam=14):
    """يولّد تدفق بلاغات حية واقعية من صور الاختبار المعزولة مع ضوضاء GPS وحالات متجاورة."""
    fault_classes = ["Pothole", "Urban_Trash", "Streetlight_Fault", "Water_Leakage"]
    base_time = datetime.now().replace(second=0, microsecond=0)
    base_lat, base_lon = 41.018500, 28.938000

    stream = []
    rpt_counter = random.randint(1000, 8000)
    incident_seq = 0
    cluster_centers = []

    # 1. تجمعات بلاغات متكررة لنفس العطل (مع انحراف GPS واقعي لبعض المواطنين)
    for _ in range(n_clusters):
        incident_seq += 1
        inc_id = f"INC-{incident_seq:03d}"
        cat = random.choice(fault_classes)
        cluster_size = random.choice([2, 3, 4, 5])
        c_lat = base_lat + random.uniform(-0.035, 0.035)
        c_lon = base_lon + random.uniform(-0.035, 0.035)
        cluster_centers.append((c_lat, c_lon, cat))

        chosen_imgs = random.sample(images_by_class[cat], k=min(cluster_size, len(images_by_class[cat])))
        for idx, img_path in enumerate(chosen_imgs):
            rpt_counter += 1
            # 15% من البلاغات المتكررة يكون فيها انحراف GPS أطول قليلاً (~45-60م) لمحاكاة ضوضاء المدينة
            if idx == len(chosen_imgs) - 1 and random.random() < 0.25:
                jitter = 0.00052
            else:
                jitter = 0.00022

            stream.append({
                "report_id": f"RPT-{rpt_counter}",
                "image_path": img_path,
                "true_label": cat,
                "true_incident_id": inc_id,
                "latitude": round(c_lat + random.uniform(-jitter, jitter), 6),
                "longitude": round(c_lon + random.uniform(-jitter, jitter), 6),
                "timestamp": (base_time - timedelta(minutes=random.randint(1, 180))).isoformat(),
            })

    # 2. بلاغات فردية متباعدة + إضافة 3 بلاغات متجاورة (Near-Miss) على بعد ~35م لاختبار عدم الدمج الخاطئ
    for s_idx in range(n_singletons):
        incident_seq += 1
        inc_id = f"INC-{incident_seq:03d}"
        rpt_counter += 1

        if s_idx < 3 and cluster_centers:
            # حادثة مستقلة قريبة جداً (~35m) من تجمع موجود لاختبار دقة الفصل المكاني/الفئوي
            ref_lat, ref_lon, ref_cat = random.choice(cluster_centers)
            cat = random.choice(fault_classes)
            lat = round(ref_lat + random.choice([-1, 1]) * random.uniform(0.00028, 0.00048), 6)
            lon = round(ref_lon + random.choice([-1, 1]) * random.uniform(0.00028, 0.00048), 6)
        else:
            cat = random.choice(fault_classes)
            lat = round(base_lat + random.uniform(-0.06, 0.06), 6)
            lon = round(base_lon + random.uniform(-0.06, 0.06), 6)

        stream.append({
            "report_id": f"RPT-{rpt_counter}",
            "image_path": random.choice(images_by_class[cat]),
            "true_label": cat,
            "true_incident_id": inc_id,
            "latitude": lat,
            "longitude": lon,
            "timestamp": (base_time - timedelta(hours=random.randint(1, 12))).isoformat(),
        })

    # 3. بلاغات سبام
    spam_imgs = random.sample(images_by_class["Spam_Irrelevant"], k=min(n_spam, len(images_by_class["Spam_Irrelevant"])))
    for img_path in spam_imgs:
        rpt_counter += 1
        stream.append({
            "report_id": f"RPT-{rpt_counter}",
            "image_path": img_path,
            "true_label": "Spam_Irrelevant",
            "true_incident_id": "SPAM",
            "latitude": round(base_lat + random.uniform(-0.06, 0.06), 6),
            "longitude": round(base_lon + random.uniform(-0.06, 0.06), 6),
            "timestamp": (base_time - timedelta(minutes=random.randint(1, 240))).isoformat(),
        })

    random.shuffle(stream)
    return stream


def evaluate_clustering_metrics(true_ids, pred_ids):
    """يحسب معايير تقييم التجميع المعتمدة في مقترح TÜBİTAK: FMR_pair, FSR_pair, Pairwise F1, ARI."""
    n = len(true_ids)
    tp = fp = fn = tn = 0
    for i, j in combinations(range(n), 2):
        same_true = (true_ids[i] == true_ids[j])
        same_pred = (pred_ids[i] == pred_ids[j])
        if same_true and same_pred:
            tp += 1
        elif not same_true and same_pred:
            fp += 1
        elif same_true and not same_pred:
            fn += 1
        else:
            tn += 1

    fmr_pair = (fp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    fsr_pair = (fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    pair_f1 = (2 * prec * rec / (prec + rec) * 100.0) if (prec + rec) > 0 else 0.0
    ari = adjusted_rand_score(true_ids, pred_ids) * 100.0

    return {
        "fmr_pair": fmr_pair,
        "fsr_pair": fsr_pair,
        "pair_f1": pair_f1,
        "ari": ari,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main():
    v3_weights = os.path.join(DRIVE_DIR, "best_resnet50_ip2_v3.pth")
    v4_weights = os.path.join(DRIVE_DIR, "best_resnet50_ip2_v4.pth")
    out_dir = "/tmp/cityguard_live_e2e"
    os.makedirs(out_dir, exist_ok=True)
    eps_space_m, eps_time_h = 50.0, 24.0

    images_by_class = prepare_unseen_test_images()

    print("=" * 115)
    print("CITYGUARD LIVE END-TO-END SYSTEM (UNSEEN TEST IMAGES -> RESNET50 v3+v4 DUAL-GATE -> ST-DBSCAN -> WORK ORDERS)")
    print("=" * 115)

    # -------------------------------------------------------------------------
    # STAGE 0: استقبال البلاغات الخام الحية
    # -------------------------------------------------------------------------
    raw_stream = generate_live_citizen_stream(images_by_class, n_clusters=8, n_singletons=20, n_spam=14)
    total_in = len(raw_stream)

    print(f"\n[STAGE 0] INCOMING LIVE CITIZEN SUBMISSIONS (Total: {total_in} Unseen Test Reports — Showing First 12):")
    print("-" * 115)
    preview_rows = [
        {
            "report_id": r["report_id"],
            "raw_image_file": os.path.basename(r["image_path"]),
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            "timestamp": r["timestamp"],
        }
        for r in raw_stream[:12]
    ]
    print(pd.DataFrame(preview_rows).to_string(index=False))

    # -------------------------------------------------------------------------
    # STAGE 1: الفحص البصري وبوابة الأمان (Dual-Gate)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print(f"[STAGE 1] LIVE RESNET50 v3+v4 DUAL-GATE VISUAL VERIFICATION (4-VIEW TTA ON ALL {total_in} IMAGES)")
    print("=" * 115)
    predictor = CityGuardDualGatePredictor(v3_weights_path=v3_weights, v4_weights_path=v4_weights)

    routed_records = []
    review_records = []
    spam_records = []
    inference_log = []

    correct_overall = 0
    correct_auto_accepted = 0
    spam_leaked_to_clustering = 0
    true_spam_total = sum(1 for r in raw_stream if r["true_label"] == "Spam_Irrelevant")
    true_spam_caught = 0

    for r in raw_stream:
        res = predictor.predict(r["image_path"])
        action = res["action"]
        pred_cls = res["final_class"]
        true_cls = r["true_label"]
        conf_norm = round(res["confidence"] / 100.0, 4)

        is_correct = (pred_cls == true_cls)
        if is_correct:
            correct_overall += 1

        if true_cls == "Spam_Irrelevant" and action != "AUTO_ACCEPTED":
            true_spam_caught += 1

        inference_log.append({
            "report_id": r["report_id"],
            "image": os.path.basename(r["image_path"]),
            "predicted_class": pred_cls,
            "conf_%": f"{res['confidence']:.1f}%",
            "v4_spam_%": f"{res['v4_spam_score']:.1f}%",
            "views": res["consensus"],
            "gate_action": action,
            "reason": res["reason"],
        })

        if action == "AUTO_ACCEPTED":
            routed_records.append({
                "report_id": r["report_id"],
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "timestamp": r["timestamp"],
                "verified_category": pred_cls,
                "cv_confidence": conf_norm,
                "gate_decision": action,
                "true_incident_id": r["true_incident_id"],
            })
            if is_correct:
                correct_auto_accepted += 1
            if true_cls == "Spam_Irrelevant":
                spam_leaked_to_clustering += 1
        elif action == "REJECT_SPAM":
            spam_records.append({
                "report_id": r["report_id"],
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "timestamp": r["timestamp"],
                "rejected_as": pred_cls,
                "cv_confidence": conf_norm,
                "gate_decision": action,
            })
        else:
            review_records.append({
                "report_id": r["report_id"],
                "suggested_category": pred_cls,
                "cv_confidence": conf_norm,
                "latitude": r["latitude"],
                "longitude": r["longitude"],
                "timestamp": r["timestamp"],
                "gate_decision": action,
                "review_reason": res["reason"],
            })

    print("\nSample Image-Level Gate Decisions (First 12):")
    print("-" * 115)
    print(pd.DataFrame(inference_log[:12]).to_string(index=False))

    overall_acc = (correct_overall / total_in * 100.0) if total_in else 0.0
    accepted_purity = (correct_auto_accepted / len(routed_records) * 100.0) if routed_records else 0.0
    spam_catch_rate = (true_spam_caught / true_spam_total * 100.0) if true_spam_total else 100.0

    print("\n" + "-" * 115)
    print(f"STAGE 1 VISUAL GATE SUMMARY & LIVE ACCURACY (Total Incoming Reports: {total_in})")
    print("-" * 115)
    print(f"   - Auto-Accepted & Routed to ST-DBSCAN (4/4 Consensus) : {len(routed_records):4d} ({len(routed_records)/total_in*100:.2f}%)")
    print(f"   - Routed to Human-in-the-Loop Review Queue (Retake)   : {len(review_records):4d} ({len(review_records)/total_in*100:.2f}%)")
    print(f"   - Auto-Blocked Spam / Irrelevant (Dual-Gate Veto)     : {len(spam_records):4d} ({len(spam_records)/total_in*100:.2f}%)")
    print("   " + "-" * 85)
    print(f"   * Overall Live Classification Accuracy (All {total_in} Images)  : {correct_overall}/{total_in} ({overall_acc:.2f}%) [Target >= 85%]")
    print(f"   * Auto-Accepted Routing Precision (Clean -> Clustering): {correct_auto_accepted}/{len(routed_records)} ({accepted_purity:.2f}%) | Spam Leaked: {spam_leaked_to_clustering}")
    print(f"   * Spam Defense / Catch Rate (Blocked or Flagged)       : {true_spam_caught}/{true_spam_total} ({spam_catch_rate:.2f}%)")

    # -------------------------------------------------------------------------
    # STAGE 2: التجميع المكاني-الزماني -> الجدول أولاً ثم الملخص ومعايير FMR / FSR
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print(f"[STAGE 2] SPATIOTEMPORAL DEDUPLICATION & WORK ORDER GENERATION | ST-DBSCAN ({eps_space_m:.0f}m, {eps_time_h:.0f}h)")
    print("=" * 115)

    df = pd.DataFrame(routed_records).rename(columns={
        "report_id": "Complaint_ID",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "timestamp": "Created_Date",
        "verified_category": "Category",
    })

    labels = st_dbscan_cluster(df, eps_space_m=eps_space_m, eps_time_h=eps_time_h, min_samples=2)
    df["Cluster_ID"] = [str(lbl) for lbl in labels]
    df["Parsed_Time"] = pd.to_datetime(df["Created_Date"])

    c_metrics = evaluate_clustering_metrics(df["true_incident_id"].tolist(), df["Cluster_ID"].tolist())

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

    print("\nTOP 15 HIGH-PRIORITY WORK ORDERS (AWAITING HUMAN-IN-THE-LOOP OPERATOR APPROVAL):")
    print("-" * 115)
    display_cols = [
        "work_order_id", "priority", "category", "report_count",
        "spatial_spread_m", "time_span_h", "centroid_lat", "centroid_lon",
        "mean_cv_conf", "merged_report_ids", "status"
    ]
    print(wo_df[display_cols].head(15).to_string(index=False))

    merged_count = int((wo_df["report_count"] > 1).sum())
    singleton_count = int((wo_df["report_count"] == 1).sum())
    consolidated_reports = len(routed_records) - singleton_count
    workload_red = (1.0 - len(wo_df) / total_in) * 100.0
    dedup_rate = (1.0 - len(wo_df) / len(routed_records)) * 100.0 if routed_records else 0.0

    print("\n" + "-" * 115)
    print(f"STAGE 2 DEDUPLICATION SUMMARY & CLUSTERING ACCURACY (Verified Input: {len(routed_records)} -> Output: {len(wo_df)} Work Orders)")
    print("-" * 115)
    print(f"   - Total Unified Work Orders Generated : {len(wo_df)} (Overall Workload Reduction: -{workload_red:.1f}% vs {total_in} raw reports)")
    print(f"   - Merged Multi-Report Clusters        : {merged_count} work orders (consolidating {consolidated_reports} duplicate reports)")
    print(f"   - Isolated Singleton Incidents        : {singleton_count} work orders")
    print(f"   - Priority Breakdown                  : {wo_df['priority'].value_counts().to_dict()}")
    print(f"   - Category Breakdown                  : {wo_df['category'].value_counts().to_dict()}")
    print("   " + "-" * 85)
    print(f"   * False Merge Rate (FMR_pair)         : {c_metrics['fmr_pair']:.2f}% (False Merges: {c_metrics['fp']}) [Target < 5.0%]")
    print(f"   * False Split Rate (FSR_pair)         : {c_metrics['fsr_pair']:.2f}% (Missed Splits: {c_metrics['fn']}) [Target < 15.0%]")
    print(f"   * Clustering Pairwise F1 / ARI Score  : Pairwise F1 = {c_metrics['pair_f1']:.2f}% | ARI = {c_metrics['ari']:.2f}%")
    print(f"   * Duplicate Crew Dispatches Prevented : {consolidated_reports - merged_count} redundant field trips saved (-{dedup_rate:.1f}% dedup)")

    # -------------------------------------------------------------------------
    # STAGE 3: طابور المراجعة البشرية وحفظ المخرجات
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print(f"[STAGE 3] HUMAN-IN-THE-LOOP REVIEW QUEUE (ALL {len(review_records)} FLAGGED REPORTS AWAITING OPERATOR VERIFICATION)")
    print("=" * 115)
    rev_df = pd.DataFrame(review_records)
    if not rev_df.empty:
        rev_cols = ["report_id", "suggested_category", "cv_confidence", "latitude", "longitude", "timestamp", "review_reason"]
        print(rev_df[rev_cols].to_string(index=False))

    wo_json_path = os.path.join(out_dir, "generated_work_orders.json")
    wo_csv_path = os.path.join(out_dir, "generated_work_orders.csv")
    rev_json_path = os.path.join(out_dir, "human_review_queue.json")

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
    main()
