# CityGuard (TÜBİTAK 2209-A)
Görsel Filtreleme (ResNet50) ve Uzamsal-Zamansal Kümeleme (ST-DBSCAN/HDBSCAN) Entegrasyonu.
- **Araştırmacılar:** Youssef Ayoubi & Ahmad Alamin
- **Danışman:** Dr. Öğr. Üyesi Sefa Aytuğ Çelik

---

## İP-2: Görsel Doğrulama ve Sınıflandırma (ResNet50 v4 Dual-Gate)

### Architecture & Routing Pipeline
- **Dual-Gate Architecture:** Combines a `ResNet50` 5-class infrastructure fault classifier (`v3`: `Pothole`, `Spam_Irrelevant`, `Streetlight_Fault`, `Urban_Trash`, `Water_Leakage`) with a `v4_1 Hard-Negative Veto` binary spam gate (`CityGuardDualGatePredictor`).
- **4-View Test-Time Augmentation (TTA):** Evaluates each input across 4 views (`original`, `horizontal flip`, `85% center crop`, and `flipped 85% center crop`), averaging softmax probabilities and checking `4/4` view consensus.
- **3-Way Operational Routing:**
  - `AUTO_ACCEPTED`: Unanimous `4/4` consensus, top-1 confidence `>= 0.75`, top-2 competing class `< 0.15`, `v3` spam risk `< 0.15`, and no spam veto (`route_to_clustering: true`).
  - `NEEDS_REVIEW`: View disagreement (`< 4/4`), moderate spam risk (`v3_spam_prob >= 0.15`), competing top-2 ambiguity (`>= 0.15`), or low confidence (`< 0.75`), flagged for retake / human review.
  - `REJECT_SPAM`: `v3` top-1 class is `Spam_Irrelevant`, or `v4_1` Hard-Negative Veto triggers (`v4_spam_prob >= 0.85`, or `v4_spam_prob >= 0.72` with `v3_top_conf < 0.995`), blocked from clustering.

### Test Set Performance (`N = 1,125`)
Evaluated on the deduplicated balanced test split (`225` images per class across `5` classes, zero MD5/pHash overlap across splits):

| Model | Accuracy | Macro F1 | Notes |
| :--- | :---: | :---: | :--- |
| `ResNet50 v3` (Baseline) | `94.84%` | `94.82%` | Single 5-class visual classifier |
| `v4 Dual-Gate` (Final Approved) | `92.98%` | **`93.03%`** | Exceeds the **85%** project target with Hard-Negative Veto |

- **Per-Class F1 (`v4 Dual-Gate`):** `Pothole` (`0.9517`), `Spam_Irrelevant` (`0.8661`), `Streetlight_Fault` (`0.8956`), `Urban_Trash` (`0.9780`), `Water_Leakage` (`0.9602`).
- **Routing Breakdown (`N = 1,125`):** `AUTO_ACCEPTED` = `71.82%` (`808`), `NEEDS_REVIEW` = `5.69%` (`64`), `REJECT_SPAM` = `22.49%` (`253`); True Spam Caught = `92.00%`, Valid Fault False Rejection Rate (FRR) = `5.11%`.

### Key Files & Artifacts
- `scripts/vision/cityguard_ip2_v4_dualgate.py`: Production Dual-Gate inference module (`CityGuardDualGatePredictor`) returning routing decisions, probabilities, and bilingual (`tr`/`ar`) user messages.
- `notebooks/CityGuard_IP2_Clean_Documentation.ipynb`: Reproducible training, validation threshold calibration (`τ = 0.75`), evaluation, and inference notebook.
- `reports/vision/ip2_v4_dualgate_test_predictions_1125.json`: Standardized JSON bridge output (`send_to_clustering` flag) ready for İP-3 (`ST-DBSCAN` / `HDBSCAN`) and İP-4 end-to-end integration.
- `reports/vision/*.png`: Confusion matrices, threshold calibration, and qualitative inspection figures:
  - `reports/vision/test_confusion_matrices_v3_vs_dualgate.png`
  - `reports/vision/validation_threshold_calibration.png`
  - `reports/vision/test_qualitative_examples.png`

> [!NOTE]
> Pre-trained `.pth` weights (`best_resnet50_ip2_v3.pth` and `best_resnet50_ip2_v4_1.pth`) are stored externally and excluded via `.gitignore`. Place both files locally under `models/` before running Dual-Gate inference.

---

## Repository Structure

```text
CityGuard-2209A/
├── data/
│   ├── raw/                  # Raw image datasets (gitignored)
│   ├── processed/            # Clean 224x224 train/val/test image splits (gitignored)
│   └── tabular/processed/    # NYC 311 PoC datasets & 775-record Dual-Gate JSON bridge
├── manifests/
│   └── image_manifest.csv    # Image provenance, split, and hash manifest
├── models/                   # Local directory for external .pth checkpoints (gitignored)
├── notebooks/
│   └── CityGuard_IP2_Clean_Documentation.ipynb
├── reports/
│   ├── vision/               # İP-2 Dual-Gate JSON predictions & evaluation PNGs
│   ├── clustering/           # İP-3 ST-DBSCAN / HDBSCAN benchmarks & work orders
│   └── experiments/          # Ablation, sensitivity & independent test CSV reports
├── scripts/
│   ├── vision/               # Dataset preparation, pHash deduplication & Dual-Gate inference
│   ├── tabular/              # NYC 311 filtering & multimodal PoC dataset builder
│   ├── clustering/           # ST-DBSCAN / HDBSCAN clustering & PoC evaluation
│   ├── experiments/          # Controlled end-to-end evaluation scripts
│   └── pipeline/             # Integrated CLI prototype
├── .gitignore
├── README.md
└── requirements.txt
```
