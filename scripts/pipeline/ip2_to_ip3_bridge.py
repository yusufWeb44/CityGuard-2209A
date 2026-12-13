import os
import io
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form
from PIL import Image
from cityguard_ip2_inference import CityGuardIP2Verifier

app = FastAPI(title="CityGuard IP-2 & IP-3 Integration Service")

MODEL_PATH = os.getenv("CITYGUARD_MODEL_PATH", "best_resnet50_ip2_v3.pth")
verifier = CityGuardIP2Verifier(model_path=MODEL_PATH)

VERIFIED_REPORTS_POOL: List[Dict[str, Any]] = []


@app.post("/api/v1/reports/verify")
async def verify_and_route_report(
    report_id: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    timestamp: str = Form(...),
    retry_count: int = Form(0),
    image: UploadFile = File(...),
):
    raw_bytes = await image.read()
    img_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    cv_result = verifier.verify_image(img_pil, retry_count=retry_count)

    clustering_record = None
    if cv_result["route_to_clustering"]:
        clustering_record = {
            "report_id": report_id,
            "latitude": latitude,
            "longitude": longitude,
            "timestamp": timestamp,
            "verified_category": cv_result["predicted_class"],
            "cv_confidence": cv_result["confidence"],
        }
        VERIFIED_REPORTS_POOL.append(clustering_record)

    return {
        "report_id": report_id,
        "ip2_decision": cv_result,
        "ip3_queued_record": clustering_record,
        "total_verified_pool_size": len(VERIFIED_REPORTS_POOL),
    }


@app.get("/api/v1/clustering/pending-batch")
def get_pending_batch_for_stdbscan(category: str | None = None):
    if category:
        filtered = [r for r in VERIFIED_REPORTS_POOL if r["verified_category"] == category]
        return {"category": category, "count": len(filtered), "records": filtered}
    return {"count": len(VERIFIED_REPORTS_POOL), "records": VERIFIED_REPORTS_POOL}
