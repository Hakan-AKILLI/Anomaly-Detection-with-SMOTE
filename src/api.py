"""
Eğitilen anomali tespit modelini REST API üzerinden ürüne açan hafif FastAPI servisi.

Çalıştırma:
    uvicorn src.api:app --reload
"""

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/rf_smote_pipeline.joblib"))

app = FastAPI(
    title="Network Anomaly Detection API",
    description="NSL-KDD üzerinde SMOTE + Random Forest ile eğitilmiş saldırı tespit servisi",
    version="1.0.0",
)


class TrafficRecord(BaseModel):
    duration: float = 0
    protocol_type: str = "tcp"
    service: str = "http"
    flag: str = "SF"
    src_bytes: float = 215
    dst_bytes: float = 45076
    land: int = 0
    wrong_fragment: int = 0
    urgent: int = 0
    hot: int = 0
    num_failed_logins: int = 0
    logged_in: int = 1
    num_compromised: int = 0
    root_shell: int = 0
    su_attempted: int = 0
    num_root: int = 0
    num_file_creations: int = 0
    num_shells: int = 0
    num_access_files: int = 0
    num_outbound_cmds: int = 0
    is_host_login: int = 0
    is_guest_login: int = 0
    count: float = 1
    srv_count: float = 1
    serror_rate: float = 0.0
    srv_serror_rate: float = 0.0
    rerror_rate: float = 0.0
    srv_rerror_rate: float = 0.0
    same_srv_rate: float = 1.0
    diff_srv_rate: float = 0.0
    srv_diff_host_rate: float = 0.0
    dst_host_count: float = 0
    dst_host_srv_count: float = 0
    dst_host_same_srv_rate: float = 0.0
    dst_host_diff_srv_rate: float = 0.0
    dst_host_same_src_port_rate: float = 0.0
    dst_host_srv_diff_host_rate: float = 0.0
    dst_host_serror_rate: float = 0.0
    dst_host_srv_serror_rate: float = 0.0
    dst_host_rerror_rate: float = 0.0
    dst_host_srv_rerror_rate: float = 0.0


@app.get("/health")
def health_check() -> dict[str, str]:
    status = "ready" if MODEL_PATH.exists() else "model_not_loaded"
    return {"status": status}


@app.post("/predict")
def predict(record: TrafficRecord) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model dosyası henüz oluşturulmadı. Önce 'python src/train.py' çalıştırın.",
        )
    pipeline = joblib.load(MODEL_PATH)
    df = pd.DataFrame([record.model_dump()])
    prediction = str(pipeline.predict(df)[0])
    probs = {
        str(cls): round(float(p), 4)
        for cls, p in zip(pipeline.classes_, pipeline.predict_proba(df)[0])
    }
    return {"prediction": prediction, "probabilities": probs}
