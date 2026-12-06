"""
Kaydedilmiş SMOTE + Random Forest modelini yükleyip örnek bir ağ trafiği kaydı
veya CSV dosyası üzerinde saldırı tahmini yapan betik.

Kullanım:
    python src/predict.py --model models/rf_smote_pipeline.joblib
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

SAMPLE_CONNECTION = {
    "duration": 0,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 215,
    "dst_bytes": 45076,
    "land": 0,
    "wrong_fragment": 0,
    "urgent": 0,
    "hot": 0,
    "num_failed_logins": 0,
    "logged_in": 1,
    "num_compromised": 0,
    "root_shell": 0,
    "su_attempted": 0,
    "num_root": 0,
    "num_file_creations": 0,
    "num_shells": 0,
    "num_access_files": 0,
    "num_outbound_cmds": 0,
    "is_host_login": 0,
    "is_guest_login": 0,
    "count": 1,
    "srv_count": 1,
    "serror_rate": 0.0,
    "srv_serror_rate": 0.0,
    "rerror_rate": 0.0,
    "srv_rerror_rate": 0.0,
    "same_srv_rate": 1.0,
    "diff_srv_rate": 0.0,
    "srv_diff_host_rate": 0.0,
    "dst_host_count": 0,
    "dst_host_srv_count": 0,
    "dst_host_same_srv_rate": 0.0,
    "dst_host_diff_srv_rate": 0.0,
    "dst_host_same_src_port_rate": 0.0,
    "dst_host_srv_diff_host_rate": 0.0,
    "dst_host_serror_rate": 0.0,
    "dst_host_srv_serror_rate": 0.0,
    "dst_host_rerror_rate": 0.0,
    "dst_host_srv_rerror_rate": 0.0,
}


def predict_single(model_path: Path, record: dict) -> tuple[str, dict[str, float]]:
    pipeline = joblib.load(model_path)
    df = pd.DataFrame([record])
    prediction = str(pipeline.predict(df)[0])
    proba_arr = pipeline.predict_proba(df)[0]
    probabilities = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(pipeline.classes_, proba_arr)
    }
    return prediction, probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="Ağ trafiği anomali tahmin betiği")
    parser.add_argument("--model", type=Path, default=Path("models/rf_smote_pipeline.joblib"))
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {args.model}. Önce 'python src/train.py' çalıştırın."
        )

    pred, probs = predict_single(args.model, SAMPLE_CONNECTION)
    print(f"Tahmin Edilen Sınıf: {pred}")
    print(f"Sınıf Olasılıkları : {probs}")


if __name__ == "__main__":
    main()
