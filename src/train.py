"""
NSL-KDD (KDDTrain+) veri seti üzerinde ön işleme, SMOTE ile sınıf dengeleme
ve Random Forest eğitimi yapıp modeli diske kaydeden eğitim betiği.

Kullanım:
    python src/train.py --data data/KDDTrain+.txt --output models/rf_smote_pipeline.joblib
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Standart NSL-KDD 41 özellik + etiket + zorluk derecesi sütunları
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Alt saldırı türlerinin 5 ana sınıfa eşlenmesi (Normal, DoS, Probe, R2L, U2R)
ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS", "mailbomb": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, header=None)
    if df.shape[1] == 43:
        df.columns = COLUMNS
        df = df.drop(columns=["difficulty"])
    elif df.shape[1] == 42:
        df.columns = COLUMNS[:-1]
    else:
        raise ValueError(f"Beklenmeyen sütun sayısı: {df.shape[1]}")

    raw_labels = df["label"].astype(str).str.strip().str.rstrip(".").str.lower()
    y = raw_labels.map(lambda lbl: ATTACK_MAP.get(lbl, lbl))
    X = df.drop(columns=["label"])
    return X, y


def build_pipeline() -> ImbPipeline:
    numeric_cols = [c for c in COLUMNS[:-2] if c not in CATEGORICAL_COLS]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ]
    )
    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="SMOTE + Random Forest eğitim betiği")
    parser.add_argument("--data", type=Path, default=Path("data/KDDTrain+.txt"), help="Eğitim veri seti yolu")
    parser.add_argument("--output", type=Path, default=Path("models/rf_smote_pipeline.joblib"), help="Kaydedilecek model yolu")
    args = parser.parse_args()

    print(f"[1/4] Veri seti okunuyor: {args.data}")
    X, y = load_dataset(args.data)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("[2/4] Ön işleme + SMOTE + Random Forest pipeline eğitiliyor...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("[3/4] Doğrulama seti değerlendirme sonuçları:")
    y_pred = pipeline.predict(X_val)
    print(classification_report(y_val, y_pred, digits=4))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.output)
    print(f"[4/4] Model kaydedildi: {args.output}")


if __name__ == "__main__":
    main()
