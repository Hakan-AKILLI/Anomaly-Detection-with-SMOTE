<p align="right">
  <img src="https://img.shields.io/badge/EN-active-0A66C2?style=flat-square" height="20" alt="English" />
  <a href="./README.tr.md"><img src="https://img.shields.io/badge/TR-T%C3%BCrk%C3%A7e-555555?style=flat-square" height="20" alt="Türkçe" /></a>
</p>

# Network Anomaly & Intrusion Detection with SMOTE

A machine learning project and sample prediction service that resolves severe **class imbalance** on the NSL-KDD (`KDDTrain+`) dataset using **SMOTE** to detect network intrusions (`DoS`, `Probe`, `R2L`, `U2R`) with high accuracy.

## Highlights

- **Leakage-Free Pipeline:** Combines `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`), `SMOTE`, and `RandomForestClassifier` inside a single `imblearn.pipeline.Pipeline`; synthetic oversampling is applied strictly within the training fold.
- **Minority-Class Improvements:** Achieved strong gains in recall and precision, particularly on underrepresented attack types such as `U2R` and `R2L`.
- **Production-Ready Structure:** Alongside the exploratory analysis notebook, includes modular training (`src/train.py`), command-line inference (`src/predict.py`), and a FastAPI-based REST endpoint (`src/api.py`).

## Experiment Results Summary

| Metric / Class | Before SMOTE | After SMOTE (Random Forest) |
|---|---|---|
| **U2R Precision** | 58% | **86%** |
| **R2L Recall** | Low (minority class) | **99%** |
| **R2L Precision** | — | **100%** |

## Project Structure

```text
Anomaly-Detection-with-SMOTE/
├── SMOTE_Anomaly_Detection.ipynb   # Exploratory data analysis, visualization, and experiments
├── src/
│   ├── train.py                    # Data preprocessing + SMOTE + Random Forest training script
│   ├── predict.py                  # Single-record inference script using the saved model
│   └── api.py                      # FastAPI service exposing the model as a REST API
├── data/                           # Dataset directory (place KDDTrain+.txt here)
├── models/                         # Saved .joblib model artifact
├── requirements.txt
└── README.md
```

## Setup and Running

### 1. Install Dependencies
```bash
git clone https://github.com/Hakan-AKILLI/Anomaly-Detection-with-SMOTE.git
cd Anomaly-Detection-with-SMOTE
pip install -r requirements.txt
```

### 2. Add the Dataset
Download `KDDTrain+.txt` from the NSL-KDD dataset and place it at `data/KDDTrain+.txt`.

### 3. Train and Save the Model
```bash
python src/train.py --data data/KDDTrain+.txt --output models/rf_smote_pipeline.joblib
```

### 4. Run Sample Inference (CLI or REST API)
To test a sample network traffic record from the command line:
```bash
python src/predict.py --model models/rf_smote_pipeline.joblib
```

To launch as a REST API:
```bash
uvicorn src.api:app --reload
```
Once running, you can test the `/predict` endpoint via the Swagger UI at `http://localhost:8000/docs`.

## Technologies Used

Python, scikit-learn, imbalanced-learn (SMOTE), Pandas, NumPy, Matplotlib, Seaborn, Joblib, FastAPI
