<p align="right">
  <a href="./README.md"><img src="https://img.shields.io/badge/EN-English-555555?style=flat-square" height="20" alt="English" /></a>
  <img src="https://img.shields.io/badge/TR-aktif-0A66C2?style=flat-square" height="20" alt="Türkçe" />
</p>

# Network Anomaly & Intrusion Detection with SMOTE

NSL-KDD (`KDDTrain+`) veri seti üzerindeki ciddi **sınıf dengesizliği (class imbalance)** problemini **SMOTE** ile çözerek ağ saldırılarını (`DoS`, `Probe`, `R2L`, `U2R`) yüksek doğrulukla tespit eden makine öğrenmesi projesi ve örnek tahmin servisi.

## Öne Çıkanlar

- **Veri Sızıntısını Önleyen Pipeline:** `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`), `SMOTE` ve `RandomForestClassifier` tek bir `imblearn.pipeline.Pipeline` içinde birleştirilmiştir; sentetik örnek üretimi yalnızca eğitim katmanında uygulanır.
- **Azınlık Sınıflarında İyileştirme:** Özellikle örnek sayısı çok düşük olan `U2R` ve `R2L` saldırı türlerinde yüksek duyarlılık ve kesinlik artışı elde edilmiştir.
- **Ürüne Entegrasyona Hazır Yapı:** Keşifsel analiz notebook'unun yanında modüler eğitim (`src/train.py`), komut satırı tahmini (`src/predict.py`) ve FastAPI tabanlı REST uç noktası (`src/api.py`) içerir.

## Deney Sonuçları Özeti

| Metrik / Sınıf | SMOTE Öncesi | SMOTE Sonrası (Random Forest) |
|---|---|---|
| **U2R Precision** | %58 | **%86** |
| **R2L Recall** | Düşük (azınlık sınıfı) | **%99** |
| **R2L Precision** | — | **%100** |

## Proje Yapısı

```text
Anomaly-Detection-with-SMOTE/
├── SMOTE_Anomaly_Detection.ipynb   # Keşifsel veri analizi, görselleştirme ve deneyler
├── src/
│   ├── train.py                    # Veri ön işleme + SMOTE + Random Forest eğitim betiği
│   ├── predict.py                  # Kaydedilen modelle tekil tahmin betiği
│   └── api.py                      # Modeli REST API olarak sunan FastAPI servisi
├── data/                           # Veri seti dizini (KDDTrain+.txt buraya eklenir)
├── models/                         # Eğitilen .joblib model çıktısı
├── requirements.txt
└── README.md
```

## Kurulum ve Çalıştırma

### 1. Bağımlılıkları Yükleyin
```bash
git clone https://github.com/Hakan-AKILLI/Anomaly-Detection-with-SMOTE.git
cd Anomaly-Detection-with-SMOTE
pip install -r requirements.txt
```

### 2. Veri Setini Ekleyin
NSL-KDD veri setinden `KDDTrain+.txt` dosyasını indirip `data/KDDTrain+.txt` yoluna yerleştirin.

### 3. Modeli Eğitin ve Kaydedin
```bash
python src/train.py --data data/KDDTrain+.txt --output models/rf_smote_pipeline.joblib
```

### 4. Örnek Tahmin Çalıştırın (CLI veya REST API)
Komut satırından örnek ağ trafiği kaydını test etmek için:
```bash
python src/predict.py --model models/rf_smote_pipeline.joblib
```

REST API olarak başlatmak için:
```bash
uvicorn src.api:app --reload
```
Servis çalıştığında `http://localhost:8000/docs` adresinden Swagger arayüzü ile `/predict` uç noktasını deneyebilirsiniz.

## Kullanılan Teknolojiler

Python, scikit-learn, imbalanced-learn (SMOTE), Pandas, NumPy, Matplotlib, Seaborn, Joblib, FastAPI
