# AI-Based Network Anomaly Detection & Intrusion Monitoring System (NIDS)

A hybrid Machine Learning Network Intrusion Detection System built on the **CIC-IDS2017** dataset, combining unsupervised anomaly detection (**Isolation Forest** & **Local Outlier Factor**) with supervised 8-class attack classification (**Random Forest**), served via a **FastAPI** backend and **Streamlit** security monitoring dashboard.

---

## Architecture

```text
CIC-IDS2017 Flows (45 Selected Features)
                 │
       ┌─────────┴─────────┐
       ▼                   ▼
Isolation Forest     Random Forest (8 Classes)
 (Anomaly Score)      (Attack Category)
       └─────────┬─────────┘
                 ▼
       Hybrid Decision Engine
                 │
   ┌─────────────┼─────────────┐
   ▼             ▼             ▼
BENIGN     KNOWN ATTACK   SUSPICIOUS_UNKNOWN
   │             │             │
   └─────────────┴─────────────┘
                 ▼
            Alert Engine
                 │
                 ▼
     FastAPI Backend (:8001)
                 │
                 ▼
   Streamlit Dashboard (:8501)
```

---

## Project Structure

```text
├── api/                        # FastAPI backend (Stage 10)
│   ├── dependencies.py         # Singleton HybridNIDSEngine loader
│   ├── main.py                 # /, /health, /predict, /predict/batch
│   └── schemas.py              # Pydantic request/response schemas
├── dashboard/                  # Streamlit security dashboard (Stage 11)
│   └── app.py                  # Overview, Traffic Analysis, Security Alerts
├── src/
│   ├── config.py               # Centralized paths, seed, logging
│   ├── verify_env.py           # Environment & dependency verification
│   ├── data/loader.py          # CIC-IDS2017 Parquet catalog & stratified sampler
│   ├── eda.py                  # Data cleaning & 5 EDA visualizations
│   ├── feature_engineering.py  # Constant/leakage/correlation screening
│   ├── feature_pipeline.py     # Leakage-free train/test & day-split pipeline
│   ├── isolation_forest.py     # Unsupervised Isolation Forest detector
│   ├── lof_model.py            # Unsupervised Local Outlier Factor detector
│   ├── threshold_optimization.py # Validation-calibrated thresholds
│   ├── random_forest.py        # 8-class Random Forest classifier
│   ├── visualize_random_forest.py # Confusion matrix & feature importance plots
│   ├── hybrid_nids.py          # Hybrid anomaly + classification engine
│   └── alert_engine.py         # Structured UUID/UTC alert generator
├── data/reports/               # Evaluation metrics, JSON reports & PNG figures
├── models/                     # Preprocessing config (models *.pkl gitignored)
├── tests/                      # Automated pytest & live API test suite
└── requirements.txt            # Pinned Python dependencies
```

---

## Verified Model Performance (CIC-IDS2017 Held-Out Test Set: 80,705 Flows)

### Unsupervised Anomaly Detection (Validation-Calibrated)
| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **Isolation Forest** | **74.51%** | 69.31% | **71.82%** | **84.05%** | **72.67%** |
| **LOF** | 65.67% | **78.15%** | 71.37% | 80.41% | 70.75% |

### Supervised 8-Class Attack Classification (`RandomForestClassifier`, 300 Trees)
- **Accuracy:** `99.75%` | **Balanced Accuracy:** `97.22%`
- **Macro F1:** `96.99%` | **Weighted F1:** `99.75%`
- **Macro ROC-AUC (OvR):** `99.97%` | **Weighted ROC-AUC (OvR):** `99.99%`

### Hybrid Decision Engine (`80,705` Test Flows)
- `BENIGN` (`LOW`): `42,193`
- `KNOWN_ATTACK_WITH_ANOMALY` (`CRITICAL`): `21,577`
- `KNOWN_ATTACK` (`HIGH`): `9,562`
- `SUSPICIOUS_UNKNOWN` (`MEDIUM`): `7,373` (rescues 9 attack flows missed as `BENIGN` by Random Forest)

---

## Quickstart (Windows 11)

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Verify environment & run pipeline (requires CIC-IDS2017 Parquet files in dataset/)
python -m src.verify_env
python -m src.data.loader
python src/eda.py
python -m src.feature_pipeline
python -m src.threshold_optimization
python src/random_forest.py
python src/hybrid_nids.py

# 3. Start FastAPI backend & Streamlit dashboard
uvicorn api.main:app --host 127.0.0.1 --port 8001
streamlit run dashboard/app.py

# 4. Run automated tests
pytest tests/ -v
```
