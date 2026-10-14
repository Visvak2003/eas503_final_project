# Telco Customer Churn Prediction: End-to-End ML Pipeline

An end-to-end machine learning system that predicts whether a telecom customer will churn. The project covers the full lifecycle: a normalized SQLite database, exploratory analysis, 32 tracked model experiments (MLflow on DagsHub), and a containerized deployment with a **FastAPI** inference service and a **Streamlit** front end, orchestrated with **Docker Compose**.

Built as the final project for **EAS 503** at the University at Buffalo.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-frontend-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![MLflow](https://img.shields.io/badge/MLflow-DagsHub-0194E2)

---

## Highlights

- **Normalized data layer:** the raw CSV is split into a star-style schema (`CustomerDim`, `ServiceDim`, `BillingFact`) in SQLite, and training data is pulled back out with SQL joins.
- **Systematic experimentation:** 4 algorithms × 4 conditions (with/without PCA, with/without Optuna tuning) = 16 runs per round, every run logged to MLflow on DagsHub with its F1 score, parameters and model artifact.
- **Production-style serving:** a FastAPI service with input validation, `/health` and `/predict` endpoints, and container health checks; a Streamlit UI that calls it over an internal Docker network.
- **Deployed model:** Optuna-tuned `RidgeClassifier` (no PCA), **F1 = 0.632** on the churn class.

## Architecture

```mermaid
flowchart LR
    A[Telco CSV<br/>7,043 customers] --> B[(SQLite<br/>CustomerDim · ServiceDim · BillingFact)]
    B -->|SQL JOIN| C[Cleaning + EDA<br/>one-hot encoding]
    C --> D[16 experiments<br/>PCA × Optuna × 4 models]
    D -->|log runs| E[MLflow on DagsHub]
    D --> F[best_model.pkl]
    F --> G[FastAPI<br/>/predict]
    G <--> H[Streamlit UI<br/>:8501]
```

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers and 21 columns covering demographics, subscribed services, contract and billing details, and the target `Churn` (Yes/No).

- Class balance: **26.5% churn** / 73.5% retained, which is why F1 on the churn class is used instead of accuracy.
- 11 rows have a blank `TotalCharges` (brand-new customers with 0 months tenure); these are coerced to numeric and filled with the median.
- After dropping `customerID` and one-hot encoding (`drop_first=True`), the model sees **30 features**.

## Database design

The flat CSV is normalized into three tables keyed on `customerID`:

| Table | Columns |
|---|---|
| `CustomerDim` | `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| `ServiceDim` | `customerID`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| `BillingFact` | `customerID`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `Churn` |

Training DataFrames are rebuilt from the database with a three-way `JOIN`, so the database (not the CSV) is the source of truth for modeling.

## Experiments and results

Each algorithm was evaluated under four conditions on the same 80/20 train/test split (`random_state=42`), with features standardized via `StandardScaler`:

- **PCA:** keep components explaining 95% of variance, or use all features
- **Tuning:** Optuna (10 trials, maximizing F1), or library defaults

All runs are tracked in the [DagsHub MLflow experiment](https://dagshub.com/Visvak2003/Customer_churn.mlflow/#/experiments/0).

### Final round (`Model_training.ipynb`): F1 on the churn class

| Algorithm | PCA, default | PCA, Optuna | No PCA, default | No PCA, Optuna |
|---|---|---|---|---|
| **RidgeClassifier** | 0.5955 | 0.5955 | 0.6311 | **0.6320** ✅ deployed |
| HistGradientBoosting | 0.5625 | 0.5758 | 0.5994 | 0.5976 |
| XGBoost | 0.5660 | 0.5907 | 0.5561 | 0.6045 |
| LightGBM | 0.5650 | 0.5770 | 0.5914 | 0.6047 |

### Earlier round (`16_experiments.ipynb`): F1 on the churn class

| Algorithm | PCA, default | PCA, Optuna | No PCA, default | No PCA, Optuna |
|---|---|---|---|---|
| Logistic Regression | 0.6106 | 0.6113 | 0.6370 | **0.6409** |
| Random Forest | 0.5566 | 0.5511 | 0.5488 | 0.5976 |
| SVC | 0.5872 | 0.5967 | 0.6030 | 0.6006 |
| XGBoost | 0.5391 | 0.5851 | 0.5848 | 0.6124 |

### Takeaways

- **PCA mostly hurt.** In 14 of 16 paired comparisons, skipping PCA gave a higher F1. With mostly one-hot features, compressing to 95% variance discards signal the models can use.
- **Linear models led.** Regularized linear models (Ridge, Logistic Regression) matched or beat the gradient-boosted ensembles on this dataset, while being smaller, faster and easier to explain.
- **Tuning paid off unevenly.** Without PCA, Optuna lifted XGBoost and Random Forest by about 0.05 F1, while Ridge barely moved with `alpha` and HistGradientBoosting was already near its best at defaults.

## Serving

### FastAPI (`api/app.py`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service info and endpoint list |
| `GET` | `/health` | Health status and loaded model/data paths |
| `POST` | `/predict` | Batch predictions with churn probabilities |
| `GET` | `/docs` | Interactive Swagger UI |

The service validates that all 19 raw fields are present and that every categorical value is allowed, then applies the same preprocessing as training (median fill, one-hot encoding aligned to the training columns, standard scaling). Because `RidgeClassifier` has no `predict_proba`, the returned probability is the sigmoid of the model's decision score.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [{
      "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
      "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
      "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
      "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
      "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85
    }]
  }'
```

Response:

```json
{"predictions": [0], "probabilities": [0.4348], "count": 1}
```

### Streamlit (`streamlit/app.py`)

A form grouped into Customer Profile, Services, Billing and Usage & Charges. On **Predict**, it posts the inputs to the FastAPI `/predict` endpoint and shows the churn label and probability.

## Getting started

### Run with Docker Compose (recommended)

Requires Docker with the Compose plugin.

```bash
git clone https://github.com/Visvak2003/eas503_final_project.git
cd eas503_final_project
docker compose up --build
```

Then open **http://localhost:8501**. The FastAPI container is reachable only from inside the Compose network (the Streamlit service calls it at `http://api:8000`); the model file and dataset are mounted into it read-only. Streamlit waits for the API's health check to pass before starting.

### Run locally without Docker

```bash
# Terminal 1: API
cd api
pip install -r requirements.txt
MODEL_PATH=../best_model.pkl \
DATASET_PATH=../WA_Fn-UseC_-Telco-Customer-Churn.csv \
uvicorn app:app --port 8000

# Terminal 2: UI
cd streamlit
pip install -r requirements.txt
API_URL=http://localhost:8000 streamlit run app.py
```

API docs are then at http://localhost:8000/docs.

### Reproduce the experiments

1. Run `EDA.ipynb`. It builds `project_data.db`, loads the data back through SQL joins, cleans it, plots the EDA charts and writes `cleaned_churn_data.csv`.
2. Run `Model_training.ipynb`. It runs the 16 experiments, saves each model to `models/` and logs everything to MLflow on DagsHub. Provide your own DagsHub username and token (for example as the `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` environment variables).
3. Optionally run `ridge_scaler.ipynb` to save a `scaler.pkl` fitted on the training split. If you mount it at `/app/models/scaler.pkl`, the API uses it; otherwise the API fits a scaler on the dataset at startup.

## Project structure

```
eas503_final_project/
├── api/
│   ├── app.py                 # FastAPI inference service
│   ├── Dockerfile
│   └── requirements.txt
├── streamlit/
│   ├── app.py                 # Streamlit front end
│   ├── Dockerfile
│   └── requirements.txt
├── docker-compose.yml         # Orchestrates API + UI
├── dataset_normalize.ipynb    # CSV → normalized SQLite tables
├── data_cleaning.ipynb        # SQL join + cleaning + encoding
├── EDA.ipynb                  # DB build, EDA plots, cleaned dataset
├── 16_experiments.ipynb       # Round 1: LogReg, RF, SVC, XGBoost
├── Model_training.ipynb       # Final round: Ridge, HistGB, XGBoost, LightGBM
├── ridge_scaler.ipynb         # Saves the training-split StandardScaler
├── best_model.pkl             # Deployed model (tuned RidgeClassifier)
└── WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Tech stack

**Data:** pandas, NumPy, SQLite · **Visualization:** Matplotlib, Seaborn · **Modeling:** scikit-learn, XGBoost, LightGBM, Optuna, PCA · **Tracking:** MLflow, DagsHub · **Serving:** FastAPI, Uvicorn, Pydantic, Streamlit · **Deployment:** Docker, Docker Compose

## Next steps

- Tune hyperparameters with cross-validation on the training split, so the test set is used only for the final score.
- Calibrate probabilities (for example with `CalibratedClassifierCV`) so the reported churn probability is a true probability.
- Ship the fitted scaler alongside the model (or save a single scikit-learn `Pipeline`) so serving uses exactly the training-time preprocessing.
- Add threshold tuning and recall-focused metrics, since missing a churner usually costs more than a false alarm.

## Author

**Visvak Sakthivel**, MS in Data Science, University at Buffalo · [GitHub](https://github.com/Visvak2003)
