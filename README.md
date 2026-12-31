# Explainable Credit Underwriting & PD/LGD Risk Studio

Production-oriented FinTech and quantitative finance application for credit risk scoring, Expected Credit Loss (ECL) estimation, and macroeconomic stress testing.

## Architecture

```mermaid
flowchart LR
    Raw[Raw loan applications CSV/Parquet] --> Ingest[Ingestion: validate schema, dedupe by application_id, atomic Parquet cache]
    Ingest --> EDA[Statistical EDA: default rate, income/debt, DTI, credit score bands]
    EDA --> Train[ML Engine: LightGBM/logistic PD model]
    Train --> Artifact[Serialized model artifact + deterministic run ID]
    Artifact --> API[FastAPI Decimal API]
    API --> Score[POST /v1/score: PD score + ECL per application]
    API --> ECL[POST /v1/ecl: ECL = PD × LGD × EAD]
    API --> Shock[POST /v1/shock: macro PD/LGD stress test]
    API --> Report[GET /v1/report.csv | /v1/report.pdf]
    API --> UI[Interactive dashboard: PD multiplier & LGD shock sliders]
```

## UI / Dashboard Preview

![Credit Underwriting & PD/LGD Risk Studio Dashboard](docs/assets/dashboard-preview.svg)

The interactive dashboard (`web/index.html`) connects to the FastAPI service at `http://localhost:8000` and provides:

- **KPI cards** with tabular-nums monospace formatting for all currency/percentage figures
- **PD multiplier & LGD shock sliders** with live macro stress-test recomputation
- **Top risk applications table** with credit-grade badges (A–E)
- **CSV and PDF export** tied to the active run ID
- **Dark/light mode support** with high-contrast institutional styling

## Financial Math Policy
All currency values use exact `Decimal` and integer minor units (cents) end-to-end. ECL = PD × LGD × EAD computed in exact integer cents. No unrounded floating-point arithmetic is used for balances, losses, or expected credit calculations.

## Quick Start

```powershell
# 1. Install Python dependencies
pip install fastapi uvicorn pandas scikit-learn joblib pyarrow reportlab
pip install lightgbm  # optional; falls back to logistic regression

# 2. Stage a loan application CSV (see tests/fixtures schema)
#    Place it at data/raw/sample_applications.csv

# 3. Start the API
uvicorn credit_underwriting_studio.service.api:app --reload

# 4. Train a model
curl -X POST http://localhost:8000/v1/train \
  -H "Content-Type: application/json" \
  -d '{"source":"data/raw/sample_applications.csv","label_column":"defaulted","transform_version":"v1"}'

# 5. Score an application
curl -X POST http://localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -d '{"application_id":"a1","application_ts_utc":"2024-01-01T00:00:00Z","borrower_id":"b1","income_cents":6000000,"debt_cents":1200000,"loan_amount_cents":10000000,"term_months":36,"credit_score":720,"employment_years":5,"home_owner":"yes"}'

# 6. Compute ECL
curl -X POST http://localhost:8000/v1/ecl \
  -H "Content-Type: application/json" \
  -d '{"pd":"0.05","lgd":"0.40","ead_cents":100000}'

# 7. Apply macro shock
curl -X POST http://localhost:8000/v1/shock \
  -H "Content-Type: application/json" \
  -d '{"pd":"0.04","lgd":"0.45","pd_multiplier":"1.35","lgd_add":"0.08"}'

# 8. Open the dashboard
#    web/index.html (connects to http://localhost:8000)
```

## Run Tests

```powershell
pip install pytest
python -m pytest tests/ -v
```

## Repository Contents

| Path | Purpose |
|------|---------|
| `src/credit_underwriting_studio/ingestion.py` | Schema validation, dedupe, atomic Parquet cache, retry/backoff |
| `src/credit_underwriting_studio/eda.py` | Default rate, income/debt, DTI, credit score bands |
| `src/credit_underwriting_studio/engine.py` | PD model training, scoring, ECL computation, macro shock |
| `src/credit_underwriting_studio/service/api.py` | FastAPI catalog, train, run, score, ECL, shock, CSV/PDF reports |
| `src/credit_underwriting_studio/service/engine.py` | Decimal cents/dollars conversion helpers |
| `tests/test_full.py` | Unit + API tests for ingestion, EDA, engine, and service |
| `web/index.html` | Interactive dashboard: KPI cards, PD/LGD shock sliders, risk table, CSV/PDF export |
| `docs/methodology.md` | Methodology, cost model, guardrails, disclaimers |

## Repository Structure

```
credit-underwriting-studio/
  CONTEXT.md                 responsibilities, contracts, published URL
  ARCHITECTURE.md            Mermaid data-flow diagram
  README.md                  setup, quick start, tests, structure
  .gitignore                 excludes caches, env, node_modules, pycache
  src/credit_underwriting_studio/
    ingestion.py
    eda.py
    engine.py
    service/api.py
    service/engine.py
  tests/test_full.py
  web/index.html
  docs/methodology.md
  artifacts/                 serialized model artifacts (excluded from Git)
  data/cache/                versioned Parquet cache (excluded from Git)
  .github/workflows/ci.yml   CI test workflow
```

## Disclaimer
Model outputs, stress scenarios, PD/LGD estimates, and ECL figures are analytical demonstrations only and do not constitute credit, lending, or legal advice. Use at your own risk.

## Repository
https://github.com/sashwattrital01-lgtm/credit-underwriting-studio
