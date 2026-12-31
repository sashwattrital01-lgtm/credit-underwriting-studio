# Architecture — credit-underwriting-studio

```mermaid
flowchart LR
    Raw[Raw loan applications CSV/Parquet] --> Ingest[Ingestion: validate schema, dedupe by application_id, atomic Parquet cache]
    Ingest --> EDA[Statistical EDA: default rate, income/debt distributions, DTI, credit score bands]
    EDA --> Train[ML Engine: LightGBM + logistic regression fallback for PD estimation]
    Train --> Artifact[Serialized model artifact + deterministic run ID]
    Artifact --> API[FastAPI Decimal API: /v1/catalog, /v1/train, /v1/runs/{id}, /v1/score, /v1/ecl, /v1/shock, /v1/report.csv, /v1/report.pdf]
    API --> UI[Interactive dashboard: PD multiplier & LGD shock sliders, KPI cards, risk table, CSV/PDF export]
    API --> ECL[Expected Credit Loss = PD × LGD × EAD in exact integer cents]
```

**Financial math policy:** `Decimal` and integer minor units (cents) end-to-end; no unrounded float currency math.
