# Methodology — Credit Underwriting & PD/LGD Risk Studio

## Objective
Estimate Probability of Default (PD) for loan applications, apply Loss Given Default (LGD) and Exposure at Default (EAD) to compute Expected Credit Loss (ECL = PD × LGD × EAD), and stress-test portfolio ECL under macroeconomic shocks.

## Data
- One observation = one loan application keyed by `application_id` with timestamp, income (cents), debt (cents), loan amount (cents), term (months), credit score, employment (years), home ownership, and optional `defaulted` label.
- Ingestion validates schema, deduplicates by `application_id`, drops rows missing keys/timestamps/loan amounts, and writes an atomic Parquet cache keyed by raw SHA-256 digest + transform version.
- Bounded retries with linear backoff on transient failures.

## Features
- `income_cents`, `debt_cents`, `loan_amount_cents`, `term_months`, `credit_score`, `employment_years` (median-imputed, standard-scaled)
- `home_owner` (one-hot encoded, unknown categories ignored)
- Derived: debt-to-income (DTI) = debt_cents / income_cents

## Model
- LightGBM classifier with `class_weight="balanced"` when available; falls back to `LogisticRegression`.
- Calibrated with isotonic regression where fold sizes permit.
- Chronological train/validation split; no future leakage.

## Metrics
- PR-AUC, ROC-AUC, Brier score
- Portfolio ECL = Σ(PD_i × LGD × EAD_i) in exact integer cents
- Credit score band default rates for explainability

## Stress Testing
- PD multiplier (e.g., 1.35× for recession)
- LGD additive shock (e.g., +0.08 for collateral value decline)
- LGD capped at 0.95; PD clamped to [0, 1]
- Shocked ECL compared to baseline ECL

## Defaults (illustrative)
- LGD: 0.45 (45%)
- Cost model is not applied; ECL is the primary risk metric

## Guardrails & Disclaimers
- Monetary math uses `Decimal` and integer minor units (cents) end-to-end; no float currency math.
- All outputs are analytical demonstrations, not credit, lending, or legal advice.
- No PII or borrower identifiers are published. Raw caches live in `data/raw/` (excluded from Git).
- Model versions are pinned per run ID; re-training produces a new artifact and run record.
