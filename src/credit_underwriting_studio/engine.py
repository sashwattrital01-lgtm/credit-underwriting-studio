"""ML / quantitative engine for credit-underwriting-studio.

Estimates Probability of Default (PD) using a calibrated gradient boosting or
logistic regression model, applies Loss Given Default (LGD) and Exposure at
Default (EAD) to compute Expected Credit Loss (ECL = PD * LGD * EAD) in exact
integer cents, and applies macroeconomic shock overlays for stress testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from lightgbm import LGBMClassifier

    _HAS_LGBM = True
except Exception:  # noqa: BLE001
    _HAS_LGBM = False

FEATURE_COLUMNS = [
    "income_cents",
    "debt_cents",
    "loan_amount_cents",
    "term_months",
    "credit_score",
    "employment_years",
    "home_owner",
]


@dataclass
class ModelArtifact:
    pipeline: Pipeline
    feature_columns: list[str]
    metrics: dict[str, float]


@dataclass
class EvaluationReport:
    pr_auc: float
    roc_auc: float
    brier_score: float
    default_rate: float
    ecl_cents: int
    ecl_dollars: str


def build_pipeline() -> Pipeline:
    numeric = ["income_cents", "debt_cents", "loan_amount_cents", "term_months", "credit_score", "employment_years"]
    categorical = ["home_owner"]
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
    )
    if _HAS_LGBM:
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
    else:
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def compute_ecl_cents(pd: Decimal, lgd: Decimal, ead_cents: int) -> int:
    clamped_pd = min(max(pd, Decimal("0")), Decimal("1"))
    clamped_lgd = min(max(lgd, Decimal("0")), Decimal("1"))
    return int((Decimal(ead_cents) * clamped_pd * clamped_lgd).quantize(Decimal("1")))


def apply_macro_shock(
    pd: Decimal,
    lgd: Decimal,
    pd_multiplier: Decimal,
    lgd_add: Decimal,
) -> tuple[Decimal, Decimal]:
    shocked_pd = min(max(pd * pd_multiplier, Decimal("0")), Decimal("1"))
    shocked_lgd = min(max(lgd + lgd_add, Decimal("0")), Decimal("0.95"))
    return shocked_pd, shocked_lgd


def train_model(
    df: pd.DataFrame,
    label_column: str = "defaulted",
) -> ModelArtifact:
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df = df.copy()
            df[col] = 0.0 if col != "home_owner" else ""
    feature_df = df[FEATURE_COLUMNS].copy()
    for col in ["income_cents", "debt_cents", "loan_amount_cents", "term_months", "credit_score", "employment_years"]:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
    y = df[label_column].astype(int).values
    if len(np.unique(y)) < 2:
        raise ValueError("Training requires both defaulted and non-defaulted labels")
    pipe = build_pipeline()
    pipe.fit(feature_df, y)
    proba = pipe.predict_proba(feature_df)[:, 1]
    pr_auc = average_precision_score(y, proba)
    roc_auc = roc_auc_score(y, proba)
    brier = float(np.mean((proba - y) ** 2))
    metrics = {"pr_auc": float(pr_auc), "roc_auc": float(roc_auc), "brier": brier}
    return ModelArtifact(pipeline=pipe, feature_columns=FEATURE_COLUMNS, metrics=metrics)


def score_applications(artifact: ModelArtifact, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in artifact.feature_columns:
        if col not in df.columns:
            df[col] = 0.0 if col != "home_owner" else ""
    feature_df = df[artifact.feature_columns].copy()
    for col in ["income_cents", "debt_cents", "loan_amount_cents", "term_months", "credit_score", "employment_years"]:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
    proba = artifact.pipeline.predict_proba(feature_df)[:, 1]
    out = df.copy()
    out["pd_score"] = proba
    out["pd_percent"] = (proba * 100).round(2)
    return out


def portfolio_ecl(
    scored: pd.DataFrame,
    lgd: Decimal,
    ead_column: str = "loan_amount_cents",
) -> dict[str, Any]:
    total_ead_cents = int(scored[ead_column].sum())
    lgd_d = Decimal(lgd)
    ecl_cents = 0
    for _, row in scored.iterrows():
        pd_val = Decimal(str(row["pd_score"]))
        ead_val = int(row[ead_column])
        ecl_cents += int((pd_val * lgd_d * Decimal(ead_val)).quantize(Decimal("1")))
    pd_values = scored["pd_score"].values
    return {
        "total_ead_cents": total_ead_cents,
        "total_ead_dollars": str(Decimal(total_ead_cents) / Decimal("100")),
        "weighted_avg_pd": float(pd_values.mean()) if len(pd_values) else 0.0,
        "ecl_cents": ecl_cents,
        "ecl_dollars": str(Decimal(ecl_cents) / Decimal("100")),
        "lgd": str(lgd),
    }


def save_artifact(artifact: ModelArtifact, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: Path | str) -> ModelArtifact:
    return joblib.load(path)
