"""Exploratory data analysis for credit-underwriting-studio.

Computes default rate, income/debt distributions, DTI, credit score bands,
employment statistics, and missingness reports used to gate model training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class EDAReport:
    total_applications: int
    default_count: int
    default_rate: float
    income_mean_cents: float
    income_median_cents: float
    dti_mean: float
    credit_score_mean: float
    credit_score_median: float
    employment_years_mean: float
    missing_income_pct: float
    missing_credit_score_pct: float
    unique_borrowers: int
    credit_score_bands: list[dict[str, Any]]


def load_cache(cache_path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(cache_path)


def run_eda(df: pd.DataFrame) -> EDAReport:
    total = len(df)
    default_col = "defaulted"
    default_count = int(df[default_col].sum()) if default_col in df.columns else 0
    default_rate = default_count / total if total else 0.0

    incomes = df["income_cents"].dropna()
    missing_income_pct = float(df["income_cents"].isna().mean() * 100) if total else 0.0
    missing_credit_score_pct = float(df["credit_score"].isna().mean() * 100) if total else 0.0

    df = df.copy()
    df["dti"] = df["debt_cents"] / df["income_cents"].replace(0, pd.NA)
    dti_mean = float(df["dti"].mean()) if "dti" in df.columns else 0.0

    credit_scores = df["credit_score"].dropna()
    bands = pd.cut(
        credit_scores,
        bins=[0, 580, 669, 739, 799, 850],
        labels=["Deep subprime", "Subprime", "Near-prime", "Prime", "Super-prime"],
    )
    band_df = pd.DataFrame({"band": bands, "defaulted": df.loc[credit_scores.index, "defaulted"]})
    band_summary = band_df.groupby("band", observed=True).agg(
        count=("defaulted", "size"),
        defaults=("defaulted", "sum"),
    )
    band_summary["default_rate"] = (band_summary["defaults"] / band_summary["count"]).round(4)
    bands_list = [
        {
            "band": str(idx),
            "count": int(row["count"]),
            "defaults": int(row["defaults"]),
            "default_rate": float(row["default_rate"]),
        }
        for idx, row in band_summary.iterrows()
    ]

    return EDAReport(
        total_applications=total,
        default_count=default_count,
        default_rate=round(default_rate, 6),
        income_mean_cents=round(float(incomes.mean()), 2) if len(incomes) else 0.0,
        income_median_cents=round(float(incomes.median()), 2) if len(incomes) else 0.0,
        dti_mean=round(dti_mean, 4),
        credit_score_mean=round(float(credit_scores.mean()), 2) if len(credit_scores) else 0.0,
        credit_score_median=round(float(credit_scores.median()), 2) if len(credit_scores) else 0.0,
        employment_years_mean=round(float(df["employment_years"].mean()), 2) if total else 0.0,
        missing_income_pct=round(missing_income_pct, 4),
        missing_credit_score_pct=round(missing_credit_score_pct, 4),
        unique_borrowers=int(df["borrower_id"].nunique()),
        credit_score_bands=bands_list,
    )


def summary_dict(report: EDAReport) -> dict[str, Any]:
    return {
        "total_applications": report.total_applications,
        "default_count": report.default_count,
        "default_rate": report.default_rate,
        "income_mean_cents": report.income_mean_cents,
        "income_median_cents": report.income_median_cents,
        "dti_mean": report.dti_mean,
        "credit_score_mean": report.credit_score_mean,
        "credit_score_median": report.credit_score_median,
        "employment_years_mean": report.employment_years_mean,
        "missing_income_pct": report.missing_income_pct,
        "missing_credit_score_pct": report.missing_credit_score_pct,
        "unique_borrowers": report.unique_borrowers,
        "credit_score_bands": report.credit_score_bands,
    }
