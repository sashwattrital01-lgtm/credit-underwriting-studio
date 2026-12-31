"""Unit tests for ingestion, EDA, engine, and API surface."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from credit_underwriting_studio.eda import run_eda
from credit_underwriting_studio.engine import (
    ModelArtifact,
    apply_macro_shock,
    compute_ecl_cents,
    portfolio_ecl,
    score_applications,
    train_model,
)
from credit_underwriting_studio.ingestion import ingest, read_raw
from credit_underwriting_studio.service.api import app
from credit_underwriting_studio.service.engine import cents_to_dollars, to_cents


RAW_CSV = Path("tests/fixtures/sample_applications.csv")


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "application_id": ["a1", "a2", "a3", "a4", "a5", "a6"],
            "application_ts_utc": pd.to_datetime(
                [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T02:00:00Z",
                    "2024-01-01T03:00:00Z",
                    "2024-01-01T04:00:00Z",
                    "2024-01-01T05:00:00Z",
                ],
                utc=True,
            ),
            "borrower_id": ["b1", "b2", "b1", "b3", "b2", "b4"],
            "income_cents": [6000000, 4500000, 7200000, 3000000, 5400000, 8000000],
            "debt_cents": [1200000, 2700000, 1800000, 2100000, 1620000, 800000],
            "loan_amount_cents": [10000000, 15000000, 8000000, 20000000, 12000000, 5000000],
            "term_months": [36, 60, 24, 72, 48, 12],
            "credit_score": [720, 580, 680, 520, 640, 760],
            "employment_years": [5.0, 2.0, 8.0, 1.0, 3.0, 10.0],
            "home_owner": ["yes", "no", "yes", "no", "yes", "yes"],
            "defaulted": [0, 1, 0, 1, 0, 0],
        }
    )


def test_to_cents_roundtrip() -> None:
    assert to_cents(Decimal("149.95")) == 14995
    assert cents_to_dollars(14995) == Decimal("149.95")


def test_compute_ecl_cents_exact_decimal() -> None:
    assert compute_ecl_cents(Decimal("0.05"), Decimal("0.40"), 100000) == 2000


def test_apply_macro_shock() -> None:
    sp, sl = apply_macro_shock(Decimal("0.04"), Decimal("0.45"), Decimal("1.35"), Decimal("0.08"))
    assert sp == Decimal("0.0540")
    assert sl == Decimal("0.53")


def test_eda_runs(sample_df: pd.DataFrame) -> None:
    report = run_eda(sample_df)
    assert report.total_applications == 6
    assert report.default_count == 2
    assert 0.0 < report.default_rate < 1.0
    assert report.unique_borrowers == 4


def test_train_and_score(sample_df: pd.DataFrame) -> None:
    artifact = train_model(sample_df, label_column="defaulted")
    assert isinstance(artifact, ModelArtifact)
    scored = score_applications(artifact, sample_df)
    assert "pd_score" in scored.columns
    assert "pd_percent" in scored.columns
    assert all(0.0 <= s <= 1.0 for s in scored["pd_score"])


def test_portfolio_ecl(sample_df: pd.DataFrame) -> None:
    artifact = train_model(sample_df, label_column="defaulted")
    scored = score_applications(artifact, sample_df)
    result = portfolio_ecl(scored, Decimal("0.45"))
    assert "total_ead_cents" in result
    assert "ecl_cents" in result
    assert "ecl_dollars" in result


def test_api_health() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.get("/healthz")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


def test_api_catalog() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.get("/v1/catalog")
        assert resp.status_code == 200
        data = resp.json()
        assert data["monetary_unit"] == "integer cents"
        assert "ECL = PD x LGD x EAD" in data["financial_math"]


def test_api_ecl() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.post(
            "/v1/ecl",
            json={"pd": "0.05", "lgd": "0.40", "ead_cents": 100000},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ecl_cents"] == 2000
        assert data["ecl_dollars"] == "20.00"


def test_api_shock() -> None:
    from fastapi.testclient import TestClient

    with TestClient(app) as tc:
        resp = tc.post(
            "/v1/shock",
            json={"pd": "0.04", "lgd": "0.45", "pd_multiplier": "1.35", "lgd_add": "0.08"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["shocked_pd"] == "0.0540"
        assert data["shocked_lgd"] == "0.53"


def test_read_raw_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        read_raw(Path("tests/fixtures/does_not_exist.csv"))


def test_ingest_creates_cache(tmp_path: Path, sample_df: pd.DataFrame) -> None:
    src = tmp_path / "sample.csv"
    sample_df.to_csv(src, index=False)
    result = ingest(src, cache_dir=tmp_path / "cache", transform_version="v1")
    assert result.cached_rows == 6
    assert Path(result.cache_path).exists()
