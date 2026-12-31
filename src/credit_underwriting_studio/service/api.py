"""FastAPI service for credit-underwriting-studio.

Exposes catalog metadata, loan application scoring, PD/LGD/ECL computation,
macro stress testing, run management, and CSV/PDF report generation. All
monetary values use integer cents (Decimal-backed) end-to-end.
"""

from __future__ import annotations

import io
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from credit_underwriting_studio.eda import run_eda, summary_dict
from credit_underwriting_studio.engine import (
    ModelArtifact,
    apply_macro_shock,
    compute_ecl_cents,
    load_artifact,
    portfolio_ecl,
    save_artifact,
    score_applications,
    train_model,
)
from credit_underwriting_studio.ingestion import ingest
from credit_underwriting_studio.service.engine import cents_to_dollars, to_cents

app = FastAPI(title="Credit Underwriting & PD/LGD Risk Studio", version="0.1.0")

ARTIFACTS_DIR = Path("artifacts")
CACHE_DIR = Path("data/cache")
RUNS_DIR = Path("data/runs")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

_MODEL: ModelArtifact | None = None
_MODEL_PATH = ARTIFACTS_DIR / "credit_model.joblib"


class CatalogResponse(BaseModel):
    name: str
    version: str
    monetary_unit: str
    financial_math: str
    endpoints: list[str]


class ScoreRequest(BaseModel):
    application_id: str
    application_ts_utc: str
    borrower_id: str
    income_cents: int
    debt_cents: int
    loan_amount_cents: int
    term_months: int
    credit_score: int
    employment_years: float
    home_owner: str


class ScoreResponse(BaseModel):
    application_id: str
    pd_score: float
    pd_percent: str
    ecl_cents: int
    ecl_dollars: str


class TrainRequest(BaseModel):
    source: str = Field(..., description="Path to raw CSV/Parquet source")
    label_column: str = "defaulted"
    transform_version: str = "v1"


class TrainResponse(BaseModel):
    run_id: str
    pr_auc: float
    roc_auc: float
    brier: float
    total_applications: int
    default_count: int
    default_rate: str
    artifact_path: str


class ECLRequest(BaseModel):
    pd: str
    lgd: str
    ead_cents: int


class ECLResponse(BaseModel):
    ecl_cents: int
    ecl_dollars: str


class ShockRequest(BaseModel):
    pd: str
    lgd: str
    pd_multiplier: str
    lgd_add: str


class ShockResponse(BaseModel):
    shocked_pd: str
    shocked_lgd: str


class RunRecord(BaseModel):
    run_id: str
    created_at_utc: str
    source: str
    total_applications: int
    default_count: int
    default_rate: str
    metrics: dict[str, Any]


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "model_loaded": "yes" if _MODEL is not None else "no"}


@app.get("/v1/catalog", response_model=CatalogResponse)
def catalog() -> CatalogResponse:
    return CatalogResponse(
        name="credit-underwriting-studio",
        version="0.1.0",
        monetary_unit="integer cents",
        financial_math="Decimal / integer minor units only; ECL = PD x LGD x EAD",
        endpoints=[
            "GET /healthz",
            "GET /v1/catalog",
            "POST /v1/train",
            "GET /v1/runs/{run_id}",
            "POST /v1/score",
            "POST /v1/ecl",
            "POST /v1/shock",
            "GET /v1/report.csv",
            "GET /v1/report.pdf",
        ],
    )


@app.post("/v1/train", response_model=TrainResponse)
def train(req: TrainRequest) -> TrainResponse:
    source = Path(req.source)
    if not source.exists():
        raise HTTPException(status_code=404, detail=f"Source not found: {source}")
    result = ingest(source, cache_dir=CACHE_DIR, transform_version=req.transform_version)
    df = pd.read_parquet(result.cache_path)
    eda = run_eda(df)
    artifact = train_model(df, label_column=req.label_column)
    run_id = str(uuid.uuid4())
    artifact_path = ARTIFACTS_DIR / f"credit_model_{run_id}.joblib"
    save_artifact(artifact, artifact_path)
    global _MODEL
    _MODEL = artifact
    run_record = RunRecord(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source=str(source),
        total_applications=eda.total_applications,
        default_count=eda.default_count,
        default_rate=str(eda.default_rate),
        metrics=artifact.metrics,
    )
    (RUNS_DIR / f"{run_id}.json").write_text(json.dumps(asdict(run_record), indent=2))
    return TrainResponse(
        run_id=run_id,
        pr_auc=artifact.metrics["pr_auc"],
        roc_auc=artifact.metrics["roc_auc"],
        brier=artifact.metrics["brier"],
        total_applications=eda.total_applications,
        default_count=eda.default_count,
        default_rate=str(eda.default_rate),
        artifact_path=str(artifact_path),
    )


@app.get("/v1/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run_path = RUNS_DIR / f"{run_id}.json"
    if not run_path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return json.loads(run_path.read_text())


@app.post("/v1/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    global _MODEL
    if _MODEL is None:
        if _MODEL_PATH.exists():
            _MODEL = load_artifact(_MODEL_PATH)
        else:
            raise HTTPException(status_code=400, detail="No trained model available. Call POST /v1/train first.")
    lgd = Decimal("0.45")
    row = {
        "application_id": req.application_id,
        "application_ts_utc": req.application_ts_utc,
        "borrower_id": req.borrower_id,
        "income_cents": req.income_cents,
        "debt_cents": req.debt_cents,
        "loan_amount_cents": req.loan_amount_cents,
        "term_months": req.term_months,
        "credit_score": req.credit_score,
        "employment_years": req.employment_years,
        "home_owner": req.home_owner,
    }
    df = pd.DataFrame([row])
    scored = score_applications(_MODEL, df)
    score_row = scored.iloc[0]
    ecl = compute_ecl_cents(
        Decimal(str(score_row["pd_score"])),
        lgd,
        req.loan_amount_cents,
    )
    return ScoreResponse(
        application_id=req.application_id,
        pd_score=float(score_row["pd_score"]),
        pd_percent=f"{float(score_row['pd_percent'])}%",
        ecl_cents=ecl,
        ecl_dollars=str(cents_to_dollars(Decimal(ecl))),
    )


@app.post("/v1/ecl", response_model=ECLResponse)
def ecl(req: ECLRequest) -> ECLResponse:
    try:
        pd_val = Decimal(req.pd)
        lgd_val = Decimal(req.lgd)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid decimal input: {exc}")
    cents = compute_ecl_cents(pd_val, lgd_val, req.ead_cents)
    return ECLResponse(ecl_cents=cents, ecl_dollars=str(cents_to_dollars(Decimal(cents))))


@app.post("/v1/shock", response_model=ShockResponse)
def shock(req: ShockRequest) -> ShockResponse:
    try:
        pd_val = Decimal(req.pd)
        lgd_val = Decimal(req.lgd)
        mult = Decimal(req.pd_multiplier)
        add = Decimal(req.lgd_add)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid decimal input: {exc}")
    sp, sl = apply_macro_shock(pd_val, lgd_val, mult, add)
    return ShockResponse(shocked_pd=str(sp), shocked_lgd=str(sl))


@app.get("/v1/report.csv")
def report_csv(run_id: str | None = Query(default=None)) -> StreamingResponse:
    run_path = RUNS_DIR / f"{run_id}.json" if run_id else None
    if run_id and not run_path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    rows = []
    if run_id:
        record = json.loads(run_path.read_text())
        rows.append(
            {
                "run_id": record["run_id"],
                "created_at_utc": record["created_at_utc"],
                "source": record["source"],
                "total_applications": record["total_applications"],
                "default_count": record["default_count"],
                "default_rate": record["default_rate"],
                "pr_auc": record["metrics"].get("pr_auc"),
                "roc_auc": record["metrics"].get("roc_auc"),
                "brier": record["metrics"].get("brier"),
            }
        )
    else:
        for p in sorted(RUNS_DIR.glob("*.json")):
            record = json.loads(p.read_text())
            rows.append(
                {
                    "run_id": record["run_id"],
                    "created_at_utc": record["created_at_utc"],
                    "source": record["source"],
                    "total_applications": record["total_applications"],
                    "default_count": record["default_count"],
                    "default_rate": record["default_rate"],
                    "pr_auc": record["metrics"].get("pr_auc"),
                    "roc_auc": record["metrics"].get("roc_auc"),
                    "brier": record["metrics"].get("brier"),
                }
            )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="credit_report.csv"'},
    )


@app.get("/v1/report.pdf")
def report_pdf(run_id: str | None = Query(default=None)) -> StreamingResponse:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=501, detail=f"PDF generation unavailable: {exc}")
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle("Credit Underwriting & PD/LGD Risk Studio Report")
    c.drawString(72, 750, "Credit Underwriting & PD/LGD Risk Studio")
    c.drawString(72, 735, f"Generated: {datetime.now(timezone.utc).isoformat()}")
    c.drawString(72, 720, "Monetary unit: integer cents (Decimal-backed exact math)")
    y = 700
    if run_id:
        run_path = RUNS_DIR / f"{run_id}.json"
        if not run_path.exists():
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        record = json.loads(run_path.read_text())
        c.drawString(72, y, f"Run ID: {record['run_id']}")
        y -= 18
        c.drawString(72, y, f"Source: {record['source']}")
        y -= 18
        c.drawString(72, y, f"Total applications: {record['total_applications']}")
        y -= 18
        c.drawString(72, y, f"Default count: {record['default_count']}")
        y -= 18
        c.drawString(72, y, f"Default rate: {record['default_rate']}")
        y -= 18
        for key, val in record["metrics"].items():
            c.drawString(72, y, f"{key}: {val}")
            y -= 18
    else:
        c.drawString(72, y, "No run specified. Add ?run_id=<id> for a scoped report.")
    c.showPage()
    c.save()
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="credit_report.pdf"'},
    )
