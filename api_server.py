"""
api_server.py
--------------
SmartEdu CRM — AI Prediction Microservice

Serves the six-field lead ranker and the student dropout model:

    GET  /                  — Health check, lists available endpoints
    POST /explain-lead-v3   — CRM enrollment profile ranking
    POST /predict-lead-v3   — Equivalent scoring endpoint
    POST /predict-dropout   — Student dropout risk (early warning system)

Run:
    uvicorn api_server:app --reload
    uvicorn api_server:app --host 0.0.0.0 --port 8000

Interactive docs:
    http://127.0.0.1:8000/docs      (Swagger UI)
    http://127.0.0.1:8000/redoc     (ReDoc)
"""

import os
import logging
from dropout_inference import ACADEMIC_FEATURES, MODEL_VERSIONS, load_dropout_bundle, score_dropout
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lead_enrollment import EnrollmentProfile, assess as assess_enrollment, load_bundle as load_enrollment

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title       = "SmartEdu CRM — AI Service",
    description = (
        "Microservice providing AI-powered predictions for the SmartEdu CRM system.\n\n"
        "**Available models:**\n"
        "- **Lead Scoring** — ranks lead profiles using the public enrollment case study\n"
        "- **Dropout Risk** — early warning system detecting students at risk of dropping out"
    ),
    version = "3.0.0",
)

# ---------------------------------------------------------------------------
# Global model registry
# Populated once at startup; all prediction handlers read from here.
# ---------------------------------------------------------------------------
_models: dict = {
    "lead_enrollment" : None,
    "dropout_risk"    : None,
    "dropout_academic_fallback": None,
    "dropout_risk_version": "none",
}


# ---------------------------------------------------------------------------
# Startup: load all trained model pipelines
# ---------------------------------------------------------------------------
@app.on_event("startup")
def _load_models() -> None:
    """Load all .pkl model files into memory when the server starts."""
    base = os.path.dirname(__file__)

    try:
        _models["lead_enrollment"] = load_enrollment()
    except (OSError, ValueError, KeyError, TypeError):
        _models["lead_enrollment"] = None
        logger.exception("Cannot load six-field lead enrollment model")

    # Finance is the primary model; use the academic model only for unknown tuition.
    for key, variant in [("dropout_risk", "uci_academic_finance"),
                         ("dropout_academic_fallback", "uci_academic")]:
        dropout_path = os.path.join(base, "ai_models", "dropout_public", f"{variant}_bundle.pkl")
        try:
            _models[key] = load_dropout_bundle(dropout_path, variant)
            logger.info("Dropout %s loaded.", variant)
        except Exception:
            _models[key] = None
            logger.exception("Cannot load dropout %s bundle", variant)
    _models["dropout_risk_version"] = MODEL_VERSIONS["uci_academic_finance"] if _models["dropout_risk"] else "none"


# ---------------------------------------------------------------------------
# Input schemas (Pydantic models for request body validation)
# ---------------------------------------------------------------------------

class DropoutFeatures(BaseModel):
    """CRM snapshot; unknown tuition selects the academic-only fallback."""
    Average_Score: Optional[float] = Field(..., ge=0, le=10)
    Pass_Rate: float = Field(..., ge=0, le=1)
    Not_Evaluated_Rate: float = Field(..., ge=0, le=1)
    Has_Debt: Optional[Literal[0, 1]] = None
    Tuition_Up_To_Date: Optional[Literal[0, 1]] = None

    class Config:
        extra = "forbid"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["System"])
def health_check():
    """
    Health check endpoint.
    Returns service status and the list of prediction endpoints.
    """
    return {
        "service" : "SmartEdu_CRM_AI_Service",
        "version" : "3.0.0",
        "status"  : "healthy",
        "models_loaded": {k: (v is not None) for k, v in _models.items() if k != "dropout_risk_version"},
        "endpoints": [
            {"path": "/predict-lead-v3", "method": "POST", "description": "Six-field public enrollment ranking"},
            {"path": "/explain-lead-v3", "method": "POST", "description": "Same ranking (alias)"},
            {"path": "/predict-dropout", "method": "POST", "description": "Student dropout early warning"},
        ],
    }


@app.post("/predict-lead-v3", tags=["Lead prioritization"])
@app.post("/explain-lead-v3", tags=["Lead prioritization"])
def predict_lead_v3(features: EnrollmentProfile):
    """Rank a profile against the public enrollment case study."""
    bundle = _models["lead_enrollment"]
    if bundle is None:
        raise HTTPException(status_code=503, detail="Lead enrollment model unavailable")
    try:
        return assess_enrollment(bundle, features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "insufficient_profile", "message": str(exc)}) from exc


@app.post("/predict-dropout", tags=["Early Warning"])
def predict_dropout(features: DropoutFeatures):
    """Use five UCI features when tuition is observed, otherwise three academic features."""
    finance_known = features.Has_Debt is not None and features.Tuition_Up_To_Date is not None
    bundle = _models["dropout_risk" if finance_known else "dropout_academic_fallback"]
    if bundle is None:
        raise HTTPException(status_code=503, detail="Run ai_models/train_dropout_public.py and restart the AI service.")
    try:
        values = features.model_dump()
        if not finance_known:
            values = {key: values[key] for key in ACADEMIC_FEATURES}
        return score_dropout(bundle, values)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
