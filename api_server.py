"""
api_server.py
--------------
SmartEdu CRM — AI Prediction Microservice

Serves the six-field lead ranker and the student dropout models:

    GET  /                  — Health check, lists available endpoints
    POST /explain-lead-v3   — CRM enrollment profile ranking
    POST /predict-lead-v3   — Equivalent scoring endpoint
    POST /predict-dropout   — Student dropout risk (early warning system)

The older v1 and v2 routes are retained for existing clients.

Run:
    uvicorn api_server:app --reload
    uvicorn api_server:app --host 0.0.0.0 --port 8000

Interactive docs:
    http://127.0.0.1:8000/docs      (Swagger UI)
    http://127.0.0.1:8000/redoc     (ReDoc)
"""

import os
import logging
import joblib
import pandas as pd
from dropout_inference import ACADEMIC_FEATURES, MODEL_VERSIONS, load_dropout_bundle, score_dropout
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lead_intake import load_bundle as load_lead_bundle, assess as assess_lead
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
    "lead_scoring"    : None,
    "lead_scoring_v2" : None,   # CRM route retained; versioned intake artifact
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
        _models["lead_scoring_v2"] = load_lead_bundle()
    except (OSError, ValueError, KeyError, TypeError):
        _models["lead_scoring_v2"] = None
        logger.exception("Cannot load lead intake model")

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

class LeadFeatures(BaseModel):
    """
    Input features for the Lead Scoring prediction.
    Collected from the CRM intake form when a prospective student enquires.
    """
    Lead_Origin    : str   = Field(..., example="Landing Page Submission")
    Lead_Source    : str   = Field(..., example="Google")
    Total_Time_Spent: float = Field(..., example=500, description="Total seconds spent on website")
    Occupation     : str   = Field(..., example="Student")
    Student_Year   : str   = Field(..., example="Year 3",
                                   description="'Year 1'–'Year 4' for students, 'Not Applicable' otherwise")
    Specialization : str   = Field(..., example="Finance Management")
    TotalVisits    : float = Field(..., example=3)
    Page_Views     : float = Field(..., example=2.5, description="Average page views per visit")

class LeadFeaturesV2(BaseModel):
    """
    CRM snapshot accepted by the versioned intake ranker.

    Only supported lead-source and occupation categories enter the learned score.
    Contact evidence identifies the consultation stage. Other snapshot fields
    remain compatible with existing clients and CRM care rules.

    Bối cảnh nghiệp vụ:
    - Lead_Source             : Kênh marketing dẫn khách đến
    - Occupation              : Phân khúc đối tượng (gộp cả năm học SV)
    - Study_Purpose           : Mục tiêu / động lực học tập
    - Course_Interested       : Sản phẩm (khóa học) quan tâm
    - Call_Attempt_Count      : Số lần Sales đã liên hệ (auto từ CRM)
    - Last_Engagement_Status  : Kết quả tương tác gần nhất (auto từ CRM)
    - Days_Since_Created      : Số ngày từ lúc tạo lead (auto tính)
    """
    Lead_Source            : str   = Field(..., example="google_ads",
                                           description="Marketing channel: facebook, google_ads, website_organic, referral, tiktok, other")
    Occupation             : str   = Field(..., example="student_y3_y4",
                                           description="Customer segment: student_y1_y2, student_y3_y4, working_professional, unemployed, parent_enrolling")
    Study_Purpose          : str   = Field(..., example="study_abroad",
                                           description="Learning goal: pass_exam, study_abroad, career_advancement, hobby, company_training")
    Course_Interested      : str   = Field(..., example="ielts",
                                           description="Target course: communication_english, ielts, toeic, frontend, backend_nodejs, data_analysis, kids_english")
    Call_Attempt_Count     : int   = Field(..., ge=0, example=2,
                                           description="Number of contact attempts by Sales (auto-tracked by CRM)")
    Last_Engagement_Status : str   = Field(..., example="positive_interaction",
                                           description="Latest interaction result: not_answering, busy_call_back, interested_need_time, positive_interaction, wrong_number, rejected")
    Days_Since_Created     : int   = Field(..., ge=0, example=3,
                                           description="Days since lead was created in CRM (auto-computed)")


    Has_Contact_Activity: Optional[bool] = None
    Days_Since_Last_Activity: Optional[int] = Field(None, ge=0)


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
        "models_loaded": {k: (v is not None) for k, v in _models.items()},
        "endpoints": [
            {"path": "/predict-lead",    "method": "POST", "description": "Lead scoring v1 (Kaggle features)"},
            {"path": "/predict-lead-v2", "method": "POST", "description": "Lead scoring v2 (CRM business features)"},
            {"path": "/explain-lead-v3", "method": "POST", "description": "Six-field public enrollment ranking"},
            {"path": "/predict-dropout", "method": "POST", "description": "Student dropout early warning"},
        ],
    }


@app.post("/predict-lead", tags=["Lead Scoring v1"], deprecated=True)
def predict_lead(features: LeadFeatures):
    """
    Predict the probability that a prospective student (lead) will convert
    into a paying enrolled student.

    Returns a probability score and a sales action label:
    - **HOT_LEAD**  (>= 80%) — high priority, follow up immediately
    - **WARM_LEAD** (>= 50%) — moderate interest, nurture with content
    - **COLD_LEAD** (<  50%) — low intent, low-touch outreach only
    """
    if _models["lead_scoring"] is None:
        try:
            _models["lead_scoring"] = joblib.load(os.path.join(os.path.dirname(__file__), "ai_models", "lead_scoring_pipeline.pkl"))
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Legacy lead v1 artifact unavailable") from exc

    try:
        input_df = pd.DataFrame([{
            "Lead Origin"                   : features.Lead_Origin,
            "Lead Source"                   : features.Lead_Source,
            "Total Time Spent on Website"   : features.Total_Time_Spent,
            "What is your current occupation": features.Occupation,
            "Specialization"                : features.Specialization,
            "TotalVisits"                   : features.TotalVisits,
            "Page Views Per Visit"          : features.Page_Views,
            "Student_Year"                  : features.Student_Year,
        }])

        prediction  = int(_models["lead_scoring"].predict(input_df)[0])
        probability = float(_models["lead_scoring"].predict_proba(input_df)[0][1])

        if probability >= 0.8:
            label = "HOT_LEAD"
        elif probability >= 0.5:
            label = "WARM_LEAD"
        else:
            label = "COLD_LEAD"

        return {
            "prediction"       : "Converted" if prediction == 1 else "Not Converted",
            "probability_score": round(probability * 100, 2),
            "recommendation"   : label,
        }

    except Exception as e:
        logger.error(f"Lead scoring prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict-lead-v2", tags=["Lead prioritization"], deprecated=True)
@app.post("/explain-lead-v2", tags=["Lead prioritization"], deprecated=True)
def predict_lead_v2(features: LeadFeaturesV2):
    """Both CRM entry points score the same intake profile and return the same attribution."""
    bundle = _models["lead_scoring_v2"]
    if bundle is None:
        raise HTTPException(status_code=503, detail="Lead intake model unavailable")
    try:
        return assess_lead(bundle, features.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code":"insufficient_profile","message":str(exc)}) from exc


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
