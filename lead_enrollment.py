"""Six-field public enrollment ranker, using the training CSV category vocabulary."""
import json
import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

VERSION = "lead_enrollment_lr_6"
ARTIFACT = Path(__file__).parent / "ai_models" / "lead_scoring_six_fields.json"
LABELS = {
    "course_interest": "Khóa quan tâm", "preferred_start": "Thời điểm muốn học",
    "study_goal": "Mục tiêu học", "self_reported_channel": "Kênh khách tự khai",
    "crm_lead_source": "Nguồn CRM", "current_occupation": "Nghề nghiệp",
}
ALIASES = {
    "crm_lead_source": {"google_ads": "google", "website_organic": "organic search", "referral": "reference"},
    # high_school is approximated as student. CRM "other" is left unscored on purpose: the model's
    # "other" weight was learnt from only 16 leads.
    "current_occupation": {"student_y1_y2": "student", "student_y3_y4": "student", "high_school": "student",
                           "working_professional": "working professional", "other": ""},
    "course_interest": {"finance management": "finance_or_accounting", "accounts": "finance_or_accounting"},
    # CRM study_purpose codes. study_abroad and pass_exam are learning goals rather than job goals,
    # so they are approximated as "knowledge gain".
    "study_goal": {"career": "getting better jobs", "improve": "knowledge gain", "hobby": "others",
                   "career_advancement": "required for getting promotion",
                   "study_abroad": "knowledge gain", "pass_exam": "knowledge gain"},
}


class EnrollmentProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    course_interest: str | None = Field(default=None, max_length=255)
    preferred_start: str | None = Field(default=None, max_length=255)
    study_goal: str | None = Field(default=None, max_length=255)
    self_reported_channel: str | None = Field(default=None, max_length=255)
    crm_lead_source: str | None = Field(default=None, max_length=255)
    current_occupation: str | None = Field(default=None, max_length=255)
    has_contact_activity: bool = False


def load_bundle(path=ARTIFACT):
    model = json.loads(path.read_text(encoding="utf-8"))
    if (model["model_type"] != "logistic_regression" or model["target"] != "X Education Converted"
            or model["features"] != list(LABELS) or not math.isfinite(model["intercept"])):
        raise ValueError("Invalid lead enrollment model")
    weights = model["weights"]
    if not isinstance(weights, dict) or {k.partition("=")[0] for k in weights} != set(LABELS):
        raise ValueError("Invalid lead enrollment features")
    for key, weight in weights.items():
        if not key.partition("=")[2] or not math.isfinite(weight):
            raise ValueError("Invalid lead enrollment coefficient")
    return model


def assess(model, profile):
    logit = model["intercept"]
    active = []
    explanation = {"positive_factors": [], "negative_factors": []}
    for field, label in LABELS.items():
        value = (getattr(profile, field) or "").strip().casefold()
        value = ALIASES.get(field, {}).get(value, value)
        weight = model["weights"].get(f"{field}={value}")
        if weight is None:
            continue
        active.append(field)
        logit += weight
        if weight:
            side = "positive_factors" if weight > 0 else "negative_factors"
            explanation[side].append(f"{label}: {value}")
    if not active:
        raise ValueError("Chưa có giá trị hồ sơ thuộc danh mục mô hình đã học.")
    p = 1 / (1 + math.exp(-logit))
    return {
        "model_version": VERSION, "api_contract_version": "lead_scoring_3",
        "score_type": "public_dataset_model_score", "prediction_horizon_days": None,
        "scoring_stage": "post_contact" if profile.has_contact_activity else "initial",
        "assessment_basis": "profile_only", "active_features": active, "probability": p,
        "conversion_probability": p, "probability_score": round(p * 100, 2),
        "prediction": "Converted" if p >= .5 else "Not Converted",
        "recommendation": "HOT_LEAD" if p >= .8 else "WARM_LEAD" if p >= .5 else "COLD_LEAD",
        "explanation": explanation, "explanation_status": "model_coefficients",
    }
