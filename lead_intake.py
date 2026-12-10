"""Intake propensity on the archived education leads dataset. No customer identifiers."""
import json
import math
from pathlib import Path

VERSION = "lead_intake_lr_4"
ARTIFACT = Path(__file__).parent / "ai_models" / "lead_intake_v4.json"
SOURCE = {
    "direct traffic": "direct",
    "google": "search", "google_ads": "search", "pay per click ads": "search",
    "organic search": "organic", "website_organic": "organic",
    "reference": "referral", "referral sites": "referral", "referral": "referral",
    "facebook": "social", "social media": "social",
}
OCCUPATION = {
    "student": "student", "student_y1_y2": "student", "student_y3_y4": "student",
    "working professional": "working", "working_professional": "working",
    "unemployed": "unemployed",
}
FEATURES = {"Source_Group": SOURCE, "Occupation_Group": OCCUPATION}
PROFILES = {"both": list(FEATURES), "source": ["Source_Group"], "occupation": ["Occupation_Group"]}


def groups(source, occupation):
    def normalize(value):
        return str(value).strip().lower()
    return {"Source_Group": SOURCE.get(normalize(source)), "Occupation_Group": OCCUPATION.get(normalize(occupation))}


def profile(row):
    if all(row.values()):
        return "both"
    if row["Source_Group"]:
        return "source"
    if row["Occupation_Group"]:
        return "occupation"
    raise ValueError("Chưa đủ tín hiệu hồ sơ được mô hình hỗ trợ.")


def load_bundle(path=ARTIFACT):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["model_version"] != VERSION or set(data["models"]) != set(PROFILES):
        raise ValueError("Invalid lead intake artifact")
    for key, fields in PROFILES.items():
        model = data["models"][key]
        if set(model["weights"]) != set(fields) or not math.isfinite(model["intercept"]):
            raise ValueError("Invalid intake model coefficients")
        for field in fields:
            if set(model["weights"][field]) != set(FEATURES[field].values()):
                raise ValueError("Incomplete category mapping")
            if not all(math.isfinite(x) for x in model["weights"][field].values()):
                raise ValueError("Non-finite model weight")
    return data


def probability(model, row):
    logit = model["intercept"] + sum(weights[row[field]] for field, weights in model["weights"].items())
    return 1 / (1 + math.exp(-logit))


def assess(bundle, payload):
    row = groups(payload["Lead_Source"], payload["Occupation"])
    mode = profile(row)
    model = bundle["models"][mode]
    p = probability(model, row)
    contact = payload.get("Has_Contact_Activity")
    if contact is None:
        contact = payload.get("Call_Attempt_Count", 0) > 0 or payload.get("Days_Since_Last_Activity") is not None
    explanation = {"positive_factors": [], "negative_factors": []}
    dimensions = {"Source_Group":"Kênh tiếp cận", "Occupation_Group":"Nhóm nghề nghiệp"}
    labels = {"search":"tìm kiếm", "organic":"tìm kiếm tự nhiên", "direct":"truy cập trực tiếp",
              "referral":"giới thiệu", "social":"mạng xã hội", "working":"đang đi làm",
              "student":"sinh viên", "unemployed":"chưa có việc làm"}
    for field in PROFILES[mode]:
        delta = model["weights"][field][row[field]]
        if abs(delta) > 0.001:
            side = "positive_factors" if delta > 0 else "negative_factors"
            explanation[side].append(f"{dimensions[field]}: {labels[row[field]]} (so với mức trung bình trong tập học).")
    return {"model_version": VERSION, "api_contract_version":"lead_scoring_3",
            "score_type":"public_dataset_model_score", "prediction_horizon_days":None,
            "scoring_stage":"post_contact" if contact else "initial", "assessment_basis":"profile_only",
            "active_features":PROFILES[mode], "probability":p, "conversion_probability":p,
            "probability_score":round(p * 100, 2), "prediction":"Converted" if p >= .5 else "Not Converted",
            "recommendation":"HOT_LEAD" if p >= .8 else "WARM_LEAD" if p >= .5 else "COLD_LEAD",
            "action":"Dùng điểm để so sánh hồ sơ; chọn bước chăm sóc theo lịch hẹn và phản hồi thực tế.",
            "explanation":explanation, "explanation_status":"model_coefficients"}
