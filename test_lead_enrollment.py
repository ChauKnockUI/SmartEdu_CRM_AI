import math
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from api_server import _models, app, predict_lead_v3
from lead_enrollment import EnrollmentProfile, VERSION, load_bundle


class EnrollmentEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle()

    def score(self, **fields):
        with patch.dict(_models, lead_enrollment=self.bundle):
            return predict_lead_v3(EnrollmentProfile(**fields))

    def test_public_artifact_and_all_six_fields(self):
        profile = dict(course_interest="finance_or_accounting", preferred_start="immediate",
                       study_goal="knowledge gain", self_reported_channel="email",
                       crm_lead_source="google", current_occupation="student")
        score = self.score(**profile)
        self.assertEqual(score["model_version"], VERSION)
        self.assertEqual(score["active_features"], list(profile))
        expected_logit = self.bundle["intercept"] + sum(self.bundle["weights"][f"{k}={v}"] for k, v in profile.items())
        self.assertAlmostEqual(score["conversion_probability"], 1 / (1 + math.exp(-expected_logit)))
        self.assertIsNone(score["prediction_horizon_days"])
        self.assertEqual(score["score_type"], "public_dataset_model_score")
        paths = {route.path: route.endpoint for route in app.routes}
        self.assertIs(paths["/predict-lead-v3"], paths["/explain-lead-v3"])

    def test_existing_crm_aliases_and_unknowns(self):
        direct = self.score(current_occupation="student", crm_lead_source="google")
        crm = self.score(current_occupation="student_y3_y4", crm_lead_source="google_ads",
                         has_contact_activity=True, course_interest="IELTS")
        self.assertEqual(crm["probability"], direct["probability"])
        self.assertEqual(crm["active_features"], ["crm_lead_source", "current_occupation"])
        self.assertEqual(crm["scoring_stage"], "post_contact")

    def test_crm_study_purpose_aliases(self):
        for crm, public in [("career", "getting better jobs"), ("improve", "knowledge gain"), ("hobby", "others"),
                            ("career_advancement", "required for getting promotion"),
                            ("study_abroad", "knowledge gain"), ("pass_exam", "knowledge gain")]:
            self.assertEqual(self.score(study_goal=crm)["probability"], self.score(study_goal=public)["probability"])

    def test_crm_occupation_aliases(self):
        self.assertEqual(self.score(current_occupation="high_school")["probability"],
                         self.score(current_occupation="student")["probability"])
        self.assertEqual(self.score(current_occupation="unemployed", crm_lead_source="google")["active_features"],
                         ["crm_lead_source", "current_occupation"])
        # CRM "other" must not borrow the weakly estimated "other" weight.
        self.assertEqual(self.score(current_occupation="other", crm_lead_source="google")["active_features"], ["crm_lead_source"])

    def test_no_known_value_and_unavailable_model(self):
        with self.assertRaises(HTTPException) as error:
            self.score(course_interest="IELTS")
        self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(error.exception.detail["code"], "insufficient_profile")
        with patch.dict(_models, lead_enrollment=None), self.assertRaises(HTTPException) as error:
            predict_lead_v3(EnrollmentProfile(current_occupation="student"))
        self.assertEqual(error.exception.status_code, 503)
