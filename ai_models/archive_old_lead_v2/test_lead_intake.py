import json
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from api_server import app, _models, predict_lead_v2, LeadFeaturesV2
from lead_intake import VERSION, load_bundle


class IntakeContractTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle()
        self.patch = patch.dict(_models,lead_scoring_v2=self.bundle)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.values = dict(Lead_Source="google_ads",Occupation="student_y1_y2",Study_Purpose="pass_exam",
                           Course_Interested="ielts",Call_Attempt_Count=0,Last_Engagement_Status="unknown",
                           Days_Since_Created=3, Has_Contact_Activity=False)

    def score(self, **updates):
        return predict_lead_v2(LeadFeaturesV2(**{**self.values, **updates}))

    def test_live_routes_and_contract(self):
        paths = {r.path:r.endpoint for r in app.routes}
        self.assertIs(paths['/explain-lead-v2'],paths['/predict-lead-v2'])
        result=self.score()
        self.assertEqual(result['model_version'],VERSION)
        self.assertEqual(result['score_type'],'public_dataset_model_score')
        self.assertIsNone(result['prediction_horizon_days'])
        self.assertEqual(result['scoring_stage'],'initial')
        self.assertEqual(result['probability_score'],round(100*result['probability'],2))
        json.dumps(result, allow_nan=False)

    def test_stage_and_non_predictors(self):
        original=self.score()
        result=self.score(Has_Contact_Activity=True,Last_Engagement_Status="rejected",Call_Attempt_Count=99,
                          Study_Purpose="anything",Course_Interested="unknown")
        self.assertEqual(result['scoring_stage'],'post_contact')
        self.assertEqual(result['assessment_basis'],'profile_only')
        self.assertEqual(result['probability'],original['probability'])

    def test_missing_category_selects_reduced_model_or_abstains(self):
        self.assertEqual(self.score(Lead_Source='zalo')['active_features'],['Occupation_Group'])
        self.assertEqual(self.score(Occupation='unknown')['active_features'],['Source_Group'])
        with self.assertRaises(HTTPException) as error:
            self.score(Lead_Source='tiktok',Occupation='parent_enrolling')
        self.assertEqual(error.exception.status_code,422)
        self.assertEqual(error.exception.detail['code'],'insufficient_profile')

    def test_unavailable_model(self):
        with patch.dict(_models,lead_scoring_v2=None), self.assertRaises(HTTPException) as error:
            self.score()
        self.assertEqual(error.exception.status_code,503)
