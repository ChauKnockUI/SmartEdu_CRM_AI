"""Retrain the six-field offline lead ranking model from the prepared CSV (dataset/leads.csv)."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import pandas as pd

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

FIELDS = [
    "course_interest", "preferred_start", "study_goal",
    "self_reported_channel", "crm_lead_source", "current_occupation",
]


def top_rate(labels, scores):
    """Precision in the top 20% of scores; ties at the boundary share the remaining slots."""
    k = math.ceil(len(labels) * .2)
    boundary = np.partition(scores, -k)[-k]
    above = scores > boundary
    return (labels[above].sum() + (k - above.sum()) * labels[scores == boundary].mean()) / k


def metrics(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    k = math.ceil(len(y) * .2)
    precision = top_rate(y, scores)
    return {"n": len(y), "k": k, "prevalence": float(y.mean()), "precision_top20pct": float(precision),
            "lift_top20pct": float(precision / y.mean()), "average_precision": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)), "brier": float(brier_score_loss(y, scores))}


def benchmark(data, fields):
    train = data.loc[data.split == "train"]
    test = data.loc[data.split == "test"]
    known = {f: set(train[f].value_counts().loc[lambda n: n >= 5].index) - {""} for f in fields}

    def encode(frame):
        rows = []
        for row in frame[fields].to_dict("records"):
            rows.append({f + "=" + v: 1 for f, v in row.items() if v in known[f]})
        return rows

    vectorizer = DictVectorizer()
    train_matrix = vectorizer.fit_transform(encode(train))
    test_matrix = vectorizer.transform(encode(test))
    model = LogisticRegression(max_iter=1000, C=1).fit(train_matrix, train.converted)
    scores = model.predict_proba(test_matrix)[:, 1]
    weights = dict(zip(vectorizer.get_feature_names_out(), model.coef_[0].tolist()))
    intercept = float(model.intercept_[0])
    # Verify standalone JSON scoring on the whole evaluation partition.
    replay = [expit(intercept + sum(weights.get(key, 0.) for key in row)) for row in encode(test)]
    np.testing.assert_allclose(scores, replay, atol=1e-12)
    return {"features": fields, "metrics": metrics(test.converted, scores),
            "test_without_recognized_input": int((test_matrix.getnnz(axis=1) == 0).sum()),
            "weights": weights, "intercept": intercept}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Prepared leads.csv with split and converted columns")
    parser.add_argument("--output", type=Path, default=Path("lead_scoring_six_fields.json"))
    args = parser.parse_args()
    if args.output.resolve() == args.csv.resolve():
        parser.error("Choose a separate output path")
    raw = args.csv.read_bytes()
    data = pd.read_csv(io.BytesIO(raw), keep_default_na=False)
    if list(data.columns) != [*FIELDS, "split", "converted"]:
        raise ValueError("Unexpected input schema")
    if not data["split"].isin(["train", "test", "undated"]).all():
        raise ValueError("Unexpected split")
    if not data["converted"].isin([0, 1]).all():
        raise ValueError("Expected binary Converted labels")
    for split in ("train", "test"):
        if data.loc[data.split == split, "converted"].nunique() != 2:
            raise ValueError(f"Expected both labels in {split}")
    result = benchmark(data, FIELDS)
    artifact = {
        "model_type": "logistic_regression",
        "target": "X Education Converted",
        "use": "offline ranking",
        "encoding": "Use field=value indicators from normalized CSV categories. Missing or unseen values contribute zero.",
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "split_counts": data.split.value_counts().to_dict(),
        **result,
    }
    output = args.output
    output.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output, result["metrics"])


if __name__ == "__main__":
    main()
