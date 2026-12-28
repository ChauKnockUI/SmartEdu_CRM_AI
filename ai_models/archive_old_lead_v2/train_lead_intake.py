"""Rebuild with the dedicated AI interpreter. Evaluate once on a fixed person-level holdout."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from lead_intake import ARTIFACT, FEATURES, PROFILES, VERSION, groups, probability, profile

DATA = Path(__file__).parent / "dataset/archive/Lead Scoring.csv"


def fit(part, fields):
    frame = part.dropna(subset=fields)
    columns = [(f, group) for f in fields for group in sorted(set(FEATURES[f].values()))]
    matrix = np.column_stack([(frame[f] == group).astype(int) for f, group in columns])
    lr = LogisticRegression(C=1, max_iter=500).fit(matrix, frame.Converted)
    # Center within each dimension so each explanation is relative to the training mean.
    intercept = float(lr.intercept_[0])
    weights = {}
    for f in fields:
        raw = {v:float(c) for (field,v),c in zip(columns,lr.coef_[0]) if field == f}
        mean = frame[f].map(raw).mean()
        intercept += mean
        weights[f] = {v:c-mean for v,c in raw.items()}
    model = {"weights":weights, "intercept":intercept, "training_rows":len(frame)}
    np.testing.assert_allclose([probability(model,r) for r in frame.to_dict("records")],
                               lr.predict_proba(matrix)[:,1], atol=1e-10)
    return model


def top_rate(labels,scores):
    k=math.ceil(len(labels)*.2)
    boundary=np.partition(scores,-k)[-k]
    above=scores>boundary
    return (labels[above].sum()+(k-above.sum())*labels[scores==boundary].mean())/k


def metrics(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    k = math.ceil(len(y)*.2)
    precision = top_rate(y,scores)
    return {"n":len(y),"k":k,"prevalence":float(y.mean()),"precision_top20pct":float(precision),
            "lift_top20pct":float(precision/y.mean()),"average_precision":float(average_precision_score(y,scores)),
            "roc_auc":float(roc_auc_score(y,scores)),"brier":float(brier_score_loss(y,scores))}


def main():
    df=pd.read_csv(DATA,usecols=["Prospect ID","Converted","Lead Source","What is your current occupation"])
    if df["Prospect ID"].isna().any() or not df["Prospect ID"].is_unique or set(df.Converted)!={0,1}:
        raise ValueError("Expected one observation per prospect with a binary label")
    rows=pd.DataFrame([groups(s,o) for s,o in zip(df["Lead Source"],df["What is your current occupation"])])
    rows["Converted"]=df.Converted
    train,test=train_test_split(rows,test_size=.2,stratify=rows.Converted,random_state=42)
    models={key:fit(train,fields) for key,fields in PROFILES.items()}
    usable=test.dropna(subset=list(FEATURES),how="all")
    prior=float(train.Converted.mean())
    rates=train.groupby("Source_Group").Converted.agg(["sum","count"])
    smooth=((rates["sum"]+20*prior)/(rates["count"]+20)).to_dict()
    records=usable.to_dict("records")
    def mode(r):
        return profile({f:None if pd.isna(r[f]) else r[f] for f in FEATURES})
    pred=[probability(models[mode(r)],r) for r in records]
    baseline=[smooth.get(r["Source_Group"],prior) for r in records]
    # Paired resampling keeps the two ranking methods on the same prospects.
    rng=np.random.default_rng(42)
    y=usable.Converted.to_numpy()
    model_scores, source_scores=np.asarray(pred),np.asarray(baseline)
    deltas=[]
    for _ in range(1000):
        idx=rng.integers(len(y),size=len(y))
        deltas.append(top_rate(y[idx],model_scores[idx])-top_rate(y[idx],source_scores[idx]))
    report={"data":"dataset/archive/Lead Scoring.csv","sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "seed":42,"train":len(train),"holdout":len(test),"scored":len(usable),"abstained":len(test)-len(usable),
            "model":metrics(usable.Converted,pred),"source_only_baseline":metrics(usable.Converted,baseline),
            "random_baseline":metrics(usable.Converted,[prior]*len(usable)),
            "top20_difference_bootstrap_95pct":np.quantile(deltas,[.025,.975]).tolist(),
            "occupation_audit":{str(name):{"holdout_rows":len(group),"scored":int(group[list(FEATURES)].notna().any(axis=1).sum()),
                                             "label_rate":float(group.Converted.mean())}
                                for name,group in test.groupby(test.Occupation_Group.fillna("unknown"))},
            "profile_counts":{m:sum(mode(r)==m for r in records) for m in PROFILES},
            "sklearn":sklearn.__version__}
    # Ship the exact coefficients evaluated on the held-out leads.
    ARTIFACT.write_text(json.dumps({"model_version":VERSION,"models":models,"evaluation":report},
                                   indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
