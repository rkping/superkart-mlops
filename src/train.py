"""Tune gradient boosting on training folds and evaluate once on the held-out rows."""
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import CAT, FEATURES, NUM, ROOT, SEED, SPLITS, TARGET


def metrics(y, pred):
    return {"RMSE": float(root_mean_squared_error(y, pred)), "MAE": float(mean_absolute_error(y, pred)),
            "R2": float(r2_score(y, pred)), "bias_pred_minus_actual": float(np.mean(pred-y))}


def run():
    train, test = [pd.read_csv(SPLITS / f"{s}.csv") for s in ("train", "test")]
    x, y = train[FEATURES], train[TARGET]
    pre = ColumnTransformer([("numeric", SimpleImputer(strategy="median"), NUM),
                             ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CAT)])
    model = Pipeline([("preprocess", pre), ("regressor", GradientBoostingRegressor(random_state=SEED))])
    grid = {"regressor__max_depth": [1, 2, 3], "regressor__n_estimators": [75, 150],
            "regressor__learning_rate": [0.03, 0.08]}
    folds = StratifiedKFold(4, shuffle=True, random_state=SEED).split(x, x.Store_Id)
    search = GridSearchCV(model, grid, scoring="neg_root_mean_squared_error", cv=list(folds),
                          n_jobs=2, error_score="raise").fit(x, y)
    results = pd.DataFrame(search.cv_results_)
    log = results.filter(regex=r"^(param_|rank_test|mean_fit_time|std_test_score)").copy()
    for col in results.filter(regex=r"^(mean|split\d+)_test_score"):
        log[col.replace("test_score", "CV_RMSE")] = -results[col]
    log = log.sort_values("rank_test_score")
    pred = search.predict(test[FEATURES])
    actual = test[TARGET]
    scores = {"global_mean": metrics(actual, np.full(len(test), y.mean())),
              "store_mean": metrics(actual, test.Store_Id.map(train.groupby("Store_Id")[TARGET].mean())),
              "gradient_boosting": metrics(actual, pred)}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    log.to_csv(out / "experiments.csv", index=False)
    details = pd.DataFrame([{"store": store, "n": len(rows), **metrics(actual.iloc[rows], pred[rows])}
                            for store, rows in test.groupby("Store_Id").indices.items()])
    details.to_csv(out / "store_metrics.csv", index=False)
    bundle = {"scores": scores, "parameters": search.best_params_, "best_cv_rmse": -search.best_score_,
              "seed": SEED, "folds": 4, "sklearn": sklearn.__version__, "train_rows": len(x),
              "test_rows": len(test), "source_revision": os.getenv("GITHUB_SHA", "local"),
              "split_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SPLITS.glob("*.csv"))}}
    (out / "metrics.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(log.to_string(index=False)); print(pd.DataFrame(scores).T.round(2).to_string())
    print(details.round(2).to_string(index=False))
    if not np.isfinite(pred).all() or scores["gradient_boosting"]["RMSE"] >= scores["store_mean"]["RMSE"]:
        raise ValueError("Promotion blocked: candidate must beat the store-mean baseline on RMSE")
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, folder / "sales.joblib", compress=3)
    inputs = {"categories": {c: sorted(x[c].dropna().unique()) for c in CAT},
              "numeric": {c: {k: float(v) for k,v in x[c].describe()[["min","50%","max"]].items()} for c in NUM}}
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    print("Promoted best cross-validation model and saved its input contract.")
    return bundle


if __name__ == "__main__":
    run()
