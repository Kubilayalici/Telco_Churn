"""Select on training folds, evaluate the selected pipeline once."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.components.data_ingestion import MODEL, ROOT, load_data, split_data
from src.components.data_transformation import make_pipeline


def candidates(extra=False):
    yield "Logistic regression", LogisticRegression(max_iter=1000), {"C": [0.1, 1.0]}
    yield "Random forest", RandomForestClassifier(n_estimators=120, random_state=42), {
        "min_samples_leaf": [5, 15]}
    yield "Histogram boosting", HistGradientBoostingClassifier(random_state=42), {
        "max_leaf_nodes": [7, 15]}
    if extra:
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
        yield "XGBoost", XGBClassifier(random_state=42, n_jobs=1), {"max_depth": [3, 5]}
        yield "CatBoost", CatBoostClassifier(random_seed=42, iterations=300, verbose=False, thread_count=2,
                                             allow_writing_files=False), {"depth": [4, 6]}


def train(X, y, extra=False):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    results, models = {}, {}
    for name, estimator, params in candidates(extra):
        grid = {"classifier__" + key: values for key, values in params.items()}
        search = GridSearchCV(make_pipeline(estimator), grid, scoring="roc_auc",
                              cv=cv, error_score="raise").fit(X, y)
        results[name] = dict(auc=search.best_score_, params=search.best_params_)
        models[name] = search.best_estimator_
    winner = max(results, key=lambda name: results[name]["auc"])
    return winner, models[winner], results


def evaluate(model, X, y, output):
    scores = model.predict_proba(X)[:, 1]
    predicted = (scores >= 0.5).astype(int)
    metrics = dict(roc_auc=roc_auc_score(y, scores), accuracy=accuracy_score(y, predicted),
                   precision=precision_score(y, predicted, zero_division=0),
                   recall=recall_score(y, predicted), f1=f1_score(y, predicted))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    RocCurveDisplay.from_predictions(y, scores, ax=left, curve_kwargs={"color": "#147659"}, name="Churn")
    left.plot([0, 1], [0, 1], "--", color="grey")
    ConfusionMatrixDisplay.from_predictions(y, predicted, ax=right, cmap="Greens",
        display_labels=["Stayed", "Left"], colorbar=False)
    right.set_title("Decision threshold 0.50")
    fig.savefig(output / "evaluation.png", dpi=130)
    plt.close(fig)
    importance = permutation_importance(model, X, y, scoring="roc_auc",
                                        n_repeats=5, random_state=42)
    idx = importance.importances_mean.argsort()[-10:]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(X.columns[idx], importance.importances_mean[idx],
            xerr=importance.importances_std[idx], color="#147659")
    ax.set_xlabel("Decrease in holdout ROC AUC after shuffling (mean ± SD, 5 repeats)")
    fig.savefig(output / "importance.png", dpi=130)
    plt.close(fig)
    return metrics


def main(extra=False):
    X, test, y, labels = split_data(*load_data())
    winner, model, results = train(X, y, extra)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    metrics = evaluate(model, test, labels, reports)
    summary = dict(train_rows=len(X), test_rows=len(test), cv=results,
                   winner=winner, threshold=0.5, test=metrics)
    text = json.dumps(summary, indent=2)
    print(text)
    (reports / "metrics.json").write_text(text + "\n", encoding="utf-8")
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true", help="Include XGBoost and CatBoost")
    with threadpool_limits(limits=1):
        main(parser.parse_args().extra)
