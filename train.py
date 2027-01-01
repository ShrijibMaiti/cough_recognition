"""Train the Random Forest and SVM baselines -> cough_classifier.pkl and results/baseline_metrics.json

Run from the project root: python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, classification_report, f1_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audio import FEATURE_NAMES, features
from data import CLASSES, SEED, Data

OUT = Path("results")


def window_report(y, pred, score):
    """Scores over 1 s windows. evaluate.py measures whole recordings, which is what the user experiences."""
    cough = y == "cough"
    fpr, recall, _ = roc_curve(cough, score, drop_intermediate=False)
    return {"macro_f1": float(f1_score(y, pred, average="macro")),
            "cough_recall": float((pred[cough] == "cough").mean()),
            "cough_false_positive_rate": float((pred[~cough] == "cough").mean()),
            "cough_average_precision": float(average_precision_score(cough, score)),
            "cough_recall_at_2pct_false_positives": float(recall[fpr <= 0.02].max()),
            "per_class": classification_report(y, pred, output_dict=True, zero_division=0)}


def report_sets(d, sets, scores_of, feature):
    """One window report per test condition; scores_of maps features -> one score per class."""
    out = {}
    for name, recipes in sets.items():
        s, y = scores_of(d.extract(recipes, feature)), d.labels(recipes)
        out[name] = window_report(y, CLASSES[s.argmax(1)], s[:, 0])
    return out


def main():
    OUT.mkdir(exist_ok=True)
    d = Data()
    print({p: len(getattr(d, p)) for p in ("train", "val", "test")}, flush=True)
    fit = [(i, None, 0, None) for i in d.train] + d.noisy_copies(d.train, 2, SEED)
    check = [(i, None, 0, None) for i in d.val] + d.noisy_copies(d.val, 1, SEED + 3)
    X, y, Xv, yv = d.extract(fit, features), d.labels(fit), d.extract(check, features), d.labels(check)
    sets = d.test_sets(d.test)
    mfcc = np.array([n.startswith("mfcc") for n in FEATURE_NAMES])
    forest = RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=3, random_state=SEED)
    svm = make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced", cache_size=1000))
    models = {"random_forest": (forest, "predict_proba"), "svm": (svm, "decision_function")}
    results = {}
    for name, (model, method) in models.items():
        val = {}
        for k, cols in {"mfcc_only": mfcc, "spectral_only": ~mfcc, "all": mfcc | True}.items():     # "all" last: it is kept
            model.fit(X[:, cols], y)
            s = getattr(model, method)(Xv[:, cols])
            val[k] = {"macro_f1": float(f1_score(yv, CLASSES[s.argmax(1)], average="macro")),
                      "cough_average_precision": float(average_precision_score(yv == "cough", s[:, 0]))}
        results[name] = {"validation": val, "test": report_sets(d, sets, getattr(model, method), features)}
        print(name, json.dumps(val), {k: round(v["cough_recall"], 3) for k, v in results[name]["test"].items()}, flush=True)
    forest.n_jobs = None
    joblib.dump({k: m for k, (m, _) in models.items()}, "cough_classifier.pkl", compress=3)
    (OUT / "baseline_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
