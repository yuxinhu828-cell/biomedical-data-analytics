"""Audit and evaluate a three-class academic symptom dataset.

No row-level predictions or input records are exported. Use authorized data only.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
FOLDS = 5
CLASSES = ["Both", "Depression", "ME/CFS"]
NUMERIC = [
    "age", "sleep_quality_index", "brain_fog_level", "physical_pain_score",
    "stress_level", "depression_phq9_score", "fatigue_severity_scale_score",
    "pem_duration_hours", "hours_of_sleep_per_night", "pem_present",
]
CATEGORICAL = [
    "gender", "work_status", "social_activity_level", "exercise_frequency",
    "meditation_or_mindfulness",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "diagnosis"


def read_input(path):
    """Read CSV without silently mangling repeated headers."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)):
        raise ValueError("Empty or duplicate CSV headers.")
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def audit_data(frame):
    """Return normalized modeling fields and a record-free integrity report."""
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in frame.columns]
    report = {
        "n_rows": len(frame), "n_columns": len(frame.columns),
        "missing_required_columns": missing,
        "extra_column_count": len(set(frame.columns) - set(required)),
        "errors": [], "review_flags": [],
    }
    if frame.columns.duplicated().any():
        report["errors"].append("Duplicate column names.")
    if missing:
        report["errors"].append("Required columns missing.")
    if not len(frame):
        report["errors"].append("No observations.")
    if report["errors"]:
        return None, report

    work = frame[required].copy()
    for col in required:
        work[col] = work[col].map(
            lambda x: x.strip() if isinstance(x, str) else x
        ).replace("", np.nan)
    report["missingness"] = {
        col: {
            "count": int(work[col].isna().sum()),
            "fraction": float(work[col].isna().mean()),
        } for col in required
    }

    invalid = {}
    for col in NUMERIC:
        converted = pd.to_numeric(work[col], errors="coerce").astype(float)
        invalid[col] = int((work[col].notna() & ~np.isfinite(converted)).sum())
        work[col] = converted.replace([np.inf, -np.inf], np.nan)
    report["invalid_numeric_counts"] = invalid
    if any(invalid.values()):
        report["errors"].append("Non-numeric or non-finite numeric field values.")

    for col in CATEGORICAL:
        work[col] = work[col].map(
            lambda x: str(x) if pd.notna(x) else np.nan
        ).astype(object)
    report["fully_missing_features"] = [
        col for col in FEATURES if work[col].isna().all()
    ]
    if report["fully_missing_features"]:
        report["errors"].append("One or more features are entirely missing.")

    labels = work[TARGET]
    report["missing_target_count"] = int(labels.isna().sum())
    report["invalid_target_count"] = int((labels.notna() & ~labels.isin(CLASSES)).sum())
    report["class_counts"] = {
        label: int((labels == label).sum()) for label in CLASSES
    }
    if report["missing_target_count"] or report["invalid_target_count"]:
        report["errors"].append("Target labels are missing or unsupported.")
    if any(count == 0 for count in report["class_counts"].values()):
        report["errors"].append("At least one expected class is absent.")

    report["duplicate_full_records"] = int(work.duplicated(keep=False).sum())
    report["duplicate_feature_records"] = int(
        work.duplicated(subset=FEATURES, keep=False).sum()
    )
    if report["duplicate_feature_records"]:
        report["errors"].append(
            "Duplicate feature vectors require provenance review before splitting."
        )
    flags = {
        "negative_age": work["age"] < 0,
        "negative_pem_duration": work["pem_duration_hours"] < 0,
        "phq9_outside_0_27": ~work["depression_phq9_score"].between(0, 27)
            & work["depression_phq9_score"].notna(),
        "sleep_hours_outside_0_24": ~work["hours_of_sleep_per_night"].between(0, 24)
            & work["hours_of_sleep_per_night"].notna(),
        "nonbinary_pem": ~work["pem_present"].isin([0, 1])
            & work["pem_present"].notna(),
    }
    report["range_review_counts"] = {
        name: int(mask.sum()) for name, mask in flags.items()
    }
    if any(report["range_review_counts"].values()):
        report["review_flags"].append(
            "Potential range or coding anomalies: verify definitions and units."
        )
    return work, report


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def candidates():
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            {"classifier__C": [0.1, 1, 10]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"classifier__max_depth": [3, 5, 7],
             "classifier__min_samples_split": [15, 20]},
        ),
        "support_vector_machine": (
            SVC(class_weight="balanced", probability=True, random_state=SEED),
            {"classifier__C": [0.1, 1, 10], "classifier__gamma": ["scale"]},
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", n_estimators=100,
                                   random_state=SEED, n_jobs=1),
            {"classifier__max_depth": [5, None],
             "classifier__min_samples_split": [2, 10]},
        ),
    }


def evaluate(estimator, X, y):
    pred = estimator.predict(X)
    matrix = confusion_matrix(y, pred, labels=CLASSES)
    details = classification_report(y, pred, labels=CLASSES, output_dict=True,
                                    zero_division=0)
    probability = estimator.predict_proba(X)
    class_order = list(estimator.classes_)
    mecfs = "ME/CFS"
    auc = roc_auc_score((y == mecfs).astype(int), probability[:, class_order.index(mecfs)])
    includes_mecfs = ["ME/CFS", "Both"]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, labels=CLASSES,
                                                  average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, labels=CLASSES,
                                            average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, labels=CLASSES,
                                    average="macro", zero_division=0)),
        "class_order": CLASSES,
        "confusion_matrix": matrix.tolist(),
        "per_class": {label: {
            **details[label],
            "false_negatives": int(matrix[i].sum() - matrix[i, i])
        } for i, label in enumerate(CLASSES)},
        "mecfs_only_roc_auc": float(auc),
        "mecfs_including_comorbidity_recall": float(
            recall_score(y.isin(includes_mecfs), pd.Series(pred).isin(includes_mecfs),
                         zero_division=0)
        ),
    }


def train(frame, model_names=None):
    """Use the holdout only for final evaluation, not candidate selection."""
    X = frame[FEATURES]
    y = frame[TARGET]
    if y.value_counts().min() < FOLDS + 2:
        raise ValueError("Insufficient class support for stratified holdout and CV.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    if y_train.value_counts().min() < FOLDS or set(y_test) != set(CLASSES):
        raise ValueError("Insufficient per-class support after splitting.")
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    model_specs = candidates()
    names = list(model_specs) if model_names is None else list(model_names)
    if not names or any(name not in model_specs for name in names):
        raise ValueError("Choose valid candidate model names.")

    results, searches = {}, {}
    for name in names:
        model, grid = model_specs[name]
        pipeline = Pipeline([("preprocessing", make_preprocessor()), ("classifier", model)])
        search = GridSearchCV(
            pipeline, grid, scoring="f1_macro", cv=cv, refit=True,
            n_jobs=1, error_score="raise",
        )
        search.fit(X_train, y_train)
        searches[name] = search
        results[name] = {
            "mean_cv_macro_f1": float(search.best_score_),
            "cv_std_at_best_setting": float(
                search.cv_results_["std_test_score"][search.best_index_]
            ),
            "best_params": search.best_params_,
        }
    winner = max(names, key=lambda name: results[name]["mean_cv_macro_f1"])
    selected = searches[winner].best_estimator_
    return {
        "protocol": "holdout_v1", "seed": SEED, "test_fraction": 0.2,
        "cv_folds": FOLDS, "selection_metric": "macro_f1",
        "n_train": len(X_train), "n_test": len(X_test),
        "selected_model": winner, "cv_comparison": results,
        "holdout": evaluate(selected, X_test, y_test),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="Write aggregate data-integrity report")
    audit.add_argument("--data", required=True, type=Path)
    audit.add_argument("--output", type=Path, default=Path("reports/data_audit.json"))
    fit = sub.add_parser("train", help="Audit and run a leakage-controlled evaluation")
    fit.add_argument("--data", required=True, type=Path)
    fit.add_argument("--output-dir", type=Path, default=Path("reports"))
    fit.add_argument("--accept-range-flags", action="store_true",
                     help="Acknowledge reviewed range flags; values remain unchanged")
    args = parser.parse_args()
    fingerprint = hashlib.sha256(args.data.read_bytes()).hexdigest()
    raw = read_input(args.data)
    frame, report = audit_data(raw)
    report["input_sha256"] = fingerprint
    out = args.output if args.command == "audit" else args.output_dir / "data_audit.json"
    write_json(out, report)
    print(f"Data audit: {out}")
    if report["errors"]:
        parser.exit(2, "Resolve data audit errors before proceeding.\n")
    if args.command == "train":
        if report["review_flags"] and not args.accept_range_flags:
            parser.exit(2, "Review flagged ranges; acknowledge only after review.\n")
        results = train(frame)
        results["input_sha256"] = fingerprint
        results["range_flags_acknowledged"] = bool(args.accept_range_flags)
        write_json(args.output_dir / "model_evaluation.json", results)
        print(f"Aggregate evaluation: {args.output_dir / 'model_evaluation.json'}")


if __name__ == "__main__":
    main()
