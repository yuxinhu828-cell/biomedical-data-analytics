"""Reproducible biomedical symptom classification using NumPy and pandas.

The public report contains aggregate metrics only. No row-level values or fitted
models are saved. The study is an exploratory coursework analysis, not diagnosis.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
CLASSES = ("Both", "Depression", "ME/CFS")
NUMERIC = (
    "age", "sleep_quality_index", "brain_fog_level", "physical_pain_score",
    "stress_level", "depression_phq9_score", "fatigue_severity_scale_score",
    "pem_duration_hours", "hours_of_sleep_per_night", "pem_present",
)
CATEGORICAL = ("gender", "work_status", "social_activity_level",
               "exercise_frequency", "meditation_or_mindfulness")
FEATURES = NUMERIC + CATEGORICAL
TARGET = "diagnosis"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(set(header)) != len(header):
        raise ValueError("Empty or duplicate CSV headers")
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def audit(frame):
    """Validate schema and report counts; do not impute or remove records."""
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError("Empty data or duplicate columns")
    missing = [c for c in FEATURES + (TARGET,) if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    data = frame.loc[:, list(FEATURES) + [TARGET]].copy()
    for c in data.columns:
        data[c] = data[c].map(lambda x: x.strip() if isinstance(x, str) else x)
        data[c] = data[c].replace(r"^\s*$", np.nan, regex=True)
    invalid = {}
    for c in NUMERIC:
        converted = pd.to_numeric(data[c], errors="coerce").astype(float)
        invalid[c] = int((data[c].notna() & ~np.isfinite(converted)).sum())
        data[c] = converted.replace([np.inf, -np.inf], np.nan)
    labels = data[TARGET]
    counts = {c: int((labels == c).sum()) for c in CLASSES}
    missing_counts = {c: int(data[c].isna().sum()) for c in FEATURES + (TARGET,)}
    duplicate_features = int(data.duplicated(subset=list(FEATURES), keep=False).sum())
    flags = {
        "negative_age": data.age < 0,
        "negative_pem_duration": data.pem_duration_hours < 0,
        "phq9_outside_0_27": data.depression_phq9_score.notna() & ~data.depression_phq9_score.between(0, 27),
        "sleep_hours_outside_0_24": data.hours_of_sleep_per_night.notna() & ~data.hours_of_sleep_per_night.between(0, 24),
        "nonbinary_pem": data.pem_present.notna() & ~data.pem_present.isin([0, 1]),
    }
    report = {
        "n_rows": len(data), "n_predictors": len(FEATURES),
        "numeric_fields": len(NUMERIC), "categorical_fields": len(CATEGORICAL),
        "class_counts": counts, "missing_counts": missing_counts,
        "missing_predictor_cells": sum(missing_counts[c] for c in FEATURES),
        "predictors_with_missingness": sum(missing_counts[c] > 0 for c in FEATURES),
        "duplicate_feature_records": duplicate_features,
        "duplicate_full_records": int(data.duplicated(keep=False).sum()),
        "invalid_numeric_counts": invalid,
        "range_review_counts": {k: int(v.sum()) for k, v in flags.items()},
        "extra_columns_excluded": len(frame.columns) - len(data.columns),
    }
    errors = []
    if labels.isna().any() or (~labels.isin(CLASSES)).any() or min(counts.values()) < 10:
        errors.append("Invalid labels or insufficient class support")
    if any(invalid.values()) or any(data[c].isna().all() for c in FEATURES):
        errors.append("Invalid numeric data or fully missing predictor")
    if duplicate_features:
        errors.append("Duplicate feature vectors require provenance review")
    report["errors"] = errors
    return data, report


class Preprocessor:
    """Training-only numeric median/scale and categorical one-hot mapping."""
    def __init__(self, excluded=()):
        self.numeric = tuple(c for c in NUMERIC if c not in excluded)
        self.categorical = tuple(c for c in CATEGORICAL if c not in excluded)

    def fit(self, frame):
        values = frame.loc[:, list(self.numeric)].to_numpy(dtype=float)
        med = np.nanmedian(values, axis=0)
        if not np.isfinite(med).all():
            raise ValueError("A training fold has an entirely missing numeric predictor")
        filled = np.where(np.isnan(values), med, values)
        self.median = med
        self.mean = filled.mean(axis=0)
        self.scale = filled.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0
        self.categories = {}
        for c in self.categorical:
            known = sorted(set(frame[c].dropna().astype(str)))
            self.categories[c] = tuple(known)
        return self

    def transform(self, frame):
        values = frame.loc[:, list(self.numeric)].to_numpy(dtype=float)
        filled = np.where(np.isnan(values), self.median, values)
        result = [(filled - self.mean) / self.scale]
        for c, known in self.categories.items():
            series = frame[c].astype("string")
            # Additional explicit missing and unknown-category columns.
            onehot = [(series == level).fillna(False).to_numpy(dtype=float)
                      for level in known]
            onehot.extend([series.isna().to_numpy(dtype=float),
                           (series.notna() & ~series.isin(known)).to_numpy(dtype=float)])
            result.append(np.column_stack(onehot))
        return np.column_stack(result)

    def original_feature_names(self):
        return list(self.numeric) + [c for c, levels in self.categories.items()
                                     for _ in range(len(levels)+2)]


def stratified_holdout(y, seed=SEED):
    rng = np.random.default_rng(seed)
    training, holdout = [], []
    for k in range(len(CLASSES)):
        rows = rng.permutation(np.flatnonzero(y == k))
        n_test = max(1, int(round(len(rows) * 0.2)))
        holdout.extend(rows[:n_test])
        training.extend(rows[n_test:])
    return rng.permutation(training), rng.permutation(holdout)


def stratified_folds(y, n_folds=5, seed=SEED):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for k in range(len(CLASSES)):
        for fold, part in zip(folds, np.array_split(rng.permutation(np.flatnonzero(y == k)), n_folds)):
            fold.extend(part)
    for fold in folds:
        val = np.array(sorted(fold), dtype=int)
        train = np.setdiff1d(np.arange(len(y)), val)
        yield train, val


def weights(y, balanced):
    if not balanced:
        return np.ones(len(y), dtype=float)
    counts = np.bincount(y, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("Class absent from training split")
    return len(y) / (len(CLASSES) * counts[y])


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class Logistic:
    def __init__(self, l2, balanced):
        self.l2, self.balanced = l2, balanced

    def fit(self, x, y):
        x = np.column_stack([np.ones(len(x)), x])
        sw = weights(y, self.balanced)
        # Reference-category multinomial logit eliminates the unidentifiable
        # common shift in class coefficients. Newton steps with line search.
        k, d = len(CLASSES)-1, x.shape[1]
        target = np.eye(len(CLASSES))[y, :k]
        beta = np.zeros((d, k))
        scale = sw / sw.sum()
        reg = np.full(d, self.l2); reg[0] = 0
        def probabilities(b):
            return softmax(np.column_stack([x @ b, np.zeros(len(x))]))
        def objective(b):
            p = probabilities(b)
            return float(-np.sum(scale * np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)))
                         + 0.5 * np.sum(reg[:, None] * b*b))
        self.converged = False
        for iteration in range(100):
            probs = probabilities(beta)[:, :k]
            grad = x.T @ ((probs - target) * scale[:, None]) + reg[:,None] * beta
            if np.linalg.norm(grad) < 1e-6:
                self.converged = True
                break
            hessian = np.empty((k*d, k*d))
            for i in range(k):
                for j in range(k):
                    coefficient = scale * probs[:,i] * ((1 if i==j else 0)-probs[:,j])
                    block = x.T @ (coefficient[:,None] * x)
                    if i==j:
                        block += np.diag(reg)
                    hessian[i*d:(i+1)*d,j*d:(j+1)*d] = block
            direction = np.linalg.solve(hessian, grad.T.reshape(-1)).reshape(k,d).T
            value = objective(beta)
            slope = float((grad * direction).sum())
            step = 1.0
            while step > 1e-8 and objective(beta-step*direction) > value-1e-4*step*slope:
                step *= 0.5
            if step <= 1e-8:
                raise RuntimeError("Logistic line search failed")
            beta -= step * direction
        if not self.converged:
            raise RuntimeError("Logistic optimizer did not meet convergence tolerance")
        self.beta = beta
        return self

    def predict_proba(self, x):
        logits = np.column_stack([np.ones(len(x)), x]) @ self.beta
        return softmax(np.column_stack([logits, np.zeros(len(x))]))


class Tree:
    """Weighted CART classifier using vectorized Gini threshold search."""
    def __init__(self, depth, min_leaf, balanced, rng=None, max_features=None):
        self.depth, self.min_leaf, self.balanced = depth, min_leaf, balanced
        self.rng = np.random.default_rng(SEED) if rng is None else rng
        self.max_features = max_features

    def fit(self, x, y):
        self.x, self.y = x, y
        self.sw = weights(y, self.balanced)
        self.root = self._build(np.arange(len(y)), 0)
        del self.x, self.y, self.sw
        return self

    def _build(self, indices, depth):
        y, sw = self.y[indices], self.sw[indices]
        counts = np.bincount(y, weights=sw, minlength=len(CLASSES))
        # Laplace smoothing yields nonzero class probabilities in terminal nodes.
        probability = (counts + 1) / (counts.sum() + len(CLASSES))
        if depth >= self.depth or len(indices) < 2 * self.min_leaf or np.count_nonzero(counts) == 1:
            return probability
        parent = 1 - (counts @ counts) / counts.sum() ** 2
        features = np.arange(self.x.shape[1])
        if self.max_features is not None:
            features = np.sort(self.rng.choice(features, min(self.max_features, len(features)), replace=False))
        best = None
        for j in features:
            values = self.x[indices, j]
            order = np.argsort(values, kind="stable")
            ordered = values[order]
            possible = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
            possible = possible[(possible >= self.min_leaf) & (possible <= len(indices) - self.min_leaf)]
            if not len(possible):
                continue
            left = np.cumsum(np.eye(len(CLASSES))[y[order]] * sw[order, None], axis=0)[possible-1]
            right = counts - left
            lw, rw = left.sum(axis=1), right.sum(axis=1)
            gain = parent - ((lw - (left * left).sum(axis=1) / lw) +
                             (rw - (right * right).sum(axis=1) / rw)) / counts.sum()
            pos = int(np.argmax(gain))
            if best is None or gain[pos] > best[0] + 1e-12:
                cut = int(possible[pos])
                best = (float(gain[pos]), int(j), float((ordered[cut-1] + ordered[cut]) / 2))
        if best is None or best[0] <= 1e-12:
            return probability
        _, j, cut = best
        mask = self.x[indices, j] <= cut
        return (j, cut, self._build(indices[mask], depth + 1), self._build(indices[~mask], depth + 1))

    def predict_proba(self, x):
        result = np.empty((len(x), len(CLASSES)))
        def walk(node, ix):
            if not len(ix):
                return
            if isinstance(node, np.ndarray):
                result[ix] = node
                return
            j, cut, left, right = node
            mask = x[ix, j] <= cut
            walk(left, ix[mask])
            walk(right, ix[~mask])
        walk(self.root, np.arange(len(x)))
        return result


class Forest:
    def __init__(self, depth, min_leaf, balanced, seed, n_trees=48):
        self.depth, self.min_leaf, self.balanced = depth, min_leaf, balanced
        self.seed, self.n_trees = seed, n_trees

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            # Stratified bootstrap: preserve training-class support.
            boot = np.concatenate([rng.choice(np.flatnonzero(y == k),
                       int((y == k).sum()), replace=True) for k in range(len(CLASSES))])
            rng.shuffle(boot)
            tree = Tree(self.depth, self.min_leaf, self.balanced, rng,
                        max_features=max(1, int(np.sqrt(x.shape[1]))))
            self.trees.append(tree.fit(x[boot], y[boot]))
        return self

    def predict_proba(self, x):
        return np.mean([tree.predict_proba(x) for tree in self.trees], axis=0)


class Majority:
    def fit(self, x, y):
        self.prob = np.bincount(y, minlength=len(CLASSES)) / len(y)
        return self

    def predict_proba(self, x):
        return np.tile(self.prob, (len(x), 1))


def candidates():
    result = [{"family": "Majority baseline"}]
    result += [{"family": "Multinomial logistic", "l2": l2, "balanced": balance}
               for l2 in (0.005, 0.02, 0.1) for balance in (False, True)]
    result += [{"family": "Decision tree", "depth": depth, "min_leaf": leaf, "balanced": balance}
               for depth in (3, 5, 7) for leaf in (8, 15) for balance in (False, True)]
    result += [{"family": "Random forest", "depth": depth, "min_leaf": 6, "balanced": balance}
               for depth in (5, 8) for balance in (False, True)]
    return result


def build(config, seed):
    family = config["family"]
    if family == "Majority baseline":
        return Majority()
    if family == "Multinomial logistic":
        return Logistic(config["l2"], config["balanced"])
    if family == "Decision tree":
        return Tree(config["depth"], config["min_leaf"], config["balanced"])
    if family == "Random forest":
        return Forest(config["depth"], config["min_leaf"], config["balanced"], seed)
    raise ValueError(f"Unknown family: {family}")


def classification_metrics(y, predicted):
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(cm, (y, predicted), 1)
    diag = cm.diagonal()
    precision = np.divide(diag, cm.sum(axis=0), out=np.zeros(len(CLASSES)), where=cm.sum(axis=0)>0)
    recall = np.divide(diag, cm.sum(axis=1), out=np.zeros(len(CLASSES)), where=cm.sum(axis=1)>0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(CLASSES)), where=precision+recall>0)
    return {"accuracy": float(diag.sum()/cm.sum()), "macro_f1": float(f1.mean()),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "confusion_matrix": cm.tolist(),
            "by_class": {c: {"precision": float(precision[k]), "recall": float(recall[k]),
                             "f1": float(f1[k]), "support": int(cm[k].sum()),
                             "false_negatives": int(cm[k].sum()-diag[k])}
                         for k,c in enumerate(CLASSES)}}


def probability_auc(y_binary, scores):
    pos = scores[y_binary]
    neg = scores[~y_binary]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUC requires positives and negatives")
    pairwise = pos[:, None] - neg[None, :]
    return float(((pairwise > 0).sum() + 0.5 * (pairwise == 0).sum()) / pairwise.size)


def bootstrap_ci(y, pred, n=2000, seed=SEED+1):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == k) for k in range(len(CLASSES))]
    summaries = []
    for _ in range(n):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        m = classification_metrics(y[ix], pred[ix])
        summaries.append((m["accuracy"], m["macro_f1"]))
    a = np.array(summaries)
    return {name: np.quantile(a[:, k], [0.025, 0.975]).tolist()
            for k, name in enumerate(("accuracy", "macro_f1"))}


def wilson_accuracy_interval(y, pred, z=1.959963984540054):
    # Wilson score interval remains non-degenerate even at observed 100% accuracy.
    n = len(y); p = float((y == pred).mean()); d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0.0, float(center-half)), min(1.0, float(center+half))]


def split_feature_names(model, pp):
    if not isinstance(model, Tree):
        return []
    names, used = pp.original_feature_names(), set()
    def visit(node):
        if not isinstance(node, np.ndarray):
            used.add(names[node[0]])
            visit(node[2]); visit(node[3])
    visit(model.root)
    return sorted(used)


def run_experiment(data, report, seed=SEED, excluded=()):
    if report["errors"]:
        raise ValueError("; ".join(report["errors"]))
    y = data[TARGET].map({c: k for k, c in enumerate(CLASSES)}).to_numpy(dtype=int)
    train_i, test_i = stratified_holdout(y, seed)
    assert len(np.intersect1d(train_i, test_i)) == 0
    y_train, y_test = y[train_i], y[test_i]
    train = data.iloc[train_i]
    holdout = data.iloc[test_i]
    # Cache only fold-local transforms, not global preprocessing statistics.
    folds = []
    for tr, val in stratified_folds(y_train, seed=seed):
        pp = Preprocessor(excluded).fit(train.iloc[tr])
        folds.append((pp.transform(train.iloc[tr]), y_train[tr],
                      pp.transform(train.iloc[val]), y_train[val]))
    scores = []
    for ci, config in enumerate(candidates()):
        values = []
        for f, (xtr, ytr, xv, yv) in enumerate(folds):
            model = build(config, seed + f).fit(xtr, ytr)
            pred = model.predict_proba(xv).argmax(axis=1)
            values.append(classification_metrics(yv, pred)["macro_f1"])
        scores.append({"config": config, "cv_macro_f1_mean": float(np.mean(values)),
                       "cv_macro_f1_sd": float(np.std(values, ddof=1)),
                       "fold_macro_f1": values})
    # Candidate order is the explicit deterministic tie breaker.
    best_by_family = []
    for family in dict.fromkeys(s["config"]["family"] for s in scores):
        best_by_family.append(max((s for s in scores if s["config"]["family"] == family),
                                  key=lambda s:s["cv_macro_f1_mean"]))
    winner = max(best_by_family, key=lambda s:s["cv_macro_f1_mean"])
    pp = Preprocessor(excluded).fit(train)
    selected = build(winner["config"], seed).fit(pp.transform(train), y_train)
    prob = selected.predict_proba(pp.transform(holdout))
    if not np.allclose(prob.sum(axis=1), 1) or not np.isfinite(prob).all():
        raise ValueError("Invalid predicted probability values")
    pred = prob.argmax(axis=1)
    metrics = classification_metrics(y_test, pred)
    auc = {c: probability_auc(y_test == k, prob[:,k]) for k,c in enumerate(CLASSES)}
    metrics["ovr_auc"] = auc
    metrics["macro_ovr_auc"] = float(np.mean(list(auc.values())))
    metrics["stratified_bootstrap_95ci"] = bootstrap_ci(y_test, pred, seed=seed+1)
    metrics["wilson_accuracy_95ci"] = wilson_accuracy_interval(y_test, pred)
    mecfs = y_test != CLASSES.index("Depression")
    metrics["mecfs_inclusive_recall"] = float((pred[mecfs] != CLASSES.index("Depression")).mean())
    return {
        "study": "Biomedical symptom-pattern classification",
        "seed": seed, "versions": {"python": platform.python_version(),
                                   "numpy": np.__version__, "pandas": pd.__version__},
        "audit": report, "class_order": list(CLASSES),
        "protocol": {"train_size": len(train_i), "holdout_size": len(test_i),
                     "cv_folds": 5, "n_candidate_configs": len(scores),
                     "selection_metric": "macro F1", "bootstrap_replicates": 2000,
                     "excluded_predictors": list(excluded)},
        "cv_comparison": best_by_family, "candidate_results": scores,
        "selected_model": winner, "selected_tree_split_features": split_feature_names(selected, pp),
        "holdout_metrics": metrics,
    }


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("audit")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    train = sub.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--accept-range-flags", action="store_true")
    args = parser.parse_args()
    data, report = audit(read_csv(args.data))
    if args.command == "audit":
        write_json(args.output, report)
        if report["errors"]:
            parser.exit(2, "; ".join(report["errors"])+"\n")
        return
    write_json(args.output_dir / "data_audit.json", report)
    if any(report["range_review_counts"].values()) and not args.accept_range_flags:
        parser.exit(2, "Review potential range anomalies before training.\n")
    results = run_experiment(data, report)
    # Post-hoc sensitivity experiment: five symptom fields with possible label
    # overlap, including the full model's split features. Same holdout means
    # exploratory sensitivity only, not an independent confirmatory result.
    excluded = ("depression_phq9_score", "pem_present", "pem_duration_hours",
                "fatigue_severity_scale_score", "brain_fog_level")
    sensitivity = run_experiment(data, report, excluded=excluded)
    results["sensitivity_analysis"] = {
        "status": "post-hoc exploratory; same holdout; not independent validation",
        **{k: sensitivity[k] for k in ("protocol", "cv_comparison", "candidate_results",
                                      "selected_model", "selected_tree_split_features", "holdout_metrics")},
    }
    write_json(args.output_dir / "summary.json", results)
    # Local-only source fingerprint; not part of the public report.
    write_json(args.output_dir / "private_provenance.json",
               {"sha256": hashlib.sha256(args.data.read_bytes()).hexdigest()})
    print(json.dumps({"selection": results["selected_model"]["config"],
                      "holdout": results["holdout_metrics"],
                      "sensitivity_selection": sensitivity["selected_model"]["config"],
                      "sensitivity_holdout": sensitivity["holdout_metrics"]}, indent=2))


if __name__ == "__main__":
    main()

