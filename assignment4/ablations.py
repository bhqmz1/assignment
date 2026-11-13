"""Assignment 4, section 4.5 ablations and required comparison experiments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from a4_utils import (
    DATA_DIR,
    ROOT,
    classification_cv,
    load_dataset,
    load_splits,
    regression_cv,
    save_json,
)
from classify import make_svm_pipeline
from regress import make_ridge_pipeline, make_tree_pipeline


def pipeline(model: Any, *, scale: bool, impute: bool = True) -> Pipeline:
    steps: list[tuple[str, Any]] = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def reference_baseline() -> dict[str, Any]:
    """Execute the course baseline so its reference values are not duplicated."""
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "baselines.py", "--json"],
        cwd=DATA_DIR,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    )
    marker = "\n{\n"
    start = proc.stdout.rfind(marker)
    if start < 0:
        raise RuntimeError("Could not locate JSON output from baselines.py")
    return json.loads(proc.stdout[start:].strip())


def reproduce_reference_metrics() -> dict[str, Any]:
    """Run every provided reference model through this assignment's pipeline."""
    _, X, y_reg, y_cls = load_dataset()
    cv = load_splits()
    classifiers = [
        ("KNN (k=5)", KNeighborsClassifier(5), True),
        ("Naive Bayes", GaussianNB(), False),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=3000),
            True,
        ),
        ("SVM (linear)", SVC(kernel="linear"), True),
        ("SVM (RBF)", SVC(), True),
        (
            "Decision Tree (d=3)",
            DecisionTreeClassifier(max_depth=3, random_state=42),
            False,
        ),
    ]
    regressors = [
        ("Linear Regression", LinearRegression(), False),
        ("Ridge (alpha=1)", Ridge(alpha=1.0), True),
        ("Lasso (alpha=0.01)", Lasso(alpha=0.01), True),
        ("SVR (RBF, C=1)", SVR(C=1.0), True),
        (
            "Regression Tree (d=3)",
            DecisionTreeRegressor(max_depth=3, random_state=42),
            False,
        ),
    ]
    mine: dict[str, Any] = {}
    for name, model, scale in classifiers:
        mine[f"cleveland/cls/{name}"] = classification_cv(
            pipeline(model, scale=scale), X, y_cls, cv
        )
    for name, model, scale in regressors:
        mine[f"cleveland/reg/{name}"] = regression_cv(
            pipeline(model, scale=scale), X, y_reg, cv
        )
    return mine


def baseline_check() -> dict[str, Any]:
    reference = reference_baseline()
    reproduced = reproduce_reference_metrics()
    rows: list[dict[str, Any]] = []
    for key, reference_metrics in reference.items():
        for metric, base_value in reference_metrics.items():
            own_value = reproduced[key][metric]
            rows.append(
                {
                    "task": key.split("/")[1],
                    "method": key.split("/", 2)[2],
                    "metric": metric,
                    "reference": float(base_value),
                    "mine": float(own_value),
                    "difference": float(own_value) - float(base_value),
                }
            )
    maximum_abs_difference = max(abs(row["difference"]) for row in rows)
    return {
        "rows": rows,
        "maximum_abs_difference": maximum_abs_difference,
        "within_tolerance": maximum_abs_difference <= 0.01,
    }


def feature_ablation(
    classification: dict[str, Any], regression: dict[str, Any]
) -> list[dict[str, Any]]:
    frame, X, y_reg, y_cls = load_dataset()
    cv = load_splits()
    keep = [column for column in frame.columns if column not in {"ca", "thal", "num"}]
    indices = [list(frame.columns).index(column) for column in keep]
    X_reduced = X[:, indices]

    rows: list[dict[str, Any]] = []
    linear_best = classification["best_models"]["linear"]
    rbf_best = classification["best_models"]["rbf"]
    for kernel, best in (("linear", linear_best), ("rbf", rbf_best)):
        full_pipe = make_svm_pipeline(
            kernel,
            C=float(best["C"]),
            gamma=best["gamma"] if best["gamma"] is not None else "scale",
        )
        reduced_pipe = make_svm_pipeline(
            kernel,
            C=float(best["C"]),
            gamma=best["gamma"] if best["gamma"] is not None else "scale",
        )
        full_metrics = classification_cv(full_pipe, X, y_cls, cv)
        reduced_metrics = classification_cv(reduced_pipe, X_reduced, y_cls, cv)
        for subset, metrics in (
            ("all_13", full_metrics),
            ("without_ca_thal", reduced_metrics),
        ):
            rows.append(
                {
                    "task": "classification",
                    "model": f"SVM-{kernel}",
                    "subset": subset,
                    **metrics,
                }
            )

    best_tree = regression["best_models"]["regression_tree"]
    best_ridge = regression["best_models"]["ridge"]
    tree_pipe = make_tree_pipeline(
        max_depth=best_tree["max_depth"],
        ccp_alpha=float(best_tree["ccp_alpha"]),
    )
    ridge_pipe = make_ridge_pipeline(float(best_ridge["alpha"]))
    for name, fitted_pipe in (
        ("Regression tree", tree_pipe),
        ("Ridge", ridge_pipe),
    ):
        for subset, features in (
            ("all_13", X),
            ("without_ca_thal", X_reduced),
        ):
            rows.append(
                {
                    "task": "regression",
                    "model": name,
                    "subset": subset,
                    **regression_cv(fitted_pipe, features, y_reg, cv),
                }
            )
    return rows


def preprocessing_summary(classification: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scan = classification["standardization_scan"]
    for kernel in ("linear", "rbf"):
        kernel_rows = [row for row in scan if row["kernel"] == kernel]
        for standardized in (True, False):
            candidates = [
                row
                for row in kernel_rows
                if row["standardized"] is standardized
            ]
            best = max(candidates, key=lambda row: row["auc"])
            rows.append(
                {
                    "kernel": kernel,
                    "standardized": standardized,
                    "best_C": best["C"],
                    "auc": best["auc"],
                    "accuracy": best["accuracy"],
                    "f1": best["f1"],
                }
            )
    return rows


def random_split_study(regression: dict[str, Any]) -> dict[str, Any]:
    _, X, y, _ = load_dataset()
    chosen_tree = regression["best_models"]["regression_tree"]
    tree_pipe = make_tree_pipeline(
        max_depth=chosen_tree["max_depth"],
        ccp_alpha=float(chosen_tree["ccp_alpha"]),
    )
    seeds = list(range(10))
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=seed,
            shuffle=True,
        )
        fitted = clone(tree_pipe).fit(X_train, y_train)
        prediction = fitted.predict(X_test)
        grade_counts = np.bincount(
            y_test.astype(int), minlength=5
        ).tolist()
        rows.append(
            {
                "seed": seed,
                "r2": float(r2_score(y_test, prediction)),
                "test_positive_fraction": float((y_test > 0).mean()),
                "test_grade_counts": grade_counts,
                "max_abs_error": float(np.max(np.abs(y_test - prediction))),
            }
        )
    values = np.asarray([row["r2"] for row in rows])
    return {
        "rows": rows,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "std": float(values.std(ddof=1)),
        "mean": float(values.mean()),
        "fixed_cv_r2": float(chosen_tree["metrics"]["r2"]),
    }


def poly_ridge_capacity() -> dict[str, Any]:
    _, X, y, _ = load_dataset()
    cv = load_splits()
    rows: list[dict[str, Any]] = []
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        estimator = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ]
        )
        rows.append({"alpha": alpha, **regression_cv(estimator, X, y, cv)})
    best = max(rows, key=lambda row: row["r2"])
    return {"rows": rows, "best": best}


def regression_as_classifier(
    classification: dict[str, Any], regression: dict[str, Any]
) -> dict[str, Any]:
    _, X, y_reg, y_cls = load_dataset()
    cv = load_splits()
    thresholds = [0.3, 0.5, 0.7, 1.0]
    predictions = {
        "regression_tree": np.asarray(regression["oof"]["tree_predictions"]),
        "ridge": np.asarray(regression["oof"]["ridge_predictions"]),
    }
    result: dict[str, Any] = {"models": {}}
    for name, scores in predictions.items():
        model_result: dict[str, Any] = {
            "auc": float(roc_auc_score(y_cls, scores)),
            "thresholds": [],
        }
        for threshold in thresholds:
            hard = (scores > threshold).astype(int)
            model_result["thresholds"].append(
                {
                    "threshold": threshold,
                    "accuracy": float(accuracy_score(y_cls, hard)),
                    "f1": float(f1_score(y_cls, hard, zero_division=0)),
                    "predicted_positive": int(hard.sum()),
                }
            )
        result["models"][name] = model_result

    linear = classification["best_models"]["linear"]
    svm_pipe = make_svm_pipeline("linear", C=float(linear["C"]))
    continuous = cross_val_predict(
        svm_pipe, X, y_cls, cv=cv, method="decision_function"
    )
    hard = (continuous > 0).astype(int)
    result["svm_linear"] = {
        "auc": float(roc_auc_score(y_cls, continuous)),
        "accuracy": float(accuracy_score(y_cls, hard)),
        "f1": float(f1_score(y_cls, hard, zero_division=0)),
        "C": linear["C"],
    }
    return result


def run_ablations(
    classification: dict[str, Any],
    regression: dict[str, Any],
    verbose: bool = True,
) -> dict[str, Any]:
    result = {
        "baseline_check": baseline_check(),
        "feature_ablation": feature_ablation(classification, regression),
        "preprocessing": preprocessing_summary(classification),
        "random_splits": random_split_study(regression),
        "poly_ridge": poly_ridge_capacity(),
        "regression_as_classifier": regression_as_classifier(
            classification, regression
        ),
    }
    if verbose:
        check = result["baseline_check"]
        print(
            "Ablations - baseline check: "
            f"max |difference|={check['maximum_abs_difference']:.6f}, "
            f"within tolerance={check['within_tolerance']}"
        )
        random_study = result["random_splits"]
        print(
            "  10 random 80/20 tree R2 range: "
            f"{random_study['minimum']:.3f}..{random_study['maximum']:.3f}, "
            f"sd={random_study['std']:.3f}"
        )
        print(
            "  polynomial Ridge best: "
            f"alpha={result['poly_ridge']['best']['alpha']}, "
            f"R2={result['poly_ridge']['best']['r2']:.3f}"
        )
    save_json(ROOT / "results" / "ablations.json", result)
    return result


if __name__ == "__main__":
    from classify import run_classification
    from regress import run_regression

    run_ablations(run_classification(verbose=False), run_regression(verbose=False))
