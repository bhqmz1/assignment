"""Task A: SVM classification experiments for Assignment 4."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from a4_utils import (
    FEATURE_COLUMNS,
    ROOT,
    classification_cv,
    load_dataset,
    load_splits,
    save_json,
)


LINEAR_C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
RBF_C_VALUES = [0.1, 1.0, 10.0, 100.0]
RBF_GAMMA_VALUES = ["scale", 0.01, 0.1, 1.0]


def make_svm_pipeline(
    kernel: str,
    *,
    C: float = 1.0,
    gamma: str | float = "scale",
    scale: bool = True,
) -> Pipeline:
    """Median imputation, optional standardization, and an SVM classifier."""
    steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    params: dict[str, Any] = {"kernel": kernel, "C": C}
    if kernel == "rbf":
        params["gamma"] = gamma
    steps.append(("model", SVC(**params)))
    return Pipeline(steps)


def pooled_classification_report(
    pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Out-of-fold labels/scores used for the confusion matrix and per-class table."""
    continuous = cross_val_predict(
        pipeline, X, y, cv=cv, method="decision_function"
    )
    # For a binary SVC, the zero decision boundary defines predict() exactly.
    hard = (continuous > 0).astype(int)
    hard_auc = float(roc_auc_score(y, hard))
    continuous_auc = float(roc_auc_score(y, continuous))
    labels = [0, 1]
    precision = precision_score(y, hard, labels=labels, average=None, zero_division=0)
    recall = recall_score(y, hard, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y, hard, labels=labels, average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, hard, labels=labels).ravel()
    return {
        "accuracy": float(accuracy_score(y, hard)),
        "hard_auc": hard_auc,
        "continuous_auc": continuous_auc,
        "auc_inflation": continuous_auc - hard_auc,
        "class_metrics": {
            "negative_0": {
                "accuracy": float(accuracy_score(y, hard)),
                "precision": float(precision[0]),
                "recall_sensitivity": float(recall[0]),
                "f1": float(f1[0]),
                "auc_one_vs_rest": float(1.0 - continuous_auc),
            },
            "positive_1": {
                "accuracy": float(accuracy_score(y, hard)),
                "precision": float(precision[1]),
                "recall_sensitivity": float(recall[1]),
                "f1": float(f1[1]),
                "auc_one_vs_rest": continuous_auc,
            },
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
        },
    }


def run_classification(verbose: bool = True) -> dict[str, Any]:
    """Run fixed-hyperparameter, grid-search, and diagnostic classification flows."""
    _, X, _, y = load_dataset()
    cv = load_splits()

    linear_base = make_svm_pipeline("linear", C=1.0)
    rbf_base = make_svm_pipeline("rbf", C=1.0, gamma="scale")
    baseline = {
        "linear": classification_cv(linear_base, X, y, cv),
        "rbf": classification_cv(rbf_base, X, y, cv),
    }

    rbf_grid: list[dict[str, Any]] = []
    for C in RBF_C_VALUES:
        for gamma in RBF_GAMMA_VALUES:
            pipeline = make_svm_pipeline("rbf", C=C, gamma=gamma)
            metrics = classification_cv(
                pipeline, X, y, cv, include_train_auc=True
            )
            train_auc_value = metrics.pop("train_auc")
            rbf_grid.append(
                {
                    "C": C,
                    "gamma": gamma,
                    "train_auc": train_auc_value,
                    **metrics,
                }
            )
    for row in rbf_grid:
        row["gap"] = row["train_auc"] - row["auc"]
    best_rbf = max(rbf_grid, key=lambda row: (row["auc"], -row["gap"]))

    linear_scan: list[dict[str, Any]] = []
    for C in LINEAR_C_VALUES:
        pipeline = make_svm_pipeline("linear", C=C)
        metrics = classification_cv(
            pipeline, X, y, cv, include_train_auc=True
        )
        train_auc = metrics.pop("train_auc")
        linear_scan.append(
            {
                "C": C,
                "train_auc": train_auc,
                **metrics,
                "gap": train_auc - metrics["auc"],
            }
        )
    best_linear = max(linear_scan, key=lambda row: (row["auc"], -row["gap"]))

    rbf_gap_by_gamma: list[dict[str, Any]] = []
    chosen_rbf_C = float(best_rbf["C"])
    for gamma in RBF_GAMMA_VALUES:
        pipeline = make_svm_pipeline("rbf", C=chosen_rbf_C, gamma=gamma)
        metrics = classification_cv(
            pipeline, X, y, cv, include_train_auc=True
        )
        train_auc_value = metrics.pop("train_auc")
        rbf_gap_by_gamma.append(
            {
                "gamma": gamma,
                "train_auc": train_auc_value,
                "cv_auc": metrics["auc"],
                "gap": train_auc_value - metrics["auc"],
            }
        )

    # Holding the selected RBF gamma fixed makes the standardization comparison
    # isolate the effect of scaling while C is scanned.
    scale_scan: list[dict[str, Any]] = []
    for kernel in ("linear", "rbf"):
        for standardize in (True, False):
            for C in (
                LINEAR_C_VALUES if kernel == "linear" else RBF_C_VALUES
            ):
                gamma = best_rbf["gamma"] if kernel == "rbf" else "scale"
                pipeline = make_svm_pipeline(
                    kernel, C=C, gamma=gamma, scale=standardize
                )
                metrics = classification_cv(pipeline, X, y, cv)
                scale_scan.append(
                    {
                        "kernel": kernel,
                        "standardized": standardize,
                        "C": C,
                        "gamma": gamma,
                        "auc": metrics["auc"],
                        "accuracy": metrics["accuracy"],
                        "f1": metrics["f1"],
                    }
                )

    best_models: OrderedDict[str, dict[str, Any]] = OrderedDict()
    best_models["linear"] = {
        "kernel": "linear",
        "C": best_linear["C"],
        "gamma": None,
        "metrics": {
            key: best_linear[key]
            for key in ("accuracy", "precision", "recall", "f1", "auc")
        },
    }
    best_models["rbf"] = {
        "kernel": "rbf",
        "C": best_rbf["C"],
        "gamma": best_rbf["gamma"],
        "metrics": {
            key: best_rbf[key]
            for key in ("accuracy", "precision", "recall", "f1", "auc")
        },
    }
    overall_kernel = max(
        ("linear", "rbf"),
        key=lambda name: best_models[name]["metrics"]["auc"],
    )
    selected = best_models[overall_kernel]
    selected_pipeline = make_svm_pipeline(
        selected["kernel"],
        C=float(selected["C"]),
        gamma=selected["gamma"] if selected["gamma"] is not None else "scale",
    )
    pooled = pooled_classification_report(selected_pipeline, X, y, cv)

    hard_label_diagnostic = {}
    for kernel, pipeline, tuned in (
        ("linear", linear_base, False),
        ("rbf", rbf_base, False),
        (
            "linear",
            make_svm_pipeline("linear", C=float(best_linear["C"])),
            True,
        ),
        (
            "rbf",
            make_svm_pipeline(
                "rbf", C=float(best_rbf["C"]), gamma=best_rbf["gamma"]
            ),
            True,
        ),
    ):
        report = pooled_classification_report(pipeline, X, y, cv)
        hard_label_diagnostic[f"{kernel}_{'tuned' if tuned else 'baseline'}"] = {
            "hard_auc": report["hard_auc"],
            "continuous_auc": report["continuous_auc"],
            "difference": report["auc_inflation"],
        }

    fitted_linear = make_svm_pipeline(
        "linear", C=float(best_linear["C"])
    ).fit(X, y)
    linear_coefficients = {
        feature: float(value)
        for feature, value in zip(
            FEATURE_COLUMNS, fitted_linear.named_steps["model"].coef_[0]
        )
    }

    majority_accuracy = float(max(y.mean(), 1.0 - y.mean()))
    result = {
        "baseline": baseline,
        "best_models": best_models,
        "selected_kernel": overall_kernel,
        "selected_pooled": pooled,
        "rbf_grid": rbf_grid,
        "rbf_gap_by_gamma": rbf_gap_by_gamma,
        "linear_scan": linear_scan,
        "standardization_scan": scale_scan,
        "hard_label_diagnostic": hard_label_diagnostic,
        "linear_coefficients": linear_coefficients,
        "majority_baseline": {
            "accuracy": majority_accuracy,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        },
    }

    if verbose:
        print("Task A - SVM classification")
        for name in ("linear", "rbf"):
            metric = baseline[name]
            print(
                f"  baseline {name:6s}: acc={metric['accuracy']:.3f}, "
                f"F1={metric['f1']:.3f}, AUC={metric['auc']:.3f}"
            )
            selected_metric = best_models[name]["metrics"]
            print(
                f"  tuned    {name:6s}: acc={selected_metric['accuracy']:.3f}, "
                f"F1={selected_metric['f1']:.3f}, AUC={selected_metric['auc']:.3f}"
            )
        print(
            f"  selected kernel: {overall_kernel}; "
            f"CV AUC={selected['metrics']['auc']:.3f}"
        )

    save_json(ROOT / "results" / "classification.json", result)
    return result


if __name__ == "__main__":
    run_classification(verbose=True)
