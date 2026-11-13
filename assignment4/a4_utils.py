"""Shared utilities for Assignment 4.

All learned preprocessing (median imputation and scaling) is kept inside a
Pipeline so that it is fitted separately on every training fold.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline


SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "assignment4-data"
DATA_PATH = DATA_DIR / "heart_cleveland.csv"
SPLIT_PATH = DATA_DIR / "splits.json"
FIGURE_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def load_dataset() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load the 13 features, binary classification target, and regression target."""
    if not DATA_PATH.exists() or not SPLIT_PATH.exists():
        raise FileNotFoundError(
            "Missing course data. Keep assignment4-data/ beside the submitted scripts."
        )
    frame = pd.read_csv(DATA_PATH)
    X = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_reg = frame["num"].to_numpy(dtype=float)
    y_cls = (y_reg > 0).astype(int)
    return frame, X, y_reg, y_cls


def load_splits() -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the fixed course folds as (train_index, test_index) pairs."""
    with SPLIT_PATH.open(encoding="utf-8") as stream:
        folds = json.load(stream)["cleveland"]["folds"]
    n_samples = sum(len(fold) for fold in folds)
    all_indices = np.arange(n_samples)
    return [
        (np.setdiff1d(all_indices, np.asarray(test)), np.asarray(test))
        for test in folds
    ]


def classification_cv(
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    include_train_auc: bool = False,
) -> dict[str, float]:
    """Return fold-averaged classification metrics.

    roc_auc from scikit-learn calls decision_function/predict_proba internally;
    it never receives predict() hard labels.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Precision is ill-defined and being set to 0.0",
            category=UserWarning,
        )
        scores = cross_validate(
            estimator,
            X,
            y,
            cv=list(cv),
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "auc": "roc_auc",
            },
            return_train_score=include_train_auc,
            n_jobs=1,
            error_score="raise",
        )
    result = {
        metric: float(np.mean(scores[f"test_{metric}"]))
        for metric in ("accuracy", "precision", "recall", "f1", "auc")
    }
    if include_train_auc:
        result["train_auc"] = float(np.mean(scores["train_auc"]))
    return result


def regression_cv(
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv: Iterable[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Return fold-averaged R2, MAE, and RMSE."""
    scores = cross_validate(
        estimator,
        X,
        y,
        cv=list(cv),
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
        },
        n_jobs=1,
        error_score="raise",
    )
    return {
        "r2": float(np.mean(scores["test_r2"])),
        "mae": float(-np.mean(scores["test_mae"])),
        "rmse": float(np.sqrt(-np.mean(scores["test_mse"]))),
    }


def training_auc(
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv: Iterable[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Mean in-sample AUC over the five fold-specific fitted pipelines."""
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score

    values: list[float] = []
    for train_idx, _ in cv:
        fitted = clone(estimator).fit(X[train_idx], y[train_idx])
        scores = fitted.decision_function(X[train_idx])
        values.append(float(roc_auc_score(y[train_idx], scores)))
    return float(np.mean(values))


def rounded(values: dict[str, Any], digits: int = 6) -> dict[str, Any]:
    """Recursively round numeric values for JSON output."""
    result: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, dict):
            result[key] = rounded(value, digits)
        elif isinstance(value, (list, tuple)):
            result[key] = [
                rounded(item, digits) if isinstance(item, dict) else item
                for item in value
            ]
        elif isinstance(value, float):
            result[key] = round(value, digits)
        else:
            result[key] = value
    return result


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(rounded(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
