"""Task B: regression-tree and ridge experiments for Assignment 4."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from a4_utils import (
    FEATURE_COLUMNS,
    ROOT,
    load_dataset,
    load_splits,
    regression_cv,
    save_json,
)


TREE_DEPTHS: list[int | None] = [1, 2, 3, 4, 5, 6, None]
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
LASSO_ALPHAS = [0.01, 0.1, 1.0, 10.0]


def make_tree_pipeline(
    *, max_depth: int | None = 3, ccp_alpha: float = 0.0
) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                DecisionTreeRegressor(
                    max_depth=max_depth,
                    ccp_alpha=ccp_alpha,
                    random_state=42,
                ),
            ),
        ]
    )


def make_ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def make_lasso_pipeline(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Lasso(alpha=alpha, max_iter=10000, random_state=42)),
        ]
    )


def tree_structure_by_fold(
    pipeline: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    cv: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    leaves: list[int] = []
    depths: list[int] = []
    for train_idx, _ in cv:
        fitted = clone(pipeline).fit(X[train_idx], y[train_idx])
        tree = fitted.named_steps["model"].tree_
        leaves.append(int(tree.n_leaves))
        depths.append(int(tree.max_depth))
    return {
        "mean_leaves": float(np.mean(leaves)),
        "mean_depth": float(np.mean(depths)),
    }


def coefficient_table(
    alphas: list[float], model_factory: Any
) -> list[dict[str, Any]]:
    _, X, y, _ = load_dataset()
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        fitted = model_factory(alpha).fit(X, y)
        coefficients = fitted.named_steps["model"].coef_
        rows.append(
            {
                "alpha": alpha,
                "coefficients": {
                    feature: float(value)
                    for feature, value in zip(FEATURE_COLUMNS, coefficients)
                },
                "nonzero_count": int(np.count_nonzero(np.abs(coefficients) > 1e-12)),
                "min_abs_coefficient": float(np.min(np.abs(coefficients))),
            }
        )
    return rows


def run_regression(verbose: bool = True) -> dict[str, Any]:
    _, X, y, _ = load_dataset()
    cv = load_splits()

    tree_baseline_pipeline = make_tree_pipeline(max_depth=3)
    ridge_baseline_pipeline = make_ridge_pipeline(1.0)
    baseline = {
        "tree_d3": {
            **regression_cv(tree_baseline_pipeline, X, y, cv),
            **tree_structure_by_fold(tree_baseline_pipeline, X, y, cv),
        },
        "ridge_a1": regression_cv(ridge_baseline_pipeline, X, y, cv),
        "mean_reference": regression_cv(
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("model", DummyRegressor(strategy="mean")),
                ]
            ),
            X,
            y,
            cv,
        ),
    }

    depth_scan: list[dict[str, Any]] = []
    for depth in TREE_DEPTHS:
        pipeline = make_tree_pipeline(max_depth=depth)
        metrics = regression_cv(pipeline, X, y, cv)
        structure = tree_structure_by_fold(pipeline, X, y, cv)
        depth_scan.append(
            {"max_depth": depth, **metrics, **structure}
        )
    best_depth_row = max(depth_scan, key=lambda row: row["r2"])

    # Build the pruning path on the first training fold only. Candidate values
    # from that path are then evaluated on all five fixed folds. This avoids
    # seeding the candidate list with outcome information from validation rows.
    train_idx, _ = cv[0]
    imputer = SimpleImputer(strategy="median").fit(X[train_idx])
    full_tree = DecisionTreeRegressor(random_state=42).fit(
        imputer.transform(X[train_idx]), y[train_idx]
    )
    path = full_tree.cost_complexity_pruning_path(
        imputer.transform(X[train_idx]), y[train_idx]
    )
    positive_alphas = np.unique(path.ccp_alphas[path.ccp_alphas > 0])
    if len(positive_alphas) > 5:
        indices = np.unique(
            np.linspace(0, len(positive_alphas) - 1, 6).astype(int)
        )
        representative_alphas = positive_alphas[indices]
    else:
        representative_alphas = positive_alphas
    candidate_alphas = sorted(
        {0.0, *[float(value) for value in representative_alphas]}
    )

    pruning_scan: list[dict[str, Any]] = []
    for alpha in candidate_alphas:
        pipeline = make_tree_pipeline(max_depth=None, ccp_alpha=alpha)
        metrics = regression_cv(pipeline, X, y, cv)
        structure = tree_structure_by_fold(pipeline, X, y, cv)
        pruning_scan.append(
            {"ccp_alpha": alpha, **metrics, **structure}
        )
    best_pruning_row = max(pruning_scan, key=lambda row: row["r2"])

    ridge_scan: list[dict[str, Any]] = []
    for alpha in RIDGE_ALPHAS:
        ridge_scan.append(
            {"alpha": alpha, **regression_cv(make_ridge_pipeline(alpha), X, y, cv)}
        )
    best_ridge_row = max(ridge_scan, key=lambda row: row["r2"])
    ridge_coefficients = coefficient_table(RIDGE_ALPHAS, make_ridge_pipeline)
    ridge_near_ols = coefficient_table([1e-8], make_ridge_pipeline)[0]

    lasso_scan: list[dict[str, Any]] = []
    for alpha in LASSO_ALPHAS:
        lasso_scan.append(
            {"alpha": alpha, **regression_cv(make_lasso_pipeline(alpha), X, y, cv)}
        )
    lasso_coefficients = coefficient_table(LASSO_ALPHAS, make_lasso_pipeline)

    # The effective tuned tree is the better of a depth-limited and a
    # cost-complexity-pruned tree, selected by cross-validated R2.
    depth_limited_metrics = {
        key: best_depth_row[key] for key in ("r2", "mae", "rmse")
    }
    pruned_metrics = {
        key: best_pruning_row[key] for key in ("r2", "mae", "rmse")
    }
    if pruned_metrics["r2"] > depth_limited_metrics["r2"]:
        tree_choice = "ccp"
        best_tree_metrics = pruned_metrics
    else:
        tree_choice = "depth"
        best_tree_metrics = depth_limited_metrics

    # DummyRegressor is evaluated separately in main.py; these pooled
    # predictions support the regression-as-classifier discussion.
    from sklearn.model_selection import cross_val_predict

    best_ridge_pipeline = make_ridge_pipeline(float(best_ridge_row["alpha"]))
    ridge_oof_predictions = cross_val_predict(
        best_ridge_pipeline, X, y, cv=cv
    )
    if tree_choice == "ccp":
        best_tree_pipeline = make_tree_pipeline(
            max_depth=None, ccp_alpha=float(best_pruning_row["ccp_alpha"])
        )
    else:
        best_tree_pipeline = make_tree_pipeline(
            max_depth=best_depth_row["max_depth"]
        )
    tree_oof_predictions = cross_val_predict(best_tree_pipeline, X, y, cv=cv)

    best_models: OrderedDict[str, dict[str, Any]] = OrderedDict()
    best_models["regression_tree"] = {
        "choice": tree_choice,
        "max_depth": (
            best_depth_row["max_depth"] if tree_choice == "depth" else None
        ),
        "ccp_alpha": (
            best_pruning_row["ccp_alpha"] if tree_choice == "ccp" else 0.0
        ),
        "metrics": best_tree_metrics,
    }
    best_models["ridge"] = {
        "alpha": best_ridge_row["alpha"],
        "metrics": {
            key: best_ridge_row[key] for key in ("r2", "mae", "rmse")
        },
    }

    result = {
        "baseline": baseline,
        "best_models": best_models,
        "depth_scan": depth_scan,
        "pruning_scan": pruning_scan,
        "ridge_scan": ridge_scan,
        "ridge_coefficients": ridge_coefficients,
        "ridge_near_ols": ridge_near_ols,
        "lasso_scan": lasso_scan,
        "lasso_coefficients": lasso_coefficients,
        "pruning_path": {
            "fold": 0,
            "ccp_alphas": [float(value) for value in path.ccp_alphas],
            "candidate_alphas": candidate_alphas,
        },
        "oof": {
            "ridge_predictions": ridge_oof_predictions.tolist(),
            "tree_predictions": tree_oof_predictions.tolist(),
        },
    }

    if verbose:
        print("Task B - regression")
        print(
            f"  baseline tree d=3: R2={baseline['tree_d3']['r2']:.3f}, "
            f"MAE={baseline['tree_d3']['mae']:.3f}"
        )
        print(
            f"  baseline ridge a=1: R2={baseline['ridge_a1']['r2']:.3f}, "
            f"MAE={baseline['ridge_a1']['mae']:.3f}"
        )
        print(
            f"  best tree ({tree_choice}): R2={best_tree_metrics['r2']:.3f}, "
            f"MAE={best_tree_metrics['mae']:.3f}"
        )
        print(
            f"  best ridge alpha={best_ridge_row['alpha']}: "
            f"R2={best_ridge_row['r2']:.3f}, MAE={best_ridge_row['mae']:.3f}"
        )

    save_json(ROOT / "results" / "regression.json", result)
    return result


if __name__ == "__main__":
    run_regression(verbose=True)
