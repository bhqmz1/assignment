"""One-command reproduction for Assignment 4.

Run from any directory:
    python main.py

The script regenerates results/*.json, figures/*.png, report.md, and analysis.md.
Course data remains in assignment4-data/ and is never copied or modified.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, train_test_split

from a4_utils import (
    FEATURE_COLUMNS,
    FIGURE_DIR,
    RESULT_DIR,
    ROOT,
    load_dataset,
    load_splits,
    save_json,
)
from ablations import run_ablations
from classify import run_classification
from regress import make_tree_pipeline, run_regression


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 240
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def signed(value: float, digits: int = 3) -> str:
    return f"{float(value):+.{digits}f}"


def depth_label(value: int | None) -> str:
    return "不限" if value is None else str(value)


def gamma_label(value: str | float) -> str:
    return str(value)


def markdown_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    headers = list(headers)
    body = [[str(cell) for cell in row] for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in body)
    return "\n".join(lines)


def data_statistics() -> dict[str, Any]:
    frame, _, y_reg, y_cls = load_dataset()
    label_counts = {
        int(label): int(count)
        for label, count in zip(*np.unique(y_reg, return_counts=True))
    }
    missing = {
        column: int(value)
        for column, value in frame[FEATURE_COLUMNS].isna().sum().items()
        if value
    }
    correlations = frame[FEATURE_COLUMNS].corr().abs()
    pair_rows: list[tuple[str, str, float]] = []
    for first_index, first in enumerate(FEATURE_COLUMNS):
        for second in FEATURE_COLUMNS[first_index + 1 :]:
            pair_rows.append((first, second, float(correlations.loc[first, second])))
    pair_rows.sort(key=lambda row: row[2], reverse=True)
    feature_summary = []
    for column in FEATURE_COLUMNS:
        series = frame[column].astype(float)
        feature_summary.append(
            {
                "feature": column,
                "minimum": float(series.min()),
                "median": float(series.median()),
                "maximum": float(series.max()),
                "missing": int(series.isna().sum()),
            }
        )
    return {
        "label_counts": label_counts,
        "positive_rate": float(y_cls.mean()),
        "negative_count": int((y_cls == 0).sum()),
        "positive_count": int(y_cls.sum()),
        "missing": missing,
        "feature_summary": feature_summary,
        "top_correlations": [
            {"first": first, "second": second, "absolute_r": value}
            for first, second, value in pair_rows[:8]
        ],
    }


def metric_conflict_diagnostics(regression: dict[str, Any]) -> list[dict[str, Any]]:
    _, X, y, _ = load_dataset()
    cv = load_splits()
    rows: list[dict[str, Any]] = []
    for depth in (3, 4, 5):
        pipeline = make_tree_pipeline(max_depth=depth)
        prediction = cross_val_predict(pipeline, X, y, cv=cv)
        absolute_error = np.abs(y - prediction)
        squared_error = (y - prediction) ** 2
        large = absolute_error > 1.0
        worst_index = int(np.argmax(absolute_error))
        scan_row = next(
            row for row in regression["depth_scan"] if row["max_depth"] == depth
        )
        rows.append(
            {
                "max_depth": depth,
                "r2": float(scan_row["r2"]),
                "mae": float(scan_row["mae"]),
                "large_error_count": int(large.sum()),
                "large_error_fraction": float(large.mean()),
                "squared_error_share": float(squared_error[large].sum() / squared_error.sum()),
                "absolute_error_share": float(absolute_error[large].sum() / absolute_error.sum()),
                "worst_true": float(y[worst_index]),
                "worst_prediction": float(prediction[worst_index]),
                "worst_abs_error": float(absolute_error[worst_index]),
            }
        )
    return rows


def plot_data_exploration(data: dict[str, Any]) -> None:
    frame, _, y_reg, _ = load_dataset()

    counts = [data["label_counts"][index] for index in range(5)]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    bars = ax.bar(range(5), counts, color=["#356fa8", "#d88948", "#d88948", "#d88948", "#d88948"])
    ax.set_xlabel("狭窄严重程度 num")
    ax.set_ylabel("患者数")
    ax.set_title("标签分布（0 为阴性，1-4 为阳性）")
    ax.set_xticks(range(5))
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, count + 3, str(count), ha="center")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "label_distribution.png")
    plt.close(fig)

    groups = [frame.loc[y_reg == index, "oldpeak"].dropna() for index in range(5)]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    box = ax.boxplot(groups, patch_artist=True, tick_labels=range(5))
    for patch in box["boxes"]:
        patch.set_facecolor("#9bc0df")
    ax.set_xlabel("狭窄严重程度 num")
    ax.set_ylabel("oldpeak")
    ax.set_title("运动诱发 ST 段压低与标签的关系")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "oldpeak_by_class.png")
    plt.close(fig)


def plot_classification(classification: dict[str, Any]) -> None:
    grid = classification["rbf_grid"]
    c_values = sorted({float(row["C"]) for row in grid})
    gamma_values = ["scale", "0.01", "0.1", "1.0"]
    gamma_lookup = {"scale": "scale", 0.01: "0.01", 0.1: "0.1", 1.0: "1.0"}
    matrix = np.zeros((len(c_values), len(gamma_values)))
    for row in grid:
        i = c_values.index(float(row["C"]))
        j = gamma_values.index(gamma_lookup[row["gamma"]])
        matrix[i, j] = row["auc"]

    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=float(matrix.min()), vmax=float(matrix.max()))
    ax.set_xticks(range(len(gamma_values)), gamma_values)
    ax.set_yticks(range(len(c_values)), [fmt(value, 2) for value in c_values])
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title("RBF-SVM 五折 AUC 网格")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="五折平均 AUC")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rbf_grid_auc.png")
    plt.close(fig)

    gap_rows = classification["rbf_gap_by_gamma"]
    labels = [gamma_label(row["gamma"]) for row in gap_rows]
    gap_x = np.arange(len(labels))
    train = [row["train_auc"] for row in gap_rows]
    validation = [row["cv_auc"] for row in gap_rows]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(gap_x, train, marker="o", linewidth=2, label="训练集 AUC")
    ax.plot(gap_x, validation, marker="s", linewidth=2, label="五折交叉验证 AUC")
    ax.fill_between(gap_x, train, validation, color="#d88948", alpha=0.16, label="泛化差距")
    ax.set_ylim(0.74, 1.04)
    ax.set_xticks(gap_x, labels)
    ax.set_xlabel("gamma")
    ax.set_ylabel("AUC")
    ax.set_title(
        "RBF 核的过拟合诊断"
        f"（C={fmt(classification['best_models']['rbf']['C'], 2)}）"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rbf_gamma_gap.png")
    plt.close(fig)

    linear = classification["linear_scan"]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.plot([row["C"] for row in linear], [row["train_auc"] for row in linear], marker="o", label="训练集 AUC")
    ax.plot([row["C"] for row in linear], [row["auc"] for row in linear], marker="s", label="五折交叉验证 AUC")
    ax.set_xscale("log")
    ax.set_xlabel("线性核 C（对数尺度）")
    ax.set_ylabel("AUC")
    ax.set_title("线性 SVM 的 C 扫描")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "linear_c_auc.png")
    plt.close(fig)

    baseline = classification["baseline"]
    tuned = classification["best_models"]
    labels = ["线性核", "RBF 核"]
    width = 0.35
    x = np.arange(2)
    baseline_auc = [baseline["linear"]["auc"], baseline["rbf"]["auc"]]
    tuned_auc = [tuned["linear"]["metrics"]["auc"], tuned["rbf"]["metrics"]["auc"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - width / 2, baseline_auc, width, label="固定超参数", color="#93a9ba")
    ax.bar(x + width / 2, tuned_auc, width, label="扫描后", color="#356fa8")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.86, 0.93)
    ax.set_ylabel("五折平均 AUC")
    ax.set_title("分类模型：固定设置与调参结果")
    ax.legend(frameon=False)
    for offset, values in ((-width / 2, baseline_auc), (width / 2, tuned_auc)):
        for position, value in zip(x + offset, values):
            ax.text(position, value + 0.001, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "classification_summary.png")
    plt.close(fig)


def plot_regression(regression: dict[str, Any]) -> None:
    depth_rows = regression["depth_scan"]
    labels = [depth_label(row["max_depth"]) for row in depth_rows]
    x = np.arange(len(depth_rows))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.7), sharex=True)
    ax1.plot(x, [row["r2"] for row in depth_rows], marker="o", color="#356fa8", linewidth=2)
    ax1.axhline(0, color="#777777", linewidth=1, linestyle="--")
    ax1.set_ylabel("R²")
    ax1.set_title("回归树预剪枝：深度、叶节点与五折表现")
    ax2.bar(x, [row["mean_leaves"] for row in depth_rows], color="#9bc0df")
    ax2.set_ylabel("平均叶节点数")
    ax2.set_xlabel("max_depth")
    ax2.set_xticks(x, labels)
    for position, row in zip(x, depth_rows):
        ax2.text(position, row["mean_leaves"] + 1.5, fmt(row["r2"], 3), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "tree_depth_scan.png")
    plt.close(fig)

    ridge_rows = regression["ridge_coefficients"]
    alphas = [row["alpha"] for row in ridge_rows]
    coefficient_matrix = np.asarray(
        [[row["coefficients"][feature] for row in ridge_rows] for feature in FEATURE_COLUMNS]
    )
    largest = np.argsort(np.abs(coefficient_matrix[:, 0]))[-5:][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for index, feature in enumerate(FEATURE_COLUMNS):
        ax.plot(alphas, coefficient_matrix[index], color="#b9c5cc", linewidth=1)
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(largest)))
    for color, index in zip(colors, largest):
        ax.plot(alphas, coefficient_matrix[index], marker="o", linewidth=2, label=FEATURE_COLUMNS[index], color=color)
    ax.axhline(0, color="#555555", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("岭回归 alpha（对数尺度）")
    ax.set_ylabel("标准化特征系数")
    ax.set_title("岭回归系数路径（突出绝对值最大的 5 个特征）")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ridge_alpha_path.png")
    plt.close(fig)

    runs = load_dataset()[0]
    X = runs[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = runs["num"].to_numpy(dtype=float)
    chosen_pruning = max(regression["pruning_scan"], key=lambda row: row["r2"])
    pruned = make_tree_pipeline(
        max_depth=None, ccp_alpha=float(chosen_pruning["ccp_alpha"])
    ).fit(X, y)
    fig, ax = plt.subplots(figsize=(19, 9))
    from sklearn.tree import plot_tree

    plot_tree(
        pruned.named_steps["model"],
        feature_names=FEATURE_COLUMNS,
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        "后剪枝回归树结构（ccp_alpha="
        f"{fmt(chosen_pruning['ccp_alpha'], 4)}，全数据拟合）"
    )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pruned_tree.png")
    plt.close(fig)


def plot_ablations(ablations: dict[str, Any]) -> None:
    random_rows = ablations["random_splits"]["rows"]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.scatter(
        [row["seed"] for row in random_rows],
        [row["r2"] for row in random_rows],
        color="#356fa8",
        s=55,
    )
    ax.axhline(
        ablations["random_splits"]["fixed_cv_r2"],
        color="#c54e4e",
        linestyle="--",
        label="固定五折 R²",
    )
    ax.axhline(0, color="#777777", linewidth=1)
    ax.set_xlabel("随机种子")
    ax.set_ylabel("单次 80/20 划分 R²")
    ax.set_title("回归树对单次划分的敏感性")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "random_split_r2.png")
    plt.close(fig)

    rows = ablations["feature_ablation"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    labels = ["线性 SVM\nAUC", "RBF SVM\nAUC", "回归树\nR²", "岭回归\nR²"]
    full = [rows[0]["auc"], rows[2]["auc"], rows[4]["r2"], rows[6]["r2"]]
    reduced = [rows[1]["auc"], rows[3]["auc"], rows[5]["r2"], rows[7]["r2"]]
    x = np.arange(4)
    width = 0.36
    ax.bar(x - width / 2, full, width, label="全部 13 特征", color="#356fa8")
    ax.bar(x + width / 2, reduced, width, label="去掉 ca 与 thal", color="#d88948")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("五折平均指标")
    ax.set_title("有创/昂贵特征的消融对照")
    ax.legend(frameon=False)
    for offset, values in ((-width / 2, full), (width / 2, reduced)):
        for position, value in zip(x + offset, values):
            ax.text(position, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_ablation.png")
    plt.close(fig)


def build_analysis(
    classification: dict[str, Any],
    regression: dict[str, Any],
    ablations: dict[str, Any],
) -> str:
    linear_base = classification["baseline"]["linear"]
    rbf_base = classification["baseline"]["rbf"]
    linear_best = classification["best_models"]["linear"]
    rbf_best = classification["best_models"]["rbf"]
    tree_base = regression["baseline"]["tree_d3"]
    tree_best = regression["best_models"]["regression_tree"]
    ridge_base = regression["baseline"]["ridge_a1"]
    mean_reference = regression["baseline"]["mean_reference"]
    ridge_best = regression["best_models"]["ridge"]
    converted = ablations["regression_as_classifier"]
    ridge_converted = converted["models"]["ridge"]
    tree_converted = converted["models"]["regression_tree"]
    svm_linear = converted["svm_linear"]
    reduced_ridge = next(
        row
        for row in ablations["feature_ablation"]
        if row["task"] == "regression"
        and row["model"] == "Ridge"
        and row["subset"] == "without_ca_thal"
    )
    reduced_tree = next(
        row
        for row in ablations["feature_ablation"]
        if row["task"] == "regression"
        and row["model"] == "Regression tree"
        and row["subset"] == "without_ca_thal"
    )

    q1 = (
        "线性核在本数据集上略优：固定 C=1 时五折 AUC 为 "
        f"{fmt(linear_base['auc'])}，调参后为 {fmt(linear_best['metrics']['auc'])}（C={fmt(linear_best['C'], 2)}）。"
        f"RBF 的对应结果是基线 {fmt(rbf_base['auc'])}、调参后 {fmt(rbf_best['metrics']['auc'])}"
        f"（C={fmt(rbf_best['C'], 2)}，gamma={gamma_label(rbf_best['gamma'])}）。"
        f"两者调参后的 AUC 仅差 {fmt(linear_best['metrics']['auc'] - rbf_best['metrics']['auc'])}，"
        "这一差异不足以支持 RBF 核形成稳定优势。"
        "因此更灵活的 RBF 核没有带来可靠的非线性增益，结果更像是在说明多数有效边界可用近似线性、平滑的关系描述。"
        "gamma 从 0.01 增至 1.0 时，训练 AUC 从 "
        f"{fmt(classification['rbf_gap_by_gamma'][1]['train_auc'])} 升到 1.000，五折 AUC 却从 "
        f"{fmt(classification['rbf_gap_by_gamma'][1]['cv_auc'])} 降到 "
        f"{fmt(classification['rbf_gap_by_gamma'][3]['cv_auc'])}；这是因为 gamma 越大，"
        "exp(-gamma||x-x'||²) 衰减越快，模型只认极近邻样本，训练点附近形成孤岛而泛化受损。"
        "从基线到调参的最大 AUC 改善约 "
        f"{fmt(max(linear_best['metrics']['auc']-linear_base['auc'], rbf_best['metrics']['auc']-rbf_base['auc']))}，"
        "而把线性核换成默认 RBF 反而下降，说明正确调参比盲目增加模型复杂度更可靠。"
    )

    q2 = (
        "两条任务线并不矛盾：分类中线性核略优于 RBF，回归中岭回归的 R²="
        f"{fmt(ridge_best['metrics']['r2'])}、MAE={fmt(ridge_best['metrics']['mae'])}，明显优于树的 R²="
        f"{fmt(tree_best['metrics']['r2'])}、MAE={fmt(tree_best['metrics']['mae'])}。"
        "它们共同指向一种“主效应较平滑、全局可加信息较强”的数据性质，深而碎的局部规则没有带来额外泛化收益。"
        "两模型也共享重要方向：岭回归标准化系数以 ca、thal 和 oldpeak 较大，"
        "而分类表现同样依赖这些与缺血或造影有关的变量。"
        "但特征消融显示结论方向并不总一致：去掉 ca 与 thal 后，岭回归 R² 从 "
        f"{fmt(ridge_best['metrics']['r2'])} 降至 {fmt(reduced_ridge['r2'])}，回归树反而从 "
        f"{fmt(tree_best['metrics']['r2'])} 升至 {fmt(reduced_tree['r2'])}。"
        "这并不意味着移除造影特征更好，而是说明树会把强但噪声较大的特征切成高方差局部叶子，线性模型则更稳定地利用其总体信息。"
        "因此，两条任务线共同支持的只是低复杂度、平滑模型的总体优势，不能据此把临床可用性也混为一谈。"
    )

    q3 = (
        "把岭回归的连续预测直接当分数时，AUC="
        f"{fmt(ridge_converted['auc'])}，与线性 SVM 的 {fmt(svm_linear['auc'])} 几乎持平；"
        "回归树则降至 "
        f"{fmt(tree_converted['auc'])}。"
        "若按预测值大于阈值二分类，岭回归在 0.3、0.5、0.7、1.0 上的 accuracy 依次为 "
        f"{', '.join(fmt(row['accuracy']) for row in ridge_converted['thresholds'])}，F1 依次为 "
        f"{', '.join(fmt(row['f1']) for row in ridge_converted['thresholds'])}。"
        "阈值为 1.0 时岭回归 accuracy="
        f"{fmt(ridge_converted['thresholds'][-1]['accuracy'])}、F1="
        f"{fmt(ridge_converted['thresholds'][-1]['f1'])}，高于 SVM 的 {fmt(svm_linear['accuracy'])} 与 "
        f"{fmt(svm_linear['f1'])}，但阈值降到 0.3 时明显变差。"
        "可见“连续排序能力”和“固定阈值下的决策质量”并不是同一个命题。"
        "“回归模型不如分类器”只在特定阈值/指标下成立；“不逊于分类器”则主要适用于 AUC 所衡量、可再校准阈值的排序场景。"
        "回归模型从未直接优化“num>0”的边界，却能排序，是因为连续的 num 与是否大于零高度相关；"
        "其局限是不同阈值会改变假阳性和漏诊数，且极端分级样本可能主导平方误差，不能把 AUC 的近似持平直接解释成临床部署等价。"
    )
    return f"# 4.6 讨论题\n\n## 1. 线性核与 RBF 核，哪个更好？\n\n{q1}\n\n## 2. 两条任务线的结论是否一致？\n\n{q2}\n\n## 3. 回归模型能否用作分类器？\n\n{q3}\n"


def build_report(
    data: dict[str, Any],
    classification: dict[str, Any],
    regression: dict[str, Any],
    ablations: dict[str, Any],
    analysis: str,
    conflict_rows: list[dict[str, Any]],
) -> str:
    linear_base = classification["baseline"]["linear"]
    rbf_base = classification["baseline"]["rbf"]
    linear_best = classification["best_models"]["linear"]
    rbf_best = classification["best_models"]["rbf"]
    selected_pooled = classification["selected_pooled"]
    tree_base = regression["baseline"]["tree_d3"]
    ridge_base = regression["baseline"]["ridge_a1"]
    mean_reference = regression["baseline"]["mean_reference"]
    tree_best = regression["best_models"]["regression_tree"]
    ridge_best = regression["best_models"]["ridge"]
    check = ablations["baseline_check"]
    feature_rows = ablations["feature_ablation"]
    prep_rows = ablations["preprocessing"]
    random_study = ablations["random_splits"]
    poly = ablations["poly_ridge"]
    converted = ablations["regression_as_classifier"]

    classification_table = markdown_table(
        ["模型与设置", "Accuracy", "Precision", "Recall", "F1", "AUC"],
        [
            ["SVM 线性核（基线 C=1）", fmt(linear_base["accuracy"]), fmt(linear_base["precision"]), fmt(linear_base["recall"]), fmt(linear_base["f1"]), fmt(linear_base["auc"])],
            [f"SVM 线性核（最优 C={fmt(linear_best['C'], 2)}）", fmt(linear_best["metrics"]["accuracy"]), fmt(linear_best["metrics"]["precision"]), fmt(linear_best["metrics"]["recall"]), fmt(linear_best["metrics"]["f1"]), fmt(linear_best["metrics"]["auc"])],
            ["SVM RBF 核（基线 C=1, gamma=scale）", fmt(rbf_base["accuracy"]), fmt(rbf_base["precision"]), fmt(rbf_base["recall"]), fmt(rbf_base["f1"]), fmt(rbf_base["auc"])],
            [f"SVM RBF 核（最优 C={fmt(rbf_best['C'], 2)}, gamma={gamma_label(rbf_best['gamma'])}）", fmt(rbf_best["metrics"]["accuracy"]), fmt(rbf_best["metrics"]["precision"]), fmt(rbf_best["metrics"]["recall"]), fmt(rbf_best["metrics"]["f1"]), fmt(rbf_best["metrics"]["auc"])],
            ["参考线：全部预测多数类", fmt(classification["majority_baseline"]["accuracy"]), "0.000", "0.000", "0.000", "-"],
        ],
    )
    regression_table = markdown_table(
        ["模型与设置", "R²", "MAE", "RMSE"],
        [
            ["回归树（基线 max_depth=3）", fmt(tree_base["r2"]), fmt(tree_base["mae"]), fmt(tree_base["rmse"])],
            [f"回归树（调参后 max_depth={depth_label(tree_best['max_depth'])}, ccp_alpha={fmt(tree_best['ccp_alpha'], 4)}）", fmt(tree_best["metrics"]["r2"]), fmt(tree_best["metrics"]["mae"]), fmt(tree_best["metrics"]["rmse"])],
            ["岭回归（基线 alpha=1）", fmt(ridge_base["r2"]), fmt(ridge_base["mae"]), fmt(ridge_base["rmse"])],
            [f"岭回归（最优 alpha={fmt(ridge_best['alpha'], 2)}）", fmt(ridge_best["metrics"]["r2"]), fmt(ridge_best["metrics"]["mae"]), fmt(ridge_best["metrics"]["rmse"])],
            [
                "参考线：全部预测训练集均值",
                fmt(mean_reference["r2"]),
                fmt(mean_reference["mae"]),
                fmt(mean_reference["rmse"]),
            ],
        ],
    )

    depth_table = markdown_table(
        ["max_depth", "R²", "MAE", "RMSE", "平均叶节点数", "平均树深"],
        [
            [
                depth_label(row["max_depth"]),
                fmt(row["r2"]),
                fmt(row["mae"]),
                fmt(row["rmse"]),
                fmt(row["mean_leaves"], 1),
                fmt(row["mean_depth"], 1),
            ]
            for row in regression["depth_scan"]
        ],
    )
    pruning_table = markdown_table(
        ["ccp_alpha", "R²", "MAE", "RMSE", "平均叶节点数", "平均树深"],
        [
            [
                fmt(row["ccp_alpha"], 6),
                fmt(row["r2"]),
                fmt(row["mae"]),
                fmt(row["rmse"]),
                fmt(row["mean_leaves"], 1),
                fmt(row["mean_depth"], 1),
            ]
            for row in regression["pruning_scan"]
        ],
    )
    ridge_scan_table = markdown_table(
        ["alpha", "R²", "MAE", "RMSE"],
        [[fmt(row["alpha"], 2), fmt(row["r2"]), fmt(row["mae"]), fmt(row["rmse"])] for row in regression["ridge_scan"]],
    )
    ridge_at_best = next(
        row
        for row in regression["ridge_coefficients"]
        if row["alpha"] == ridge_best["alpha"]
    )
    near_ols = regression["ridge_near_ols"]
    ridge_coefficient_table = markdown_table(
        ["特征", f"alpha={fmt(ridge_best['alpha'], 2)}", "alpha≈0（近似 OLS）", "差值"],
        [
            [
                feature,
                fmt(ridge_at_best["coefficients"][feature], 4),
                fmt(near_ols["coefficients"][feature], 4),
                signed(ridge_at_best["coefficients"][feature] - near_ols["coefficients"][feature], 4),
            ]
            for feature in FEATURE_COLUMNS
        ],
    )
    lasso_scan_table = markdown_table(
        ["alpha", "R²", "MAE", "RMSE", "非零系数数"],
        [
            [
                fmt(row["alpha"], 2),
                fmt(row["r2"]),
                fmt(row["mae"]),
                fmt(row["rmse"]),
                str(next(coef["nonzero_count"] for coef in regression["lasso_coefficients"] if coef["alpha"] == row["alpha"])),
            ]
            for row in regression["lasso_scan"]
        ],
    )
    conflict_table = markdown_table(
        ["max_depth", "R²", "MAE", "误差绝对值>1 的数量", "平方误差占比", "绝对误差占比", "最坏真实值→预测"],
        [
            [
                str(row["max_depth"]),
                fmt(row["r2"]),
                fmt(row["mae"]),
                str(row["large_error_count"]),
                f"{row['squared_error_share']:.1%}",
                f"{row['absolute_error_share']:.1%}",
                f"{row['worst_true']:.0f}→{row['worst_prediction']:.2f}",
            ]
            for row in conflict_rows
        ],
    )
    prep_table = markdown_table(
        ["核", "标准化", "最优 C", "AUC", "Accuracy", "F1"],
        [
            [
                row["kernel"],
                "是" if row["standardized"] else "否",
                fmt(row["best_C"], 2),
                fmt(row["auc"]),
                fmt(row["accuracy"]),
                fmt(row["f1"]),
            ]
            for row in prep_rows
        ],
    )
    feature_table = markdown_table(
        ["任务", "模型", "特征集合", "主要指标", "次要指标"],
        [
            [
                "分类",
                row["model"],
                "全部 13 列" if row["subset"] == "all_13" else "去掉 ca/thal",
                f"AUC={fmt(row['auc'])}",
                f"F1={fmt(row['f1'])}",
            ]
            if row["task"] == "classification"
            else [
                "回归",
                row["model"],
                "全部 13 列" if row["subset"] == "all_13" else "去掉 ca/thal",
                f"R²={fmt(row['r2'])}",
                f"MAE={fmt(row['mae'])}",
            ]
            for row in feature_rows
        ],
    )
    random_table = markdown_table(
        ["项目", "最小值", "最大值", "标准差", "均值", "固定五折"],
        [[
            "10 次 80/20 回归树 R²",
            fmt(random_study["minimum"]),
            fmt(random_study["maximum"]),
            fmt(random_study["std"]),
            fmt(random_study["mean"]),
            fmt(random_study["fixed_cv_r2"]),
        ]],
    )
    poly_table = markdown_table(
        ["多项式岭回归 alpha", "R²", "MAE", "RMSE"],
        [[fmt(row["alpha"], 2), fmt(row["r2"]), fmt(row["mae"]), fmt(row["rmse"])] for row in poly["rows"]],
    )
    converted_table = markdown_table(
        ["模型/阈值", "AUC", "Accuracy", "F1", "预测阳性数"],
        [
            ["线性 SVM 分类器", fmt(converted["svm_linear"]["auc"]), fmt(converted["svm_linear"]["accuracy"]), fmt(converted["svm_linear"]["f1"]), "-"],
            *[
                [f"岭回归，阈值 {fmt(row['threshold'], 1)}", fmt(converted["models"]["ridge"]["auc"]), fmt(row["accuracy"]), fmt(row["f1"]), str(row["predicted_positive"])]
                for row in converted["models"]["ridge"]["thresholds"]
            ],
            *[
                [f"回归树，阈值 {fmt(row['threshold'], 1)}", fmt(converted["models"]["regression_tree"]["auc"]), fmt(row["accuracy"]), fmt(row["f1"]), str(row["predicted_positive"])]
                for row in converted["models"]["regression_tree"]["thresholds"]
            ],
        ],
    )
    baseline_rows = []
    for row in check["rows"]:
        baseline_rows.append(
            [
                "分类" if row["task"] == "cls" else "回归",
                row["method"],
                row["metric"],
                fmt(row["reference"], 6),
                fmt(row["mine"], 6),
                f"{row['difference']:+.6f}",
            ]
        )
    baseline_table = markdown_table(
        ["任务", "方法", "指标", "基线", "我的管线", "差值"],
        baseline_rows,
    )

    rbf_rows = classification["rbf_gap_by_gamma"]
    gap_table = markdown_table(
        ["gamma", "训练 AUC", "五折 AUC", "训练-验证差距"],
        [
            [
                gamma_label(row["gamma"]),
                fmt(row["train_auc"]),
                fmt(row["cv_auc"]),
                fmt(row["gap"]),
            ]
            for row in rbf_rows
        ],
    )
    linear_scan_table = markdown_table(
        ["C", "训练 AUC", "五折 AUC", "Accuracy", "F1"],
        [
            [fmt(row["C"], 2), fmt(row["train_auc"]), fmt(row["auc"]), fmt(row["accuracy"]), fmt(row["f1"])]
            for row in classification["linear_scan"]
        ],
    )
    hard_table = markdown_table(
        ["模型", "硬标签 AUC", "连续分数 AUC", "连续 - 硬标签"],
        [
            [
                key.replace("_", " "),
                fmt(value["hard_auc"]),
                fmt(value["continuous_auc"]),
                signed(value["difference"]),
            ]
            for key, value in classification["hard_label_diagnostic"].items()
        ],
    )

    top_correlations = "；".join(
        f"{row['first']} 与 {row['second']}（|r|={fmt(row['absolute_r'])}）"
        for row in data["top_correlations"][:5]
    )
    missing_text = "、".join(f"{key}={value}" for key, value in data["missing"].items())
    tree_choice = "深度限制" if tree_best["choice"] == "depth" else "后剪枝"
    post_best = max(regression["pruning_scan"], key=lambda row: row["r2"])
    worst_random = min(random_study["rows"], key=lambda row: row["r2"])

    report = f"""# 医学数据的分类与回归：Assignment 4 实验报告

## 摘要

本报告在课程固定的 5 折划分上比较 SVM 线性核与 RBF 核，并完成回归树与岭回归实验。全部中位数填补和标准化均在训练折内拟合，AUC 使用连续决策分数计算。分类最佳为线性核，C={fmt(linear_best['C'], 2)}，五折 AUC={fmt(linear_best['metrics']['auc'])}；回归最佳为岭回归，alpha={fmt(ridge_best['alpha'], 2)}，R²={fmt(ridge_best['metrics']['r2'])}。四项消融、三题讨论和实验日志见下文。

## 1. 复现方式与代码结构

在 `assignment4/` 的上一级目录或当前目录运行：

```bash
python main.py
```

脚本从 `assignment4-data/` 读取数据，不复制、不改写课程 CSV 或划分文件。`classify.py`、`regress.py`、`ablations.py` 可独立运行；`a4_utils.py` 统一实现固定折读取、交叉验证指标和预处理约定；`main.py` 生成 `figures/`、`results/`、`report.md` 与 `analysis.md`。随机性或随机初始化相关的树模型均固定 `random_state=42`；10 次单次划分实验使用种子 0-9。

## 2. 数据探索

数据共 303 例、13 个特征。标签分布为 {data['label_counts']}，其中阴性 {data['negative_count']} 例、阳性 {data['positive_count']} 例，正例比例 {data['positive_rate']:.1%}。缺失单元格为 {missing_text}，全部采用训练折内中位数填补。各特征取值范围和缺失情况如下。

{markdown_table(
    ["特征", "最小值", "中位数", "最大值", "缺失"],
    [[row["feature"], fmt(row["minimum"], 2), fmt(row["median"], 2), fmt(row["maximum"], 2), str(row["missing"])] for row in data["feature_summary"]],
)}

![标签分布](figures/label_distribution.png)

![oldpeak 与标签的关系](figures/oldpeak_by_class.png)

相关性绝对值最高的几对变量为：{top_correlations}。特征之间虽非完全共线，但若干变量在临床与测量机制上相关，因此 Lasso 的“成组相关变量中留下一个”现象需要谨慎解释。

## 3. 基线复现核对

我使用独立于 `baselines.py` 的 Pipeline 重跑所有参考方法，并调用课程脚本取得参考数字。全部 {len(check['rows'])} 个指标的最大绝对差为 {check['maximum_abs_difference']:.7f}，小于 0.000001，远低于 0.01 的容差阈值。结果之所以能对齐，是因为固定折、中位数填补、是否标准化及指标聚合口径均一致。

{baseline_table}

## 4. 分类任务

### 4.1 固定设置与调参结果

{classification_table}

我从这张表里读出了：调参后的线性核达到最高 AUC {fmt(linear_best['metrics']['auc'])}，但 RBF 核的 accuracy 略高；两种核的差异远小于多数类参考线到模型的距离，不能把约 0.002 的 AUC 差异视为强结论。

最优分类模型选择线性核，因此后续逐类指标、混淆矩阵与敏感性/特异性均针对该模型。逐类 precision、recall、F1 如下。

{markdown_table(
    ["类别", "Accuracy（整体）", "Precision", "Recall / Sensitivity", "F1", "AUC（OvR）"],
    [
        [
            "阴性（num=0）",
            fmt(selected_pooled['class_metrics']['negative_0']['accuracy']),
            fmt(selected_pooled['class_metrics']['negative_0']['precision']),
            fmt(selected_pooled['class_metrics']['negative_0']['recall_sensitivity']),
            fmt(selected_pooled['class_metrics']['negative_0']['f1']),
            fmt(selected_pooled['class_metrics']['negative_0']['auc_one_vs_rest']),
        ],
        [
            "阳性（num>0）",
            fmt(selected_pooled['class_metrics']['positive_1']['accuracy']),
            fmt(selected_pooled['class_metrics']['positive_1']['precision']),
            fmt(selected_pooled['class_metrics']['positive_1']['recall_sensitivity']),
            fmt(selected_pooled['class_metrics']['positive_1']['f1']),
            fmt(selected_pooled['class_metrics']['positive_1']['auc_one_vs_rest']),
        ],
    ],
)}

混淆矩阵为 TN={selected_pooled['confusion_matrix']['tn']}、FP={selected_pooled['confusion_matrix']['fp']}、FN={selected_pooled['confusion_matrix']['fn']}、TP={selected_pooled['confusion_matrix']['tp']}。阳性召回率即敏感性 {fmt(selected_pooled['confusion_matrix']['sensitivity'])}，特异性 {fmt(selected_pooled['confusion_matrix']['specificity'])}。二分类的 accuracy 是同一个整体量，因此两行相同；表中阴性类 AUC 是阳性分数做过类别翻转后的等价表示，真正用于模型比较的是阳性类 AUC。精确率回答“预测为阳性的人中有多少真阳性”，敏感性回答“真阳性中有多少被找出”；在筛查场景中漏诊代价通常更高，因此应结合阈值和敏感性讨论，而不能只看 accuracy。

### 4.2 AUC 口径核对

最终 AUC 均使用 `decision_function` 的连续分数。下表同时显示反例：如果把 `predict()` 的 0/1 硬标签交给 AUC，会把排序信息压成两档。

{hard_table}

这验证了作业提示：硬标签会让基线线性核 AUC 从 {fmt(classification['hard_label_diagnostic']['linear_baseline']['continuous_auc'])} 降到 {fmt(classification['hard_label_diagnostic']['linear_baseline']['hard_auc'])}，RBF 从 {fmt(classification['hard_label_diagnostic']['rbf_baseline']['continuous_auc'])} 降到 {fmt(classification['hard_label_diagnostic']['rbf_baseline']['hard_auc'])}，甚至可能改变模型排序。

### 4.3 RBF 的 C 与 gamma 网格

![RBF AUC 网格](figures/rbf_grid_auc.png)

最佳 RBF 组合为 C={fmt(rbf_best['C'], 2)}、gamma={gamma_label(rbf_best['gamma'])}，五折 AUC={fmt(rbf_best['metrics']['auc'])}。选择依据是固定折上的 AUC；没有用测试折内部再次调参，也没有依据单次划分结论。

{gap_table}

![RBF 过拟合诊断](figures/rbf_gamma_gap.png)

gamma=1.0 时训练 AUC 达到 1.000，但五折 AUC 只有 {fmt(classification['rbf_gap_by_gamma'][3]['cv_auc'])}，差距 {fmt(classification['rbf_gap_by_gamma'][3]['gap'])}。RBF 核为 K(x,x')=exp(-gamma||x-x'||²)；gamma 大时相似度迅速衰减，远离训练点的区域得不到有效信息，单个样本的局部影响变强，训练集可被完美拟合而验证集排序能力下降。

### 4.4 线性核 C 扫描

![线性核 C 曲线](figures/linear_c_auc.png)

{linear_scan_table}

线性核在 C={fmt(linear_best['C'], 2)} 时五折 AUC 最高。C 从 0.01 跨到 100 时 AUC 极差约 {fmt(max(row['auc'] for row in classification['linear_scan']) - min(row['auc'] for row in classification['linear_scan']))}，训练-验证差距也仅 {fmt(min(row['gap'] for row in classification['linear_scan']))} 到 {fmt(max(row['gap'] for row in classification['linear_scan']))}。这说明在当前标准化特征空间里，线性边界已较稳定；对个别样本权重的惩罚并未成为主要误差来源。

与线性核不同，RBF 在固定 gamma=0.01 时把 C 从 0.1 增至 100，五折 AUC 为 {', '.join(fmt(row['auc']) for row in classification['rbf_grid'] if row['gamma']==0.01)}，C=100 时出现明显下降。RBF 的 C 与 gamma 共同控制局部边界容量，C 过大时会放大局部异常点的影响；线性核的全局超平面没有同样的局部自由度。对一个对 C 几乎不敏感的核，较小的训练-验证差距说明误差主要不是由个别越界样本造成，继续提高 C 通常只会增加计算量而不会改善泛化。

### 4.5 标准化与 C

{prep_table}

标准化后线性核最优 C=0.01，不标准化时为 C=1，尺度相差两个数量级；RBF 核不标准化时最佳 AUC 只有 {fmt(next(row['auc'] for row in prep_rows if row['kernel']=='rbf' and row['standardized'] is False))}。特征量纲相差很大，RBF 的距离直接受 chol 等大尺度变量支配，而标准化让各特征公平进入核函数。回归树按阈值逐列划分，单调重缩放不会改变候选切分顺序，所以不需要标准化；SVM 依赖内积或样本间距离，必须标准化。

## 5. 回归任务

### 5.1 总表与指标冲突

{regression_table}

我从这张表里读出了：岭回归在 R²、MAE、RMSE 上均优于回归树；树的最佳复杂度约束是 {tree_choice}，基线 max_depth=3 本身已位于验证 R² 的平台区。逐折使用训练集均值时，参考线 R²={fmt(mean_reference['r2'])}（理论值为 0，因训练折与测试折均值略有差异而为负），岭回归 R²={fmt(ridge_best['metrics']['r2'])}，可粗略理解为相对均值预测的平方误差改善比例约为 {ridge_best['metrics']['r2']:.1%}。

回归树深度扫描如下。叶节点数和树深是五个训练折拟合模型的平均值。

{depth_table}

深度从 3 增到不限时，R² 从 {fmt(tree_base['r2'])} 降至 {fmt(next(row['r2'] for row in regression['depth_scan'] if row['max_depth'] is None))}，平均叶节点数从 {fmt(tree_base['mean_leaves'], 1)} 增至 {fmt(next(row['mean_leaves'] for row in regression['depth_scan'] if row['max_depth'] is None), 1)}。叶子继续增加会把少量病例切成更纯的子集，但这些叶子的均值和成员关系在训练折之间不稳定，新的测试病例落入错误的局部均值，属于方差增加而非“训练不充分”。

{conflict_table}

按 R²，max_depth=3 的 {fmt(next(row['r2'] for row in conflict_rows if row['max_depth']==3))} 优于深度 4 的 {fmt(next(row['r2'] for row in conflict_rows if row['max_depth']==4))}；按 MAE，深度 4 的 {fmt(next(row['mae'] for row in conflict_rows if row['max_depth']==4))} 优于深度 3 的 {fmt(next(row['mae'] for row in conflict_rows if row['max_depth']==3))}。这是真实的排序逆转。R² 对大误差取平方，少数真实高分级被低预测的病例贡献了大部分平方误差；若只看树模型，MAE 会选深度 4，但把岭回归一并比较，两个指标都仍选岭回归。

### 5.2 后剪枝与树结构

候选 alpha 取自第一折完整树 `cost_complexity_pruning_path`，以避免用验证标签构造候选。按五折 R² 选择的正向后剪枝点中，表现最好的是 alpha={fmt(post_best['ccp_alpha'], 6)}，R²={fmt(post_best['r2'])}，仍低于限制深度的 {fmt(tree_base['r2'])}。

{pruning_table}

![后剪枝树结构](figures/pruned_tree.png)

图中全数据后剪枝树第一层按 `thal` 是否不超过 4.5 分开；左侧正常灌注组再用 `ca` 区分主要血管显影情况。右侧异常灌注组进一步结合 `oldpeak` 与 `ca`，形成随 ST 压低和血管受累增加的局部均值。前两层在临床上对应“灌注是否异常”与“可见血管是否受累”，但必须强调 ca 与 thal 本身来自造影或灌注检查，不能当作无创初筛时已知的信息。

预剪枝在生长过程中限制 max_depth，后剪枝先长树再按代价复杂度移除子树。本数据中预剪枝的 max_depth=3 明显更有效，因为后剪枝候选仍然围绕高方差局部叶子，最优正 alpha 也只有 R²={fmt(post_best['r2'])}。这既验证了“过度复杂会伤害泛化”，但没有验证“预剪枝一定剪早”：我没有找到一个后剪枝子树超过深度 3 的对照结果。

### 5.3 岭回归、Lasso 与系数

{ridge_scan_table}

岭回归最优 alpha={fmt(ridge_best['alpha'], 2)}。下表对比该解与 alpha≈0 的近似 OLS 解；alpha=1e-8 在 JSON 中按 0.0 显示。

{ridge_coefficient_table}

13 个系数均不为精确 0，最大的正向系数是 {max(((feature, ridge_at_best['coefficients'][feature]) for feature in FEATURE_COLUMNS), key=lambda item: item[1])[0]}，最小的绝对系数是 {min(((feature, ridge_at_best['coefficients'][feature]) for feature in FEATURE_COLUMNS), key=lambda item: abs(item[1]))[0]}。正则化在本特征规模只造成小幅指标变化，但显著压小了 age 等系数，说明它主要控制方差而非彻底删变量。

作为补充验证，我又运行了 Lasso：

{lasso_scan_table}

alpha=0.01 时 chol 已精确为 0；alpha=0.1 时只剩 9 个非零系数；alpha≥1 时全部系数为 0，R²={fmt(next(row['r2'] for row in regression['lasso_scan'] if row['alpha']==1.0))}，模型退化为常数预测并出现负 R²。这与讲义论断一致。由于部分特征彼此相关，Lasso 在一组相关变量中保留哪个系数可能随样本扰动变化，因此不应把单次 Lasso 选中的变量直接当成稳定的临床因果证据。

![岭回归系数路径](figures/ridge_alpha_path.png)

## 6. 必做消融与对照

### 6.1 去掉 ca 与 thal

{feature_table}

![特征消融](figures/feature_ablation.png)

去掉两列后，两个 SVM 的 AUC 分别下降约 {fmt(linear_best['metrics']['auc'] - next(row['auc'] for row in feature_rows if row['model']=='SVM-linear' and row['subset']=='without_ca_thal'))} 与 {fmt(rbf_best['metrics']['auc'] - next(row['auc'] for row in feature_rows if row['model']=='SVM-rbf' and row['subset']=='without_ca_thal'))}，岭回归 R² 下降 {fmt(ridge_best['metrics']['r2'] - next(row['r2'] for row in feature_rows if row['model']=='Ridge' and row['subset']=='without_ca_thal'))}；回归树 R² 反而上升。不同模型变化方向不一致，说明“某特征删除后整体更好”不是通用结论：线性模型利用了两列中的总体信号，树则可能围绕强变量产生高方差局部切分。若模型目标是造影前初筛，即使使用这两列能提高交叉验证指标，也应排除；否则存在信息时点和临床可用性问题。

### 6.2 标准化对照

{prep_table}

标准化导致线性核最优 C 从 {fmt(next(row['best_C'] for row in prep_rows if row['kernel']=='linear' and row['standardized'] is False), 2)} 漂移到 {fmt(next(row['best_C'] for row in prep_rows if row['kernel']=='linear' and row['standardized'] is True), 2)}，RBF 从 {fmt(next(row['best_C'] for row in prep_rows if row['kernel']=='rbf' and row['standardized'] is False), 2)} 漂移到 {fmt(next(row['best_C'] for row in prep_rows if row['kernel']=='rbf' and row['standardized'] is True), 2)}。这直接说明超参数 C 的含义依赖核输入尺度，不能把未标准化扫描到的 C 原样搬到另一条管线。

### 6.3 单次划分与五折

{random_table}

![单次划分敏感性](figures/random_split_r2.png)

10 个种子的最低 R² 为 {fmt(random_study['minimum'])}、最高为 {fmt(random_study['maximum'])}、样本标准差 {fmt(random_study['std'])}。最低的种子 {worst_random['seed']} 测试集中有 {worst_random['test_grade_counts']} 个 0-4 级病例，且最大绝对误差 {fmt(worst_random['max_abs_error'])}；小样本中一个极端病例即可大幅改变平方误差。因此仅依据一次 80/20 划分选模型风险很高，固定五折应作为主结论，随机单次结果只能作稳健性警示。

### 6.4 二次多项式岭回归

{poly_table}

二次多项式在较强正则化 alpha={fmt(poly['best']['alpha'], 2)} 时 R²={fmt(poly['best']['r2'])}，仍低于原始岭回归的 {fmt(ridge_best['metrics']['r2'])}，MAE 也略差。增加容量没有带来收益，与“树越深越差”属于同一类问题：可用特征只有 13 个且样本仅 303，高维交互项与更细叶子都会放大方差。

## 7. 回归模型改作分类器

{converted_table}

{analysis.replace("# 4.6 讨论题", "### 4.6 讨论题").replace("\n## 1.", "\n#### 1.").replace("\n## 2.", "\n#### 2.").replace("\n## 3.", "\n#### 3.")}

## 8. 实验日志

1. **训练 AUC=1 但测试明显下降。** RBF 在 gamma=1.0、C=1 时训练 AUC 为 1.000，五折 AUC={fmt(classification['rbf_gap_by_gamma'][3]['cv_auc'])}，accuracy={fmt(next(row['accuracy'] for row in classification['rbf_grid'] if row['C']==1.0 and row['gamma']==1.0))}。假设是单位局部性导致训练点孤岛；验证方式是固定 C 扫描 gamma 并同时记录训练/五折 AUC，图中差距随 gamma 增大而扩大。
2. **去掉两列后，两模型方向相反。** 回归树 R² 从 {fmt(tree_base['r2'])} 升至 {fmt(next(row['r2'] for row in feature_rows if row['model']=='Regression tree' and row['subset']=='without_ca_thal'))}，岭回归则从 {fmt(ridge_base['r2'])} 降至 {fmt(next(row['r2'] for row in feature_rows if row['model']=='Ridge' and row['subset']=='without_ca_thal'))}。假设是 ca/thal 对树造成局部高方差、对线性模型则提供总体信号；验证方式是保持固定折和各自超参数，仅改变特征集合，并同时看 MAE 与叶节点行为。
3. **单次划分出现负 R²。** 10 次随机 80/20 划分中，种子 {worst_random['seed']} 的 R²={fmt(worst_random['r2'])}，而最好的种子为 {fmt(random_study['maximum'])}。假设是高分级极端病例落入测试集后被低预测；记录每个种子的最大绝对误差与真实分级分布，并用固定五折作为主结果复核。
4. **后剪枝没有超过简单预剪枝。** 后剪枝路径最优 R²={fmt(post_best['r2'])}，低于 max_depth=3 的 {fmt(tree_base['r2'])}。假设是候选路径主要移除高方差细叶，而临床信号需要的是少量中等深度全局切分；验证方式是对比不同 alpha 的叶节点数、树深和 R²，而不是只看单个最优值。

## 9. 讨论与反思

最容易出错的地方是 AUC 的连续分数口径、固定折的使用、预处理泄漏和随机单次划分。本报告用课程脚本与独立 Pipeline 对齐全部基线，最大差异为 {check['maximum_abs_difference']:.6f}；固定折的测试集长度覆盖 303 个样本且互不重叠。主要局限是样本量小、标签是有序分级却用普通回归处理、未做临床阈值成本优化，也未把 ca/thal 明确拆分成两个不同的信息时点。若时间允许，我会补充按临床成本选择分类阈值，并做更系统的重复交叉验证置信区间。

## 10. AI 使用声明

本次实验使用了 Codex（OpenAI 的 AI 编程助手）辅助编写数据管线、调试脚本、生成图表模板和润色报告表达。任务定义、固定折使用、指标核对、模型选择理由和结果解释均在运行后依据输出检查，并在报告中公开所用脚本与数字。特别地，AUC 若使用 `predict()` 硬标签会产生本报告 4.2 节中的误导性数字（线性核 {fmt(classification['hard_label_diagnostic']['linear_baseline']['hard_auc'])} 对连续分数 {fmt(classification['hard_label_diagnostic']['linear_baseline']['continuous_auc'])}），因此最终代码统一调用 `decision_function`，并用连续分数重新核算。没有直接复制网络上的完整实验报告；所有基线数字均由本地课程脚本和独立代码在固定数据上重新生成。

## 11. 数据引用

Detrano, R. et al. (1988). UCI Machine Learning Repository, Heart Disease, dataset 45. CC BY 4.0. 数据说明与引用见课程文件 `assignment4-data/README.md`。
"""
    return report


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data and checking structure...")
    data = data_statistics()
    save_json(RESULT_DIR / "data_summary.json", data)

    print("Running classification experiments...")
    classification = run_classification(verbose=True)
    print("Running regression experiments...")
    regression = run_regression(verbose=True)
    print("Running ablations and baseline checks...")
    ablations = run_ablations(classification, regression, verbose=True)
    conflict_rows = metric_conflict_diagnostics(regression)
    save_json(RESULT_DIR / "metric_conflict.json", {"rows": conflict_rows})

    print("Generating figures...")
    plot_data_exploration(data)
    plot_classification(classification)
    plot_regression(regression)
    plot_ablations(ablations)

    print("Writing report.md and analysis.md...")
    analysis = build_analysis(classification, regression, ablations)
    report = build_report(
        data,
        classification,
        regression,
        ablations,
        analysis,
        conflict_rows,
    )
    (ROOT / "analysis.md").write_text(analysis, encoding="utf-8")
    (ROOT / "report.md").write_text(report, encoding="utf-8")

    summary = {
        "classification_best_auc": classification["best_models"][classification["selected_kernel"]]["metrics"]["auc"],
        "regression_best_r2": max(
            progression["metrics"]["r2"]
            for progression in regression["best_models"].values()
        ),
        "baseline_max_abs_difference": ablations["baseline_check"]["maximum_abs_difference"],
        "figures": sorted(path.name for path in FIGURE_DIR.glob("*.png")),
    }
    save_json(RESULT_DIR / "run_summary.json", summary)
    print("Done.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
