#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments.py — 报告用的补充实验（作业二）

运行::

    python experiments.py            # 结果写入 figures/experiment_results_extra.md

包含 5 组对照实验：

1. 朴素贝叶斯的预处理方式（二值化 / 灰度计数 / 离散化）× 平滑系数 alpha；
2. 朴素贝叶斯的平滑系数敏感性（alpha 从 1e-3 扫到 1e3）；
3. 贝叶斯网络的平滑系数敏感性；
4. 结构消融：去掉特征间有向边、只保留中间行依赖、只保留摘要特征依赖；
5. 特征集消融：讲义建议的“上/中/下 + 左/中/右 分带密度” vs “3x3 网格密度”。

所有对照实验都在训练集上完成（先划出 10,000 张验证集），测试集不参与选择。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from naive_bayes import NaiveBayesClassifier  # noqa: E402
import bayes_net as bn  # noqa: E402
import main as pipeline  # noqa: E402


# ---------------------------------------------------------------------- #
# 公共数据
# ---------------------------------------------------------------------- #
def split_data(data_dir: Path, seed: int = 0, val_size: int = 10000):
    X_train, y_train, X_test, y_test = pipeline.load_mnist(data_dir)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_train))
    val_idx, fit_idx = perm[:val_size], perm[val_size:]
    return (X_train[fit_idx], y_train[fit_idx], X_train[val_idx], y_train[val_idx],
            X_test, y_test)


# ---------------------------------------------------------------------- #
# 实验 1：朴素贝叶斯的预处理与平滑
# ---------------------------------------------------------------------- #
def exp_nb_variants(X_fit, y_fit, X_val, y_val):
    grid = [
        ("伯努利（pixel>0）", {"variant": "bernoulli", "threshold": 0.0}),
        ("伯努利（pixel>128）", {"variant": "bernoulli", "threshold": 0.5}),
        ("多项式（灰度计数）", {"variant": "multinomial"}),
        ("离散化 3 档", {"variant": "categorical", "n_bins": 3}),
        ("离散化 5 档", {"variant": "categorical", "n_bins": 5}),
        ("离散化 8 档", {"variant": "categorical", "n_bins": 8}),
        ("离散化 16 档", {"variant": "categorical", "n_bins": 16}),
    ]
    alphas = (0.001, 0.01, 0.1, 1.0, 10.0)
    rows = []
    for label, params in grid:
        accs = []
        for alpha in alphas:
            clf = NaiveBayesClassifier(alpha=alpha, **params).fit(X_fit, y_fit)
            accs.append(float((clf.predict(X_val) == y_val).mean()))
        rows.append({"model": label, **params, "accuracies": accs})
        print(f"  {label:20s} " + " ".join(f"{a:.4f}" for a in accs))
    return {"alphas": list(alphas), "rows": rows}


# ---------------------------------------------------------------------- #
# 实验 2/3：平滑系数敏感性
# ---------------------------------------------------------------------- #
def exp_alpha_sensitivity(X_fit, y_fit, X_val, y_val, F_fit, F_val):
    alphas = np.array([1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0])
    nb_acc, bn_acc = [], []
    for alpha in alphas:
        nb = NaiveBayesClassifier(alpha=float(alpha), variant="categorical", n_bins=8)
        nb.fit(X_fit, y_fit)
        nb_acc.append(float((nb.predict(X_val) == y_val).mean()))
        net = bn.BayesNetClassifier(alpha=float(alpha)).fit_features(F_fit, y_fit)
        bn_acc.append(float((net.predict_features(F_val) == y_val).mean()))
        print(f"  alpha={alpha:<8} NB={nb_acc[-1]:.4f}  BN={bn_acc[-1]:.4f}")
    return {"alphas": alphas.tolist(), "naive_bayes": nb_acc, "bayes_net": bn_acc}


# ---------------------------------------------------------------------- #
# 实验 4：结构消融
# ---------------------------------------------------------------------- #
def exp_structure_ablation(F_fit, y_fit, F_val, y_val, F_test, y_test):
    C = {name: k for k, name in enumerate(bn.FEATURE_NAMES)}
    full = [list(p) for p in bn.PARENTS]

    def with_edges(edges):
        parents = [[] for _ in bn.FEATURE_NAMES]
        for child, pas in edges.items():
            parents[C[child]] = [C[p] for p in pas]
        return parents

    mid_row = {"cell_10": ("cell_00", "cell_20"), "cell_11": ("cell_01", "cell_21"),
               "cell_12": ("cell_02", "cell_22")}
    summary = {"holes": ("cell_11", "cell_01"), "sym_lr": ("cell_10", "cell_12"),
               "slant": ("cell_02", "cell_20")}
    variants = [
        ("无边（朴素，仅 P(F|Y)）", [[] for _ in bn.FEATURE_NAMES]),
        ("仅中间行依赖（6 条边）", with_edges(mid_row)),
        ("仅 3 个摘要特征依赖（6 条边）", with_edges(summary)),
        ("完整 DAG（12 条特征间边）", full),
    ]
    rows = []
    for label, parents in variants:
        bn.PARENTS = parents
        clf = bn.BayesNetClassifier(alpha=1.0).fit_features(F_fit, y_fit)
        row = {
            "structure": label,
            "edges": sum(len(p) for p in parents),
            "val_accuracy": float((clf.predict_features(F_val) == y_val).mean()),
            "test_accuracy": float((clf.predict_features(F_test) == y_test).mean()),
        }
        # 平均对数似然：真实类别的 log P(y, F) 在训练集上的均值（越大拟合越好）
        joint = clf.predict_log_joint_features(F_fit)
        ll = float(joint[np.arange(len(y_fit)), np.searchsorted(clf.classes_, y_fit)].mean())
        row["mean_max_log_joint"] = ll
        rows.append(row)
        print(f"  {label:26s} edges={row['edges']:2d} val={row['val_accuracy']:.4f} "
              f"test={row['test_accuracy']:.4f}")
    bn.PARENTS = full
    return rows


# ---------------------------------------------------------------------- #
# 实验 5：特征集消融（分带密度 vs 3x3 网格）
# ---------------------------------------------------------------------- #
_BAND_KEYS = ["top", "mid", "bot", "left", "right", "center", "aspect",
              "holes", "slit", "sym", "sym_ud", "slant"]


def _sym_ud(X):
    """上下镜像吻合度（与 bayes_net 中左右对称的定义一致，只是沿行方向镜像）。"""
    A = bn._as_images(X)
    Ai = A.astype(np.int16, copy=False)
    has_row = (A > 128).any(axis=2)
    r0 = has_row.argmax(axis=1)
    r1 = 27 - has_row[:, ::-1].argmax(axis=1)
    flip = np.roll(Ai[:, ::-1, :], r0 + r1 - 27, axis=1)
    return 1.0 - np.abs(Ai - flip).sum(axis=(1, 2), dtype=np.int64) / np.maximum(
        (Ai + flip).sum(axis=(1, 2), dtype=np.int64), 1)


def _band_raw(X) -> dict:
    """讲义建议的特征方案的连续量：上/中/下 + 左/中/右 分带密度、宽高比、孔洞、
    连通域、左右对称、倾斜度。"""
    mask = bn._as_images(X) > 128
    vals = bn.raw_feature_values(X)
    comps, holes = bn._topology_stats(mask)
    return {
        "top": mask[:, 0:10, :].mean(axis=(1, 2)),
        "mid": mask[:, 10:19, :].mean(axis=(1, 2)),
        "bot": mask[:, 19:28, :].mean(axis=(1, 2)),
        "left": mask[:, :, 0:10].mean(axis=(1, 2)),
        "right": mask[:, :, 18:28].mean(axis=(1, 2)),
        "center": mask[:, 9:19, 9:19].mean(axis=(1, 2)),
        "aspect": mask.any(axis=1).sum(axis=1) / np.maximum(mask.any(axis=2).sum(axis=1), 1),
        "holes": np.minimum(holes, 2).astype(float),
        "slit": np.clip(np.minimum(comps, 3) - 1, 0, 2).astype(float),
        "sym": vals["sym_lr"],
        "sym_ud": _sym_ud(X),
        "slant": vals["slant"],
    }


def _band_features(X, cuts):
    """把上面的连续量离散化并拼成特征矩阵（孔洞/连通域用固定三档）。"""
    raw = _band_raw(X)
    cols = []
    for name in _BAND_KEYS:
        values = raw[name]
        if name in ("holes", "slit"):
            cols.append(values.astype(np.int64))
        else:
            cols.append(np.digitize(values, cuts[name], right=True))
    return np.stack(cols, axis=1).astype(np.int64)


def exp_feature_sets(X_fit, y_fit, X_val, y_val, F_fit, F_val):
    """同一套 CPT 学习与预测代码，比较两种特征方案（都不加特征间边）。"""
    raw = _band_raw(X_fit)
    cuts = {k: tuple(sorted(set(np.quantile(v, (1 / 3, 2 / 3)).tolist())))
            for k, v in raw.items()}
    Fb_fit = _band_features(X_fit, cuts)
    Fb_val = _band_features(X_val, cuts)

    saved_levels, saved_parents = bn.N_LEVELS, bn.PARENTS
    bn.N_LEVELS = [len(cuts[k]) + 1 if k not in ("holes", "slit") else 3
                   for k in _BAND_KEYS]
    bn.PARENTS = [[] for _ in bn.N_LEVELS]
    band = bn.BayesNetClassifier(alpha=1.0).fit_features(Fb_fit, y_fit)
    band_acc = float((band.predict_features(Fb_val) == y_val).mean())

    bn.N_LEVELS = saved_levels
    bn.PARENTS = [[] for _ in saved_levels]
    grid = bn.BayesNetClassifier(alpha=1.0).fit_features(F_fit, y_fit)
    grid_acc = float((grid.predict_features(F_val) == y_val).mean())

    bn.PARENTS = saved_parents
    full = bn.BayesNetClassifier(alpha=1.0).fit_features(F_fit, y_fit)
    full_acc = float((full.predict_features(F_val) == y_val).mean())

    print(f"  分带密度特征（12 个，无边）   val={band_acc:.4f}")
    print(f"  3x3 网格特征（12 个，无边）   val={grid_acc:.4f}")
    print(f"  3x3 网格特征（12 个，完整 DAG）val={full_acc:.4f}")
    return [{"features": "上/中/下 + 左/中/右 分带密度（+宽高比/孔洞/连通域/对称/倾斜）",
             "val_accuracy": band_acc, "edges": 0},
            {"features": "3x3 网格密度（+孔洞/左右对称/倾斜）", "val_accuracy": grid_acc, "edges": 0},
            {"features": "3x3 网格密度（+孔洞/左右对称/倾斜）", "val_accuracy": full_acc,
             "edges": sum(len(p) for p in saved_parents)}]
# ---------------------------------------------------------------------- #
# 画图与写报告
# ---------------------------------------------------------------------- #
def plot_alpha_curve(data, path, cjk):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(data["alphas"], data["naive_bayes"], "o-", label="Naive Bayes（离散化 8 档）")
    ax.semilogx(data["alphas"], data["bayes_net"], "s-", label="Bayes Net（完整 DAG）")
    ax.set_xlabel("平滑系数 alpha")
    ax.set_ylabel("验证集准确率")
    ax.set_title("平滑系数对两个模型的影响" if cjk else "Effect of smoothing")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_structure_ablation(rows, path, cjk):
    labels = [r["structure"] for r in rows]
    vals = [r["test_accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(vals)), vals, color="tab:purple", alpha=0.85)
    ax.set_xticks(range(len(vals)), labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylim(min(vals) - 0.05, max(vals) + 0.02)
    ax.set_ylabel("测试集准确率")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_title("结构消融实验：特征间有向边的贡献" if cjk else "Structure ablation")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_markdown(nb, alpha, ablation, features) -> str:
    lines = ["# 补充实验结果（experiments.py 自动生成）", "",
             "> 所有对照实验都在训练集内部完成：50,000 张训练 / 10,000 张验证。", "",
             "## 1. 朴素贝叶斯的预处理方式 × 平滑系数（验证集准确率）", "",
             "| 模型 | " + " | ".join(f"alpha={a}" for a in nb["alphas"]) + " |",
             "| --- |" + " --- |" * len(nb["alphas"])]
    for row in nb["rows"]:
        lines.append(f"| {row['model']} | " + " | ".join(f"{a:.4f}" for a in row["accuracies"]) + " |")
    lines += ["", "## 2. 平滑系数敏感性", "",
              "| alpha | " + " | ".join(f"{a:g}" for a in alpha["alphas"]) + " |",
              "| --- |" + " --- |" * len(alpha["alphas"]),
              "| Naive Bayes | " + " | ".join(f"{v:.4f}" for v in alpha["naive_bayes"]) + " |",
              "| Bayes Net | " + " | ".join(f"{v:.4f}" for v in alpha["bayes_net"]) + " |",
              "", "## 3. 结构消融", "",
              "| 结构 | 特征间边数 | 验证集 | 测试集 | 平均对数似然 log P(y,F) |",
              "| --- | --- | --- | --- | --- |"]
    for r in ablation:
        lines.append(f"| {r['structure']} | {r['edges']} | {r['val_accuracy']:.4f} | "
                     f"{r['test_accuracy']:.4f} | {r['mean_max_log_joint']:.1f} |")
    lines += ["", "## 4. 特征集消融（同样的 CPT 学习代码，只换特征）", "",
              "| 特征方案 | 特征间边数 | 验证集准确率 |", "| --- | --- | --- |"]
    for r in features:
        lines.append(f"| {r['features']} | {r['edges']} | {r['val_accuracy']:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    out_dir = HERE / "figures"
    out_dir.mkdir(exist_ok=True)
    cjk = pipeline.setup_fonts()
    data_dir = HERE / "assignment2-data" / "mnist"
    print("切分数据（训练 50k / 验证 10k / 测试 10k）...")
    X_fit, y_fit, X_val, y_val, X_test, y_test = split_data(data_dir)

    print("\n[1] 朴素贝叶斯：预处理 × 平滑")
    nb = exp_nb_variants(X_fit, y_fit, X_val, y_val)

    print("\n[2] 贝叶斯网络：特征提取")
    t0 = time.time()
    F_fit = bn.extract_features(X_fit)
    F_val = bn.extract_features(X_val)
    F_test = bn.extract_features(X_test)
    print(f"  完成，用时 {time.time() - t0:.1f}s")

    print("\n[3] 平滑系数敏感性")
    alpha = exp_alpha_sensitivity(X_fit, y_fit, X_val, y_val, F_fit, F_val)

    print("\n[4] 结构消融")
    ablation = exp_structure_ablation(F_fit, y_fit, F_val, y_val, F_test, y_test)

    print("\n[5] 特征集消融")
    features = exp_feature_sets(X_fit, y_fit, X_val, y_val, F_fit, F_val)

    plot_alpha_curve(alpha, out_dir / "alpha_sensitivity.png", cjk)
    plot_structure_ablation(ablation, out_dir / "structure_ablation.png", cjk)
    (out_dir / "experiment_results_extra.md").write_text(
        render_markdown(nb, alpha, ablation, features), encoding="utf-8")
    print(f"\n已写入 {out_dir}/alpha_sensitivity.png、structure_ablation.png、"
          "experiment_results_extra.md")


if __name__ == "__main__":
    main()
