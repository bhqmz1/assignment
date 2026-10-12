#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main.py — 作业二：训练与评估入口

用法::

    python main.py                  # 完整实验：调参 -> 训练 -> 测试集评估 -> 出图
    python main.py --quick          # 小样本快速跑通流程（冒烟测试）
    python main.py --no-sweep       # 跳过超参数搜索，直接用默认配置

产出（默认写入 assignment2/figures/）：

    confusion_matrix_naive_bayes.png / confusion_matrix_bayes_net.png
    misclassified_naive_bayes.png    / misclassified_bayes_net.png
    bayes_net_structure.png          # 贝叶斯网络结构图
    feature_information.png          # 每个特征与类别的互信息
    metrics.json / experiment_results.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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

N_CLASSES = 10


# ---------------------------------------------------------------------- #
# 中文字体：有就显示中文，没有就退回英文，避免图上出现方块
# ---------------------------------------------------------------------- #
def setup_fonts() -> bool:
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                 "WenQuanYi Zen Hei", "PingFang SC", "Heiti SC"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def load_mnist(data_dir: Path):
    """加载课程提供的 MNIST 数据（复用课程自带的 mnist_loader.py）。"""
    loader_path = data_dir / "mnist_loader.py"
    if not loader_path.exists():
        raise SystemExit(
            f"找不到 {loader_path}。\n"
            "请先把 assignment2-data.zip 解压到 assignment2/ 目录下（仓库不提交原始数据）。"
        )
    spec = importlib.util.spec_from_file_location("course_mnist_loader", loader_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    X_train, y_train, X_test, y_test = module.load_mnist(data_dir)
    flat = lambda X: X.reshape(len(X), -1).astype(np.float64)  # noqa: E731
    return flat(X_train), y_train, flat(X_test), y_test


# ---------------------------------------------------------------------- #
# 评价指标（全部自己实现，不调用 sklearn.metrics）
# ---------------------------------------------------------------------- #
def confusion_matrix(y_true, y_pred) -> np.ndarray:
    return np.bincount(y_true * N_CLASSES + y_pred, minlength=N_CLASSES ** 2).reshape(
        N_CLASSES, N_CLASSES)


def _safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, dtype=float)), where=np.asarray(b) != 0)


def evaluate(y_true, y_pred) -> dict:
    """返回 Accuracy、Macro Precision/Recall/F1、每类指标与混淆矩阵。"""
    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_precision": [float(v) for v in precision],
        "per_class_recall": [float(v) for v in recall],
        "per_class_f1": [float(v) for v in f1],
        "confusion_matrix": cm.tolist(),
    }


def most_confused_pairs(cm: np.ndarray, top: int = 6):
    """最容易混淆的数字对（按双向错误数排序，忽略对角线）。"""
    pairs = []
    for i in range(N_CLASSES):
        for j in range(i + 1, N_CLASSES):
            pairs.append((int(cm[i, j] + cm[j, i]), i, j, int(cm[i, j]), int(cm[j, i])))
    return sorted(pairs, reverse=True)[:top]


# ---------------------------------------------------------------------- #
# 超参数选择（在训练集划出的验证集上做，测试集只用于最终报告）
# ---------------------------------------------------------------------- #
NB_GRID = [
    ("bernoulli", {"variant": "bernoulli", "threshold": t, "alpha": a})
    for t in (0.0, 0.5) for a in (0.01, 1.0)
] + [
    ("multinomial", {"variant": "multinomial", "alpha": a}) for a in (0.1, 1.0)
] + [
    ("categorical", {"variant": "categorical", "n_bins": b, "alpha": a})
    for b in (3, 5, 8, 16) for a in (0.01, 1.0)
]


def sweep_naive_bayes(X_fit, y_fit, X_val, y_val, verbose=True):
    """在小验证集上比较朴素贝叶斯的各种预处理/平滑配置。"""
    rows = []
    for _, params in NB_GRID:
        t0 = time.time()
        clf = NaiveBayesClassifier(**params).fit(X_fit, y_fit)
        acc = float((clf.predict(X_val) == y_val).mean())
        rows.append({**params, "val_accuracy": acc, "seconds": time.time() - t0})
        if verbose:
            tag = params["variant"]
            extra = (f"threshold={params['threshold']}" if tag == "bernoulli"
                     else f"n_bins={params['n_bins']}" if tag == "categorical" else "")
            print(f"    {tag:12s} alpha={params['alpha']:<5} {extra:18s} val_acc={acc:.4f}")
    best = max(rows, key=lambda r: r["val_accuracy"])
    params = {k: v for k, v in best.items() if k not in ("val_accuracy", "seconds")}
    return params, rows


BN_ALPHAS = (1.0, 0.5, 0.1, 0.01)


def sweep_bayes_net(F_fit, y_fit, F_val, y_val, verbose=True):
    rows = []
    for alpha in BN_ALPHAS:
        t0 = time.time()
        clf = bn.BayesNetClassifier(alpha=alpha).fit_features(F_fit, y_fit)
        acc = float((clf.predict_features(F_val) == y_val).mean())
        rows.append({"alpha": alpha, "val_accuracy": acc, "seconds": time.time() - t0})
        if verbose:
            print(f"    alpha={alpha:<5} val_acc={acc:.4f}")
    best = max(rows, key=lambda r: r["val_accuracy"])
    return {"alpha": best["alpha"]}, rows


# ---------------------------------------------------------------------- #
# 特征与结构信息（报告用）
# ---------------------------------------------------------------------- #
def feature_information(F, y):
    """每个特征与类别 Y 的互信息 I(F;Y)（bit）。"""
    n = len(y)
    out = []
    for j, name in enumerate(bn.FEATURE_NAMES):
        joint = np.zeros((bn.N_LEVELS[j], N_CLASSES))
        for level in range(bn.N_LEVELS[j]):
            for c in range(N_CLASSES):
                joint[level, c] = ((F[:, j] == level) & (y == c)).sum()
        p = joint / n
        px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = p * np.log2(p / (px * py))
        out.append({"feature": name, "name_cn": bn.FEATURE_CN[j],
                    "levels": int(bn.N_LEVELS[j]), "mutual_information": float(np.nansum(term))})
    return out


# ---------------------------------------------------------------------- #
# 画图
# ---------------------------------------------------------------------- #
def plot_confusion(cm, title, path, cjk):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(N_CLASSES), range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES), range(N_CLASSES))
    ax.set_xlabel("预测标签" if cjk else "Predicted")
    ax.set_ylabel("真实标签" if cjk else "True")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_misclassified(X, y_true, y_pred, proba, path, title, cjk, count=12):
    """绘制误分类样例：优先覆盖不同的 (真实, 预测) 组合，组内挑最有把握的错误。"""
    wrong = np.flatnonzero(y_true != y_pred)
    conf = proba[np.arange(len(proba)), y_pred]
    confident = wrong[np.argsort(-conf[wrong])]
    counts = {}
    for k in wrong:
        counts[(int(y_true[k]), int(y_pred[k]))] = counts.get((int(y_true[k]), int(y_pred[k])), 0) + 1
    picked, seen = [], set()
    for k in confident:                                   # 每个混淆组合先各取一个
        pair = (int(y_true[k]), int(y_pred[k]))
        if pair not in seen:
            seen.add(pair)
            picked.append(k)
        if len(picked) >= count:
            break
    for k in confident:                                   # 不够 12 张时用剩余最自信的补齐
        if len(picked) >= count:
            break
        if k not in picked:
            picked.append(k)
    order = sorted(picked, key=lambda k: -counts[(int(y_true[k]), int(y_pred[k]))])
    cols = 6
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.9))
    for ax, k in zip(np.ravel(axes), order):
        ax.imshow(X[k].reshape(28, 28), cmap="gray_r")
        ax.set_title(f"{y_true[k]}→{y_pred[k]}  p={conf[k]:.2f}", fontsize=9)
        ax.axis("off")
    for ax in np.ravel(axes)[len(order):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [int(k) for k in order]


def plot_structure(path, cjk):
    """手工绘制贝叶斯网络结构图（Y 为根节点，3x3 网格按空间位置摆放）。"""
    spec = bn.dag_spec()
    names = spec["names"]
    labels = dict(zip(names, spec["names_cn"]))
    labels["Y"] = "类别 Y" if cjk else "class Y"

    xs, ys = (0.15, 0.37, 0.59), (0.72, 0.46, 0.20)   # 网格：列 x、行 y（上到下）
    pos = {"Y": (0.37, 0.95)}
    for i in range(3):
        for j in range(3):
            pos[names[i * 3 + j]] = (xs[j], ys[i])
    pos[names[9]], pos[names[10]], pos[names[11]] = (0.90, 0.72), (0.90, 0.46), (0.90, 0.20)

    # 特征之间的边：网格内的短边画直线，连到摘要特征的边画弧线以免穿过其他节点
    curved = {(names.index("cell_11"), 9): 0.18, (names.index("cell_01"), 9): -0.18,
              (names.index("cell_10"), 10): -0.12, (names.index("cell_12"), 10): 0.28,
              (names.index("cell_02"), 11): 0.0, (names.index("cell_20"), 11): 0.22}

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for name in names:                              # Y -> 每个特征（浅灰）
        ax.annotate("", xy=pos[name], xytext=pos["Y"],
                    arrowprops=dict(arrowstyle="->", color="0.62", lw=0.9, alpha=0.5,
                                    shrinkA=24, shrinkB=17))
    for k, name in enumerate(names):                # 特征 -> 特征（红色）
        for pa in spec["parents"][k]:
            ax.annotate("", xy=pos[name], xytext=pos[names[pa]],
                        arrowprops=dict(arrowstyle="-|>", color="tab:red", lw=1.8,
                                        connectionstyle=f"arc3,rad={curved.get((pa, k), 0.0)}",
                                        shrinkA=17, shrinkB=17, alpha=0.9))
    for name, (x, y) in pos.items():
        root = name == "Y"
        ax.text(x, y, labels[name], ha="center", va="center", zorder=5,
                fontsize=11 if root else 9.5, color="white",
                bbox=dict(boxstyle="round,pad=0.45", fc="tab:blue" if root else "0.45",
                          ec="none"))
    legend = [plt.Line2D([], [], color="0.62", lw=1.4,
                         label="P(F|Y)：类别决定每个特征" if cjk else "P(F|Y)"),
              plt.Line2D([], [], color="tab:red", lw=1.8,
                         label="P(F|Parents,Y)：特征之间的依赖" if cjk else "P(F|Parents,Y)")]
    ax.legend(handles=legend, loc="lower left", frameon=False, fontsize=10)
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.02, 1.02)
    ax.axis("off")
    ax.set_title("贝叶斯网络结构：根节点 Y + 12 个离散特征节点（12 条特征间有向边）"
                 if cjk else "Bayesian network structure (root Y + 12 feature nodes)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_information(info, path, cjk):
    names = [f"{d['name_cn']}\n{d['feature']}" if cjk else d["feature"] for d in info]
    vals = [d["mutual_information"] for d in info]
    order = np.argsort(vals)[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(range(len(vals)), [vals[i] for i in order], color="tab:green", alpha=0.8)
    ax.set_xticks(range(len(vals)), [names[i] for i in order], fontsize=8, rotation=30,
                  ha="right")
    ax.set_ylabel("I(F;Y) / bit" if cjk else "I(F;Y) bits")
    ax.set_title("每个离散特征与类别标签的互信息" if cjk else "Mutual information with the label")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- #
# 主流程
# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="作业二：MNIST 上的朴素贝叶斯与小型贝叶斯网络")
    ap.add_argument("--data", default=str(HERE / "assignment2-data" / "mnist"))
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-size", type=int, default=10000)
    ap.add_argument("--quick", action="store_true", help="小样本冒烟测试")
    ap.add_argument("--no-sweep", action="store_true", help="跳过超参数搜索")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cjk = setup_fonts()

    print("=" * 70)
    print("作业二：手写数字识别（朴素贝叶斯 + 小型贝叶斯网络）")
    print("=" * 70)
    X_train, y_train, X_test, y_test = load_mnist(Path(args.data))
    if args.quick:
        X_train, y_train = X_train[:6000], y_train[:6000]
        X_test, y_test = X_test[:2000], y_test[:2000]
    print(f"训练集 {X_train.shape}  测试集 {X_test.shape}")

    # 训练集再切出一个验证集：调参只看验证集，测试集留到最后
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X_train))
    val_idx = perm[:min(args.val_size, len(perm) // 5)]
    fit_idx = perm[len(val_idx):]
    X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]
    print(f"其中训练子集 {X_fit.shape[0]}，验证集 {X_val.shape[0]}")

    metrics = {"config": vars(args), "nb_sweep": [], "bn_sweep": []}

    # ---------------- 朴素贝叶斯 ----------------
    print("\n[1/4] 朴素贝叶斯：在验证集上选择预处理与平滑系数")
    if args.no_sweep:
        nb_params = {"variant": "categorical", "n_bins": 8, "alpha": 1.0}
    else:
        nb_params, nb_rows = sweep_naive_bayes(X_fit, y_fit, X_val, y_val)
        metrics["nb_sweep"] = nb_rows
    print("  选中配置:", nb_params)
    t0 = time.time()
    nb = NaiveBayesClassifier(**nb_params).fit(X_train, y_train)
    nb_fit_seconds = time.time() - t0
    t0 = time.time()
    nb_proba = nb.predict_proba(X_test)
    nb_pred = nb.classes_[np.argmax(nb_proba, axis=1)]
    nb_predict_seconds = time.time() - t0
    nb_metrics = evaluate(y_test, nb_pred)
    nb_metrics.update({"params": nb_params, "fit_seconds": nb_fit_seconds,
                       "predict_seconds": nb_predict_seconds})

    # ---------------- 贝叶斯网络 ----------------
    print("\n[2/4] 贝叶斯网络：提取特征并在验证集上选择平滑系数")
    t0 = time.time()
    F_train = bn.extract_features(X_train)
    F_val = bn.extract_features(X_val)
    F_test = bn.extract_features(X_test)
    print(f"  特征提取完成（{len(bn.FEATURE_NAMES)} 个离散特征，"
          f"{np.array(bn.N_LEVELS)} 档），用时 {time.time() - t0:.1f}s")
    if args.no_sweep:
        bn_params = {"alpha": 1.0}
    else:
        bn_params, bn_rows = sweep_bayes_net(F_train[fit_idx], y_fit, F_val, y_val)
        metrics["bn_sweep"] = bn_rows
    print("  选中配置:", bn_params)
    t0 = time.time()
    net = bn.BayesNetClassifier(**bn_params).fit_features(F_train, y_train)
    net_fit_seconds = time.time() - t0
    net_proba = net.predict_proba_features(F_test)
    net_pred = net.classes_[np.argmax(net_proba, axis=1)]
    net_metrics = evaluate(y_test, net_pred)
    net_metrics.update({"params": bn_params, "fit_seconds": net_fit_seconds})

    # 对照：同样 12 个特征、但没有任何特征间边的朴素版本
    old_parents = bn.PARENTS
    bn.PARENTS = [[] for _ in bn.FEATURE_NAMES]
    plain = bn.BayesNetClassifier(**bn_params).fit_features(F_train, y_train)
    plain_pred = plain.predict_features(F_test)
    plain_metrics = evaluate(y_test, plain_pred)
    bn.PARENTS = old_parents
    print(f"  对照（无边形状网络）: acc={plain_metrics['accuracy']:.4f}")

    # ---------------- 报告与图 ----------------
    print("\n[3/4] 指标与混淆矩阵")
    for label, m, pred in (("Naive Bayes", nb_metrics, nb_pred), ("Bayes Net", net_metrics, net_pred)):
        print(f"  {label:12s} acc={m['accuracy']:.4f}  macroP={m['macro_precision']:.4f}  "
              f"macroR={m['macro_recall']:.4f}  macroF1={m['macro_f1']:.4f}")
    nb_info = feature_information(F_train, y_train)
    for key, val in (("naive_bayes", nb_metrics), ("bayes_net", net_metrics),
                     ("bayes_net_no_edges", plain_metrics)):
        metrics[key] = val
    metrics["feature_information"] = nb_info
    metrics["most_confused_pairs"] = {
        "naive_bayes": most_confused_pairs(np.array(nb_metrics["confusion_matrix"])),
        "bayes_net": most_confused_pairs(np.array(net_metrics["confusion_matrix"])),
    }

    print("\n[4/4] 保存图片与结果")
    plot_confusion(np.array(nb_metrics["confusion_matrix"]), "Naive Bayes 混淆矩阵",
                   out_dir / "confusion_matrix_naive_bayes.png", cjk)
    plot_confusion(np.array(net_metrics["confusion_matrix"]), "Bayes Net 混淆矩阵",
                   out_dir / "confusion_matrix_bayes_net.png", cjk)
    nb_wrong = plot_misclassified(X_test, y_test, nb_pred, nb_proba,
                                  out_dir / "misclassified_naive_bayes.png",
                                  "朴素贝叶斯误分类样例（真实→预测）", cjk)
    net_wrong = plot_misclassified(X_test, y_test, net_pred, net_proba,
                                   out_dir / "misclassified_bayes_net.png",
                                   "贝叶斯网络误分类样例（真实→预测）", cjk)
    plot_structure(out_dir / "bayes_net_structure.png", cjk)
    plot_feature_information(nb_info, out_dir / "feature_information.png", cjk)
    metrics["misclassified_examples"] = {"naive_bayes": nb_wrong, "bayes_net": net_wrong}

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    text = render_results(metrics, cjk)
    (out_dir / "experiment_results.md").write_text(text, encoding="utf-8")
    print(f"  已写入 {out_dir}/（metrics.json、experiment_results.md、6 张图）")
    print("\n完成。")


def render_results(metrics, cjk) -> str:
    nb, net, plain = metrics["naive_bayes"], metrics["bayes_net"], metrics["bayes_net_no_edges"]
    lines = [
        "# 实验结果（main.py 自动生成）", "",
        f"- 训练集 60000 / 测试集 10000；验证集 10000（仅用于选择超参数）",
        f"- Naive Bayes 选中配置：`{nb['params']}`（拟合 {nb['fit_seconds']:.1f}s）",
        f"- Bayes Net 选中配置：`{net['params']}`（拟合 {net['fit_seconds']:.1f}s）", "",
        "## 测试集指标", "",
        "| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |",
        "| --- | --- | --- | --- | --- |",
        f"| Naive Bayes | {nb['accuracy']:.4f} | {nb['macro_precision']:.4f} | "
        f"{nb['macro_recall']:.4f} | {nb['macro_f1']:.4f} |",
        f"| Bayes Net | {net['accuracy']:.4f} | {net['macro_precision']:.4f} | "
        f"{net['macro_recall']:.4f} | {net['macro_f1']:.4f} |",
        f"| Bayes Net（去掉特征间有向边，同样 12 个特征） | {plain['accuracy']:.4f} | "
        f"{plain['macro_precision']:.4f} | {plain['macro_recall']:.4f} | {plain['macro_f1']:.4f} |",
        "", "## 每类召回率", "",
        "| 数字 | " + " | ".join(str(d) for d in range(N_CLASSES)) + " |",
        "| --- |" + " --- |" * N_CLASSES,
        "| Naive Bayes | " + " | ".join(f"{v:.3f}" for v in nb["per_class_recall"]) + " |",
        "| Bayes Net | " + " | ".join(f"{v:.3f}" for v in net["per_class_recall"]) + " |",
        "", "## 最容易混淆的数字对（双向错误数）", "",
        "| 数字对 | 合计 | i→j | j→i |",
        "| --- | --- | --- | --- |",
    ]
    for total, i, j, ij, ji in metrics["most_confused_pairs"]["bayes_net"]:
        lines.append(f"| {i} ↔ {j} | {total} | {ij} | {ji} |")
    lines += ["", "## 特征与类别的互信息", "",
              "| 特征 | 含义 | 档数 | I(F;Y)/bit |", "| --- | --- | --- | --- |"]
    for d in sorted(metrics["feature_information"], key=lambda x: -x["mutual_information"]):
        lines.append(f"| `{d['feature']}` | {d['name_cn']} | {d['levels']} | "
                     f"{d['mutual_information']:.4f} |")
    if metrics.get("nb_sweep"):
        lines += ["", "## 朴素贝叶斯验证集搜索", "",
                  "| 配置 | 验证集准确率 |", "| --- | --- |"]
        for r in metrics["nb_sweep"]:
            desc = ", ".join(f"{k}={v}" for k, v in r.items()
                             if k not in ("val_accuracy", "seconds"))
            lines.append(f"| {desc} | {r['val_accuracy']:.4f} |")
    if metrics.get("bn_sweep"):
        lines += ["", "## 贝叶斯网络平滑系数搜索", "", "| alpha | 验证集准确率 |", "| --- | --- |"]
        for r in metrics["bn_sweep"]:
            lines.append(f"| {r['alpha']} | {r['val_accuracy']:.4f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
