#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""naive_bayes.py — 朴素贝叶斯分类器（人工智能 作业二，统一协议 v1）

协议接口（文件名、类名、签名均不可修改）::

    class NaiveBayesClassifier:
        def __init__(self, alpha: float = 1.0): ...
        def fit(self, X, y): ...
        def predict(self, X): ...

算法要点
--------
* 判据：``y_hat = argmax_y P(y) * prod_i P(x_i | y)``。784 个概率直接连乘
  会下溢成 0，因此本实现全程在**对数域**运算：
  ``log P(y|X) = log P(y) + sum_i log P(x_i|y) + const``，
  每个样本只需一次矩阵乘法（向量化的对数似然累积）。
* 条件独立假设：给定类别 y 后，任意两个像素 x_i、x_j 相互独立，于是
  ``P(X|y)`` 从 784 维联合分布退化成 784 个一维分布之积；每个像素的
  条件分布只有 1~2 个参数（由 ``variant`` 决定），60,000 张训练图像就足以
  把 10 x 784 张条件概率表估准。
* 平滑：所有条件概率都做加 alpha 平滑（alpha=1 即 Laplace 平滑），
  ``theta = (count + alpha) / (total + alpha * n_values)``；先验同样平滑。
  没有平滑时，只要某个像素组合在训练集中没出现过，连乘结果就恒为 0。
* 三种像素建模方式（``variant``），对应“对像素做合适预处理”的三种选择：

  ===============  ==========================================================
  ``bernoulli``    先按 ``pixel > threshold * 255`` 二值化，对每个像素估计
                   ``P(x_i = 1 | y)``，即伯努利（Bernoulli）朴素贝叶斯。
  ``multinomial``  直接使用 0-255 的灰度值（视为该像素的计数），估计
                   ``P(gray_i | y)`` 多项分布，即多项式（Multinomial）NB。
  ``categorical``  把灰度离散成 ``n_bins`` 档后按分类分布建模，即离散化
                   （Categorical）NB，是上面两种方式的推广。
  ===============  ==========================================================

本文件只依赖 NumPy，**没有**调用 ``sklearn.naive_bayes`` 或任何现成的
朴素贝叶斯实现；先验、条件概率、对数似然与预测全部自行推导实现。
"""

from __future__ import annotations

import numpy as np

__all__ = ["NaiveBayesClassifier"]

VARIANTS = ("bernoulli", "multinomial", "categorical")


def _as_2d(X) -> np.ndarray:
    """把 (n, 28, 28) 或 (n, 784) 的输入统一成 (n, 784) 的 float64 矩阵。"""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 3:
        X = X.reshape(X.shape[0], -1)
    if X.ndim != 2:
        raise ValueError(f"X 应为 (n, 28, 28) 或 (n, 784)，实际 shape={X.shape}")
    return X


def _log_bin_edges(n_bins: int) -> np.ndarray:
    """离散化用的分档边界：0 单独一档（纸面背景），其余按灰度均匀分档。

    返回 ``n_bins - 1`` 个边界，因此恰好把 0-255 分成 ``n_bins`` 档。
    例如 ``n_bins=5`` -> ``[1, 64, 128, 192]``，对应 5 档：
    ``[0] [1,64] [65,128] [129,192] [193,255]``。把 0 单独拎出来，
    是因为“有没有笔画”（``pixel > 0``）是单个像素上信息量最大的区分。
    """
    if n_bins < 2:
        raise ValueError("n_bins 至少为 2")
    interior = np.linspace(0.0, 256.0, n_bins)[1:-1]
    return np.unique(np.concatenate(([1.0], interior)))


class NaiveBayesClassifier:
    """朴素贝叶斯分类器（课程协议 v1）。

    Parameters
    ----------
    alpha:
        拉普拉斯平滑系数，默认 1.0（协议默认值）。
    variant:
        ``"bernoulli"`` / ``"multinomial"`` / ``"categorical"``，见模块文档。
        默认 ``"categorical"``（配合 ``n_bins=8``），这是在本作业验证集上
        通过对比三种预处理方式后选出的最优配置；只调用
        ``NaiveBayesClassifier(alpha=1.0)`` 即可得到报告中的模型。
    threshold:
        仅 ``bernoulli`` 使用，二值化阈值（占 255 的比例），``0`` 表示 ``pixel > 0``。
    n_bins:
        仅 ``categorical`` 使用，灰度离散档数（默认 8，实验范围 3~16）。
    prior_alpha:
        先验平滑系数，``None`` 表示与 ``alpha`` 相同。
    """

    def __init__(
        self,
        alpha: float = 1.0,
        variant: str = "categorical",
        threshold: float = 0.5,
        n_bins: int = 8,
        prior_alpha: float | None = None,
    ):
        if alpha <= 0:
            raise ValueError("alpha 必须为正数（平滑系数）")
        if variant not in VARIANTS:
            raise ValueError(f"variant 必须是 {VARIANTS} 之一，实际为 {variant!r}")
        self.alpha = float(alpha)
        self.variant = variant
        self.threshold = float(threshold)
        self.n_bins = int(n_bins)
        self.prior_alpha = float(alpha if prior_alpha is None else prior_alpha)
        self._edges: np.ndarray | None = None  # categorical 的分档边界（fit 时确定）

    # ------------------------------------------------------------------ #
    # 预处理：原始像素 -> 建模用的特征表示
    # ------------------------------------------------------------------ #
    def _binarize(self, X: np.ndarray) -> np.ndarray:
        return (X > self.threshold * 255.0).astype(np.float64)

    def _discretize(self, X: np.ndarray) -> np.ndarray:
        return np.searchsorted(self._edges, X, side="right").astype(np.int16)

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if self.variant == "bernoulli":
            return self._binarize(X)
        if self.variant == "multinomial":
            return X
        if self._edges is None:
            self._edges = _log_bin_edges(self.n_bins)
        return self._discretize(X)

    # ------------------------------------------------------------------ #
    # 训练：数数 + 平滑，得到 log 先验与 log 条件概率
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        """用训练数据估计先验 P(y) 与条件概率 P(x_i|y)。"""
        X = _as_2d(X)
        y = np.asarray(y).astype(np.int64).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("X 与 y 的样本数不一致")
        if X.shape[1] != 784:
            raise ValueError(f"每个样本应为 784 维像素，实际 {X.shape[1]}")

        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        n_classes = self.classes_.size
        n_samples, n_features = X.shape

        # 类别先验 P(y)：加 alpha 平滑（避免某个类别在训练集中缺席时 P(y)=0）
        counts_y = np.array([(y == c).sum() for c in self.classes_], dtype=np.float64)
        self.log_prior_ = np.log(counts_y + self.prior_alpha) - np.log(
            counts_y.sum() + self.prior_alpha * n_classes
        )

        if self.variant == "categorical" and self._edges is None:
            self._edges = _log_bin_edges(self.n_bins)
        F = self._transform(X)

        if self.variant == "bernoulli":
            # counts_1[c, i] = 类别 c 中第 i 个像素为 1 的样本数
            counts_1 = np.stack([F[y == c].sum(axis=0) for c in self.classes_])
            totals = counts_y[:, None]
            theta = (counts_1 + self.alpha) / (totals + 2.0 * self.alpha)
            self.log_prob_ = np.log(theta)                  # log P(x_i = 1 | y)
            self.log_prob_neg_ = np.log1p(-theta)           # log P(x_i = 0 | y)
            # 预测用的紧凑形式：logit = log P(1|y) - log P(0|y)
            self.log_odds_ = self.log_prob_ - self.log_prob_neg_
            self.log_const_ = self.log_prob_neg_.sum(axis=1)
        elif self.variant == "multinomial":
            # counts_n[c, i] = 类别 c 中第 i 个像素的灰度总和
            counts_n = np.stack([F[y == c].sum(axis=0) for c in self.classes_])
            theta = (counts_n + self.alpha) / (
                counts_n.sum(axis=1, keepdims=True) + self.alpha * n_features
            )
            self.log_prob_ = np.log(theta)
        else:  # categorical
            n_bins = int(self._edges.size) + 1
            self.log_prob_ = np.empty((n_classes, n_features, n_bins), dtype=np.float64)
            for k, c in enumerate(self.classes_):  # 每档一次矩阵累加，避免 Python 逐样本循环
                F_c = F[y == c]
                for b in range(n_bins):
                    counts_b = (F_c == b).sum(axis=0).astype(np.float64)
                    self.log_prob_[k, :, b] = np.log(
                        (counts_b + self.alpha) / (counts_y[k] + self.alpha * n_bins)
                    )
            self.n_bins_ = n_bins

        self.n_features_out_ = n_features
        return self

    # ------------------------------------------------------------------ #
    # 预测：log 联合概率最大者获胜
    # ------------------------------------------------------------------ #
    def _joint_log_likelihood(self, X) -> np.ndarray:
        """返回 (n_samples, n_classes) 的 log P(y) + log P(X|y)（未归一化后验）。"""
        X = _as_2d(X)
        F = self._transform(X)
        if self.variant == "bernoulli":
            # sum_i [ x_i * log P(1|y) + (1-x_i) * log P(0|y) ]
            # = F @ logit.T + sum_i log P(0|y)
            return F @ self.log_odds_.T + self.log_const_ + self.log_prior_
        if self.variant == "multinomial":
            # 多项式系数与 y 无关，可省略
            return F @ self.log_prob_.T + self.log_prior_
        # categorical：对每一档取出 log P(第 b 档 | y) 再按像素求和
        joint = np.tile(self.log_prior_, (F.shape[0], 1))
        table = self.log_prob_  # (n_classes, n_features, n_bins)
        for b in range(table.shape[2]):
            mask = (F == b).astype(np.float64)      # (n_samples, n_features)
            joint += mask @ table[:, :, b].T        # (n_samples, n_classes)
        return joint

    def predict(self, X):
        """返回 shape 为 (n_samples,) 的预测标签数组。"""
        if not hasattr(self, "log_prior_"):
            raise RuntimeError("请先调用 fit() 训练模型")
        joint = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(joint, axis=1)]

    def predict_log_proba(self, X) -> np.ndarray:
        """归一化的对数后验 log P(y|X)（用 log-sum-exp 保证数值稳定）。"""
        if not hasattr(self, "log_prior_"):
            raise RuntimeError("请先调用 fit() 训练模型")
        joint = self._joint_log_likelihood(X)
        shift = joint.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(joint - shift).sum(axis=1, keepdims=True)) + shift
        return joint - log_z

    def predict_proba(self, X) -> np.ndarray:
        """归一化的后验 P(y|X)，便于误差分析。"""
        return np.exp(self.predict_log_proba(X))


if __name__ == "__main__":  # 极简自检：用玩具数据验证接口可跑通
    rng = np.random.default_rng(0)
    X_toy = rng.integers(0, 256, size=(40, 784))
    y_toy = rng.integers(0, 10, size=40)
    for _v in VARIANTS:
        _clf = NaiveBayesClassifier(alpha=1.0, variant=_v).fit(X_toy, y_toy)
        _p = _clf.predict(X_toy)
        _pr = _clf.predict_proba(X_toy)
        assert _p.shape == (40,) and _pr.shape == (40, 10)
        assert np.allclose(_pr.sum(axis=1), 1.0)
        print(f"{_v:12s} 训练/预测接口正常（预测分布和=1）")
