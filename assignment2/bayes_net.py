#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bayes_net.py — 小型手工贝叶斯网络分类器（人工智能 作业二，统一协议 v1）

协议接口（文件名、类名、签名均不可修改）::

    class BayesNetClassifier:
        def __init__(self, alpha: float = 1.0): ...
        def fit(self, X, y): ...
        def predict(self, X): ...

    def extract_features(X): ...

设计思路
--------
朴素贝叶斯把 784 个像素直接当特征，假设“给定类别后像素两两独立”；这个假设在
图像上明显不成立（相邻像素高度相关）。本模型走相反的路线：**先把图像压缩成 12
个有明确语义的离散特征**，再让类别节点 ``Y`` 作为根，用少量有向边显式描述特征
之间的依赖（“局部墨迹是由周边墨迹决定的”）。

联合分布按 DAG 分解（课程讲义 §1.2）::

    P(y, F_1..F_k) = P(y) * prod_i P(F_i | Parents(F_i), y)

预测时所有特征都被观测到，因此不需要近似推理，直接取对数联合概率最大者::

    y_hat = argmax_y [ log P(y) + sum_i log P(F_i | Parents(F_i), y) ]

特征（12 个，取值 3~4 档）
--------------------------
========  ==================================================================
编号       含义（连续量按训练集四分位点切档，重合的分位点自动合并）
========  ==================================================================
F1-F9    3x3 网格每格的墨迹密度 ``cell_ij``（i 是行、j 是列，各占 1/3 画面）
         行列方向求和即可得到讲义提到的“上/中/下区域密度”与“左/中/右区域密度”，
         因此网格是对区域密度的细化（见 report.md 的消融实验）。
F10      孔洞数（闭合环个数）0 / 1 / >=2 —— “0,6,8,9 有环”，判别力最强
F11      左右镜像吻合度（对齐到数字外接框后与原图的重合程度）low/mid/high
F12      倾斜度（上半墨迹质心横坐标 − 下半墨迹质心横坐标）左倾/竖直/右倾
========  ==================================================================

有向边（12 条 = 6 个节点 × 2 个父节点；每个特征节点的父节点数不超过 2）

=========================  ======================================================
边                          语义
=========================  ======================================================
F1,F7 -> F4                中间一行由上下两行决定（中左格由左上、左下格决定）
F2,F8 -> F5                中心格由上中、下中格决定
F3,F9 -> F6                中右格由右上、右下格决定
F5,F2 -> F10               笔画围住中心/上中区域时才会出现闭合环（0,6,8,9）
F4,F6 -> F11               左右两侧的墨迹分布决定整体是否左右镜像对称
F3,F7 -> F12               右上格与左下格的墨迹刻画了“右上—左下”的走向（倾斜方向）
=========================  ======================================================

CPT 学习与平滑
--------------
每个节点一张条件概率表 ``P(F_i | Parents(F_i), y)``，用训练集计数 + 加 alpha 平滑
（alpha=1 即 Laplace）估计；父节点组合没出现过时，平滑让该行退化为均匀分布，
而不是让整条链式乘积变成 0。

本文件只依赖 NumPy（``scipy.ndimage`` 存在时仅用于加速连通域标注，缺失时自动
切换到等价的、完全自实现的向量化标注算法），**没有**使用 pgmpy / bnlearn 等
贝叶斯网络库，也没有做任何自动结构学习。
"""

from __future__ import annotations

import numpy as np

try:  # 可选加速：仅用于连通域标注，缺失时下面的纯 NumPy 版本会接管
    from scipy import ndimage as _ndimage
except ImportError:  # pragma: no cover
    _ndimage = None

__all__ = [
    "BayesNetClassifier", "extract_features", "dag_spec",
    "FEATURE_NAMES", "FEATURE_CN", "N_LEVELS", "PARENTS",
]

_IMG = 28                       # 图像边长
_N_PIX = _IMG * _IMG
_INK_THRESHOLD = 128.0          # 二值化阈值：>128 视为笔画（墨水）像素
_CELL_BOUNDS = (0, 10, 19, 28)  # 3x3 网格的行/列分界（28 行三等分）

# ---------------------------------------------------------------------- #
# 特征定义
# ---------------------------------------------------------------------- #
_CELL_NAMES = [f"cell_{i}{j}" for i in range(3) for j in range(3)]
FEATURE_NAMES = _CELL_NAMES + ["holes", "sym_lr", "slant"]
FEATURE_CN = (
    ["左上格", "上中格", "右上格", "中左格", "中心格", "中右格", "左下格", "下中格", "右下格"]
    + ["孔洞数", "左右对称", "倾斜度"]
)

# 连续量的分档切点（训练集分位点，见 report.md §3.2；重合的分位点已合并）。
_THRESH = {
    "cell_00": (0.0000, 0.0400),
    "cell_01": (0.1556, 0.2111, 0.2778),
    "cell_02": (0.0000, 0.0333, 0.0889),
    "cell_10": (0.0000, 0.0667, 0.1556),
    "cell_11": (0.3086, 0.4074, 0.5062),
    "cell_12": (0.0000, 0.0617, 0.1605),
    "cell_20": (0.0000, 0.0222, 0.1000),
    "cell_21": (0.1728, 0.2346, 0.2963),
    "cell_22": (0.0000, 0.0370),
    "sym_lr": (0.1060, 0.1735, 0.2446),
    "slant": (-0.0332, 0.0307, 0.0999),
}

# 每个特征节点的档数：连续量 = 切点数 + 1；孔洞数固定三档 (0 / 1 / >=2)
N_LEVELS = [len(_THRESH[name]) + 1 for name in _CELL_NAMES + ["sym_lr", "slant"]]
N_LEVELS.insert(9, 3)  # F10 holes 插在网格之后

# 每个特征节点的父节点（用下标表示）；Y 是根节点，不出现在父节点里。
_C = {name: k for k, name in enumerate(FEATURE_NAMES)}
PARENTS = [
    [],                    # F1  cell_00    <- Y
    [],                    # F2  cell_01    <- Y
    [],                    # F3  cell_02    <- Y
    [_C["cell_00"], _C["cell_20"]],   # F4  cell_10 <- Y, cell_00, cell_20
    [_C["cell_01"], _C["cell_21"]],   # F5  cell_11 <- Y, cell_01, cell_21
    [_C["cell_02"], _C["cell_22"]],   # F6  cell_12 <- Y, cell_02, cell_22
    [],                    # F7  cell_20    <- Y
    [],                    # F8  cell_21    <- Y
    [],                    # F9  cell_22    <- Y
    [_C["cell_11"], _C["cell_01"]],   # F10 holes  <- Y, cell_11, cell_01
    [_C["cell_10"], _C["cell_12"]],   # F11 sym_lr <- Y, cell_10, cell_12
    [_C["cell_02"], _C["cell_20"]],   # F12 slant  <- Y, cell_02, cell_20
]


# ---------------------------------------------------------------------- #
# 图像预处理与连通域标注
# ---------------------------------------------------------------------- #
def _as_images(X) -> np.ndarray:
    """把 (n, 784) 或 (n, 28, 28) 统一成 (n, 28, 28) 的浮点数组。"""
    X = np.asarray(X)
    if X.ndim == 2 and X.shape[1] == _N_PIX:
        X = X.reshape(-1, _IMG, _IMG)
    if X.ndim == 3 and X.shape[1:] == (_IMG, _IMG):
        return X.astype(np.float32, copy=False)
    raise ValueError(f"X 应为 (n, 784) 或 (n, 28, 28)，实际 shape={X.shape}")


_STRUCT_2D = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def _label_components_numpy(mask: np.ndarray) -> np.ndarray:
    """完全自实现的 4 邻域连通域标注（不依赖 scipy 的备用路径）。

    给每个前景像素一个唯一编号，反复用 min 把邻居编号“向下传播”直到收敛；收敛后
    同一连通域内所有像素都取该域中最小的编号，因此“编号等于自身下标”的前景像素
    个数就是连通域个数。

    传播时背景要用一个大哨兵值（而不是 0），否则 0 会沿着邻居关系把前景编号抹平。
    """
    h, w = mask.shape[1], mask.shape[2]
    sentinel = np.int32(h * w + 1)
    idx = np.arange(1, h * w + 1, dtype=np.int32).reshape(h, w)
    labels = np.where(mask, idx, sentinel).astype(np.int32)
    while True:
        prev = labels
        m = labels.copy()
        m[:, 1:, :] = np.minimum(m[:, 1:, :], labels[:, :-1, :])
        m[:, :-1, :] = np.minimum(m[:, :-1, :], labels[:, 1:, :])
        m[:, :, 1:] = np.minimum(m[:, :, 1:], labels[:, :, :-1])
        m[:, :, :-1] = np.minimum(m[:, :, :-1], labels[:, :, 1:])
        labels = np.where(mask, m, sentinel)
        if np.array_equal(labels, prev):
            return np.where(mask, labels, 0)


def _topology_stats_scipy(mask: np.ndarray, chunk: int = 8192):
    """批量连通域标注：一次标注整个 batch（batch 维不加连通边，域不会跨样本合并），
    再把「每个域的像素散列写到所属样本号」，一次算出各样本的域个数。"""
    n = mask.shape[0]
    comps = np.zeros(n, dtype=np.int64)
    holes = np.zeros(n, dtype=np.int64)
    structure = np.zeros((3, 3, 3), dtype=np.uint8)
    structure[1] = _STRUCT_2D
    for s in range(0, n, chunk):
        block = mask[s:s + chunk]
        m = block.shape[0]
        sample_of_pixel = np.repeat(np.arange(m, dtype=np.int64), _N_PIX)
        labels, total = _ndimage.label(block, structure=structure)      # 前景连通域
        owner = np.zeros(total + 1, dtype=np.int64)
        owner[labels.ravel()] = sample_of_pixel    # 同一个域内像素的样本号相同
        comps[s:s + m] = np.bincount(owner[1:], minlength=m)

        bg_labels, bg_total = _ndimage.label(~block, structure=structure)  # 背景连通域
        owner_bg = np.zeros(bg_total + 1, dtype=np.int64)
        owner_bg[bg_labels.ravel()] = sample_of_pixel
        touches = np.zeros(bg_total + 1, dtype=bool)
        for edge in (bg_labels[:, 0, :], bg_labels[:, -1, :],
                     bg_labels[:, :, 0], bg_labels[:, :, -1]):
            touches[edge.ravel()] = True
        ids = np.arange(1, bg_total + 1)
        holes[s:s + m] = np.bincount(owner_bg[ids[~touches[ids]]], minlength=m)
    return comps, holes


def _topology_stats_fallback(mask: np.ndarray):
    """无 scipy 时的等价实现（逐样本调用自实现的标注算法，较慢但结果一致）。"""
    n = mask.shape[0]
    comps = np.zeros(n, dtype=np.int64)
    holes = np.zeros(n, dtype=np.int64)
    for i in range(n):
        fg = mask[i]
        labels = _label_components_numpy(fg[None])[0]
        comps[i] = np.unique(labels[labels > 0]).size
        bg_labels = _label_components_numpy((~fg)[None])[0]
        border = np.concatenate((bg_labels[0], bg_labels[-1],
                                 bg_labels[:, 0], bg_labels[:, -1]))
        holes[i] = (np.unique(bg_labels[bg_labels > 0]).size
                    - np.unique(border[border > 0]).size)
    return comps, holes


def _topology_stats(mask: np.ndarray):
    """返回 (连通域数, 孔洞数)，均为 (n,) 数组。"""
    if mask.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if _ndimage is not None:
        return _topology_stats_scipy(mask)
    return _topology_stats_fallback(mask)


# ---------------------------------------------------------------------- #
# 连续特征 -> 离散特征
# ---------------------------------------------------------------------- #
def raw_feature_values(X) -> dict:
    """计算全部连续中间量（离散化之前），供 extract_features 与阈值统计共用。"""
    A = _as_images(X)
    Ai = A.astype(np.int16, copy=False)
    mask = A > _INK_THRESHOLD
    values = {}

    # 3x3 网格：每格的墨迹密度
    b = _CELL_BOUNDS
    for i in range(3):
        for j in range(3):
            cell = mask[:, b[i]:b[i + 1], b[j]:b[j + 1]]
            values[f"cell_{i}{j}"] = cell.mean(axis=(1, 2))

    # 外接框：把镜像对齐到数字自身，避免“位置偏移”污染对称性度量
    has_row = mask.any(axis=2)
    has_col = mask.any(axis=1)
    row0 = has_row.argmax(axis=1)
    row1 = _IMG - 1 - has_row[:, ::-1].argmax(axis=1)
    col0 = has_col.argmax(axis=1)
    col1 = _IMG - 1 - has_col[:, ::-1].argmax(axis=1)

    # 灰度镜像吻合度 1 - |A - mirror(A)|_1 / (|A| + |mirror(A)|)_1，落在 [-1,1]
    flip_lr = np.roll(Ai[:, :, ::-1], col0 + col1 - (_IMG - 1), axis=2)
    values["sym_lr"] = 1.0 - np.abs(Ai - flip_lr).sum(axis=(1, 2), dtype=np.int64) / np.maximum(
        (Ai + flip_lr).sum(axis=(1, 2), dtype=np.int64), 1)
    del flip_lr

    # 倾斜度：上下两半墨迹质心的横向偏移，除以 27 归一到 [-1,1]
    cols = np.arange(_IMG, dtype=np.float32)[None, None, :]
    top_half, bot_half = mask[:, :14, :], mask[:, 14:, :]
    cx_top = (top_half * cols).sum(axis=(1, 2)) / np.maximum(top_half.sum(axis=(1, 2)), 1)
    cx_bot = (bot_half * cols).sum(axis=(1, 2)) / np.maximum(bot_half.sum(axis=(1, 2)), 1)
    values["slant"] = (cx_top - cx_bot) / (_IMG - 1)
    return values


def _discretize(values: np.ndarray, name: str) -> np.ndarray:
    """按训练集分位切点分档（``right=True``：区间形如 (a, b]，最小值落在第 0 档）。"""
    return np.digitize(values, _THRESH[name], right=True).astype(np.int8)


def extract_features(X):
    """从原始 784 维图像中提取 12 个离散特征。

    :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵（也接受 (n,28,28)）。
    :return: shape 为 (n_samples, 12) 的离散特征矩阵，第 j 列取值 0..N_LEVELS[j]-1。
    """
    A = _as_images(X)
    values = raw_feature_values(A)
    _comps, holes = _topology_stats(A > _INK_THRESHOLD)

    features = np.empty((A.shape[0], len(FEATURE_NAMES)), dtype=np.int8)
    for j, name in enumerate(FEATURE_NAMES):
        if name == "holes":
            features[:, j] = np.minimum(holes, 2)
        else:
            features[:, j] = _discretize(values[name], name)
    return features


def suggest_thresholds(X, quantiles=(0.25, 0.5, 0.75)) -> dict:
    """（开发用工具）在给定数据上计算各连续特征的切点，便于固定离散化阈值。"""
    values = raw_feature_values(X)
    return {name: tuple(sorted(set(np.quantile(v, quantiles).tolist())))
            for name, v in values.items()}


# ---------------------------------------------------------------------- #
# 贝叶斯网络分类器
# ---------------------------------------------------------------------- #
class BayesNetClassifier:
    """小型手工贝叶斯网络分类器（课程协议 v1）。

    :param alpha: CPT 的拉普拉斯平滑系数，默认 1.0。
    """

    def __init__(self, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha 必须为正数（平滑系数）")
        self.alpha = float(alpha)
        self.structure_ = [list(p) for p in PARENTS]

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        """协议入口：从原始图像提取特征并学习 CPT。"""
        return self.fit_features(extract_features(X), y)

    def fit_features(self, F, y):
        """用已经提取好的离散特征训练（调参时避免重复做特征提取）。"""
        F = np.asarray(F).astype(np.int64)
        y = np.asarray(y).astype(np.int64).ravel()
        if F.shape[0] != y.shape[0]:
            raise ValueError("X 与 y 的样本数不一致")
        if F.shape[1] != len(FEATURE_NAMES):
            raise ValueError("特征列数与 FEATURE_NAMES 不一致")

        self.classes_ = np.unique(y)
        self.n_features_ = F.shape[1]
        C = self.classes_.size
        class_index = np.searchsorted(self.classes_, y)      # 类别 -> 0..C-1

        # 先验 P(y)（同样加 alpha 平滑）
        counts_y = np.bincount(class_index, minlength=C).astype(np.float64)
        self.log_prior_ = np.log(counts_y + self.alpha) - np.log(
            counts_y.sum() + self.alpha * C)

        # 每个节点一张拉平后的 log CPT：位置 = ((c * n_pa) + pa_idx) * L + value
        self.n_configs_ = []
        self.log_cpt_ = []
        for j, parents in enumerate(PARENTS):
            L = N_LEVELS[j]
            n_pa = int(np.prod([N_LEVELS[p] for p in parents])) if parents else 1
            pa_idx = np.zeros(F.shape[0], dtype=np.int64)
            for p in parents:                                 # 父节点取值 -> 单一编号
                pa_idx = pa_idx * N_LEVELS[p] + F[:, p]
            flat = (class_index * n_pa + pa_idx) * L + F[:, j]
            counts = np.bincount(flat, minlength=C * n_pa * L).reshape(C * n_pa, L)
            theta = (counts + self.alpha) / (counts.sum(axis=1, keepdims=True) + self.alpha * L)
            self.n_configs_.append(n_pa)
            self.log_cpt_.append(np.log(theta).ravel())
        return self

    # ------------------------------------------------------------------ #
    # 预测：log 联合概率最大者获胜（所有特征均被观测，无需近似推理）
    # ------------------------------------------------------------------ #
    def predict_log_joint_features(self, F) -> np.ndarray:
        """返回 (n_samples, n_classes) 的 log P(y) + Σ_i log P(F_i | Parents(F_i), y)。"""
        if not hasattr(self, "log_prior_"):
            raise RuntimeError("请先调用 fit() 训练模型")
        F = np.asarray(F).astype(np.int64)
        C = self.classes_.size
        joint = np.tile(self.log_prior_, (F.shape[0], 1))
        for j, parents in enumerate(PARENTS):
            L, n_pa, table = N_LEVELS[j], self.n_configs_[j], self.log_cpt_[j]
            pa_idx = np.zeros(F.shape[0], dtype=np.int64)
            for p in parents:
                pa_idx = pa_idx * N_LEVELS[p] + F[:, p]
            base = pa_idx * L + F[:, j]          # CPT 中不含类别偏移的位置
            for c in range(C):
                joint[:, c] += table[c * n_pa * L + base]
        return joint

    def predict_log_joint(self, X) -> np.ndarray:
        """同上，但输入是原始图像。"""
        return self.predict_log_joint_features(extract_features(X))

    def predict(self, X):
        """返回 shape 为 (n_samples,) 的预测标签数组。"""
        return self.predict_features(extract_features(X))

    def predict_features(self, F):
        """用已提取好的特征做预测（与 extract_features 配对使用）。"""
        joint = self.predict_log_joint_features(F)
        return self.classes_[np.argmax(joint, axis=1)]

    def predict_proba_features(self, F) -> np.ndarray:
        """归一化的后验 P(y|F)（log-sum-exp 保证数值稳定）。"""
        joint = self.predict_log_joint_features(F)
        shift = joint.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(joint - shift).sum(axis=1, keepdims=True)) + shift
        return np.exp(joint - log_z)

    def predict_proba(self, X) -> np.ndarray:
        """归一化的后验 P(y|X)。"""
        return self.predict_proba_features(extract_features(X))


def dag_spec() -> dict:
    """返回图结构描述，供报告与作图使用。"""
    return {
        "names": list(FEATURE_NAMES),
        "names_cn": list(FEATURE_CN),
        "levels": list(N_LEVELS),
        "parents": [list(p) for p in PARENTS],
        "edges": [(p, j) for j, ps in enumerate(PARENTS) for p in ps],
    }


if __name__ == "__main__":  # 极简自检：接口 + 连通域/孔洞计数
    _rng = np.random.default_rng(0)
    _X = (_rng.random((30, 784)) * 255).astype(np.float64)
    _y = _rng.integers(0, 10, size=30)
    _F = extract_features(_X)
    assert _F.shape == (30, len(FEATURE_NAMES))
    assert (_F.max(axis=0) < np.array(N_LEVELS)).all() and (_F.min(axis=0) >= 0).all()
    _clf = BayesNetClassifier(alpha=1.0).fit(_X, _y)
    assert _clf.predict(_X).shape == (30,)
    assert np.allclose(_clf.predict_proba(_X).sum(axis=1), 1.0)

    _mask = np.zeros((2, 28, 28), dtype=bool)
    _mask[0, 5:10, 5:10] = True            # 实心方块：1 个连通域、0 个孔洞
    _mask[1, 5:20, 5:20] = True
    _mask[1, 10:15, 10:15] = False         # 方框：1 个连通域、1 个孔洞
    _labels = _label_components_numpy(_mask)
    _idx = np.arange(1, _N_PIX + 1, dtype=np.int32).reshape(28, 28)
    _np_comp = ((_labels == _idx) & _mask).sum(axis=(1, 2))
    assert list(_np_comp) == [1, 1], _np_comp
    _c2, _h2 = _topology_stats_fallback(_mask)
    assert list(_c2) == [1, 1] and list(_h2) == [0, 1], (_c2, _h2)
    if _ndimage is not None:  # 两条实现路径必须给出完全相同的结果
        _c1, _h1 = _topology_stats_scipy(_mask)
        assert list(_c1) == list(_c2) and list(_h1) == list(_h2), (_c1, _h1)
    print("bayes_net.py 自检通过：12 个离散特征、CPT 学习、预测接口、"
          "连通域/孔洞计数（两条实现路径一致）均正常")
