#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selfcheck.py — 作业二：协议一致性 / 数值正确性自检

运行::

    python selfcheck.py

检查内容：
1. 文件名、类名、接口签名是否与课程协议（Protocol v1）一致；
2. `fit` 是否返回 self、`predict` 的输出形状与取值是否合法；
3. `predict_proba` 是否归一化；
4. 输入 (n,28,28) 的 3 维写法是否同样可用；
5. 模型是否**没有**调用现成的朴素贝叶斯 / 贝叶斯网络库（源码扫描）；
6. 贝叶斯网络的每一行 CPT 是否严格归一化为 1（这是联合分布归一化的充分条件）；
7. 无 SciPy 时的连通域实现与 SciPy 实现结果是否完全一致；
8. 相同输入是否给出确定性（可复现）的预测。
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PASS, FAIL = "[通过]", "[失败]"
_results = []


def check(name, condition, detail=""):
    _results.append((name, bool(condition), detail))
    print(f"{PASS if condition else FAIL} {name}" + (f"  —— {detail}" if detail else ""))
    return bool(condition)


def check_protocol():
    nb = importlib.import_module("naive_bayes")
    net = importlib.import_module("bayes_net")

    check("naive_bayes.py 中定义了 NaiveBayesClassifier",
          hasattr(nb, "NaiveBayesClassifier"))
    check("bayes_net.py 中定义了 BayesNetClassifier 与 extract_features",
          hasattr(net, "BayesNetClassifier") and callable(net.extract_features))

    sig_nb = inspect.signature(nb.NaiveBayesClassifier.__init__)
    check("NaiveBayesClassifier.__init__(alpha=1.0)",
          "alpha" in sig_nb.parameters
          and sig_nb.parameters["alpha"].default == 1.0,
          str(sig_nb))
    sig_net = inspect.signature(net.BayesNetClassifier.__init__)
    check("BayesNetClassifier.__init__(alpha=1.0)",
          "alpha" in sig_net.parameters
          and sig_net.parameters["alpha"].default == 1.0,
          str(sig_net))
    for cls, mod in ((nb.NaiveBayesClassifier, nb), (net.BayesNetClassifier, net)):
        for method in ("fit", "predict"):
            params = list(inspect.signature(getattr(cls, method)).parameters)
            check(f"{cls.__name__}.{method}(self, X, y)" if method == "fit"
                  else f"{cls.__name__}.{method}(self, X)",
                  params[:3] == (["self", "X", "y"] if method == "fit" else ["self", "X"]),
                  f"参数 = {params}")
    check("extract_features(X) 签名正确",
          list(inspect.signature(net.extract_features).parameters) == ["X"])

    # 源码扫描：不得调用现成的概率模型库
    forbidden = ("sklearn", "scikit", "pgmpy", "bnlearn", "pomegranate",
                 "tensorflow", "torch", "statsmodels")
    for path in (HERE / "naive_bayes.py", HERE / "bayes_net.py"):
        text = path.read_text(encoding="utf-8")
        hits = sorted({m for m in forbidden if re.search(rf"^\s*(?:import|from)\s+{m}\b",
                                                         text, re.M)})
        check(f"{path.name} 未导入任何现成的贝叶斯/概率模型库", not hits, f"命中 = {hits}")
    return nb, net


def check_behaviour(nb, net):
    rng = np.random.default_rng(0)
    X = (rng.random((60, 784)) * 255)
    y = rng.integers(0, 10, size=60)

    clf = nb.NaiveBayesClassifier()
    check("NaiveBayesClassifier(alpha=1.0) 可用默认参数构造", True)
    check("fit 返回 self", clf.fit(X, y) is clf)
    pred = clf.predict(X)
    check("predict 返回 (n,) 的整数标签，取值 0–9",
          pred.shape == (60,) and np.issubdtype(pred.dtype, np.integer)
          and pred.min() >= 0 and pred.max() <= 9)
    proba = clf.predict_proba(X)
    check("predict_proba 每行和为 1",
          proba.shape == (60, 10) and np.allclose(proba.sum(axis=1), 1.0))
    check("接受 (n,28,28) 的三维输入", clf.predict(X.reshape(60, 28, 28)).shape == (60,))

    net_clf = net.BayesNetClassifier()
    check("BayesNetClassifier(alpha=1.0) 可用默认参数构造", True)
    check("fit 返回 self", net_clf.fit(X, y) is net_clf)
    pred_net = net_clf.predict(X)
    check("predict 返回 (n,) 的整数标签，取值 0–9",
          pred_net.shape == (60,) and np.issubdtype(pred_net.dtype, np.integer)
          and pred_net.min() >= 0 and pred_net.max() <= 9)
    F = net.extract_features(X)
    check("extract_features 返回 (n,12) 且每列取值在合法档位内",
          F.shape == (60, len(net.FEATURE_NAMES))
          and all(F[:, j].max() < net.N_LEVELS[j] and F[:, j].min() >= 0
                  for j in range(len(net.FEATURE_NAMES))))

    # 确定性
    again = nb.NaiveBayesClassifier().fit(X, y).predict(X)
    check("连续两次训练+预测结果完全一致（确定性）", np.array_equal(pred, again))

    # CPT 行归一化（= 联合分布归一化的充分条件）
    ok = True
    for n_levels_of_node, table in zip(net.N_LEVELS, net_clf.log_cpt_):
        rows = table.reshape(-1, n_levels_of_node)     # 每个 (类别, 父节点组合) 一行
        ok &= np.allclose(np.exp(rows).sum(axis=1), 1.0, atol=1e-9)
    check("贝叶斯网络每行 CPT 归一化为 1", ok)

    # 两个连通域实现必须一致
    mask = rng.random((40, 28, 28)) > 0.7
    c1, h1 = net._topology_stats_scipy(mask)
    c2, h2 = net._topology_stats_fallback(mask)
    check("scipy 与自实现连通域算法结果完全一致",
          np.array_equal(c1, c2) and np.array_equal(h1, h2))


def main():
    print("=" * 66)
    print("作业二自检：协议一致性 / 数值正确性")
    print("=" * 66)
    nb, net = check_protocol()
    check_behaviour(nb, net)
    failed = [name for name, ok, _ in _results if not ok]
    print("-" * 66)
    print(f"共 {len(_results)} 项检查，通过 {len(_results) - len(failed)} 项"
          + (f"，失败：{failed}" if failed else "，全部通过 ✅"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
