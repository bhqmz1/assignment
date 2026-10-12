# Assignment 2：手写数字识别（朴素贝叶斯 + 小型贝叶斯网络）

在 MNIST（60,000 训练 / 10,000 测试）上完成 0–9 十分类，**从零实现**两个概率分类器：

* `NaiveBayesClassifier`——784 个像素的条件独立模型，对数域计算 + 加 alpha 平滑，
  支持伯努利 / 多项式 / 离散化三种像素建模方式（默认离散化 8 档）；
* `BayesNetClassifier`——先把图像压缩成 12 个可解释的离散特征（3×3 网格密度、
  孔洞数、左右对称度、倾斜度），再用 12 条特征间有向边手工搭出 DAG，
  用计数 + 平滑估计 CPT，按对数联合概率分类。

两个模型的先验、条件概率、平滑、对数似然与预测逻辑全部自行实现，**没有**调用
`sklearn.naive_bayes`、`pgmpy`、`bnlearn` 等现成实现，也没有做自动结构学习。

## 结果速览（完整测试集）

| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Naive Bayes（离散化 8 档，alpha=0.01） | 0.8495 | 0.8504 | 0.8470 | 0.8478 |
| Bayes Net（12 条特征间有向边） | 0.7323 | 0.7342 | 0.7288 | 0.7266 |
| Bayes Net（同样特征，去掉特征间边） | 0.6523 | 0.6469 | 0.6480 | 0.6404 |

结构消融说明：同样 12 个特征下，加上 12 条有向边把准确率从 0.6523 提到 0.7323；
特征消融说明：把“分带密度”换成“3×3 网格密度”，准确率从 0.5120 提到 0.6484。
详细分析见 [`report.md`](./report.md)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `naive_bayes.py` | 统一协议模型 `NaiveBayesClassifier`（评测程序直接加载） |
| `bayes_net.py` | 统一协议模型 `BayesNetClassifier` + `extract_features` |
| `main.py` | 训练 / 评估入口，生成 `figures/` 下全部图片与指标 |
| `experiments.py` | 报告用的补充实验（预处理×平滑、平滑敏感性、结构与特征消融） |
| `selfcheck.py` | 协议一致性与数值正确性自检 |
| `figures/` | 混淆矩阵、结构图、误分类样例、指标 JSON 与实验表 |
| `report.md` | 实验报告 |

## 运行

先把课程数据包解压到本目录（**原始 MNIST 数据不入库**）：

```bash
unzip assignment2-data.zip -d .      # 得到 assignment2-data/mnist/
pip install -r requirements.txt
python main.py                       # 训练 + 评估 + 出图
python experiments.py                # 补充实验
python selfcheck.py                  # 自检（23 项全部通过）
```

`python main.py --quick` 可用 6,000/2,000 张图快速跑通全流程；
`NaiveBayesClassifier()` / `BayesNetClassifier()` 用默认参数即可复现报告中的模型。
