# 实验结果（main.py 自动生成）

- 训练集 60000 / 测试集 10000；验证集 10000（仅用于选择超参数）
- Naive Bayes 选中配置：`{'variant': 'categorical', 'n_bins': 8, 'alpha': 0.01}`（拟合 1.4s）
- Bayes Net 选中配置：`{'alpha': 1.0}`（拟合 0.0s）

## 测试集指标

| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Naive Bayes | 0.8495 | 0.8504 | 0.8470 | 0.8478 |
| Bayes Net | 0.7323 | 0.7342 | 0.7288 | 0.7266 |
| Bayes Net（去掉特征间有向边，同样 12 个特征） | 0.6523 | 0.6469 | 0.6480 | 0.6404 |

## 每类召回率

| 数字 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes | 0.904 | 0.954 | 0.835 | 0.840 | 0.821 | 0.733 | 0.896 | 0.850 | 0.791 | 0.846 |
| Bayes Net | 0.861 | 0.947 | 0.511 | 0.733 | 0.824 | 0.567 | 0.692 | 0.704 | 0.761 | 0.688 |

## 最容易混淆的数字对（双向错误数）

| 数字对 | 合计 | i→j | j→i |
| --- | --- | --- | --- |
| 2 ↔ 3 | 255 | 212 | 43 |
| 3 ↔ 5 | 215 | 35 | 180 |
| 3 ↔ 7 | 183 | 99 | 84 |
| 6 ↔ 9 | 173 | 97 | 76 |
| 4 ↔ 9 | 158 | 82 | 76 |
| 0 ↔ 6 | 139 | 57 | 82 |

## 特征与类别的互信息

| 特征 | 含义 | 档数 | I(F;Y)/bit |
| --- | --- | --- | --- |
| `holes` | 孔洞数 | 3 | 0.6476 |
| `cell_10` | 中左格 | 4 | 0.4275 |
| `cell_12` | 中右格 | 4 | 0.3906 |
| `cell_20` | 左下格 | 4 | 0.3742 |
| `cell_01` | 上中格 | 4 | 0.3103 |
| `cell_11` | 中心格 | 4 | 0.2338 |
| `cell_22` | 右下格 | 3 | 0.2269 |
| `cell_21` | 下中格 | 4 | 0.2261 |
| `cell_02` | 右上格 | 4 | 0.1995 |
| `sym_lr` | 左右对称 | 4 | 0.1860 |
| `cell_00` | 左上格 | 3 | 0.1708 |
| `slant` | 倾斜度 | 4 | 0.0990 |

## 朴素贝叶斯验证集搜索

| 配置 | 验证集准确率 |
| --- | --- |
| variant=bernoulli, threshold=0.0, alpha=0.01 | 0.8275 |
| variant=bernoulli, threshold=0.0, alpha=1.0 | 0.8268 |
| variant=bernoulli, threshold=0.5, alpha=0.01 | 0.8330 |
| variant=bernoulli, threshold=0.5, alpha=1.0 | 0.8321 |
| variant=multinomial, alpha=0.1 | 0.8184 |
| variant=multinomial, alpha=1.0 | 0.8184 |
| variant=categorical, n_bins=3, alpha=0.01 | 0.8360 |
| variant=categorical, n_bins=3, alpha=1.0 | 0.8345 |
| variant=categorical, n_bins=5, alpha=0.01 | 0.8373 |
| variant=categorical, n_bins=5, alpha=1.0 | 0.8347 |
| variant=categorical, n_bins=8, alpha=0.01 | 0.8386 |
| variant=categorical, n_bins=8, alpha=1.0 | 0.8354 |
| variant=categorical, n_bins=16, alpha=0.01 | 0.8379 |
| variant=categorical, n_bins=16, alpha=1.0 | 0.8335 |

## 贝叶斯网络平滑系数搜索

| alpha | 验证集准确率 |
| --- | --- |
| 1.0 | 0.6792 |
| 0.5 | 0.6752 |
| 0.1 | 0.6683 |
| 0.01 | 0.6657 |
