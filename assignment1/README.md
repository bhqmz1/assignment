# 广义五子棋 Gomoku（Assignment 1）

在 N×N 棋盘上连成 K 子获胜（(m,n,k)-Game），支持**人人 / 人机 / 机机**三种模式，
AI 遵循课程统一协议 **Gomoku AI Protocol v1**，MiniMax(Negamax) + Alpha-Beta 剪枝
+ 迭代加深，N 与 K 全部自适应。

## 文件说明

| 文件 | 作用 |
|---|---|
| `gomoku_ai.py` | **提交给裁判的 AI（第三版：置换表 + 强制着法延伸 + 棋型分类评估 + 时限用满）**（协议 v1，路径/类名/签名不可改） |
| `gomoku2_ai.py` | 第二版 AI（置换表 + 强制着法延伸 + 候选预筛；保留作对照） |
| `gomoku1_ai.py` | 第一版 AI（保留作对照，裁判不会加载它） |
| `gomoku_game.py` | 棋局规则（落子、K 连判定、和棋、悔棋）+ 玩家抽象 + AI 加载 |
| `main.py` | 游戏主程序统一入口（默认 GUI，`--cli` 切命令行） |
| `main_cli.py` | 命令行界面 |
| `gui.py` | tkinter 图形界面 |
| `random_ai.py` | 课程提供的随机 AI（测试对手） |
| `experiments.py` | 自动对战与统计脚本（报告实验数据的来源） |
| `selfcheck.py` | 自检：增量评估一致性 + 多种 (N,K) 下的协议健壮性 |
| `report.md` | 实验报告 |
| `requirements.txt` | 依赖说明（无第三方依赖） |

## 快速开始

```bash
# 图形界面（人人 / 人机 / 机机，界面里可改 N、K、时限）
python main.py

# 命令行：人人对战
python main_cli.py --mode pvp --board 15 --win 5

# 命令行：人机对战（玩家执黑）
python main_cli.py --mode pve --board 15 --win 5 --time 2.0

# 命令行：机机对战（自己的 AI vs 随机 AI）
python main_cli.py --mode eve --board 9 --win 4 --time 1.0 \
    --ai1 gomoku_ai.py --ai2 random_ai.py
```

人类玩家输入 `行 列`（0 起），例如 `7 7`；输入 `q` 退出。

## 用课程裁判测试

```bash
python arena.py gomoku_ai.py random_ai.py --board 15 --win 5 --time 1.0
python arena.py gomoku_ai.py random_ai.py --board 9  --win 4 --time 1.0 --games 1 --quiet
```

## 复现报告中的实验

```bash
python experiments.py --time 1.0      # 完整实验（约 20 分钟）
python experiments.py --quick          # 快速小规模自检
```

结果会打印到终端并写入 `experiment_results.md`。

## 自检

```bash
python selfcheck.py     # 增量评估/胜负判定一致性 + 10 组 (N,K) 的协议检查
```
