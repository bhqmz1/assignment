#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments.py — 自动对战与统计脚本（报告第三部分的数据来源）

完全按照课程裁判 ``arena.py`` 的规则组织对局：超时（墙钟）、非法落子、
抛出异常一律立即判负；同一实例在每局开始时重新创建。

用法::

    python experiments.py --quick          # 小规模快速跑一遍
    python experiments.py --time 1.0       # 指定每步时限
    python experiments.py --only vs_random

结果同时打印到终端并写入 ``experiment_results.md``。
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


# ---------------------------------------------------------------- AI 加载
def load_module(path, alias):
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def variant(base, name, **attrs):
    """生成带不同参数的 AI 子类（用于深度/评估函数对比实验）。"""
    attrs["NAME"] = name
    return type(name.replace("-", "_"), (base,), attrs)


def call_ai(ai, board, last_move, time_limit):
    """与 arena.py 相同的带看门狗调用；返回 (move, elapsed, error)。"""
    holder = {}

    def target():
        try:
            holder["move"] = ai.get_move([row[:] for row in board],
                                         last_move, time_limit)
        except BaseException as exc:                    # noqa: BLE001
            holder["error"] = exc

    start = time.perf_counter()
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(time_limit)
    elapsed = time.perf_counter() - start
    if thread.is_alive():
        return None, elapsed, "timeout"
    if "error" in holder:
        return None, elapsed, f"exception: {holder['error']!r}"
    return holder.get("move"), elapsed, None


def check_win(board, r, c, player, k):
    n = len(board)
    for dr, dc in DIRECTIONS:
        count = 1
        for sign in (1, -1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= k:
            return True
    return False


def valid_move(move, board):
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if isinstance(r, bool) or isinstance(c, bool):
        return False
    if not isinstance(r, int) or not isinstance(c, int):
        return False
    n = len(board)
    return 0 <= r < n and 0 <= c < n and board[r][c] == EMPTY


# ---------------------------------------------------------------- 对局
def play_game(class_black, class_white, n, k, time_limit, name_black, name_white):
    board = [[EMPTY] * n for _ in range(n)]
    ais = {BLACK: class_black(BLACK, n, k), WHITE: class_white(WHITE, n, k)}
    names = {BLACK: name_black, WHITE: name_white}
    stats = {"black": {"times": [], "depths": []},
             "white": {"times": [], "depths": []}}
    last = {BLACK: None, WHITE: None}
    player = BLACK
    winner, reason, moves = 0, "board full", 0

    while moves < n * n:
        move, elapsed, error = call_ai(ais[player], board, last[3 - player],
                                       time_limit)
        key = "black" if player == BLACK else "white"
        stats[key]["times"].append(elapsed)
        depth = getattr(ais[player], "stats", {}).get("depth", 0)
        stats[key]["depths"].append(depth)
        if error == "timeout":
            winner, reason = 3 - player, "timeout"
            break
        if error:
            winner, reason = 3 - player, error
            break
        if not valid_move(move, board):
            winner, reason = 3 - player, f"illegal move {move!r}"
            break
        r, c = move
        board[r][c] = player
        last[player] = (r, c)
        moves += 1
        if check_win(board, r, c, player, k):
            winner, reason = player, f"{k}-in-a-row"
            break
        player = 3 - player

    return {"winner": winner, "reason": reason, "moves": moves,
            "name_black": name_black, "name_white": name_white, "stats": stats}


def summarize(games, k, labels):
    """按“选手名”汇总一组对局（同一选手可能执黑也可能执白）。"""
    wins = {label: 0 for label in labels}
    draws = 0
    lengths = []
    times = {label: [] for label in labels}
    depths = {label: [] for label in labels}
    first_move_win = {label: 0 for label in labels}
    illegal = 0
    for game in games:
        lengths.append(game["moves"])
        if game["winner"] == BLACK:
            wins[game["name_black"]] += 1
            first_move_win[game["name_black"]] += 1
        elif game["winner"] == WHITE:
            wins[game["name_white"]] += 1
        else:
            draws += 1
        if game["reason"] not in (f"{k}-in-a-row", "board full"):
            illegal += 1
        times[game["name_black"]].extend(game["stats"]["black"]["times"])
        times[game["name_white"]].extend(game["stats"]["white"]["times"])
        depths[game["name_black"]].extend(game["stats"]["black"]["depths"])
        depths[game["name_white"]].extend(game["stats"]["white"]["depths"])

    def mean(seq):
        return statistics.fmean(seq) if seq else 0.0

    return {
        "games": len(games),
        "wins": wins,
        "draws": draws,
        "first_move_win": first_move_win,
        "avg_moves": mean(lengths),
        "avg_time": {label: mean(times[label]) for label in labels},
        "avg_depth": {label: mean(depths[label]) for label in labels},
        "max_time": max([t for label in labels for t in times[label]], default=0.0),
        "illegal": illegal,
    }


# ---------------------------------------------------------------- 实验
def suite_vs_random(ai_class, random_class, n, k, limit, per_side, seeds):
    games = []
    for i in range(per_side):
        cls = variant(ai_class, f"AI-s{seeds[i]}", SEED_BASE=seeds[i])
        games.append(play_game(cls, random_class, n, k, limit,
                               "Ours", "Random"))
        cls = variant(ai_class, f"AI-s{seeds[i + 1000]}", SEED_BASE=seeds[i + 1000])
        games.append(play_game(random_class, cls, n, k, limit,
                               "Random", "Ours"))
    return games


def suite_selfplay(ai_class, n, k, limit, per_side, seeds):
    games = []
    for i in range(per_side):
        b = variant(ai_class, f"Black-s{seeds[i]}", SEED_BASE=seeds[i])
        w = variant(ai_class, f"White-s{seeds[i] + 77}", SEED_BASE=seeds[i] + 77)
        games.append(play_game(b, w, n, k, limit, "Ours1", "Ours2"))
    return games


def suite_configs(ai_class, random_class, configs, limit, per_side, seeds):
    out = {}
    for n, k in configs:
        out[(n, k)] = suite_vs_random(ai_class, random_class, n, k, limit,
                                      per_side, seeds)
    return out


def suite_depth(ai_class, n, k, limit, per_config, seeds):
    """不同搜索深度限制之间的对比（对局双方同源，仅深度不同）。"""
    out = {}
    for depth in (1, 2, 4):
        shallow = variant(ai_class, f"Depth{depth}", SEARCH_DEPTH_LIMIT=depth)
        games = []
        for i in range(per_config):
            seed = seeds[i]
            full = variant(ai_class, f"Full-s{seed}", SEED_BASE=seed)
            games.append(play_game(shallow, full, n, k, limit,
                                   f"Depth{depth}", "Full"))
            full2 = variant(ai_class, f"Full2-s{seed}", SEED_BASE=seed + 31)
            shallow2 = variant(ai_class, f"Depth{depth}b", SEARCH_DEPTH_LIMIT=depth)
            games.append(play_game(full2, shallow2, n, k, limit,
                                   "Full", f"Depth{depth}"))
        out[depth] = games
    return out


def suite_eval(ai_class, n, k, limit, per_config, seeds):
    """评估函数消融实验，返回 {变体名: 对局列表}。

    两组对比：

    * ``NoOpen``  —— 去掉“两端开口加成”（开口端数不再影响分值）；
    * ``Uniform`` —— 把棋型权重公比 100 改成 1（只数“活的窗口数”，
      即退化为“不看连子长度”的朴素评估）。
    """
    out = {}
    for tag, attrs in (("NoOpen", {"OPEN_UNIT": 0}),
                       ("Uniform", {"WEIGHT_BASE": 1})):
        games = []
        for i in range(per_config):
            seed = seeds[i]
            full = variant(ai_class, f"Full-s{seed}", SEED_BASE=seed)
            other = variant(ai_class, tag, **attrs)
            games.append(play_game(other, full, n, k, limit, tag, "Full"))
            full2 = variant(ai_class, f"Full2-s{seed}", SEED_BASE=seed + 17)
            other2 = variant(ai_class, tag + "2", **attrs)
            games.append(play_game(full2, other2, n, k, limit, "Full", tag))
        out[tag] = games
    return out


# ---------------------------------------------------------------- 输出
def report_group(title, games, n, k, limit, labels):
    s = summarize(games, k, labels)
    print(f"\n== {title} ==")
    print(f"  棋盘 {n}x{n}，K={k}，时限 {limit}s，共 {s['games']} 局")
    for label in labels:
        print(f"  {label}: 胜 {s['wins'][label]}，"
              f"平均每步 {s['avg_time'][label]:.3f}s，"
              f"平均深度 {s['avg_depth'][label]:.2f}")
    print(f"  和棋 {s['draws']}，违规/超时 {s['illegal']}，"
          f"平均手数 {s['avg_moves']:.1f}，单步最大用时 {s['max_time']:.3f}s")
    return s


def main():
    parser = argparse.ArgumentParser(description="Gomoku AI 实验脚本")
    parser.add_argument("--time", type=float, default=1.0, help="每步时限（秒）")
    parser.add_argument("--quick", action="store_true", help="小规模快速模式")
    parser.add_argument("--only", type=str, default=None,
                        help="只跑某一组: vs_random/selfplay/configs/depth/eval")
    parser.add_argument("--out", type=str, default=str(HERE / "experiment_results.md"))
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    mod = load_module(HERE / "gomoku_ai.py", "gomoku_ai_exp")
    rnd = load_module(HERE / "random_ai.py", "random_ai_exp")
    ai_class, ai_name = mod.GomokuAI, mod.NAME
    random_class = rnd.GomokuAI
    limit = args.time
    log = []

    def emit(text):
        print(text)
        log.append(text)

    emit(f"# Gomoku AI 实验记录\n")
    emit(f"- AI: `{ai_name}`（`gomoku_ai.py`），对局时限 {limit} 秒/步\n")

    scale = 0.25 if args.quick else 1.0
    per_side = 20 if not args.quick else 4
    seeds = [1 + 7 * i for i in range(2000)]

    if args.only in (None, "vs_random"):
        t0 = time.perf_counter()
        games = suite_vs_random(ai_class, random_class, 15, 5, limit,
                                per_side, seeds)
        s = report_group(f"实验一：对 random_ai（{per_side} 局执黑 + {per_side} 局执白）",
                         games, 15, 5, limit, ["Ours", "Random"])
        emit(f"\n## 实验一：对 random_ai（15x15, K=5, {limit}s/步）\n")
        emit(f"- 局数：{s['games']}（执黑 {per_side} 局，执白 {per_side} 局）")
        emit(f"- 我方胜：{s['wins']['Ours']} / {s['games']}"
             f"（胜率 {100.0 * s['wins']['Ours'] / s['games']:.1f}%）"
             f"，随机 AI 胜：{s['wins']['Random']}，和棋：{s['draws']}")
        emit(f"- 平均对局长度：{s['avg_moves']:.1f} 手")
        emit(f"- 平均每步思考时间：{s['avg_time']['Ours']:.3f}s，"
             f"单步最大 {s['max_time']:.3f}s（时限 {limit}s）")
        emit(f"- 平均搜索深度：{s['avg_depth']['Ours']:.2f}")
        emit(f"- 违规/超时局数：{s['illegal']}")
        emit(f"\n（该组耗时 {time.perf_counter() - t0:.0f}s）")

    if args.only in (None, "selfplay"):
        t0 = time.perf_counter()
        per = max(2, int(4 * scale)) if not args.quick else 2
        games = suite_selfplay(ai_class, 15, 5, limit, per, seeds)
        s = report_group(f"实验二：自对战（先后手各 {per} 局）", games, 15, 5,
                         limit, ["Ours1", "Ours2"])
        emit(f"\n## 实验二：AI 自对战（15x15, K=5, {limit}s/步）\n")
        emit(f"- 局数：{s['games']}（黑白各 {per} 局）")
        emit(f"- 先手胜：{s['first_move_win']['Ours1']}，"
             f"后手胜：{s['wins']['Ours2']}，和棋：{s['draws']}")
        emit(f"- 平均对局长度：{s['avg_moves']:.1f} 手")
        emit(f"- 平均每步思考时间：{s['avg_time']['Ours1']:.3f}s（先手）/ "
             f"{s['avg_time']['Ours2']:.3f}s（后手）")
        emit(f"- 平均搜索深度：{s['avg_depth']['Ours1']:.2f}（先手）/ "
             f"{s['avg_depth']['Ours2']:.2f}（后手）")
        emit(f"- 单步最大用时：{s['max_time']:.3f}s，违规/超时：{s['illegal']}")
        emit(f"\n（该组耗时 {time.perf_counter() - t0:.0f}s）")

    if args.only in (None, "configs"):
        t0 = time.perf_counter()
        configs = [(9, 3), (9, 4), (15, 5), (15, 6)] if not args.quick \
            else [(9, 4), (15, 5)]
        per = max(2, int(10 * scale)) if not args.quick else 2
        results = suite_configs(ai_class, random_class, configs, limit, per, seeds)
        emit(f"\n## 实验三：不同 (N, K) 配置下的表现（对 random_ai，"
             f"每组 {per} 局执黑 + {per} 局执白）\n")
        emit("| (N, K) | 局数 | 我方胜率 | 平均手数 | 平均每步用时(s) | 平均深度 | 超时/违规 |")
        emit("|---|---|---|---|---|---|---|")
        for (n, k), games in results.items():
            s = report_group(f"配置 N={n}, K={k}", games, n, k, limit,
                             ["Ours", "Random"])
            emit(f"| ({n}, {k}) | {s['games']} | "
                 f"{100.0 * s['wins']['Ours'] / s['games']:.1f}% | "
                 f"{s['avg_moves']:.1f} | "
                 f"{s['avg_time']['Ours']:.3f} | "
                 f"{s['avg_depth']['Ours']:.2f} | "
                 f"{s['illegal']} |")
        emit(f"\n（该组耗时 {time.perf_counter() - t0:.0f}s）")

    if args.only in (None, "depth"):
        t0 = time.perf_counter()
        per = max(1, int(4 * scale)) if not args.quick else 1
        results = suite_depth(ai_class, 15, 5, limit, per, seeds)
        emit(f"\n## 实验四：不同搜索深度上限的对比（15x15, K=5, {limit}s/步）\n")
        emit("| 受限深度 | 对完整 AI 战绩（黑+白） | 平均手数 | 平均用时(s) |")
        emit("|---|---|---|---|")
        for depth, games in results.items():
            s = summarize(games, 5, [f"Depth{depth}", "Full"])
            emit(f"| {depth} | {s['wins'][f'Depth{depth}']} 胜 "
                 f"{s['wins']['Full']} 负 {s['draws']} 和 | "
                 f"{s['avg_moves']:.1f} | "
                 f"{s['avg_time'][f'Depth{depth}']:.3f} |")
        emit(f"\n（该组耗时 {time.perf_counter() - t0:.0f}s）")

    if args.only in (None, "eval"):
        t0 = time.perf_counter()
        per = max(2, int(6 * scale)) if not args.quick else 2
        results = suite_eval(ai_class, 15, 5, limit, per, seeds)
        emit(f"\n## 实验五：评估函数消融（15x15, K=5, {limit}s/步）\n")
        emit("| 评估函数变体 | 对完整评估战绩（黑+白） | 平均手数 |")
        emit("|---|---|---|")
        for tag, games in results.items():
            s = summarize(games, 5, [tag, "Full"])
            label = {"NoOpen": "去掉两端开口加成",
                     "Uniform": "权重公比改为 1（只数活窗口）"}[tag]
            emit(f"| {label} | {s['wins'][tag]} 胜 {s['wins']['Full']} 负 "
                 f"{s['draws']} 和 | {s['avg_moves']:.1f} |")
            print(f"\n== 评估函数消融：{label} ==  变体胜 {s['wins'][tag]}，"
                  f"完整评估胜 {s['wins']['Full']}，和 {s['draws']}，"
                  f"平均手数 {s['avg_moves']:.1f}")
        emit(f"\n（该组耗时 {time.perf_counter() - t0:.0f}s）")

    Path(args.out).write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"\n结果已写入 {args.out}")


if __name__ == "__main__":
    main()
