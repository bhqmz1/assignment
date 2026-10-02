#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selfcheck.py — 自检脚本（正确性与协议健壮性验证）

运行::

    python selfcheck.py

包含三部分：

1. **增量评估一致性**：随机对局中，每一步都用“全量重算”校验增量维护的
   棋型总分（含撤销），要求逐位相等；
2. **胜负判定一致性**：增量落子返回的“是否成 K 连”与独立实现的规则判定一致；
3. **协议健壮性**：在 10 组 (N, K) 配置下反复调用 ``get_move``，
   检查返回的坐标始终是合法的 ``(int, int)`` 且落在空位上。
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gomoku_ai as ai_module                                       # noqa: E402

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def full_stats(engine):
    """按棋盘全量重算：返回 (棋型总分, 活四数, 冲四数, 活三数)。"""
    totals = [0, 0, 0]
    four_open = [0, 0, 0]
    four_closed = [0, 0, 0]
    three_open = [0, 0, 0]
    for lid in range(len(engine.lines)):
        for role in (1, 2):
            score, fo, fc, to = engine.line_stats(lid, role)
            totals[role] += score
            four_open[role] += fo
            four_closed[role] += fc
            three_open[role] += to
    return totals, four_open, four_closed, three_open


def stats_match(engine):
    """增量维护的统计量与全量重算是否完全一致。"""
    totals, four_open, four_closed, three_open = full_stats(engine)
    return (engine.total == totals
            and engine.four_open == four_open
            and engine.four_closed == four_closed
            and engine.three_open == three_open)


def rule_win(board, r, c, player, k):
    """独立实现的 K 连判定（不依赖被测代码）。"""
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


def test_incremental(n, k, steps, seed):
    rng = random.Random(seed)
    engine = ai_module._Engine(n, k)
    board = [[0] * n for _ in range(n)]
    placed = []
    for _ in range(steps):
        empties = [(r, c) for r in range(n) for c in range(n) if board[r][c] == 0]
        if not empties:
            break
        r, c = rng.choice(empties)
        player = 1 + (len(placed) % 2)
        board[r][c] = player
        idx = r * n + c
        won = engine.place(idx, player)
        placed.append((idx, player))
        if not stats_match(engine):
            print(f"[FAIL] n={n} k={k} 第 {len(placed)} 手增量统计与全量不一致 "
                  f"(total={engine.total}, 活四={engine.four_open}, "
                  f"冲四={engine.four_closed}, 活三={engine.three_open})")
            return False
        if engine.hash != hash_of(engine, board):
            print(f"[FAIL] n={n} k={k} 第 {len(placed)} 手 Zobrist 哈希不一致")
            return False
        if won != rule_win(board, r, c, player, k):
            print(f"[FAIL] n={n} k={k} 第 {len(placed)} 手胜负判定不一致")
            return False
        if won:
            break
    while placed:                       # 逐个撤销并校验完全还原
        idx, player = placed.pop()
        engine.remove(idx, player)
        board[idx // n][idx % n] = 0
        if not stats_match(engine):
            print(f"[FAIL] n={n} k={k} 撤销后评估不一致")
            return False
        if engine.hash != hash_of(engine, board):
            print(f"[FAIL] n={n} k={k} 撤销后 Zobrist 哈希不一致")
            return False
    if engine.stones != 0 or engine.nearby:
        print(f"[FAIL] n={n} k={k} 撤销后状态未清空")
        return False
    return True


def hash_of(engine, board):
    """按棋盘重算 Zobrist 哈希（棋子部分），用于校验增量维护。"""
    value = 0
    n = len(board)
    for r in range(n):
        for c in range(n):
            stone = board[r][c]
            if stone:
                value ^= engine.zobr[stone][r * n + c]
    return value


def valid_move(move, board):
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if isinstance(r, bool) or isinstance(c, bool):
        return False
    if not isinstance(r, int) or not isinstance(c, int):
        return False
    n = len(board)
    return 0 <= r < n and 0 <= c < n and board[r][c] == 0


def test_protocol(configs):
    ok = True
    for n, k in configs:
        for seed in (1, 2):
            rng = random.Random(seed)
            player = 1 if seed == 1 else 2
            ai = ai_module.GomokuAI(player, n, k)
            board = [[0] * n for _ in range(n)]
            last = None
            good = True
            for _ in range(30):
                move = ai.get_move(board, last, 0.2)
                if not valid_move(move, board):
                    print(f"[FAIL] n={n} k={k} 返回非法着法 {move!r}")
                    good = False
                    break
                r, c = move
                board[r][c] = player
                last = (r, c)
                if rule_win(board, r, c, player, k):
                    break
            ok &= good
        print(f"  (N={n:>2}, K={k:>2}) 协议检查 {'通过' if ok else '失败'}")
    return ok


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                        # noqa: BLE001
        pass
    print("== 1/2 增量评估与胜负判定一致性 ==")
    ok = True
    for n, k in [(5, 3), (8, 3), (9, 4), (15, 5), (15, 6)]:
        passed = test_incremental(n, k, 300, seed=n * 31 + k)
        print(f"  (N={n:>2}, K={k:>2}) 逐步校验 300 手 + 全部撤销: "
              f"{'通过' if passed else '失败'}")
        ok &= passed

    print("\n== 2/2 协议健壮性（多种 (N,K) 配置）==")
    ok &= test_protocol([(5, 3), (5, 4), (6, 3), (8, 3), (9, 4), (9, 5),
                         (13, 7), (15, 5), (15, 6), (15, 15)])
    print("\n全部通过 ✅" if ok else "\n存在问题 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
