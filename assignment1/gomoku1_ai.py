#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gomoku_ai.py — 广义五子棋 AI（人工智能 作业一，统一对战协议 v1）

协议接口（文件名、类名、签名均不可修改）::

    class GomokuAI:
        def __init__(self, player_id, board_size, win_length): ...
        def get_move(self, board, last_opponent_move, time_limit) -> (row, col)

算法要点
--------
* 搜索      : Negamax + Alpha-Beta 剪枝 + 迭代加深（Iterative Deepening），
              带墙钟时间预算与节点级超时检查。
* 候选着法  : 只考虑已有棋子附近（切比雪夫距离 <= 2）的空点；先在候选里
              找“一步成 K 连”，再找“对手一步成 K 连（必须堵）”，其余按
              启发式分数排序后截断，形成有效的窄宽度搜索。
* 着法排序  : 局部棋型启发式（连子长度 + 活口数量），进攻与防守加权求和。
* 评估函数  : 把棋盘拆成 N 行 + N 列 + 2N-1 条↘对角 + 2N-1 条↗对角，
              共 6N-2 条线；在每条线上滑动长度为 K 的窗口，窗口内只含有
              一方的棋子时按子数加权，并给予“两端开口”加成。权重与 K
              自适应（相差一个棋子相差 100 倍），因此 K=3..N 都能工作。
* 增量维护  : 一次落子只会改变经过该点的 4 条线，落子/撤销的评估更新为
              O(K)，使得深层搜索在纯 Python 下依然可行。

本文件只依赖 Python 标准库，不读取任何外部资源，不修改裁判传入的 board。
"""

from __future__ import annotations

import random
import time

NAME = "Gomoku1-AI"

EMPTY = 0
BLACK = 1
WHITE = 2

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# 评估分数全部使用精确整数，避免深层搜索中大量加减带来的浮点误差累积。
# 棋型分级的公比为 100：window_value = 100^own * (10 + 5 * 开口端数) / 10，
# 这里统一乘 10 以保持整数运算。
OPEN_UNIT = 5           # 每个“开口端”的加成（配合 OPEN_BASE 使用）
OPEN_BASE = 10
DEFENCE_MUL = 11        # 评估对手威胁的权重 11/10 = 1.1（略偏防守）
DEFENCE_DIV = 10
WEIGHT_BASE = 100       # 棋型权重公比：w[m] = WEIGHT_BASE ** m

INF = float("inf")


class _TimeUp(Exception):
    """内部信号：本次搜索的墙钟预算已经用完。"""


# --------------------------------------------------------------------------- #
#  棋盘状态 + 增量式评估引擎
# --------------------------------------------------------------------------- #
class _Engine:
    """棋盘状态、增量评估分数、候选空点集合。

    线的编号顺序：行(0..N-1)、列(N..2N-1)、↘对角(2N..3N-2)、↗对角(3N-1..4N-3)。
    每个格子固定在 4 条线上，``cell_lines[cell] = [(line_id, position), ...]``。
    """

    def __init__(self, board_size, win_length, radius=2,
                 open_unit=OPEN_UNIT, open_base=OPEN_BASE,
                 def_mul=DEFENCE_MUL, def_div=DEFENCE_DIV,
                 weight_base=WEIGHT_BASE):
        n = int(board_size)
        k = int(win_length)
        if n < 1:
            n = 1
        if k < 1:
            k = 1
        if k > n:
            k = n
        self.n = n
        self.k = k
        self.radius = radius
        # 评估函数参数（实验脚本可做消融对比）
        self.open_unit = open_unit
        self.open_base = open_base
        self.def_mul = def_mul
        self.def_div = def_div
        self.weight_base = weight_base
        size = n * n
        self.cells = [EMPTY] * size
        self.nb = [0] * size          # 半径内棋子数（用于候选点维护）
        self.nearby = set()           # 附近有棋子的空点
        self.stones = 0
        self.total = [0, 0, 0]        # 双方各自的棋型总分（精确整数）
        # 棋型权重：相邻棋型相差 100 倍；win 取 w[K] 的 100 倍，
        # 保证“真的成 K 连”压倒任何由小棋型堆出来的分数。
        self.w = [0] * (k + 1)
        for m in range(1, k + 1):
            self.w[m] = weight_base ** m
        self.win = 100 ** (k + 1)
        self._build_lines()
        self._build_neighbors(radius)

    # ---------------------------------------------------------------- 结构
    def _build_lines(self):
        n = self.n
        lines = []
        for r in range(n):                                   # 行
            lines.append([r * n + c for c in range(n)])
        for c in range(n):                                   # 列
            lines.append([r * n + c for r in range(n)])
        for d in range(-(n - 1), n):                         # ↘ (r - c = d)
            r0, c0 = max(d, 0), max(-d, 0)
            line = []
            r, c = r0, c0
            while r < n and c < n:
                line.append(r * n + c)
                r += 1
                c += 1
            lines.append(line)
        for s in range(2 * n - 1):                           # ↗ (r + c = s)
            r0 = max(0, s - (n - 1))
            c0 = s - r0
            line = []
            r, c = r0, c0
            while r < n and c >= 0:
                line.append(r * n + c)
                r += 1
                c -= 1
            lines.append(line)
        self.lines = lines
        self.cell_lines = [[] for _ in range(n * n)]
        for lid, line in enumerate(lines):
            for pos, cell in enumerate(line):
                self.cell_lines[cell].append((lid, pos))

    def _build_neighbors(self, radius):
        n = self.n
        offsets = [(dr, dc)
                   for dr in range(-radius, radius + 1)
                   for dc in range(-radius, radius + 1)
                   if dr or dc]
        self.neighbors = []
        for r in range(n):
            for c in range(n):
                cell_neighbors = []
                for dr, dc in offsets:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        cell_neighbors.append(rr * n + cc)
                self.neighbors.append(cell_neighbors)

    def reinit(self, board_size, win_length):
        """棋盘尺寸/连珠数变化时重建内部结构。"""
        self.__init__(board_size, win_length, self.radius, self.open_unit,
                      self.open_base, self.def_mul, self.def_div,
                      self.weight_base)

    # ---------------------------------------------------------------- 评估
    def _window_value(self, own, opp, mult):
        if opp or own <= 0:
            return 0
        if own >= self.k:
            return self.win
        return self.w[own] * mult

    def line_score_full(self, lid, role):
        """完整重算某条线对 role 的得分（初始化与自检用）。"""
        line = self.lines[lid]
        length = len(line)
        k = self.k
        if length < k:
            return 0
        cells = self.cells
        w = self.w
        win = self.win
        open_base = self.open_base
        open_unit = self.open_unit
        own = opp = 0
        for j in range(k):
            v = cells[line[j]]
            if v == role:
                own += 1
            elif v:
                opp += 1
        total = 0
        for start in range(length - k + 1):
            if start:
                v = cells[line[start - 1]]
                if v == role:
                    own -= 1
                elif v:
                    opp -= 1
                v = cells[line[start + k - 1]]
                if v == role:
                    own += 1
                elif v:
                    opp += 1
            if opp == 0 and own > 0:
                mult = open_base
                if start > 0 and cells[line[start - 1]] == EMPTY:
                    mult += open_unit
                if start + k < length and cells[line[start + k]] == EMPTY:
                    mult += open_unit
                total += win if own >= k else w[own] * mult
        return total

    def line_delta(self, lid, pos, placed, role):
        """在 ``lid`` 线的 ``pos`` 处放上 ``placed`` 色棋子后，该线对 ``role``
        的得分变化。代价为 O(K)。

        需要更新的窗口有两类：

        1. 包含 ``pos`` 的窗口 —— 窗口内的子数发生变化；
        2. 紧贴 ``pos`` 的窗口（``pos`` 恰好是窗口两端之外的第一格）——
           窗口内的子数不变，但“开口”加成会消失。
        """
        line = self.lines[lid]
        length = len(line)
        k = self.k
        if length < k:
            return 0
        lo = pos - k
        if lo < 0:
            lo = 0
        hi = pos + 1
        if hi > length - k:
            hi = length - k
        if hi < lo:
            return 0
        cells = self.cells
        w = self.w
        win = self.win
        open_base = self.open_base
        open_unit = self.open_unit
        same = (placed == role)
        own = opp = 0
        for j in range(lo, lo + k):
            v = cells[line[j]]
            if v == role:
                own += 1
            elif v:
                opp += 1
        delta = 0
        for start in range(lo, hi + 1):
            if start > lo:
                v = cells[line[start - 1]]
                if v == role:
                    own -= 1
                elif v:
                    opp -= 1
                v = cells[line[start + k - 1]]
                if v == role:
                    own += 1
                elif v:
                    opp += 1
            # 新状态下的开口情况
            new_left = start > 0 and cells[line[start - 1]] == EMPTY
            new_right = (start + k < length
                         and cells[line[start + k]] == EMPTY)
            # 旧状态下 pos 处为空，因此以 pos 为边界的窗口当时是“开口”
            old_left = new_left or (start - 1 == pos)
            old_right = new_right or (start + k == pos)
            mult_new = open_base + open_unit * (new_left + new_right)
            mult_old = open_base + open_unit * (old_left + old_right)
            if opp == 0 and own > 0:
                delta += win if own >= k else w[own] * mult_new
            if start <= pos <= start + k - 1:            # 窗口包含落子点
                own_old = own - 1 if same else own
                opp_old = opp if same else opp - 1
            else:                                        # 只是边界变化
                own_old, opp_old = own, opp
            if opp_old == 0 and own_old > 0:
                delta -= win if own_old >= k else w[own_old] * mult_old
        return delta

    def evaluate(self, player):
        """从 ``player``（轮走方）视角的静态评估值。"""
        return (self.total[player] * self.def_div
                - self.total[3 - player] * self.def_mul)

    # ---------------------------------------------------------------- 落子
    def _touch(self, idx, sign):
        """更新 idx 附近格子的候选计数。"""
        cells = self.cells
        nb = self.nb
        nearby = self.nearby
        for j in self.neighbors[idx]:
            v = nb[j] + sign
            nb[j] = v
            if v > 0 and cells[j] == EMPTY:
                nearby.add(j)
            else:
                nearby.discard(j)

    def is_win_at(self, idx, player):
        """idx 处已有 player 的棋子，判断是否形成 K 连（含长连）。"""
        n = self.n
        k = self.k
        cells = self.cells
        r, c = divmod(idx, n)
        for dr, dc in DIRECTIONS:
            count = 1
            rr, cc = r + dr, c + dc
            while 0 <= rr < n and 0 <= cc < n and cells[rr * n + cc] == player:
                count += 1
                rr += dr
                cc += dc
                if count >= k:
                    return True
            rr, cc = r - dr, c - dc
            while 0 <= rr < n and 0 <= cc < n and cells[rr * n + cc] == player:
                count += 1
                rr -= dr
                cc -= dc
                if count >= k:
                    return True
        return False

    def place(self, idx, player):
        """落子并增量更新评估；返回该子是否直接成 K 连。"""
        self.cells[idx] = player
        self.nearby.discard(idx)
        self._touch(idx, 1)
        self.stones += 1
        other = 3 - player
        total = self.total
        for lid, pos in self.cell_lines[idx]:
            total[player] += self.line_delta(lid, pos, player, player)
            total[other] += self.line_delta(lid, pos, player, other)
        return self.is_win_at(idx, player)

    def remove(self, idx, player):
        """撤销落子并还原评估分数。"""
        other = 3 - player
        total = self.total
        for lid, pos in self.cell_lines[idx]:
            total[player] -= self.line_delta(lid, pos, player, player)
            total[other] -= self.line_delta(lid, pos, player, other)
        self.cells[idx] = EMPTY
        self.stones -= 1
        self._touch(idx, -1)
        if self.nb[idx] > 0:
            self.nearby.add(idx)

    def reset_from(self, board):
        """按裁判传入的棋盘重建全部内部状态（每步调用一次，代价 ~O(N^2 K)）。"""
        rows = len(board)
        cols = len(board[0]) if rows else 0
        if rows != self.n or cols != self.n:
            self.reinit(rows, self.k)
        n = self.n
        cells = self.cells
        for r in range(n):
            row = board[r]
            base = r * n
            for c in range(n):
                cells[base + c] = int(row[c])
        nb = [0] * (n * n)
        stones = 0
        for r in range(n):
            base = r * n
            for c in range(n):
                if cells[base + c]:
                    stones += 1
                    for j in self.neighbors[base + c]:
                        nb[j] += 1
        self.nb = nb
        self.stones = stones
        self.nearby = {j for j in range(n * n) if nb[j] > 0 and cells[j] == EMPTY}
        total = [0, 0, 0]
        for lid in range(len(self.lines)):
            total[BLACK] += self.line_score_full(lid, BLACK)
            total[WHITE] += self.line_score_full(lid, WHITE)
        self.total = total


# --------------------------------------------------------------------------- #
#  统一协议 AI
# --------------------------------------------------------------------------- #
class GomokuAI:
    """统一对战协议 v1 的 AI 实现。

    类属性（仅供实验脚本调参，不属于协议接口）：

    * ``SEARCH_DEPTH_LIMIT``：限制最大搜索深度，``None`` 表示只受时间限制；
    * ``BRANCH_CAP``：各深度下的候选着法上限。
    """

    SEARCH_DEPTH_LIMIT = None
    MAX_DEPTH = 12
    TIME_RESERVE = 0.4          # 为协议开销预留的秒数（上限）
    TIME_FRACTION = 0.90        # 最多使用时限的比例
    SEED_BASE = 20260928        # 根节点同分着法随机打散的种子（便于复现）
    BRANCH_CAP = {1: 6, 2: 8, 3: 10, 4: 12}
    DEFAULT_BRANCH_CAP = 14
    # 评估函数参数（子类可覆盖，用于实验对比）
    OPEN_UNIT = OPEN_UNIT
    OPEN_BASE = OPEN_BASE
    DEFENCE_MUL = DEFENCE_MUL
    DEFENCE_DIV = DEFENCE_DIV
    WEIGHT_BASE = WEIGHT_BASE

    def __init__(self, player_id, board_size, win_length):
        self.player_id = int(player_id)
        self.board_size = int(board_size)
        self.win_length = int(win_length)
        cls = type(self)
        self.engine = _Engine(self.board_size, self.win_length,
                              open_unit=cls.OPEN_UNIT,
                              open_base=cls.OPEN_BASE,
                              def_mul=cls.DEFENCE_MUL,
                              def_div=cls.DEFENCE_DIV,
                              weight_base=cls.WEIGHT_BASE)
        self._rng = random.Random(type(self).SEED_BASE + self.player_id)
        self._deadline = 0.0
        self._nodes = 0
        self.stats = {"calls": 0, "nodes": 0, "time": 0.0, "depth": 0,
                      "last_nodes": 0}

    # ---------------------------------------------------------------- 协议
    def get_move(self, board, last_opponent_move, time_limit):
        """返回落子坐标 ``(row, col)``；任何内部异常都会退化为合法兜底着法。"""
        try:
            return self._get_move(board, last_opponent_move, time_limit)
        except Exception:                                   # noqa: BLE001
            return self._fallback(board)

    # ------------------------------------------------------------ 主流程
    def _get_move(self, board, last_opponent_move, time_limit):
        start = time.perf_counter()
        engine = self.engine
        engine.reset_from(board)
        n = engine.n

        if not engine.nearby:                               # 空盘 / 已下满
            if engine.stones == 0:
                mid = n // 2
                return (mid, mid)                           # 一般性启发：占天元
            return self._fallback(board)

        player = self.player_id
        try:
            limit = float(time_limit)
        except (TypeError, ValueError):
            limit = 5.0
        if not (limit > 0):
            limit = 1.0
        reserve = min(self.TIME_RESERVE, limit * 0.25)
        budget = min(limit * self.TIME_FRACTION, limit - reserve)
        if budget <= 0:
            budget = limit * 0.5
        self._deadline = start + budget
        self._nodes = 0

        depth_limit = self.SEARCH_DEPTH_LIMIT or self.MAX_DEPTH
        best_idx = None
        best_val = -INF
        last_time = 0.0
        reached = 0

        for depth in range(1, depth_limit + 1):
            try:
                idx, val = self._root_search(depth, player)
            except _TimeUp:
                break
            if idx is None:
                break
            best_idx, best_val = idx, val
            reached = depth
            used = time.perf_counter() - start
            step = used - last_time
            ratio = (used / last_time) if last_time > 1e-6 else 4.0
            ratio = min(max(ratio, 1.5), 8.0)
            last_time = used
            if best_val >= engine.win // 2:                 # 已找到必胜路线
                break
            if used + step * ratio > budget:                # 下一层大概率超时
                break

        if best_idx is None:
            moves = self._ordered_moves(player, 1)
            best_idx = moves[0] if moves else self._any_empty()

        self.stats["calls"] += 1
        self.stats["nodes"] += self._nodes
        self.stats["time"] += time.perf_counter() - start
        self.stats["depth"] = reached
        self.stats["last_nodes"] = self._nodes
        return divmod(best_idx, n)

    # ------------------------------------------------------------ 搜索
    def _root_search(self, depth, player):
        moves = self._ordered_moves(player, depth, root=True)
        if not moves:
            return None, 0.0
        engine = self.engine
        opponent = 3 - player
        best_idx = moves[0]
        best_val = -INF
        alpha = -INF
        for idx in moves:
            if engine.place(idx, player):
                value = engine.win + depth
            else:
                value = -self._search(depth - 1, -INF, -alpha, opponent)
            engine.remove(idx, player)
            self._nodes += 1
            if value > best_val:
                best_val = value
                best_idx = idx
                if value > alpha:
                    alpha = value
        return best_idx, best_val

    def _search(self, depth, alpha, beta, player):
        self._nodes += 1
        if not (self._nodes & 127) and time.perf_counter() > self._deadline:
            raise _TimeUp
        if depth <= 0:
            return self.engine.evaluate(player)
        moves = self._ordered_moves(player, depth)
        if not moves:
            return self.engine.evaluate(player)
        engine = self.engine
        opponent = 3 - player
        best = -INF
        for idx in moves:
            if engine.place(idx, player):
                value = engine.win + depth
            else:
                value = -self._search(depth - 1, -beta, -alpha, opponent)
            engine.remove(idx, player)
            if value > best:
                best = value
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    # ------------------------------------------------------- 着法生成/排序
    def _ordered_moves(self, player, depth, root=False):
        engine = self.engine
        candidates = list(engine.nearby)
        if not candidates:
            return []
        if root:
            self._rng.shuffle(candidates)
        opponent = 3 - player
        scored = []
        forced = []
        for idx in candidates:
            mine, win_mine = self._cell_potential(idx, player)
            if win_mine:                       # 自己能立刻成 K 连 -> 直接下
                return [idx]
            theirs, win_theirs = self._cell_potential(idx, opponent)
            if win_theirs:                     # 对手能在此立刻成 K 连 -> 必须堵
                forced.append((theirs, idx))
                continue
            scored.append((mine * self.DEFENCE_DIV
                           + theirs * self.DEFENCE_MUL, idx))
        if forced:
            forced.sort(key=lambda item: (-item[0], item[1]))
            return [idx for _, idx in forced]
        scored.sort(key=lambda item: (-item[0], item[1]))
        cap = self.BRANCH_CAP.get(depth, self.DEFAULT_BRANCH_CAP)
        return [idx for _, idx in scored[:cap]]

    def _cell_potential(self, idx, player):
        """假设 player 在 idx 落子：返回 (局部棋型分, 是否立刻成 K 连)。

        沿着 4 个方向统计两侧连续棋子数与开口情况 —— 既是排序依据，也是
        “一步取胜 / 必须防守”的判定依据。
        """
        engine = self.engine
        cells = engine.cells
        n = engine.n
        k = engine.k
        w = engine.w
        r, c = divmod(idx, n)
        score = 0.0
        win = False
        for dr, dc in DIRECTIONS:
            count = 1
            opens = 0
            rr, cc = r + dr, c + dc
            steps = 0
            while 0 <= rr < n and 0 <= cc < n and steps < k:
                if cells[rr * n + cc] != player:
                    break
                count += 1
                steps += 1
                rr += dr
                cc += dc
            if 0 <= rr < n and 0 <= cc < n and cells[rr * n + cc] == EMPTY:
                opens += 1
            rr, cc = r - dr, c - dc
            steps = 0
            while 0 <= rr < n and 0 <= cc < n and steps < k:
                if cells[rr * n + cc] != player:
                    break
                count += 1
                steps += 1
                rr -= dr
                cc -= dc
            if 0 <= rr < n and 0 <= cc < n and cells[rr * n + cc] == EMPTY:
                opens += 1
            if count >= k:
                win = True
                score += engine.win
            else:
                score += w[count] * (engine.open_base
                                     + engine.open_unit * opens)
        return score, win

    # ---------------------------------------------------------------- 兜底
    def _any_empty(self):
        cells = self.engine.cells
        for idx, value in enumerate(cells):
            if value == EMPTY:
                return idx
        return 0

    def _fallback(self, board):
        """绝不抛出异常、绝不返回非法坐标的最后一道保险。"""
        try:
            n = len(board)
            for r in range(n):
                row = board[r]
                for c in range(len(row)):
                    if row[c] == EMPTY:
                        return (r, c)
        except Exception:                                   # noqa: BLE001
            pass
        return (0, 0)


# --------------------------------------------------------------------------- #
#  简单自检：python gomoku_ai.py
# --------------------------------------------------------------------------- #
def _self_test():
    ai = GomokuAI(1, 15, 5)
    board = [[0] * 15 for _ in range(15)]
    print("empty board ->", ai.get_move(board, None, 5.0))
    board[7][7] = 2
    print("reply       ->", ai.get_move(board, (7, 7), 2.0))
    # 白棋 4 连，己方必须去堵
    board = [[0] * 15 for _ in range(15)]
    for c in range(3, 7):
        board[5][c] = 2
    board[6][6] = 1
    print("must block  ->", ai.get_move(board, (5, 6), 2.0))
    # 己方 4 连，应该直接取胜
    board = [[0] * 15 for _ in range(15)]
    for c in range(3, 7):
        board[5][c] = 1
    board[6][6] = 2
    print("win now     ->", ai.get_move(board, (6, 6), 2.0))


if __name__ == "__main__":
    _self_test()

