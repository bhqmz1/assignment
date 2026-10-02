#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gomoku_ai.py — 广义五子棋 AI（人工智能 作业一，统一对战协议 v1）

协议接口（文件名、类名、签名均不可修改）::

    class GomokuAI:
        def __init__(self, player_id, board_size, win_length): ...
        def get_move(self, board, last_opponent_move, time_limit) -> (row, col)

算法要点（第二版，第一版备份为 ``gomoku1_ai.py``）
--------------------------------------------------
* 搜索      : Negamax + Alpha-Beta 剪枝 + 迭代加深（Iterative Deepening），
              带墙钟时间预算与节点级超时检查。
* 置换表    : Zobrist 哈希 + (深度, 值, 上下界, 最佳着法)，同一局面不重复搜索，
              并用表内最佳着法做优先排序。
* 强制着法延伸：到达深度上限后，只要还存在“一步成 K 连”的威胁就只沿
              必胜/必堵着法继续延伸（静态搜索），消除地平线效应。
* 候选着法  : 只考虑已有棋子附近的空点（紧贴棋子，或半径 2 内 >= 2 个棋子）；
              先在候选里找“一步成 K 连”，再找“对手一步成 K 连（必须堵）”。
* 着法排序  : 上一轮迭代的最佳着法（PV）> 置换表着法 > killer 着法 >
              历史启发 > 局部棋型启发式（连子长度 + 活口数量）。
* 评估函数  : 把棋盘拆成 N 行 + N 列 + 2N-1 条↘对角 + 2N-1 条↗对角，
              共 6N-2 条线；在每条线上滑动长度为 K 的窗口，窗口内只含有
              一方的棋子时按子数加权，并给予“两端开口”加成。权重与 K
              自适应（相差一个棋子相差 100 倍），因此 K=3..N 都能工作。
* 增量维护  : 一次落子只会改变经过该点的 4 条线，落子/撤销的评估更新为
              O(K)；候选点、半径 1/2 邻居计数与 Zobrist 哈希都增量维护，
              因此纯 Python 下也能搜到较深。

本文件只依赖 Python 标准库，不读取任何外部资源，不修改裁判传入的 board。
"""

from __future__ import annotations

import random
import time

NAME = "Gomoku-AI"

EMPTY = 0
BLACK = 1
WHITE = 2

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# 评估分数全部使用精确整数，避免深层搜索中大量加减带来的浮点误差累积。
# 窗口分值 = w[own] × (OPEN_BASE + OPEN_UNIT × 开口端数) / OPEN_BASE，
# 其中 w[m] = WEIGHT_BASE^m，相邻连子数相差 100 倍。
#
# OPEN_UNIT 决定“活棋 / 眠棋”的区分度：窗口两端都开口的活棋得
# (OPEN_BASE + 2×OPEN_UNIT)/OPEN_BASE 倍分。第二版取 5（活棋仅为眠棋的 2 倍，
# 区分过弱）；本版取 20，活棋是眠棋的 5 倍、单开口的 3 倍，更符合
# “活三远比眠三有价值、活四基本等于胜”的棋理。
OPEN_UNIT = 20          # 每个“开口端”的加成（配合 OPEN_BASE 使用）
OPEN_BASE = 10
DEFENCE_MUL = 11        # 评估对手威胁的权重 11/10 = 1.1（略偏防守）
DEFENCE_DIV = 10
WEIGHT_BASE = 100       # 棋型权重公比：w[m] = WEIGHT_BASE ** m

INF = float("inf")

# 置换表条目类型（Negamax 中的上下界标记）
_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2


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
        self.nb1 = [0] * size         # 半径 1 内的棋子数
        self.nearby = set()           # 附近有棋子的空点
        self.nearby1 = set()          # 半径 1 内的空点（必胜/必堵扫描用）
        self.stones = 0
        self.total = [0, 0, 0]        # 双方各自的棋型总分（精确整数）
        # Zobrist 哈希：落子/撤销时只需异或，用于置换表
        rng = random.Random(0x5DEECE66D ^ (n * 1000003 + k))
        self.zobr = [None,
                     [rng.getrandbits(64) for _ in range(size)],
                     [rng.getrandbits(64) for _ in range(size)]]
        self.hash = 0
        # 棋型权重：相邻棋型相差 100 倍；win 取 w[K] 的 100 倍，
        # 保证“真的成 K 连”压倒任何由小棋型堆出来的分数。
        self.w = [0] * (k + 1)
        for m in range(1, k + 1):
            self.w[m] = weight_base ** m
        self.win = 100 ** (k + 1)
        # 棋型类别计数（K 自适应，用于“K-1 连活棋 / 双活三”等威胁识别）：
        #   four_open   —— 窗口内己方 K-1 子且两端开口（活四；出现两个即成杀）
        #   four_closed —— 窗口内己方 K-1 子且只一端开口（冲四，可被堵）
        #   three_open  —— 窗口内己方 K-2 子且两端开口（活三，可发展成活四）
        # 只要 four_open + four_closed > 0，就说明该方存在“一步成 K 连”的着法，
        # 因此它同时充当 O(1) 的“局面是否平静”判据（静态搜索的门控）。
        self.four_open = [0, 0, 0]
        self.four_closed = [0, 0, 0]
        self.three_open = [0, 0, 0]
        self.threat_win = self.win // 4         # 双四（活四/双冲四）≈ 必胜
        self.threat_three = self.win // 64      # 双活三 ≈ 强威胁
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
        offsets2 = [(dr, dc)
                    for dr in range(-radius, radius + 1)
                    for dc in range(-radius, radius + 1)
                    if dr or dc]
        offsets1 = [(dr, dc) for dr, dc in offsets2
                    if abs(dr) <= 1 and abs(dc) <= 1]
        self.neighbors = []
        self.neighbors1 = []
        for r in range(n):
            for c in range(n):
                near2 = []
                for dr, dc in offsets2:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        near2.append(rr * n + cc)
                self.neighbors.append(near2)
                near1 = []
                for dr, dc in offsets1:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        near1.append(rr * n + cc)
                self.neighbors1.append(near1)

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

    def line_stats(self, lid, role):
        """完整重算某条线对 ``role`` 的全部统计量。

        返回 ``(窗口总分, 活四数, 冲四数, 活三数)``。棋型类别全部以 K 为参数，
        自动适配任意连珠数：

        * **活四 / 冲四**：长度 K 的窗口内己方子数恰为 ``K-1``（再落一子即
          成 K 连）；窗口两端都开口记作活四，只一端开口记作冲四。
        * **活三**：窗口内己方子数恰为 ``K-2`` 且窗口两端开口，即“K-2 连活棋”，
          再补一子就能变成活四。

        “两端开口”指窗口两端之外的第一格为空，这正是活棋与眠棋的差别。
        """
        line = self.lines[lid]
        length = len(line)
        k = self.k
        if length < k:
            return 0, 0, 0, 0
        cells = self.cells
        w = self.w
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
        four_open = four_closed = three_open = 0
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
            if opp or own <= 0:
                continue
            if own >= k:                      # 已成 K 连
                total += self.win
                continue
            opens = 0
            if start > 0 and cells[line[start - 1]] == EMPTY:
                opens += 1
            if start + k < length and cells[line[start + k]] == EMPTY:
                opens += 1
            total += w[own] * (open_base + open_unit * opens)
            if own == k - 1:
                if opens == 2:
                    four_open += 1
                else:
                    four_closed += 1
            elif own == k - 2 and opens == 2:
                three_open += 1
        return total, four_open, four_closed, three_open

    def line_score_full(self, lid, role):
        """完整重算某条线对 role 的得分（初始化与自检用）。"""
        return self.line_stats(lid, role)[0]

    def line_delta(self, lid, pos, placed, role):
        """在 ``lid`` 线的 ``pos`` 处放上 ``placed`` 色棋子后，该线对 ``role``
        的统计量变化，返回 ``(分数增量, 活四增量, 冲四增量, 活三增量)``。
        代价为 O(K)。

        需要更新的窗口有两类：

        1. 包含 ``pos`` 的窗口 —— 窗口内的子数发生变化；
        2. 紧贴 ``pos`` 的窗口（``pos`` 恰好是窗口两端之外的第一格）——
           窗口内的子数不变，但“开口”加成会消失。
        """
        line = self.lines[lid]
        length = len(line)
        k = self.k
        if length < k:
            return 0, 0, 0, 0
        lo = pos - k
        if lo < 0:
            lo = 0
        hi = pos + 1
        if hi > length - k:
            hi = length - k
        if hi < lo:
            return 0, 0, 0, 0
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
        d_four_open = d_four_closed = d_three_open = 0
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
            # 棋型类别的增量（新状态添上、旧状态减去）
            if not opp and 0 < own < k:
                opens = (mult_new - open_base) // open_unit
                if own == k - 1:
                    if opens == 2:
                        d_four_open += 1
                    else:
                        d_four_closed += 1
                elif own == k - 2 and opens == 2:
                    d_three_open += 1
            if not opp_old and 0 < own_old < k:
                opens_old = (mult_old - open_base) // open_unit
                if own_old == k - 1:
                    if opens_old == 2:
                        d_four_open -= 1
                    else:
                        d_four_closed -= 1
                elif own_old == k - 2 and opens_old == 2:
                    d_three_open -= 1
        return delta, d_four_open, d_four_closed, d_three_open

    def evaluate(self, player):
        """从 ``player``（轮走方）视角的静态评估值。

        在“棋型窗口加权和”之外，额外识别两类**组合威胁**（作业要求里
        “K-1 连活棋”一类的启发式）：

        * 出现两个及以上“四”类窗口（活四，或两条线各一个冲四）——对手只能堵一
          个，等价于必胜，给接近取胜量级的加分；
        * 出现四个及以上“活三”窗口（相当于双活三）——同样是双威胁，给较小加分。

        对手的同类威胁按防守权重（略大于 1）扣分，使 AI 在均势时优先化解威胁。
        """
        other = 3 - player
        score = (self.total[player] * self.def_div
                 - self.total[other] * self.def_mul)
        four_mine = self.four_open[player] + self.four_closed[player]
        four_theirs = self.four_open[other] + self.four_closed[other]
        if four_mine >= 2:
            score += self.threat_win * self.def_div
        if four_theirs >= 2:
            score -= self.threat_win * self.def_mul
        if self.three_open[player] >= 4:
            score += self.threat_three * self.def_div
        if self.three_open[other] >= 4:
            score -= self.threat_three * self.def_mul
        return score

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
        nb1 = self.nb1
        nearby1 = self.nearby1
        for j in self.neighbors1[idx]:
            v = nb1[j] + sign
            nb1[j] = v
            if v > 0 and cells[j] == EMPTY:
                nearby1.add(j)
            else:
                nearby1.discard(j)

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
        self.nearby1.discard(idx)
        self.hash ^= self.zobr[player][idx]
        self._touch(idx, 1)
        self.stones += 1
        other = 3 - player
        total = self.total
        four_open = self.four_open
        four_closed = self.four_closed
        three_open = self.three_open
        for lid, pos in self.cell_lines[idx]:
            ds, dfo, dfc, dto = self.line_delta(lid, pos, player, player)
            total[player] += ds
            four_open[player] += dfo
            four_closed[player] += dfc
            three_open[player] += dto
            ds, dfo, dfc, dto = self.line_delta(lid, pos, player, other)
            total[other] += ds
            four_open[other] += dfo
            four_closed[other] += dfc
            three_open[other] += dto
        return self.is_win_at(idx, player)

    def remove(self, idx, player):
        """撤销落子并还原评估分数。"""
        other = 3 - player
        total = self.total
        four_open = self.four_open
        four_closed = self.four_closed
        three_open = self.three_open
        for lid, pos in self.cell_lines[idx]:
            ds, dfo, dfc, dto = self.line_delta(lid, pos, player, player)
            total[player] -= ds
            four_open[player] -= dfo
            four_closed[player] -= dfc
            three_open[player] -= dto
            ds, dfo, dfc, dto = self.line_delta(lid, pos, player, other)
            total[other] -= ds
            four_open[other] -= dfo
            four_closed[other] -= dfc
            three_open[other] -= dto
        self.cells[idx] = EMPTY
        self.hash ^= self.zobr[player][idx]
        self.stones -= 1
        self._touch(idx, -1)
        if self.nb[idx] > 0:
            self.nearby.add(idx)
        if self.nb1[idx] > 0:
            self.nearby1.add(idx)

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
        nb1 = [0] * (n * n)
        stones = 0
        zhash = 0
        for r in range(n):
            base = r * n
            for c in range(n):
                value = cells[base + c]
                if value:
                    stones += 1
                    zhash ^= self.zobr[value][base + c]
                    for j in self.neighbors[base + c]:
                        nb[j] += 1
                    for j in self.neighbors1[base + c]:
                        nb1[j] += 1
        self.nb = nb
        self.nb1 = nb1
        self.stones = stones
        self.hash = zhash
        self.nearby = {j for j in range(n * n) if nb[j] > 0 and cells[j] == EMPTY}
        self.nearby1 = {j for j in range(n * n)
                        if nb1[j] > 0 and cells[j] == EMPTY}
        total = [0, 0, 0]
        four_open = [0, 0, 0]
        four_closed = [0, 0, 0]
        three_open = [0, 0, 0]
        for lid in range(len(self.lines)):
            for role in (BLACK, WHITE):
                score, fo, fc, to = self.line_stats(lid, role)
                total[role] += score
                four_open[role] += fo
                four_closed[role] += fc
                three_open[role] += to
        self.total = total
        self.four_open = four_open
        self.four_closed = four_closed
        self.three_open = three_open


# --------------------------------------------------------------------------- #
#  统一协议 AI
# --------------------------------------------------------------------------- #
class GomokuAI:
    """统一对战协议 v1 的 AI 实现（第二版）。

    相对第一版（``gomoku1_ai.py``）新增：

    * **置换表**：Zobrist 哈希 + (深度, 值, 上下界标志, 最佳着法) 的四元表，
      同一局面不再重复搜索，并用表里的最佳着法做着法排序；
    * **强制着法延伸（威胁延伸 / 静态搜索）**：到达搜索深度上限时，若局面
      仍存在“一步成 K 连”的强制威胁，则继续只看必堵/必胜着法延伸若干层，
      避免“地平线效应”把必胜/必败算错；
    * **着法排序增强**：PV 着法（上一轮迭代的最佳着法）优先、置换表着法优先、
      再加上 killer 着法与历史启发；
    * 半径 1 的候选集合用于必胜/必堵扫描（必胜点必然与已有棋子相邻）。

    类属性（仅供实验脚本调参，不属于协议接口）：

    * ``SEARCH_DEPTH_LIMIT``：限制最大搜索深度，``None`` 表示只受时间限制；
    * ``BRANCH_CAP``：各深度下的候选着法上限。
    """

    SEARCH_DEPTH_LIMIT = None
    MAX_DEPTH = 16
    TIME_RESERVE = 0.4          # 为协议开销预留的秒数（上限）
    TIME_FRACTION = 0.80        # 最多使用时限的比例（留有 20% 余量，不顶格）
    SEED_BASE = 20260928        # 根节点同分着法随机打散的种子（便于复现）
    BRANCH_CAP = {1: 6, 2: 8, 3: 10, 4: 12}
    DEFAULT_BRANCH_CAP = 14
    EXTENSION = 6               # 强制着法延伸的最大层数
    TT_LIMIT = 300000           # 置换表条目上限（超出后清空重建）
    NEIGHBOR_MIN = 2            # 半径 2 的非相邻点需邻近至少这么多棋子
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
        self._side_key = self._rng.getrandbits(64)
        self._tt = {}
        self._killer = {}
        self._history = [[0] * (self.board_size ** 2) for _ in range(3)]
        self._deadline = 0.0
        self._nodes = 0
        self._partial = None        # 被时限中断时，本层已搜完的最优根着法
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
        self._ensure_tables()                               # 棋盘尺寸变化时重建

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
        pv_move = None                                      # 上一轮迭代的最佳着法

        for depth in range(1, depth_limit + 1):
            self._partial = None
            try:
                idx, val = self._root_search(depth, player, pv_move)
            except _TimeUp:
                # 本层被时限中断：根着法都是用完整窗口搜索的，因此“已搜完的
                # 根着法中的最优者”依然可靠，用来更新结果不会比上一层差。
                partial = self._partial
                if partial is not None and partial[1] > best_val:
                    best_idx, best_val = partial
                    pv_move = best_idx
                break
            if idx is None:
                break
            best_idx, best_val = idx, val
            pv_move = idx
            reached = depth
            used = time.perf_counter() - start
            last_time = used
            if best_val >= engine.win // 2:                 # 已找到必胜路线
                break
            # 只要还剩一成以上预算就继续尝试更深一层：即便这一层搜不完，
            # 也会被时限中断并保留“已搜完的最佳根着法”，不会超时判负，
            # 因此把预算用满比提前收手更划算。
            if budget - used < max(0.02, budget * 0.10):
                break

        if best_idx is None:
            moves = self._ordered_moves(player, 1)
            best_idx = moves[0] if moves else self._any_empty()

        if len(self._tt) > self.TT_LIMIT:                   # 置换表过大则清空
            self._tt.clear()
        self.stats["calls"] += 1
        self.stats["nodes"] += self._nodes
        self.stats["time"] += time.perf_counter() - start
        self.stats["depth"] = reached
        self.stats["last_nodes"] = self._nodes
        return divmod(best_idx, n)

    def _ensure_tables(self):
        """killer/历史表按当前棋盘大小就绪（协议约定 N 不变，这里只作防御）。"""
        size = self.engine.n * self.engine.n
        if len(self._history[1]) != size:
            self._history = [[0] * size for _ in range(3)]
            self._killer = {}

    # ------------------------------------------------------------ 搜索
    def _root_search(self, depth, player, pv_move=None):
        moves = self._ordered_moves(player, depth, tt_move=pv_move, root=True)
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
                self._partial = (best_idx, best_val)       # 中断时可用
        return best_idx, best_val

    def _search(self, depth, alpha, beta, player):
        """Negamax + Alpha-Beta；带置换表、killer/历史排序与强制着法延伸。"""
        self._nodes += 1
        if not (self._nodes & 127) and time.perf_counter() > self._deadline:
            raise _TimeUp
        engine = self.engine
        key = engine.hash ^ (self._side_key if player == WHITE else 0)
        entry = self._tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_value, e_flag, e_move = entry
            tt_move = e_move
            if e_depth >= depth:
                if e_flag == _TT_EXACT:
                    return e_value
                if e_flag == _TT_LOWER and e_value >= beta:
                    return e_value
                if e_flag == _TT_UPPER and e_value <= alpha:
                    return e_value
        if depth <= 0:
            return self._quiesce(alpha, beta, player, self.EXTENSION)
        moves = self._ordered_moves(player, depth, tt_move=tt_move)
        if not moves:
            return engine.evaluate(player)
        opponent = 3 - player
        best = -INF
        best_move = moves[0]
        alpha0 = alpha
        for idx in moves:
            if engine.place(idx, player):
                value = engine.win + depth
            else:
                value = -self._search(depth - 1, -beta, -alpha, opponent)
            engine.remove(idx, player)
            if value > best:
                best = value
                best_move = idx
            if best > alpha:
                alpha = best
            if alpha >= beta:
                self._remember_cutoff(player, depth, idx, moves)
                break
        if best <= alpha0:
            flag = _TT_UPPER
        elif best >= beta:
            flag = _TT_LOWER
        else:
            flag = _TT_EXACT
        self._tt[key] = (depth, best, flag, best_move)
        return best

    def _quiesce(self, alpha, beta, player, ext):
        """静态搜索：只沿“必胜 / 必堵”的强制着法继续延伸，解决地平线效应。

        若当前没有一步成 K 连的威胁，局面视为平静，直接返回静态评估。
        """
        if ext <= 0:
            return self.engine.evaluate(player)
        engine = self.engine
        # 平静局面判定（O(1)）：只要某一方存在“四”类窗口，就意味着该方有
        # 一步成 K 连的着法，必须继续延伸；否则局面平静，直接返回静态评估。
        if (engine.four_open[1] + engine.four_closed[1]
                + engine.four_open[2] + engine.four_closed[2]) == 0:
            return engine.evaluate(player)
        forced = self._forced_moves(player)
        if not forced:
            return engine.evaluate(player)
        self._nodes += 1
        if not (self._nodes & 127) and time.perf_counter() > self._deadline:
            raise _TimeUp
        opponent = 3 - player
        best = -INF
        for idx in forced:
            if engine.place(idx, player):
                value = engine.win
            else:
                value = -self._quiesce(-beta, -alpha, opponent, ext - 1)
            engine.remove(idx, player)
            if value > best:
                best = value
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def _forced_moves(self, player):
        """返回强制着法列表；没有强制着法则返回 None。

        * 自己一步能成 K 连 -> 只返回该点；
        * 对手一步能成 K 连 -> 只返回所有必须堵的点。

        成 K 连的点必然与已有棋子相邻，因此只需扫描半径 1 的空点。
        """
        opponent = 3 - player
        blocks = None
        first = (player == BLACK)
        for idx in self.engine.nearby1:
            s1, w1, s2, w2 = self._cell_potential_pair(idx)
            mine = w1 if first else w2
            if mine:
                return [idx]
            if (w2 if first else w1):
                if blocks is None:
                    blocks = [idx]
                else:
                    blocks.append(idx)
        return blocks

    def _remember_cutoff(self, player, depth, idx, moves):
        """记录 killer 着法与历史启发（只影响排序，不影响正确性）。"""
        slots = self._killer.setdefault(depth, [None, None])
        if slots[0] != idx:
            slots[1] = slots[0]
            slots[0] = idx
        history = self._history[player]
        if idx < len(history):
            history[idx] += depth * depth
            if history[idx] > 1 << 40:                      # 防止数值无限增长
                for i in range(len(history)):
                    history[i] >>= 1

    # ------------------------------------------------------- 着法生成/排序
    def _candidates(self):
        """候选着法预筛：紧贴棋子的点，或半径 2 内有 >= NEIGHBOR_MIN 个棋子的点。

        这一步只用增量维护的邻居计数（O(1) 判断），能把需要做棋型打分的
        格子数减少近一半，从而在同样时限内搜得更深。
        """
        engine = self.engine
        nb = engine.nb
        nb1 = engine.nb1
        limit = self.NEIGHBOR_MIN
        out = [idx for idx in engine.nearby if nb1[idx] > 0 or nb[idx] >= limit]
        return out or list(engine.nearby)

    def _ordered_moves(self, player, depth, tt_move=None, root=False):
        engine = self.engine
        candidates = self._candidates()
        if not candidates:
            return []
        if root:
            self._rng.shuffle(candidates)
        opponent = 3 - player
        scored = []
        forced = []
        first = (player == BLACK)
        for idx in candidates:
            s1, w1, s2, w2 = self._cell_potential_pair(idx)
            mine = s1 if first else s2
            theirs = s2 if first else s1
            win_mine = w1 if first else w2
            if win_mine:                       # 自己能立刻成 K 连 -> 直接下
                return [idx]
            if (w2 if first else w1):          # 对手能在此立刻成 K 连 -> 必须堵
                forced.append((theirs, idx))
                continue
            scored.append((mine * self.DEFENCE_DIV
                           + theirs * self.DEFENCE_MUL, idx))
        if forced:
            forced.sort(key=lambda item: (-item[0], item[1]))
            return [idx for _, idx in forced]
        # 排序优先级：置换表着法 > killer 着法 > 历史启发 / 棋型分
        killers = self._killer.get(depth)
        history = self._history[player]
        ranked = []
        for score, idx in scored:
            if idx == tt_move:
                rank = 3
            elif killers is not None and idx in killers:
                rank = 2
            else:
                rank = 0
            ranked.append((rank, score, history[idx], idx))
        ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        cap = self.BRANCH_CAP.get(depth, self.DEFAULT_BRANCH_CAP)
        return [item[3] for item in ranked[:cap]]

    def _cell_potential(self, idx, player):
        """假设 player 在 idx 落子：返回 (局部棋型分, 是否立刻成 K 连)。

        这是“单方”的参考实现，主搜索使用一次遍历算双方的
        :meth:`_cell_potential_pair`（更快），两者结果必须一致。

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

    def _cell_potential_pair(self, idx):
        """一次遍历同时算出**双方**在 idx 落子的 (棋型分, 是否成 K 连)。

        返回 ``(score1, win1, score2, win2)``。因为主搜索里每算一个候选点都要
        同时用到“我方进攻分”和“对方进攻分（防守价值）”，合并成一次遍历可以把
        这一热点函数的开销近似减半。
        """
        engine = self.engine
        cells = engine.cells
        n = engine.n
        k = engine.k
        w = engine.w
        base = engine.open_base
        unit = engine.open_unit
        win = engine.win
        r, c = divmod(idx, n)
        score1 = score2 = 0
        win1 = win2 = False
        for dr, dc in DIRECTIONS:
            for sign in (1, -1):
                run1 = run2 = 0
                open1 = open2 = False
                done1 = done2 = False
                rr = r + sign * dr
                cc = c + sign * dc
                while 0 <= rr < n and 0 <= cc < n:
                    v = cells[rr * n + cc]
                    if not done1:
                        if v == 1:
                            run1 += 1
                            if run1 >= k:
                                done1 = True
                        else:
                            done1 = True
                            open1 = (v == EMPTY)
                    if not done2:
                        if v == 2:
                            run2 += 1
                            if run2 >= k:
                                done2 = True
                        else:
                            done2 = True
                            open2 = (v == EMPTY)
                    if done1 and done2:
                        break
                    rr += sign * dr
                    cc += sign * dc
                if sign > 0:
                    plus1, plus_open1, plus2, plus_open2 = run1, open1, run2, open2
                else:
                    minus1, minus_open1, minus2, minus_open2 = run1, open1, run2, open2
            total1 = 1 + plus1 + minus1
            if total1 >= k:
                win1 = True
                score1 += win
            else:
                score1 += w[total1] * (base + unit * (plus_open1 + minus_open1))
            total2 = 1 + plus2 + minus2
            if total2 >= k:
                win2 = True
                score2 += win
            else:
                score2 += w[total2] * (base + unit * (plus_open2 + minus_open2))
        return score1, win1, score2, win2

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
