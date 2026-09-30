#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gomoku_game.py — 广义五子棋棋局逻辑（与界面无关）

本模块只负责规则本身：落子、K 连判定、和棋判定、悔棋；
CLI（``main_cli.py``）、GUI（``gui.py``）与实验脚本（``experiments.py``）
都复用这里的规则，保证三处判定完全一致。

棋盘坐标 ``(row, col)`` 从 0 开始，``(0, 0)`` 在左上角；
``0`` 空位、``1`` 黑棋（先手）、``2`` 白棋。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

EMPTY, BLACK, WHITE = 0, 1, 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))   # 横、竖、两条斜线
STONE_CHAR = {EMPTY: ".", BLACK: "X", WHITE: "O"}
COLOR_NAME = {BLACK: "黑棋(X)", WHITE: "白棋(O)", EMPTY: "空"}


class IllegalMove(Exception):
    """AI 返回了非法着法（越界 / 已占用 / 类型错误）。"""


class GomokuGame:
    """一局广义五子棋：(m, n, k)-Game 中的 N x N / K 连规则。"""

    def __init__(self, board_size: int = 15, win_length: int = 5):
        board_size = int(board_size)
        win_length = int(win_length)
        if board_size < 3:
            raise ValueError("board_size 必须 >= 3")
        if not 3 <= win_length <= board_size:
            raise ValueError("必须满足 3 <= win_length <= board_size")
        self.board_size = board_size
        self.win_length = win_length
        self.reset()

    # ------------------------------------------------------------- 状态
    def reset(self):
        n = self.board_size
        self.board = [[EMPTY] * n for _ in range(n)]
        self.history = []              # [(row, col, player), ...]
        self.current_player = BLACK
        self.winner = EMPTY            # 0=未结束, 1/2=胜者
        self.last_move = None

    @property
    def is_over(self) -> bool:
        return self.winner != EMPTY or self.is_full()

    @property
    def move_count(self) -> int:
        return len(self.history)

    def is_full(self) -> bool:
        return len(self.history) >= self.board_size ** 2

    def in_bounds(self, row, col) -> bool:
        n = self.board_size
        return 0 <= row < n and 0 <= col < n

    def is_legal(self, row, col) -> bool:
        return (self.in_bounds(row, col)
                and self.board[row][col] == EMPTY
                and self.winner == EMPTY)

    def legal_moves(self):
        n = self.board_size
        return [(r, c) for r in range(n) for c in range(n)
                if self.board[r][c] == EMPTY]

    # ------------------------------------------------------------- 落子
    def place(self, row, col) -> bool:
        """在当前轮走方落子；非法返回 False。成功返回 True。"""
        if not isinstance(row, int) or not isinstance(col, int):
            return False
        if isinstance(row, bool) or isinstance(col, bool):
            return False
        if not self.is_legal(row, col):
            return False
        player = self.current_player
        self.board[row][col] = player
        self.history.append((row, col, player))
        self.last_move = (row, col)
        if self.check_win(row, col, player):
            self.winner = player
        else:
            self.current_player = 3 - player
        return True

    def undo(self):
        """悔棋一步（AI 对战时用于复盘）。"""
        if not self.history:
            return
        row, col, player = self.history.pop()
        self.board[row][col] = EMPTY
        self.winner = EMPTY
        self.current_player = player
        self.last_move = self.history[-1][:2] if self.history else None

    def check_win(self, row, col, player) -> bool:
        """(row, col) 处刚落下的 player 是否形成 K 连（长连同样算胜）。"""
        n = self.board_size
        k = self.win_length
        board = self.board
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (1, -1):
                rr, cc = row + sign * dr, col + sign * dc
                while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= k:
                return True
        return False

    # ------------------------------------------------------------- 工具
    def board_copy(self):
        """传给 AI 的棋盘副本（协议要求 AI 视为只读）。"""
        return [row[:] for row in self.board]

    def result_text(self) -> str:
        if self.winner == BLACK:
            return "黑棋(X) 获胜"
        if self.winner == WHITE:
            return "白棋(O) 获胜"
        if self.is_full():
            return "和棋（棋盘下满）"
        return "对局进行中"

    def render(self) -> str:
        n = self.board_size
        header = "     " + " ".join(f"{c:>2}" for c in range(n))
        lines = [header]
        for r in range(n):
            cells = " ".join(f"{STONE_CHAR[v]:>2}" for v in self.board[r])
            lines.append(f"{r:>3}  {cells}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  玩家抽象：人 / AI，统一由游戏引擎调用
# --------------------------------------------------------------------------- #
class Player:
    """玩家基类。``color`` 为 1(黑) 或 2(白)。"""

    is_ai = False

    def __init__(self, name: str, color: int):
        self.name = name
        self.color = color

    def choose_move(self, game: GomokuGame, time_limit: float):
        raise NotImplementedError


class HumanPlayer(Player):
    """从命令行读取坐标的玩家；GUI 中由鼠标事件代替。"""

    def __init__(self, name="玩家", color=BLACK, input_fn=input, output_fn=print):
        super().__init__(name, color)
        self.input_fn = input_fn
        self.output_fn = output_fn

    def choose_move(self, game: GomokuGame, time_limit: float):
        n = game.board_size
        while True:
            raw = self.input_fn(f"{self.name} 落子（输入 行 列，0~{n - 1}；q 退出）: ")
            text = str(raw).strip().lower()
            if text in ("q", "quit", "exit"):
                return None
            parts = text.replace(",", " ").replace("，", " ").split()
            if len(parts) != 2:
                self.output_fn("格式错误，请输入两个整数，例如：7 7")
                continue
            try:
                row, col = int(parts[0]), int(parts[1])
            except ValueError:
                self.output_fn("请输入整数坐标。")
                continue
            if not game.is_legal(row, col):
                self.output_fn("该位置不合法（越界或已有棋子），请重新输入。")
                continue
            return (row, col)


class AIPlayer(Player):
    """包装统一协议 ``GomokuAI`` 的玩家。

    * ``choose_move`` 供 CLI / 实验脚本使用（同步调用）；
    * ``compute_move`` 只依赖传入的棋盘快照，可在后台线程中调用（GUI 用）。
    """

    is_ai = True

    def __init__(self, name, color, ai_class, ai_path=None):
        super().__init__(name, color)
        self.ai_class = ai_class
        self.ai_path = str(ai_path) if ai_path else None
        self.instance = None
        self.last_elapsed = 0.0
        self.last_depth = 0

    def new_game(self, board_size, win_length):
        """每局开始调用一次：协议规定每局重新创建 AI 实例。"""
        self.instance = self.ai_class(self.color, board_size, win_length)
        self.last_elapsed = 0.0
        self.last_depth = 0

    def compute_move(self, board, last_opponent_move, time_limit):
        """在后台线程中安全调用：只使用棋盘快照。"""
        import time
        start = time.perf_counter()
        move = self.instance.get_move(board, last_opponent_move, time_limit)
        self.last_elapsed = time.perf_counter() - start
        self.last_depth = int(getattr(self.instance, "stats", {}).get("depth", 0))
        return move

    def choose_move(self, game: GomokuGame, time_limit: float):
        if self.instance is None:
            self.new_game(game.board_size, game.win_length)
        move = self.compute_move(game.board_copy(), game.last_move, time_limit)
        if move is None:
            raise IllegalMove(f"{self.name} 未返回着法")
        if isinstance(move, (list, tuple)) and len(move) == 2:
            row, col = move
        else:
            raise IllegalMove(f"{self.name} 返回了非法着法: {move!r}")
        if isinstance(row, bool) or isinstance(col, bool):
            raise IllegalMove(f"{self.name} 返回了非法着法: {move!r}")
        if not (isinstance(row, int) and isinstance(col, int)):
            raise IllegalMove(f"{self.name} 返回了非整数坐标: {move!r}")
        if not game.is_legal(row, col):
            raise IllegalMove(f"{self.name} 落子非法: {(row, col)}")
        return (row, col)


# --------------------------------------------------------------------------- #
#  加载符合统一协议的 AI 文件
# --------------------------------------------------------------------------- #
_loader_seq = [0]


def load_ai_class(path):
    """从 ``path`` 加载 ``GomokuAI`` 类，返回 ``(类, 显示名)``。

    与课程裁判 ``arena.py`` 的加载方式一致。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"AI 文件不存在: {path}")
    _loader_seq[0] += 1
    module_name = f"_gomoku_ai_loaded_{_loader_seq[0]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 AI 文件: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "GomokuAI"):
        raise AttributeError(f"{path} 中未找到 GomokuAI 类")
    name = getattr(module, "NAME", None) or path.stem
    return module.GomokuAI, str(name)


def default_ai_path():
    """与本文件同目录的 ``gomoku_ai.py``。"""
    return Path(__file__).resolve().parent / "gomoku_ai.py"


def build_parser(mode_choices=("pvp", "pve", "eve")):
    """命令行公共参数（CLI 与 GUI 入口共用）。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=list(mode_choices), default="pvp",
                        help="对战模式: pvp=人人, pve=人机, eve=机机")
    parser.add_argument("--board", type=int, default=15, help="棋盘边长 N（默认 15）")
    parser.add_argument("--win", type=int, default=5, help="连珠数 K（默认 5）")
    parser.add_argument("--time", type=float, default=5.0,
                        help="AI 每步时限（秒，默认 5.0）")
    parser.add_argument("--ai", type=str, default=None,
                        help="人机模式下的 AI 文件（默认同目录 gomoku_ai.py）")
    parser.add_argument("--ai1", type=str, default=None,
                        help="机机模式下的黑棋 AI 文件")
    parser.add_argument("--ai2", type=str, default=None,
                        help="机机模式下的白棋 AI 文件")
    parser.add_argument("--human-color", choices=("black", "white"), default="black",
                        help="人机模式下玩家执子颜色（默认 black 先手）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（兼容用，可选）")
    return parser
