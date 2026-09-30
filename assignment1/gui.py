#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gui.py — 广义五子棋图形界面（tkinter，Python 自带，无需第三方库）

支持三种模式（人人 / 人机 / 机机）、任意 N 与 K 配置、鼠标点击落子、
最近一手高亮、AI 后台线程思考（界面不卡死）以及实时状态与用时显示。
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from gomoku_game import (BLACK, WHITE, AIPlayer, GomokuGame, HumanPlayer,
                         default_ai_path, load_ai_class)

MARGIN = 34          # 棋盘外边距（像素）
CELL = 38            # 单格边长（像素）
STONE_R = 15         # 棋子半径

MODE_LABEL = {"pvp": "人人对战", "pve": "人机对战", "eve": "机机对战"}
MODE_KEY = {label: key for key, label in MODE_LABEL.items()}


class GomokuApp:
    """tkinter 主界面。"""

    def __init__(self, root: tk.Tk, args=None):
        self.root = root
        self.root.title("广义五子棋 Gomoku (Assignment 1)")
        self.ai_queue = queue.Queue()
        self.game = None
        self.players = {}
        self.thinking = False
        self.ai_delay = 120          # 机机对战时的观赏延时（毫秒）
        self._after_id = None        # 待执行的定时回调（关闭窗口时取消）
        self._closing = False
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # 初始设置：命令行传入的参数优先，未传入时用默认值
        init_mode = getattr(args, "mode", "pvp") if args else "pvp"
        init_ai = getattr(args, "ai", None) if args else None
        self.ai_path = Path(init_ai) if init_ai else Path(default_ai_path())
        self._init_mode = MODE_LABEL.get(init_mode, MODE_LABEL["pvp"])
        self._init_board = int(getattr(args, "board", 15)) if args else 15
        self._init_win = int(getattr(args, "win", 5)) if args else 5
        self._init_time = float(getattr(args, "time", 5.0)) if args else 5.0
        human = getattr(args, "human_color", "black") if args else "black"
        self._init_human = "黑棋(先手)" if human == "black" else "白棋(后手)"

        self._build_widgets()
        self.new_game(self.board_var.get(), self.win_var.get(),
                      self.mode_var.get())

    # ------------------------------------------------------- 定时回调管理
    def _schedule(self, delay_ms, func):
        """安排一次性回调，保证同一时刻只有一个待执行任务。"""
        if self._closing:
            return
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
        self._after_id = self.root.after(delay_ms, func)

    def on_close(self):
        """关闭窗口：取消定时器，避免残留回调报 TclError。"""
        self._closing = True
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        self.root.destroy()

    # ------------------------------------------------------------ 界面构建
    def _build_widgets(self):
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.grid(row=0, column=0, sticky="ew")

        ttk.Label(top, text="模式").grid(row=0, column=0, padx=(0, 4))
        self.mode_var = tk.StringVar(value=self._init_mode)
        ttk.Combobox(top, textvariable=self.mode_var, width=10, state="readonly",
                     values=("人人对战", "人机对战", "机机对战"))\
            .grid(row=0, column=1, padx=(0, 10))

        ttk.Label(top, text="棋盘 N").grid(row=0, column=2, padx=(0, 4))
        self.board_var = tk.IntVar(value=self._init_board)
        ttk.Spinbox(top, from_=5, to=25, width=4, textvariable=self.board_var)\
            .grid(row=0, column=3, padx=(0, 10))

        ttk.Label(top, text="连珠 K").grid(row=0, column=4, padx=(0, 4))
        self.win_var = tk.IntVar(value=self._init_win)
        ttk.Spinbox(top, from_=3, to=25, width=4, textvariable=self.win_var)\
            .grid(row=0, column=5, padx=(0, 10))

        ttk.Label(top, text="AI 时限(秒)").grid(row=0, column=6, padx=(0, 4))
        self.time_var = tk.DoubleVar(value=self._init_time)
        ttk.Spinbox(top, from_=0.1, to=60.0, increment=0.5, width=6,
                    textvariable=self.time_var).grid(row=0, column=7, padx=(0, 10))

        ttk.Label(top, text="玩家执子").grid(row=0, column=8, padx=(0, 4))
        self.human_color_var = tk.StringVar(value=self._init_human)
        ttk.Combobox(top, textvariable=self.human_color_var, width=10,
                     state="readonly", values=("黑棋(先手)", "白棋(后手)"))\
            .grid(row=0, column=9, padx=(0, 10))

        ttk.Button(top, text="开始新对局", command=self.on_new_game)\
            .grid(row=0, column=10, padx=(0, 6))
        ttk.Button(top, text="选择 AI 文件…", command=self.on_pick_ai)\
            .grid(row=0, column=11)

        self.ai_label = ttk.Label(top, text=f"AI: {self.ai_path.name}")
        self.ai_label.grid(row=1, column=0, columnspan=12, sticky="w", pady=(6, 0))

        self.canvas = tk.Canvas(self.root, background="#e8b96a",
                                highlightthickness=0)
        self.canvas.grid(row=1, column=0, padx=8, pady=6)
        self.canvas.bind("<Button-1>", self.on_click)

        bottom = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        bottom.grid(row=2, column=0, sticky="ew")
        self.status_var = tk.StringVar(value="准备开始")
        ttk.Label(bottom, textvariable=self.status_var,
                  font=("Microsoft YaHei", 11)).grid(row=0, column=0, sticky="w")
        self.info_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.info_var, foreground="#555")\
            .grid(row=1, column=0, sticky="w")

    # ------------------------------------------------------------ 对局管理
    def on_new_game(self):
        self.new_game(self.board_var.get(), self.win_var.get(), self.mode_var.get())

    def on_pick_ai(self):
        path = filedialog.askopenfilename(
            title="选择符合统一协议的 AI 文件",
            initialdir=str(self.ai_path.parent),
            filetypes=[("Python 文件", "*.py"), ("所有文件", "*.*")])
        if path:
            self.ai_path = Path(path)
            self.ai_label.config(text=f"AI: {self.ai_path.name}")

    @staticmethod
    def mode_key(mode_text):
        return MODE_KEY.get(mode_text, "pvp")

    def new_game(self, board_size, win_length, mode):
        board_size = int(board_size)
        win_length = int(win_length)
        if not 3 <= board_size <= 25:
            messagebox.showerror("参数错误", "棋盘边长 N 需在 3~25 之间")
            return
        if not 3 <= win_length <= board_size:
            messagebox.showerror("参数错误", "需满足 3 <= K <= N")
            return
        try:
            self.game = GomokuGame(board_size, win_length)
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        mode_key = self.mode_key(mode)
        self.mode = mode_key
        self.mode_var.set(MODE_LABEL.get(mode_key, MODE_LABEL["pvp"]))
        self.thinking = False
        self.ai_queue = queue.Queue()
        human_color = BLACK if self.human_color_var.get().startswith("黑") else WHITE

        try:
            ai_class, ai_name = load_ai_class(self.ai_path)
        except Exception as exc:                                  # noqa: BLE001
            messagebox.showerror("AI 加载失败", f"{self.ai_path}\n{exc}")
            return

        if mode_key == "pvp":
            black = HumanPlayer("黑方玩家", BLACK)
            white = HumanPlayer("白方玩家", WHITE)
        elif mode_key == "pve":
            human = HumanPlayer("玩家", human_color)
            ai = AIPlayer(f"{ai_name}(AI)", 3 - human_color, ai_class, self.ai_path)
            black, white = (human, ai) if human_color == BLACK else (ai, human)
        else:
            other = default_ai_path()
            class2, name2 = load_ai_class(other)
            black = AIPlayer(f"{ai_name}(黑)", BLACK, ai_class, self.ai_path)
            white = AIPlayer(f"{name2}(白)", WHITE, class2, other)

        self.players = {BLACK: black, WHITE: white}
        for player in (black, white):
            if isinstance(player, AIPlayer):
                player.new_game(board_size, win_length)

        self.ai_label.config(text=f"AI: {self.ai_path.name}")
        self.info_var.set("")
        self.redraw()
        self.update_status(f"新对局：{board_size}x{board_size}，K={win_length}，"
                           f"{black.name} 先手")
        self._schedule(self.ai_delay, self.maybe_ai_move)

    # ------------------------------------------------------------ 绘制
    def _geometry(self):
        n = self.game.board_size
        return n, MARGIN * 2 + CELL * (n - 1)

    def redraw(self):
        n, size = self._geometry()
        self.canvas.config(width=size, height=size)
        self.canvas.delete("all")
        span = MARGIN + (n - 1) * CELL
        for i in range(n):
            pos = MARGIN + i * CELL
            self.canvas.create_line(MARGIN, pos, span, pos, fill="#5a3a12")
            self.canvas.create_line(pos, MARGIN, pos, span, fill="#5a3a12")
        stars = {5: [(2, 2)], 7: [(3, 3)], 9: [(4, 4)],
                 13: [(3, 3), (3, 9), (9, 3), (9, 9), (6, 6)],
                 15: [(3, 3), (3, 11), (11, 3), (11, 11), (7, 7)]}
        for r, c in stars.get(n, []):
            x, y = MARGIN + c * CELL, MARGIN + r * CELL
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                                    fill="#3b2708", outline="")
        for i in range(n):
            pos = MARGIN + i * CELL
            self.canvas.create_text(pos, MARGIN - 18, text=str(i),
                                    fill="#3b2708", font=("Consolas", 9))
            self.canvas.create_text(MARGIN - 18, pos, text=str(i),
                                    fill="#3b2708", font=("Consolas", 9))
        for r in range(n):
            for c in range(n):
                value = self.game.board[r][c]
                if value:
                    self._draw_stone(r, c, value)
        if self.game.last_move:
            r, c = self.game.last_move
            x, y = MARGIN + c * CELL, MARGIN + r * CELL
            self.canvas.create_rectangle(x - 4, y - 4, x + 4, y + 4,
                                         outline="#d21f1f", width=2)

    def _draw_stone(self, r, c, value):
        x, y = MARGIN + c * CELL, MARGIN + r * CELL
        if value == BLACK:
            fill, outline = "#111111", "#000000"
        else:
            fill, outline = "#fbfbfb", "#8a8a8a"
        self.canvas.create_oval(x - STONE_R, y - STONE_R, x + STONE_R, y + STONE_R,
                                fill=fill, outline=outline, width=1)

    def update_status(self, text):
        self.status_var.set(text)

    # ------------------------------------------------------------ 交互
    def on_click(self, event):
        if self.game is None or self.game.is_over or self.thinking:
            return
        player = self.players[self.game.current_player]
        if player.is_ai:
            return
        col = int(round((event.x - MARGIN) / CELL))
        row = int(round((event.y - MARGIN) / CELL))
        if not self.game.in_bounds(row, col):
            return
        self.try_place(row, col)

    def try_place(self, row, col):
        player = self.players[self.game.current_player]
        if not self.game.place(row, col):
            return False
        self.redraw()
        self.info_var.set(f"最近一手：({row}, {col})")
        if self.game.winner:
            self.update_status(f"对局结束：{self.game.result_text()}"
                               f"（共 {self.game.move_count} 手）")
            return True
        if self.game.is_full():
            self.update_status("对局结束：和棋（棋盘下满）")
            return True
        side = "黑" if self.game.current_player == BLACK else "白"
        self.update_status(f"{player.name} 落子 ({row}, {col})，轮到{side}方")
        self._schedule(self.ai_delay, self.maybe_ai_move)
        return True

    # ------------------------------------------------------------ AI 线程
    def maybe_ai_move(self):
        if self._closing or self.game is None or self.game.is_over or self.thinking:
            return
        player = self.players[self.game.current_player]
        if not player.is_ai:
            self.update_status(f"轮到你落子（{player.name}）")
            return
        self.thinking = True
        self.update_status(f"{player.name} 思考中…")
        board = self.game.board_copy()
        last = self.game.last_move
        limit = float(self.time_var.get())

        def worker():
            start = time.perf_counter()
            try:
                move = player.compute_move(board, last, limit)
                error = None
            except Exception as exc:                              # noqa: BLE001
                move, error = None, repr(exc)
            self.ai_queue.put((move, error, time.perf_counter() - start))

        threading.Thread(target=worker, daemon=True).start()
        self._schedule(30, self.poll_ai)

    def poll_ai(self):
        if self._closing:
            return
        try:
            move, error, elapsed = self.ai_queue.get_nowait()
        except queue.Empty:
            self._schedule(30, self.poll_ai)
            return
        self.thinking = False
        player = self.players[self.game.current_player]
        if error is not None:
            messagebox.showerror("AI 异常", f"{player.name} 抛出异常：{error}")
            self.update_status(f"{player.name} 异常，判负")
            self.game.winner = 3 - player.color
            return
        if move is None or not isinstance(move, (list, tuple)) or len(move) != 2:
            messagebox.showerror("AI 非法着法", f"{player.name} 返回：{move!r}")
            self.game.winner = 3 - player.color
            return
        row, col = int(move[0]), int(move[1])
        if not self.game.is_legal(row, col):
            messagebox.showerror("AI 非法着法",
                                 f"{player.name} 返回非法坐标：{(row, col)}")
            self.game.winner = 3 - player.color
            return
        depth = int(getattr(player, "last_depth", 0))
        self.info_var.set(f"{player.name} 用时 {elapsed:.2f}s"
                          + (f"，搜索深度 {depth}" if depth else ""))
        self.try_place(row, col)


def run_gui(args=None):
    root = tk.Tk()
    root.resizable(False, False)
    try:
        root.call("tk", "scaling", 1.2)
    except tk.TclError:
        pass
    GomokuApp(root, args)          # 构造时即按参数开好第一局
    root.mainloop()


if __name__ == "__main__":
    run_gui()

