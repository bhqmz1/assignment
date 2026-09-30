#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main_cli.py — 广义五子棋命令行界面

三种模式：

    python main_cli.py --mode pvp --board 15 --win 5
    python main_cli.py --mode pve --board 15 --win 5 --ai gomoku_ai.py
    python main_cli.py --mode eve --board 15 --win 5 --ai1 gomoku_ai.py --ai2 random_ai.py

人类玩家输入 ``行 列``（从 0 开始），例如 ``7 7``；输入 ``q`` 退出。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from gomoku_game import (BLACK, WHITE, AIPlayer, GomokuGame, HumanPlayer,
                         IllegalMove, build_parser, default_ai_path,
                         load_ai_class)


def make_players(args):
    """按命令行参数构造两个玩家（黑、白）。"""
    if args.mode == "pvp":
        return (HumanPlayer("玩家1", BLACK), HumanPlayer("玩家2", WHITE))

    if args.mode == "pve":
        ai_path = Path(args.ai) if args.ai else default_ai_path()
        ai_class, ai_name = load_ai_class(ai_path)
        human_color = BLACK if args.human_color == "black" else WHITE
        human = HumanPlayer("玩家", human_color)
        ai = AIPlayer(f"{ai_name}(AI)", 3 - human_color, ai_class, ai_path)
        return (human, ai) if human_color == BLACK else (ai, human)

    # 机机模式
    path1 = Path(args.ai1) if args.ai1 else default_ai_path()
    path2 = Path(args.ai2) if args.ai2 else default_ai_path()
    class1, name1 = load_ai_class(path1)
    class2, name2 = load_ai_class(path2)
    return (AIPlayer(f"{name1}", BLACK, class1, path1),
            AIPlayer(f"{name2}", WHITE, class2, path2))


def run_game(game: GomokuGame, black, white, time_limit: float,
             verbose: bool = True, max_moves: int = 10000):
    """进行一整局；返回 (胜者, 说明文本)。"""
    for player in (black, white):
        if isinstance(player, AIPlayer):
            player.new_game(game.board_size, game.win_length)

    while not game.is_over and game.move_count < max_moves:
        player = black if game.current_player == BLACK else white
        start = time.perf_counter()
        try:
            move = player.choose_move(game, time_limit)
        except IllegalMove as exc:
            loser = player.color
            game.winner = 3 - loser
            if verbose:
                print(f"!! {exc} -> {game.result_text()}")
            return game.winner, str(exc)
        except (EOFError, KeyboardInterrupt):
            if verbose:
                print("已退出对局。")
            return None, "quit"
        except Exception as exc:                       # AI 抛出异常 -> 判负
            game.winner = 3 - player.color
            if verbose:
                print(f"!! {player.name} 抛出异常 {exc!r} -> {game.result_text()}")
            return game.winner, f"exception: {exc!r}"
        elapsed = time.perf_counter() - start

        if move is None:                       # 人类玩家主动退出
            if verbose:
                print("已退出对局。")
            return None, "quit"
        row, col = move
        if not game.place(row, col):
            game.winner = 3 - player.color
            if verbose:
                print(f"!! {player.name} 非法落子 {(row, col)} -> 判负")
            return game.winner, "illegal move"

        if verbose:
            tag = "AI" if player.is_ai else "人"
            extra = ""
            if isinstance(player, AIPlayer):
                extra = f"，深度 {player.last_depth}"
            print(f"[{game.move_count:>3}] {player.name}({tag}) -> "
                  f"({row}, {col})  {elapsed:.2f}s{extra}")
            print(game.render())

        if game.winner == BLACK or game.winner == WHITE:
            break

    if game.winner == 0 and game.move_count >= max_moves:
        return None, "move limit"
    return game.winner or 0, game.result_text()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        game = GomokuGame(args.board, args.win)
    except ValueError as exc:
        print(f"参数错误: {exc}")
        return 2

    print(f"广义五子棋 CLI | 棋盘 {args.board}x{args.board} | 连珠 {args.win} | "
          f"模式 {args.mode}")
    black, white = make_players(args)
    print(f"黑棋: {black.name}   白棋: {white.name}")
    print(game.render())
    winner, reason = run_game(game, black, white, args.time)
    print(game.render())
    print(f"结果: {game.result_text()}（{reason}），共 {game.move_count} 手")
    return 0


if __name__ == "__main__":
    sys.exit(main())
