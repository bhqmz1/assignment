#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main.py — 广义五子棋游戏主程序（统一入口）

默认启动图形界面；没有图形环境或显式指定 ``--cli`` 时使用命令行界面。

示例::

    python main.py                                  # GUI，人人对战
    python main.py --mode pve --board 15 --win 5    # GUI，人机对战
    python main.py --mode eve --time 1.0            # GUI，机机对战（两个 AI 文件）
    python main.py --cli --mode eve --board 9 --win 4 --time 0.5

三种模式与 N/K 配置都可以在界面或命令行中设置，判定逻辑统一来自
``gomoku_game.GomokuGame``，与 ``gomoku_ai.py`` 的实现完全解耦。
"""

from __future__ import annotations

import sys

from gomoku_game import build_parser


def main(argv=None):
    parser = build_parser()
    parser.add_argument("--cli", action="store_true", help="强制使用命令行界面")
    parser.add_argument("--gui", action="store_true", help="强制使用图形界面")
    args = parser.parse_args(argv)

    use_gui = args.gui
    if not args.cli and not args.gui:
        try:
            import tkinter  # noqa: F401
            use_gui = True
        except Exception:                                    # noqa: BLE001
            use_gui = False

    if use_gui:
        try:
            from gui import run_gui
        except Exception as exc:                             # noqa: BLE001
            print(f"图形界面不可用（{exc}），改用命令行界面。")
            use_gui = False

    if use_gui:
        try:
            run_gui(args)
            return 0
        except Exception as exc:                             # noqa: BLE001
            print(f"图形界面启动失败（{exc}），改用命令行界面。")

    from main_cli import main as cli_main
    # 去掉本入口专用的 --cli/--gui，其余参数原样交给命令行界面
    raw = sys.argv[1:] if argv is None else list(argv)
    return cli_main([a for a in raw if a not in ("--cli", "--gui")])


if __name__ == "__main__":
    sys.exit(main())
