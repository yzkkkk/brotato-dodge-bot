from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from brotato_bot.app import BrotatoDodgeApp
from brotato_bot.config import load_config
from brotato_bot.simulator import run_demo
from brotato_bot.tuner import run_hsv_tuner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="土豆兄弟自动走位助手 (Brotato Auto-Dodge Bot)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="配置文件路径 (默认: config.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=["balanced", "survival"],
        default=None,
        help="覆盖配置中的走位策略：balanced(平衡捡材料) 或 survival(纯生存躲避)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="启动时打开实时视觉调试窗口（显示识别框、弹幕预测线与8方向走位雷达）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="干跑模式：运行完整截屏、识别与决策，但不实际发送键盘按键",
    )
    parser.add_argument(
        "--start-active",
        action="store_true",
        help="启动后默认开启自动走位（切入游戏窗口立即接管，无需先按 F8）",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="无需启动游戏，运行内置模拟竞技场演示完整视觉+走位效果",
    )
    parser.add_argument(
        "--demo-seconds",
        type=float,
        default=0.0,
        help="配合 --demo 使用，指定运行秒数（0 表示手动按 Q 退出）",
    )
    parser.add_argument(
        "--tuner",
        action="store_true",
        help="打开交互式 HSV 颜色校准工具，用于适配不同显示器或画质设置",
    )
    parser.add_argument(
        "--tuner-image",
        type=str,
        default=None,
        help="配合 --tuner 使用，加载本地游戏截图进行离线颜色校准",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.mode is not None:
        cfg.steering.mode = args.mode

    if args.demo:
        stats = run_demo(cfg, seconds=args.demo_seconds, headless=False)
        print(f"[模拟演示结束] {stats}")
        return

    if args.tuner:
        run_hsv_tuner(cfg, args.config, image_path=args.tuner_image)
        return

    app = BrotatoDodgeApp(
        cfg,
        debug=args.debug,
        dry_run=args.dry_run,
        start_active=True if args.start_active else None,
    )
    app.run()


if __name__ == "__main__":
    main()
