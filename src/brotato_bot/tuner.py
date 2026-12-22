from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .capture import ScreenCapture
from .config import BotConfig, save_vision_config


TARGETS = [
    ("enemy", "enemy_lower", "enemy_upper", "紫色怪物 (Enemies)"),
    ("material", "material_lower", "material_upper", "绿色材料 (Materials)"),
    ("crate", "crate_lower", "crate_upper", "金色宝箱 (Crates)"),
    ("red1", "red_lower_1", "red_upper_1", "红弹/红叉 低色相 (Red 0-15)"),
    ("red2", "red_lower_2", "red_upper_2", "红弹/红叉 高色相 (Red 165-179)"),
]


def run_hsv_tuner(cfg: BotConfig, config_path: Path, image_path: str | None = None) -> None:
    """Interactive OpenCV HSV threshold tuner for adapting to any monitor/skin."""
    static_frame: np.ndarray | None = None
    capturer: ScreenCapture | None = None

    if image_path:
        static_frame = cv2.imread(image_path)
        if static_frame is None:
            raise FileNotFoundError(f"无法读取截图文件: {image_path}")
        if static_frame.shape[1] > 1100:
            scale = 960.0 / static_frame.shape[1]
            static_frame = cv2.resize(static_frame, (0, 0), fx=scale, fy=scale)
    else:
        capturer = ScreenCapture(cfg.window)
        if capturer.refresh_window() is None:
            print("[校准工具] 未检测到土豆兄弟窗口，请先打开游戏或用 --tuner-image 指定一张游戏截图。")
            capturer.close()
            return

    win = "Brotato HSV Tuner  [1-5]切换类别  [S]保存到config.yaml  [Q]退出"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    target_idx = 0

    def _nothing(_val: int) -> None:
        pass

    for name, max_val in (("H_min", 179), ("H_max", 179), ("S_min", 255), ("S_max", 255), ("V_min", 255), ("V_max", 255)):
        cv2.createTrackbar(name, win, 0, max_val, _nothing)

    def _load_trackbars(idx: int) -> None:
        _, lo_attr, hi_attr, label = TARGETS[idx]
        lo = getattr(cfg.vision, lo_attr)
        hi = getattr(cfg.vision, hi_attr)
        cv2.setTrackbarPos("H_min", win, int(lo[0]))
        cv2.setTrackbarPos("S_min", win, int(lo[1]))
        cv2.setTrackbarPos("V_min", win, int(lo[2]))
        cv2.setTrackbarPos("H_max", win, int(hi[0]))
        cv2.setTrackbarPos("S_max", win, int(hi[1]))
        cv2.setTrackbarPos("V_max", win, int(hi[2]))
        print(f"[校准工具] 当前类别: {label}")

    _load_trackbars(target_idx)

    try:
        while True:
            if static_frame is not None:
                frame = static_frame.copy()
            else:
                assert capturer is not None
                grabbed = capturer.grab()
                if grabbed is None:
                    cv2.waitKey(100)
                    continue
                frame, _ = grabbed

            lo_vals = [
                cv2.getTrackbarPos("H_min", win),
                cv2.getTrackbarPos("S_min", win),
                cv2.getTrackbarPos("V_min", win),
            ]
            hi_vals = [
                cv2.getTrackbarPos("H_max", win),
                cv2.getTrackbarPos("S_max", win),
                cv2.getTrackbarPos("V_max", win),
            ]

            _, lo_attr, hi_attr, label = TARGETS[target_idx]
            setattr(cfg.vision, lo_attr, lo_vals)
            setattr(cfg.vision, hi_attr, hi_vals)

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array(lo_vals, dtype=np.uint8), np.array(hi_vals, dtype=np.uint8))
            highlighted = cv2.bitwise_and(frame, frame, mask=mask)

            # Side-by-side original + mask preview
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            preview = np.hstack([cv2.addWeighted(frame, 0.45, highlighted, 0.85, 0), mask_bgr])
            cv2.putText(
                preview,
                f"Target [{target_idx + 1}/5]: {TARGETS[target_idx][0]}  LO={lo_vals}  HI={hi_vals}  |  [S]Save [Q]Quit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, preview)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")):
                save_vision_config(config_path, cfg.vision)
                print(f"[校准工具] 已保存当前 HSV 参数到 {config_path}")
            if ord("1") <= key <= ord("5"):
                target_idx = key - ord("1")
                _load_trackbars(target_idx)
    finally:
        cv2.destroyAllWindows()
        if capturer is not None:
            capturer.close()
