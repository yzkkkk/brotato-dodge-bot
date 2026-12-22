from __future__ import annotations

import os
import time
from pathlib import Path

import cv2

from .capture import ScreenCapture
from .config import BotConfig
from .controller import (
    HotkeyPoller,
    WASDController,
    is_window_elevation_blocked,
    read_manual_wasd,
)
from .hud_reader import CharacterIdentifier, get_character_profile
from .steering import ContextSteeringAI
from .vision import BrotatoVision
from .visualizer import render_debug_overlay, render_standby_frame


class BrotatoDodgeApp:
    """Main real-time loop: capture -> vision -> steering -> WASD control."""

    def __init__(
        self,
        cfg: BotConfig,
        *,
        debug: bool = False,
        dry_run: bool = False,
        start_active: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.debug = debug
        self.dry_run = dry_run

        self.capturer = ScreenCapture(cfg.window)
        self.vision, self.vision_backend_label = self._create_vision(cfg)
        self.char_identifier = CharacterIdentifier()
        self.ai = ContextSteeringAI(cfg.steering)
        self.controller = WASDController(cfg.control, dry_run=dry_run)
        self.hotkeys = HotkeyPoller(cfg.hotkeys)

        self.active = bool(cfg.control.enabled_on_start) if start_active is None else bool(start_active)
        self._debug_window = "Brotato Dodge Bot - Live Debug"
        self._last_move: tuple[float, float] = (0.0, 0.0)
        self._last_char_scan_ts: float = 0.0

    @staticmethod
    def _create_vision(cfg: BotConfig) -> tuple[BrotatoVision, str]:
        backend = (cfg.vision.backend or "auto").lower()
        root = Path(__file__).resolve().parents[2]
        # Prefer fast, high-precision 9-class YOLO11s @ 800px (~13ms / 75+ FPS on RTX 5070)
        candidates = [
            Path(cfg.vision.yolo_model_path),
            Path("models/brotato_yolo11s.pt"),
            Path("models/brotato_yolo11m.pt"),
        ]
        model_path: Path | None = None
        for cand in candidates:
            p = cand if cand.is_absolute() else (root / cand)
            if p.exists():
                model_path = p
                break

        if backend in ("auto", "yolo") and model_path is not None:
            try:
                from .yolo_vision import YOLOBrotatoVision

                yv = YOLOBrotatoVision(
                    cfg,
                    model_path,
                    conf=float(cfg.vision.yolo_conf),
                    imgsz=int(cfg.vision.yolo_imgsz),
                )
                dev = "GPU CUDA" if yv.device != "cpu" else "CPU"
                tag = "YOLO11m" if "11m" in model_path.stem.lower() else "YOLO11s"
                return yv, f"{tag} 神经网络 ({dev})"
            except Exception as exc:
                print(f"[警告] 加载 YOLO 视觉模型失败，自动回退 OpenCV 模式: {exc}")
        return BrotatoVision(cfg), "OpenCV HSV"

    def run(self) -> None:
        hk = self.cfg.hotkeys
        print("=" * 62)
        print(" 土豆兄弟自动走位助手 (Brotato Dodge Bot)")
        print("=" * 62)
        print(f" 视觉引擎  : {self.vision_backend_label}")
        print(f" 模式      : {self.cfg.steering.mode} ({'干跑模式，不按键' if self.dry_run else '真实按键模式'})")
        print(f" 初始状态  : {'已开启（切入游戏窗口立即接管）' if self.active else '已暂停（按 F8 开启）'}")
        print(f" 启停热键  : {hk.toggle_bot}  (波次中开启，进商店可随时暂停)")
        print(f" 切换策略  : {hk.toggle_mode}  (balanced 平衡模式 <-> survival 极限生存)")
        print(f" 调试画面  : {hk.toggle_debug}  (开关实时识别可视化窗口)")
        print(f" 安全退出  : {hk.quit}  (或 Ctrl+C)")
        print("-" * 62)
        print("[等待] 正在寻找游戏窗口 (Brotato / 土豆兄弟)...")

        frame_budget = 1.0 / max(self.cfg.window.target_fps, 1)
        ema_fps = float(self.cfg.window.target_fps)
        last_loop_ts = time.perf_counter()
        last_warn_ts = 0.0
        window_found_logged = False
        last_controlling: bool | None = None
        last_in_combat: bool | None = None
        combat_streak = 0
        stop_file_env = os.environ.get("BROTATO_STOP_FILE", "").strip()
        stop_file = Path(stop_file_env) if stop_file_env else None
        cmd_file_env = os.environ.get("BROTATO_CMD_FILE", "").strip()
        cmd_file = Path(cmd_file_env) if cmd_file_env else None

        try:
            while True:
                if stop_file is not None and stop_file.exists():
                    print("\n[退出] 收到桌面控制台停止指令，正在松开所有按键...")
                    break
                loop_start = time.perf_counter()
                dt = max(loop_start - last_loop_ts, 1e-3)
                last_loop_ts = loop_start
                ema_fps = ema_fps * 0.9 + (1.0 / dt) * 0.1

                # 1. Poll global hotkeys + optional desktop launcher IPC command
                actions = self.hotkeys.poll()
                if cmd_file is not None and cmd_file.exists():
                    try:
                        raw_cmd = cmd_file.read_text(encoding="utf-8").strip()
                        cmd_file.unlink(missing_ok=True)
                        for tok in raw_cmd.splitlines():
                            tok = tok.strip()
                            if tok and tok not in actions:
                                actions.append(tok)
                    except Exception:
                        pass

                if "quit" in actions:
                    print("\n[退出] 检测到退出热键，正在松开所有按键...")
                    break
                if "toggle_bot" in actions:
                    self.active = not self.active
                    last_controlling = None
                    if not self.active:
                        self.controller.release_all()
                        self._last_move = (0.0, 0.0)
                    else:
                        self.vision.reset()
                        self.ai.reset()
                    print(f"[状态] 自动走位已 {'开启 (ACTIVE)' if self.active else '暂停 (PAUSED)'}")
                if "toggle_mode" in actions:
                    self.cfg.steering.mode = (
                        "survival" if self.cfg.steering.mode == "balanced" else "balanced"
                    )
                    print(f"[策略] 当前模式切换为: {self.cfg.steering.mode}")
                if "toggle_debug" in actions:
                    self.debug = not self.debug
                    if not self.debug:
                        cv2.destroyAllWindows()
                    print(f"[视图] 调试窗口已 {'开启' if self.debug else '关闭'}")

                # 2. Locate game window & suspend capture completely if user is in another app (e.g. Douyin)
                win = self.capturer.current_window if self.capturer.is_window_alive() else None
                if win is None:
                    win = self.capturer.refresh_window()
                if win is None:
                    self.controller.release_all()
                    self._last_move = (0.0, 0.0)
                    window_found_logged = False
                    last_controlling = None
                    last_in_combat = None
                    combat_streak = 0
                    if loop_start - last_warn_ts > 3.0:
                        print("[等待] 未找到土豆兄弟窗口，请先启动游戏（窗口化或无边框全屏）...")
                        last_warn_ts = loop_start
                    if self.debug:
                        standby = render_standby_frame(
                            active=self.active,
                            mode=self.cfg.steering.mode,
                            message="Waiting for Brotato game window...",
                        )
                        cv2.imshow(self._debug_window, standby)
                        if (cv2.waitKey(1) & 0xFF) == 27:
                            self.debug = False
                            cv2.destroyAllWindows()
                    time.sleep(0.15)
                    continue

                focused = (not self.cfg.window.require_focus) or self.capturer.is_game_focused()
                if self.cfg.window.require_focus and not focused:
                    self.controller.release_all()
                    self._last_move = (0.0, 0.0)
                    self.vision.reset()
                    combat_streak = 0
                    last_in_combat = None
                    if last_controlling is not False:
                        if self.active:
                            print("[待机] 游戏窗口未在前台，已暂停识别与按键（切回《土豆兄弟》自动恢复）")
                        last_controlling = False
                    if self.debug:
                        standby = render_standby_frame(
                            active=self.active,
                            mode=self.cfg.steering.mode,
                        )
                        cv2.imshow(self._debug_window, standby)
                        if (cv2.waitKey(1) & 0xFF) == 27:
                            self.debug = False
                            cv2.destroyAllWindows()
                    time.sleep(0.10)
                    continue

                grabbed = self.capturer.grab()
                if grabbed is None:
                    self.controller.release_all()
                    self._last_move = (0.0, 0.0)
                    window_found_logged = False
                    last_controlling = None
                    last_in_combat = None
                    combat_streak = 0
                    time.sleep(0.15)
                    continue

                frame, win = grabbed
                if not window_found_logged:
                    hint = "请点击游戏画面即可自动接管走位" if self.active else f"按 {hk.toggle_bot} 开启自动走位"
                    print(
                        f"[就绪] 已锁定窗口: '{win.title}' ({win.width}x{win.height})，{hint}"
                    )
                    if not self.dry_run and is_window_elevation_blocked(win.hwnd):
                        print(
                            "[警告] 检测到《土豆兄弟》以管理员权限运行，Windows 会拦截普通权限按键！"
                            "请右键桌面快捷方式选择「以管理员身份运行」。"
                        )
                    window_found_logged = True

                # 3. Perception & Context Steering (only runs while Brotato is actually in foreground)
                move_hint = self._last_move if (self.active and focused) else read_manual_wasd()
                state = self.vision.analyze(frame, dt=dt, move_hint=move_hint)

                if state.in_combat:
                    combat_streak += 1
                else:
                    combat_streak = 0
                    # On Pause / Shop / Character screens, automatically scan the '道具' inventory for character icon!
                    if (loop_start - self._last_char_scan_ts) >= 0.65:
                        self._last_char_scan_ts = loop_start
                        hit = self.char_identifier.identify(frame)
                        if hit is not None:
                            prof, corr = hit
                            if prof.char_id != self.vision.character_id:
                                self.vision.character_id = prof.char_id
                                state.character_id = prof.char_id
                                print(
                                    f"[角色] 已从物品栏识别角色: {prof.zh_name} ({prof.char_id}, 置信度 {corr:.2f}) "
                                    f"-> 策略配置: {prof.style}"
                                )

                in_combat_ready = state.in_combat and combat_streak >= 3
                if state.in_combat != last_in_combat:
                    if not state.in_combat:
                        self.controller.release_all()
                        self._last_move = (0.0, 0.0)
                        print("[自动暂停] 检测到菜单/暂停/商店界面，已自动释放按键")
                    elif last_in_combat is False:
                        self.ai.reset()
                        print("[自动恢复] 检测到进入战斗波次，自动走位已恢复！")
                    last_in_combat = state.in_combat

                decision = self.ai.decide(state)

                # 4. Focus-guarded + Combat-guarded WASD actuation
                controlling = self.active and focused and in_combat_ready
                if controlling != last_controlling:
                    if controlling:
                        print("[控制] 游戏窗口已聚焦，自动走位接管中！")
                    elif self.active and not focused:
                        print("[待机] 游戏窗口未在前台（请点击《土豆兄弟》窗口以激活走位）")
                    last_controlling = controlling

                if controlling:
                    # Bypass hold debounce immediately in emergency danger (incoming bullet/panic enemy)
                    urgent = decision.current_danger >= 5.0
                    self.controller.set_keys(decision.keys, force=urgent)
                    self._last_move = (decision.dx, decision.dy)
                else:
                    self.controller.release_all()
                    self._last_move = (0.0, 0.0)

                # 5. Optional real-time visual debug window
                if self.debug:
                    vis = render_debug_overlay(
                        frame,
                        state,
                        decision,
                        active=self.active,
                        mode=self.cfg.steering.mode,
                        fps=ema_fps,
                        focused=focused,
                    )
                    cv2.imshow(self._debug_window, vis)
                    k = cv2.waitKey(1) & 0xFF
                    if k == 27:  # ESC closes debug window without killing bot
                        self.debug = False
                        cv2.destroyAllWindows()

                # 6. Pace loop to target FPS
                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_budget - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n[退出] 收到 Ctrl+C，正在清理...")
        finally:
            self.controller.release_all()
            self.capturer.close()
            cv2.destroyAllWindows()
            print("[完成] 所有按键已释放，程序安全退出。")
