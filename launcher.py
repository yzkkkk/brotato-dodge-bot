from __future__ import annotations

import ctypes
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
from PIL import Image

ROOT = Path(__file__).resolve().parent
ICON_PATH = ROOT / "assets" / "potato_bot.ico"
CONFIG_PATH = ROOT / "config.yaml"
RUN_SCRIPT = ROOT / "run.py"

# Safety WASD scancodes for guaranteed key release on forced stop
_SCANCODES = (0x11, 0x1E, 0x1F, 0x20)  # W, A, S, D

# Refined obsidian gaming palette
BG_APP = "#0B0E14"
BG_CARD = "#131823"
BG_ELEVATED = "#1B2232"
BG_LOG = "#080B10"
BORDER_SUBTLE = "#222B3E"
BORDER_STRONG = "#303D56"

TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

EMERALD = "#10B981"
EMERALD_HOVER = "#059669"
EMERALD_SOFT = "#0F2922"

CRIMSON = "#EF4444"
CRIMSON_HOVER = "#DC2626"
CRIMSON_SOFT = "#2B1419"

AMBER = "#F59E0B"
BLUE_ACCENT = "#38BDF8"


def _apply_windows_titlebar_style(window: ctk.CTk, hex_color: str = BG_APP) -> None:
    """Blend Windows 11 native titlebar color seamlessly with the dark app background."""
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        # DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        dark_mode = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 20, ctypes.byref(dark_mode), ctypes.sizeof(dark_mode)
        )
        # DWMWA_CAPTION_COLOR = 35 (COLORREF is 0x00BBGGRR)
        rgb = hex_color.lstrip("#")
        r, g, b = int(rgb[0:2], 16), int(rgb[2:4], 16), int(rgb[4:6], 16)
        colorref = ctypes.c_int((b << 16) | (g << 8) | r)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref)
        )
    except Exception:
        pass


def _safety_release_wasd() -> None:
    """Release W/A/S/D via Win32 SendInput as a failsafe after stopping a child process."""
    try:
        src_dir = ROOT / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from brotato_bot.controller import _send_scancode

        for sc in _SCANCODES:
            _send_scancode(sc, key_up=True)
    except Exception:
        pass


def _resolve_python_exe() -> str:
    """Prefer the project's .venv python.exe for running bot subprocesses."""
    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    current = Path(sys.executable)
    if current.name.lower() == "pythonw.exe":
        sibling = current.with_name("python.exe")
        if sibling.exists():
            return str(sibling)
    return str(current)


class DodgeLauncherApp(ctk.CTk):
    """Sleek modern desktop control panel for Brotato Auto-Dodge Bot."""

    STRATEGY_LABELS = {
        "平衡模式 · 躲避+捡材料": "balanced",
        "极限生存 · 纯躲避": "survival",
    }

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        # Avoid "Brotato" / "土豆兄弟" in window title so ScreenCapture never locks onto this panel.
        self.title("土豆走位控制台")
        self.geometry("490x710")
        self.minsize(460, 660)
        self.configure(fg_color=BG_APP)

        if ICON_PATH.exists():
            try:
                self.iconbitmap(str(ICON_PATH))
            except Exception:
                pass

        self.proc: subprocess.Popen[str] | None = None
        self.stop_file: Path | None = None
        self.cmd_file: Path | None = None
        self.current_task_name: str = ""
        self.bot_paused: bool = False
        self.log_queue: queue.Queue[str] = queue.Queue()

        self.strategy_var = ctk.StringVar(value="平衡模式 · 躲避+捡材料")
        self.debug_var = ctk.BooleanVar(value=True)
        self.dry_run_var = ctk.BooleanVar(value=False)

        self._hero_icon: ctk.CTkImage | None = self._load_hero_icon()
        self._build_ui()
        self._center_window(490, 710)
        self.after(10, lambda: _apply_windows_titlebar_style(self, BG_APP))
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_logs()

    def _load_hero_icon(self) -> ctk.CTkImage | None:
        if not ICON_PATH.exists():
            return None
        try:
            img = Image.open(ICON_PATH).convert("RGBA")
            return ctk.CTkImage(light_image=img, dark_image=img, size=(46, 46))
        except Exception:
            return None

    def _center_window(self, width: int, height: int) -> None:
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2 - 24)
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _build_ui(self) -> None:
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=20, pady=(10, 16))

        # 1. Header Row
        header = ctk.CTkFrame(container, fg_color="transparent")
        header.pack(fill="x", pady=(0, 14))

        if self._hero_icon is not None:
            icon_lbl = ctk.CTkLabel(header, text="", image=self._hero_icon)
            icon_lbl.pack(side="left", padx=(0, 12))

        title_block = ctk.CTkFrame(header, fg_color="transparent")
        title_block.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(
            title_block,
            text="土豆兄弟 · 自动走位",
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=19, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")

        has_11s = (ROOT / "models" / "brotato_yolo11s.pt").exists()
        has_11m = (ROOT / "models" / "brotato_yolo11m.pt").exists()
        has_yolo = has_11s or has_11m
        model_tag = "YOLO11s" if has_11s else "YOLO11m"
        subtitle_txt = (
            f"{model_tag} 9类神经视觉 · 血量与角色自适应 (GPU)"
            if has_yolo
            else "实时视觉预判  ·  Win32 硬件扫描码控制"
        )
        ctk.CTkLabel(
            title_block,
            text=subtitle_txt,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=11),
            text_color=EMERALD if has_yolo else TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w", pady=(1, 0))

        self.status_pill = ctk.CTkFrame(
            header,
            fg_color=BG_ELEVATED,
            corner_radius=999,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        self.status_pill.pack(side="right", anchor="center")

        self.status_dot = ctk.CTkLabel(
            self.status_pill,
            text="●",
            font=ctk.CTkFont(size=10),
            text_color=TEXT_MUTED,
        )
        self.status_dot.pack(side="left", padx=(10, 4), pady=4)

        self.status_text = ctk.CTkLabel(
            self.status_pill,
            text="待命中",
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
        )
        self.status_text.pack(side="left", padx=(0, 11), pady=4)

        # 2. Primary Action Card
        self.btn_main = ctk.CTkButton(
            container,
            text="▶   启动自动走位",
            height=48,
            corner_radius=13,
            fg_color=EMERALD,
            hover_color=EMERALD_HOVER,
            text_color="#041A12",
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=15, weight="bold"),
            command=self._toggle_live,
        )
        self.btn_main.pack(fill="x", pady=(0, 9))

        # Secondary Utility Row
        sub_actions = ctk.CTkFrame(container, fg_color="transparent")
        sub_actions.pack(fill="x", pady=(0, 12))
        sub_actions.grid_columnconfigure((0, 1, 2), weight=1, uniform="tools")

        self.btn_tuner = ctk.CTkButton(
            sub_actions,
            text="颜色校准",
            height=36,
            corner_radius=10,
            fg_color=BG_CARD,
            hover_color=BG_ELEVATED,
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=12),
            command=self._start_tuner,
        )
        self.btn_tuner.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        self.btn_config = ctk.CTkButton(
            sub_actions,
            text="编辑配置",
            height=36,
            corner_radius=10,
            fg_color=BG_CARD,
            hover_color=BG_ELEVATED,
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=12),
            command=self._open_config,
        )
        self.btn_config.grid(row=0, column=1, sticky="ew", padx=5)

        self.btn_folder = ctk.CTkButton(
            sub_actions,
            text="项目目录",
            height=36,
            corner_radius=10,
            fg_color=BG_CARD,
            hover_color=BG_ELEVATED,
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=12),
            command=self._open_folder,
        )
        self.btn_folder.grid(row=0, column=2, sticky="ew", padx=(5, 0))

        # 3. Settings Card (Strategy Segmented Switch + Modern Toggle Switches)
        settings_card = ctk.CTkFrame(
            container,
            fg_color=BG_CARD,
            corner_radius=14,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        settings_card.pack(fill="x", pady=(0, 12))

        settings_inner = ctk.CTkFrame(settings_card, fg_color="transparent")
        settings_inner.pack(fill="x", padx=16, pady=12)

        ctk.CTkLabel(
            settings_inner,
            text="走位策略",
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=12, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(anchor="w", pady=(0, 6))

        self.strategy_seg = ctk.CTkSegmentedButton(
            settings_inner,
            values=list(self.STRATEGY_LABELS.keys()),
            variable=self.strategy_var,
            height=34,
            corner_radius=10,
            fg_color=BG_APP,
            selected_color="#243049",
            selected_hover_color=BORDER_STRONG,
            unselected_color=BG_APP,
            unselected_hover_color="#141A26",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=12, weight="bold"),
        )
        self.strategy_seg.pack(fill="x", pady=(0, 12))

        # Divider
        ctk.CTkFrame(settings_inner, height=1, fg_color=BORDER_SUBTLE).pack(fill="x", pady=(0, 10))

        self.sw_debug = self._build_switch_row(
            settings_inner,
            title="实时视觉调试窗口",
            subtitle="叠加显示敌弹预判轨迹、怪物识别框与 8 方向走位雷达",
            variable=self.debug_var,
        )
        self.sw_debug.pack(fill="x", pady=(0, 8))

        self.sw_dry_run = self._build_switch_row(
            settings_inner,
            title="仅观察不发送按键",
            subtitle="干跑测试识别精度，不接管键盘 WASD 控制",
            variable=self.dry_run_var,
        )
        self.sw_dry_run.pack(fill="x")

        # 4. Hotkey Keycap Strip
        hk_card = ctk.CTkFrame(
            container,
            fg_color=BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        hk_card.pack(fill="x", pady=(0, 12))

        hk_grid = ctk.CTkFrame(hk_card, fg_color="transparent")
        hk_grid.pack(fill="x", padx=12, pady=8)
        hk_grid.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="hk")

        hotkeys = (
            ("F8", "启停走位", EMERALD),
            ("F7", "切换策略", BLUE_ACCENT),
            ("F6", "调试画面", AMBER),
            ("F10", "安全退出", CRIMSON),
        )
        for idx, (key_txt, desc, accent) in enumerate(hotkeys):
            cell = ctk.CTkFrame(hk_grid, fg_color="transparent")
            cell.grid(row=0, column=idx, sticky="ew")

            cap = ctk.CTkLabel(
                cell,
                text=key_txt,
                width=38,
                height=24,
                corner_radius=6,
                fg_color=BG_ELEVATED,
                text_color=accent,
                font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            )
            cap.pack(pady=(0, 4))

            ctk.CTkLabel(
                cell,
                text=desc,
                font=ctk.CTkFont(family="Microsoft YaHei UI", size=11),
                text_color=TEXT_SECONDARY,
            ).pack()

        # 5. Live Log Panel
        log_card = ctk.CTkFrame(
            container,
            fg_color=BG_CARD,
            corner_radius=14,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        log_card.pack(fill="both", expand=True)

        log_header = ctk.CTkFrame(log_card, fg_color="transparent")
        log_header.pack(fill="x", padx=14, pady=(10, 4))

        ctk.CTkLabel(
            log_header,
            text="运行日志",
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=11, weight="bold"),
            text_color=TEXT_MUTED,
        ).pack(side="left")

        ctk.CTkButton(
            log_header,
            text="清空",
            width=46,
            height=22,
            corner_radius=6,
            fg_color="transparent",
            hover_color=BG_ELEVATED,
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=11),
            command=self._clear_logs,
        ).pack(side="right")

        self.log_box = ctk.CTkTextbox(
            log_card,
            height=115,
            fg_color=BG_LOG,
            text_color="#CBD5E1",
            corner_radius=10,
            border_width=0,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=11),
            wrap="word",
            activate_scrollbars=True,
        )
        self.log_box.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        self.log_box.configure(state="disabled")

        self._append_log(
            "就绪：点击上方绿色按钮启动后，直接切回《土豆兄弟》窗口即可自动走位！\n"
            "• 进商店时按 F8（或点左上「暂停走位」）暂停，下一波再恢复即可。\n"
            "• 游戏请使用「无边框全屏」或「窗口化」模式。\n"
        )

    def _build_switch_row(
        self,
        parent: ctk.CTkFrame,
        *,
        title: str,
        subtitle: str,
        variable: ctk.BooleanVar,
    ) -> ctk.CTkFrame:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        left = ctk.CTkFrame(row, fg_color="transparent")
        left.pack(side="left", fill="x", expand=True, padx=(0, 12))

        ctk.CTkLabel(
            left,
            text=title,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=13),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")

        ctk.CTkLabel(
            left,
            text=subtitle,
            font=ctk.CTkFont(family="Microsoft YaHei UI", size=11),
            text_color=TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w")

        sw = ctk.CTkSwitch(
            row,
            text="",
            width=44,
            variable=variable,
            progress_color=EMERALD,
            button_color=TEXT_PRIMARY,
            button_hover_color="#FFFFFF",
            fg_color=BORDER_STRONG,
        )
        sw.pack(side="right", anchor="center")
        return row

    def _is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _set_running_state(self, running: bool, label: str = "") -> None:
        if running:
            self.bot_paused = False
            self.btn_main.configure(
                text=f"■   停止{label}",
                fg_color=CRIMSON,
                hover_color=CRIMSON_HOVER,
                text_color="#FFFFFF",
            )
            self.status_pill.configure(fg_color=EMERALD_SOFT, border_color=EMERALD)
            self.status_dot.configure(text_color=EMERALD)
            self.status_text.configure(text="等待切入游戏" if label != "颜色校准" else "校准中", text_color=EMERALD)
            if label != "颜色校准":
                self.btn_tuner.configure(
                    text="⏸ 暂停走位",
                    state="normal",
                    command=self._toggle_pause_running,
                )
            else:
                self.btn_tuner.configure(state="disabled")
            self.strategy_seg.configure(state="disabled")
        else:
            self.bot_paused = False
            self.btn_main.configure(
                text="▶   启动自动走位",
                fg_color=EMERALD,
                hover_color=EMERALD_HOVER,
                text_color="#041A12",
            )
            self.status_pill.configure(fg_color=BG_ELEVATED, border_color=BORDER_SUBTLE)
            self.status_dot.configure(text_color=TEXT_MUTED)
            self.status_text.configure(text="待命中", text_color=TEXT_SECONDARY)
            self.btn_tuner.configure(
                text="颜色校准",
                state="normal",
                command=self._start_tuner,
            )
            self.strategy_seg.configure(state="normal")

    def _toggle_pause_running(self) -> None:
        if not self._is_running() or self.cmd_file is None:
            return
        try:
            self.cmd_file.write_text("toggle_bot\n", encoding="utf-8")
        except Exception:
            pass

    def _toggle_live(self) -> None:
        if self._is_running():
            self._stop_current()
            return

        mode = self.STRATEGY_LABELS.get(self.strategy_var.get(), "balanced")
        args = ["--mode", mode, "--start-active"]
        if self.debug_var.get():
            args.append("--debug")
        if self.dry_run_var.get():
            args.append("--dry-run")
        tag = "观察模式" if self.dry_run_var.get() else "自动走位"
        self._spawn_bot(args, tag)

    def _start_tuner(self) -> None:
        if self._is_running():
            messagebox.showinfo("提示", "请先停止当前运行中的任务，再打开颜色校准工具。")
            return
        self._spawn_bot(["--tuner"], "颜色校准")

    def _spawn_bot(self, extra_args: list[str], task_name: str) -> None:
        python_exe = _resolve_python_exe()
        cmd = [python_exe, "-u", str(RUN_SCRIPT), *extra_args]

        run_token = f"{os.getpid()}_{id(cmd)}"
        stop_path = Path(tempfile.gettempdir()) / f"brotato_bot_stop_{run_token}.flag"
        cmd_path = Path(tempfile.gettempdir()) / f"brotato_bot_cmd_{run_token}.flag"
        for p in (stop_path, cmd_path):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        self.stop_file = stop_path
        self.cmd_file = cmd_path

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["BROTATO_STOP_FILE"] = str(stop_path)
        env["BROTATO_CMD_FILE"] = str(cmd_path)

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._append_log(f"\n>>> 启动 [{task_name}] ({' '.join(extra_args)})\n")

        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creation_flags,
            )
        except Exception as exc:
            self._append_log(f"[错误] 启动失败: {exc}\n")
            self.proc = None
            self.stop_file = None
            return

        self.current_task_name = task_name
        self._set_running_state(True, task_name)

        reader = threading.Thread(target=self._stream_process_output, args=(self.proc,), daemon=True)
        reader.start()

    def _stream_process_output(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self.log_queue.put(line)
        except Exception:
            pass
        code = proc.wait()
        self.log_queue.put(f"__PROC_EXIT__:{code}")

    def _stop_current(self) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            self._set_running_state(False)
            return

        self._append_log("[控制台] 正在安全停止并释放所有按键...\n")
        if self.stop_file is not None:
            try:
                self.stop_file.write_text("stop", encoding="utf-8")
            except Exception:
                pass

        def _killer(target: subprocess.Popen[str]) -> None:
            try:
                target.wait(timeout=0.8)
            except subprocess.TimeoutExpired:
                try:
                    target.terminate()
                    target.wait(timeout=1.5)
                except Exception:
                    try:
                        target.kill()
                    except Exception:
                        pass
            finally:
                _safety_release_wasd()

        threading.Thread(target=_killer, args=(proc,), daemon=True).start()

    def _poll_logs(self) -> None:
        try:
            while True:
                item = self.log_queue.get_nowait()
                if item.startswith("__PROC_EXIT__:"):
                    code = item.split(":", 1)[1]
                    self._append_log(f"<<< [{self.current_task_name}] 已停止 (退出码 {code})\n")
                    self._cleanup_ipc_files()
                    self.proc = None
                    self._set_running_state(False)
                    _safety_release_wasd()
                else:
                    self._sync_status_from_log(item)
                    self._append_log(item)
        except queue.Empty:
            pass
        self.after(60, self._poll_logs)

    def _sync_status_from_log(self, line: str) -> None:
        if not self._is_running() or self.current_task_name == "颜色校准":
            return
        if "暂停 (PAUSED)" in line:
            self.bot_paused = True
            self.status_pill.configure(fg_color="#2A2112", border_color=AMBER)
            self.status_dot.configure(text_color=AMBER)
            self.status_text.configure(text="已暂停 (F8)", text_color=AMBER)
            self.btn_tuner.configure(text="▶ 恢复走位")
        elif "开启 (ACTIVE)" in line:
            self.bot_paused = False
            self.status_pill.configure(fg_color=EMERALD_SOFT, border_color=EMERALD)
            self.status_dot.configure(text_color=EMERALD)
            self.status_text.configure(text="等待切入游戏", text_color=EMERALD)
            self.btn_tuner.configure(text="⏸ 暂停走位")
        elif "自动暂停" in line and not self.bot_paused:
            self.status_pill.configure(fg_color="#2A2112", border_color=AMBER)
            self.status_dot.configure(text_color=AMBER)
            self.status_text.configure(text="菜单中（已暂停）", text_color=AMBER)
        elif "自动走位接管中" in line or "自动走位已恢复" in line:
            self.bot_paused = False
            self.status_pill.configure(fg_color=EMERALD_SOFT, border_color=EMERALD)
            self.status_dot.configure(text_color=EMERALD)
            self.status_text.configure(text="走位接管中", text_color=EMERALD)
            self.btn_tuner.configure(text="⏸ 暂停走位")
        elif "游戏窗口未在前台" in line and not self.bot_paused:
            self.status_pill.configure(fg_color=BG_ELEVATED, border_color=BLUE_ACCENT)
            self.status_dot.configure(text_color=BLUE_ACCENT)
            self.status_text.configure(text="等待切入游戏", text_color=BLUE_ACCENT)

    def _cleanup_ipc_files(self) -> None:
        for attr in ("stop_file", "cmd_file"):
            p = getattr(self, attr, None)
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_logs(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _open_config(self) -> None:
        if CONFIG_PATH.exists():
            os.startfile(str(CONFIG_PATH))
        else:
            messagebox.showwarning("提示", f"未找到配置文件: {CONFIG_PATH}")

    def _open_folder(self) -> None:
        os.startfile(str(ROOT))

    def _on_close(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            if self.stop_file is not None:
                try:
                    self.stop_file.write_text("stop", encoding="utf-8")
                except Exception:
                    pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                except Exception:
                    pass
            _safety_release_wasd()
            self._cleanup_ipc_files()
        self.destroy()


def main() -> None:
    app = DodgeLauncherApp()
    app.mainloop()


if __name__ == "__main__":
    main()
