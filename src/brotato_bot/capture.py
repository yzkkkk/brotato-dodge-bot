from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

import cv2
import mss
import numpy as np

from .config import WindowConfig

user32 = ctypes.windll.user32


def enable_dpi_awareness() -> None:
    """Ensure Win32 window coordinates match physical screen pixels."""
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass(slots=True)
class WindowRect:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int

    @property
    def is_valid(self) -> bool:
        return self.width >= 320 and self.height >= 240


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


def _get_window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def _get_client_rect_screen(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    origin = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    return origin.x, origin.y, width, height


_EXCLUDED_TITLE_KEYWORDS = (
    "dodge bot",
    "hsv tuner",
    "simulator",
    "走位助手",
    "走位控制台",
)


def find_game_window(title_keywords: list[str]) -> WindowRect | None:
    """Find the first visible top-level window matching any title keyword."""
    keywords_lower = [k.lower() for k in title_keywords if k]
    matches: list[WindowRect] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title = _get_window_title(hwnd)
        if not title:
            return True
        title_l = title.lower()
        if any(ex in title_l for ex in _EXCLUDED_TITLE_KEYWORDS):
            return True
        if any(kw in title_l for kw in keywords_lower):
            client = _get_client_rect_screen(hwnd)
            if client is not None:
                left, top, width, height = client
                rect = WindowRect(hwnd, title, left, top, width, height)
                if rect.is_valid:
                    matches.append(rect)
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    if not matches:
        return None
    # Prefer the largest matching window (ignores tiny launcher/helper windows)
    matches.sort(key=lambda r: r.width * r.height, reverse=True)
    return matches[0]


def is_window_focused(hwnd: int) -> bool:
    return int(user32.GetForegroundWindow()) == int(hwnd)


class ScreenCapture:
    """High-FPS screen capturer locked onto the Brotato client window."""

    def __init__(self, cfg: WindowConfig) -> None:
        enable_dpi_awareness()
        self.cfg = cfg
        self._sct = mss.mss()
        self._cached_window: WindowRect | None = None

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass

    def refresh_window(self) -> WindowRect | None:
        self._cached_window = find_game_window(self.cfg.title_keywords)
        return self._cached_window

    @property
    def current_window(self) -> WindowRect | None:
        return self._cached_window

    def is_window_alive(self) -> bool:
        win = self._cached_window
        return bool(win is not None and user32.IsWindow(win.hwnd) and not user32.IsIconic(win.hwnd))

    def is_game_focused(self) -> bool:
        if self._cached_window is None:
            return False
        return is_window_focused(self._cached_window.hwnd)

    def grab(self) -> tuple[np.ndarray, WindowRect] | None:
        win = self._cached_window
        if win is None or not user32.IsWindow(win.hwnd) or user32.IsIconic(win.hwnd):
            win = self.refresh_window()
            if win is None:
                return None
        else:
            client = _get_client_rect_screen(win.hwnd)
            if client is None:
                win = self.refresh_window()
                if win is None:
                    return None
            else:
                left, top, width, height = client
                win = WindowRect(win.hwnd, win.title, left, top, width, height)
                self._cached_window = win

        if not win.is_valid:
            return None

        monitor = {
            "left": win.left,
            "top": win.top,
            "width": win.width,
            "height": win.height,
        }
        raw = self._sct.grab(monitor)
        frame = np.asarray(raw, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR
        scale = float(self.cfg.capture_scale)
        if 0.1 < scale < 0.99:
            new_w = max(160, int(round(win.width * scale)))
            new_h = max(90, int(round(win.height * scale)))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(frame), win
