from __future__ import annotations

import atexit
import ctypes
import time
from ctypes import wintypes

from .config import ControlConfig, HotkeyConfig

user32 = ctypes.windll.user32

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

# Hardware scan codes for WASD (reliable across Godot / DirectInput games)
SCANCODES: dict[str, int] = {
    "w": 0x11,
    "a": 0x1E,
    "s": 0x1F,
    "d": 0x20,
}

# Virtual key codes for global hotkeys and manual-key inspection
VK_CODES: dict[str, int] = {
    "W": 0x57,
    "A": 0x41,
    "S": 0x53,
    "D": 0x44,
    "F1": 0x70,
    "F2": 0x71,
    "F3": 0x72,
    "F4": 0x73,
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
    "ESC": 0x1B,
}

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


def _send_scancode(scancode: int, key_up: bool = False) -> bool:
    flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if key_up else 0)
    inp = INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=flags, time=0, dwExtraInfo=0),
    )
    sent = user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    return bool(sent)


def read_manual_wasd() -> tuple[float, float]:
    """Read current physical WASD key states as a normalized movement hint."""
    dx = (1.0 if (user32.GetAsyncKeyState(VK_CODES["D"]) & 0x8000) else 0.0) - (
        1.0 if (user32.GetAsyncKeyState(VK_CODES["A"]) & 0x8000) else 0.0
    )
    dy = (1.0 if (user32.GetAsyncKeyState(VK_CODES["S"]) & 0x8000) else 0.0) - (
        1.0 if (user32.GetAsyncKeyState(VK_CODES["W"]) & 0x8000) else 0.0
    )
    if dx != 0.0 and dy != 0.0:
        inv = 0.70710678
        return dx * inv, dy * inv
    return dx, dy


def _is_process_elevated(process_handle: int) -> bool | None:
    advapi32 = ctypes.windll.advapi32
    kernel32 = ctypes.windll.kernel32
    TOKEN_QUERY = 0x0008
    TokenElevation = 20
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(process_handle, TOKEN_QUERY, ctypes.byref(token)):
        return None
    try:
        elev = wintypes.DWORD(0)
        ret_len = wintypes.DWORD(0)
        ok = advapi32.GetTokenInformation(
            token, TokenElevation, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret_len)
        )
        if not ok:
            return None
        return bool(elev.value)
    finally:
        kernel32.CloseHandle(token)


def is_window_elevation_blocked(hwnd: int) -> bool:
    """Return True if target window belongs to an elevated process while we are non-elevated."""
    try:
        kernel32 = ctypes.windll.kernel32
        self_elev = _is_process_elevated(kernel32.GetCurrentProcess())
        if self_elev:
            return False

        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return False

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not hproc:
            # Access denied when querying another process from non-admin usually indicates elevation
            return ctypes.get_last_error() == 5
        try:
            target_elev = _is_process_elevated(hproc)
            return target_elev is True
        finally:
            kernel32.CloseHandle(hproc)
    except Exception:
        return False


class WASDController:
    """Zero-latency Win32 SendInput WASD controller with debouncing and safe release."""

    def __init__(self, cfg: ControlConfig, dry_run: bool = False) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self._held: set[str] = set()
        self._last_change_ts: float = 0.0
        atexit.register(self.release_all)

    @property
    def held_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._held))

    def set_keys(self, target_keys: tuple[str, ...], force: bool = False) -> None:
        target = {k.lower() for k in target_keys if k.lower() in SCANCODES}
        if target == self._held:
            return

        now = time.perf_counter()
        min_hold_sec = self.cfg.min_direction_hold_ms / 1000.0
        if not force and (now - self._last_change_ts) < min_hold_sec:
            return

        to_release = self._held - target
        to_press = target - self._held

        if not self.dry_run:
            for k in to_release:
                _send_scancode(SCANCODES[k], key_up=True)
            for k in to_press:
                _send_scancode(SCANCODES[k], key_up=False)

        self._held = target
        self._last_change_ts = now

    def release_all(self) -> None:
        if not self._held:
            return
        if not self.dry_run:
            for k in list(self._held):
                _send_scancode(SCANCODES[k], key_up=True)
        self._held.clear()


class HotkeyPoller:
    """Non-blocking edge-triggered global hotkey detector using GetAsyncKeyState."""

    def __init__(self, cfg: HotkeyConfig) -> None:
        self._bindings: dict[str, int] = {}
        for action, key_name in (
            ("toggle_bot", cfg.toggle_bot),
            ("toggle_mode", cfg.toggle_mode),
            ("toggle_debug", cfg.toggle_debug),
            ("quit", cfg.quit),
        ):
            vk = VK_CODES.get(key_name.upper())
            if vk is not None:
                self._bindings[action] = vk
        self._prev_down: dict[str, bool] = {a: False for a in self._bindings}

    def poll(self) -> list[str]:
        triggered: list[str] = []
        for action, vk in self._bindings.items():
            is_down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
            if is_down and not self._prev_down[action]:
                triggered.append(action)
            self._prev_down[action] = is_down
        return triggered
