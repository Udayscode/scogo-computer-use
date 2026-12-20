"""Direct Win32 SendInput wrapper — avoids pyautogui's Python overhead and default 0.1s PAUSE."""
from __future__ import annotations

import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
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
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
user32.SendInput.restype = wintypes.UINT

VK_MAP: dict[str, int] = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "delete": 0x2E,
    "del": 0x2E,
    "win": 0x5B,
    "winleft": 0x5B,
    "super": 0x5B,
    "lwin": 0x5B,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
}


def _send(inputs: list[INPUT]) -> int:
    n = len(inputs)
    if n == 0:
        return 0
    arr = (INPUT * n)(*inputs)
    return int(user32.SendInput(n, arr, ctypes.sizeof(INPUT)))


def _abs_coords(x: int, y: int, screen_w: int, screen_h: int) -> tuple[int, int]:
    ax = int(max(0, min(screen_w - 1, x)) * 65535 / max(screen_w - 1, 1))
    ay = int(max(0, min(screen_h - 1, y)) * 65535 / max(screen_h - 1, 1))
    return ax, ay


def _mouse_event(dx: int, dy: int, flags: int, mouse_data: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        u=_INPUT_UNION(mi=MOUSEINPUT(dx=dx, dy=dy, mouseData=mouse_data, dwFlags=flags, time=0, dwExtraInfo=0)),
    )


def _key_event(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        u=_INPUT_UNION(ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)),
    )


def click(x: int, y: int, screen_w: int = 0, screen_h: int = 0, button: str = "left") -> int:
    if screen_w <= 0:
        screen_w = user32.GetSystemMetrics(0)
    if screen_h <= 0:
        screen_h = user32.GetSystemMetrics(1)
    ax, ay = _abs_coords(x, y, screen_w, screen_h)
    down = MOUSEEVENTF_RIGHTDOWN if button == "right" else MOUSEEVENTF_LEFTDOWN
    up = MOUSEEVENTF_RIGHTUP if button == "right" else MOUSEEVENTF_LEFTUP
    return _send([
        _mouse_event(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
        _mouse_event(0, 0, down),
        _mouse_event(0, 0, up),
    ])


def double_click(x: int, y: int, screen_w: int = 0, screen_h: int = 0) -> int:
    if screen_w <= 0:
        screen_w = user32.GetSystemMetrics(0)
    if screen_h <= 0:
        screen_h = user32.GetSystemMetrics(1)
    ax, ay = _abs_coords(x, y, screen_w, screen_h)
    return _send([
        _mouse_event(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
        _mouse_event(0, 0, MOUSEEVENTF_LEFTDOWN),
        _mouse_event(0, 0, MOUSEEVENTF_LEFTUP),
        _mouse_event(0, 0, MOUSEEVENTF_LEFTDOWN),
        _mouse_event(0, 0, MOUSEEVENTF_LEFTUP),
    ])


def move_to(x: int, y: int, screen_w: int = 0, screen_h: int = 0) -> int:
    if screen_w <= 0:
        screen_w = user32.GetSystemMetrics(0)
    if screen_h <= 0:
        screen_h = user32.GetSystemMetrics(1)
    ax, ay = _abs_coords(x, y, screen_w, screen_h)
    return _send([_mouse_event(ax, ay, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)])


def scroll(amount: int) -> int:
    return _send([_mouse_event(0, 0, MOUSEEVENTF_WHEEL, mouse_data=int(amount) & 0xFFFFFFFF)])


def type_text(text: str) -> int:
    events: list[INPUT] = []
    for ch in text:
        code = ord(ch)
        if code == 0x0A:
            events.append(_key_event(vk=0x0D))
            events.append(_key_event(vk=0x0D, flags=KEYEVENTF_KEYUP))
        else:
            events.append(_key_event(scan=code, flags=KEYEVENTF_UNICODE))
            events.append(_key_event(scan=code, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
    return _send(events)


def _resolve_vk(key: str) -> int | None:
    k = key.strip().lower()
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1:
        vk_scan = user32.VkKeyScanW(ord(k))
        if vk_scan != -1:
            return vk_scan & 0xFF
    return None


def press_key(key_spec: str) -> int:
    """Press a single key ('enter') or chord ('ctrl+l')."""
    parts = [p.strip() for p in key_spec.split("+") if p.strip()]
    vks = [_resolve_vk(p) for p in parts]
    if not vks or any(v is None for v in vks):
        return 0
    down = [_key_event(vk=int(v)) for v in vks]
    up = [_key_event(vk=int(v), flags=KEYEVENTF_KEYUP) for v in reversed(vks)]
    return _send(down + up)

