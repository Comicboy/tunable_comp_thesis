#!/usr/bin/env python3
"""Large fingertip-force display for the perturbation pulls (2026-12-10).

    python scripts/real/force_display.py                     # live, next to record_real.py
    python scripts/real/force_display.py --replay logs/real/glove/pull_test.npz      # a tick log
    python scripts/real/force_display.py --replay logs/real/glove/pull_test.npz --at 76.5   # one frame

Run it in a second terminal, full-screen, with a large font (Ctrl + in most terminals): the digits
grow to fill the window. record_real.py sends every tick's forces to 127.0.0.1:5599 by itself
(--force-port; force_stream.py); this script only listens, so starting, stopping or crashing it
changes nothing in the recording. It needs numpy only (no robot, no Quest, no glove).

What it shows (index finger by default, --finger):
  * the force now [N]: the mean over the last --smooth s (0.2 s; the glove reading jitters by
    about +-0.3 N tick to tick);
  * the force above the finger's hold level [N], in colour: grey below the target band
    (--target, default 0.5..1.5 N, the agreed pull size), green inside it, red above it. The hold
    level is the 20th percentile of the smoothed force over the last --window s (3 s) while in
    contact, so a ~1 s pull hardly moves it; a pull held much longer than 2 s starts to raise it;
  * how long the force has been above the band's lower edge (aim: about 1 s);
  * the other two pinch fingers (thumb, middle) small, with their own rise: where a pull's load
    goes (the 2026-12-10 pull test loaded the thumb, not the index);
  * the episode phase (home / hold still / recording / saved). Never K.
"""

from __future__ import annotations

import argparse
import collections
import shutil
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source" / "tunable_comp_real"))
from tunable_comp_real.force_stream import DEFAULT_PORT, HOST, unpack  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "little")
PHASES = {0: "home", 4: "HOLD STILL", 1: "RECORDING", 2: "success: put it down", 3: "finished"}
GREY, GREEN, RED, YELLOW, BOLD, RESET = "\033[90m", "\033[1;32m", "\033[1;31m", "\033[1;33m", "\033[1m", "\033[0m"
CLEAR_TO_END, HOME, HIDE, SHOW = "\033[J", "\033[H", "\033[?25l", "\033[?25h"

#: Block digits in the style of session.py's HOLD STILL letters (5 rows).
_FONT = {
    "0": [" ███ ", "█   █", "█   █", "█   █", " ███ "],
    "1": ["  █  ", " ██  ", "  █  ", "  █  ", " ███ "],
    "2": [" ███ ", "█   █", "  ██ ", " █   ", "█████"],
    "3": ["████ ", "    █", " ███ ", "    █", "████ "],
    "4": ["█   █", "█   █", "█████", "    █", "    █"],
    "5": ["█████", "█    ", "████ ", "    █", "████ "],
    "6": [" ███ ", "█    ", "████ ", "█   █", " ███ "],
    "7": ["█████", "    █", "   █ ", "  █  ", "  █  "],
    "8": [" ███ ", "█   █", " ███ ", "█   █", " ███ "],
    "9": [" ███ ", "█   █", " ████", "    █", " ███ "],
    ".": ["   ", "   ", "   ", "   ", " █ "],
    "+": ["     ", "  █  ", "█████", "  █  ", "     "],
    "-": ["     ", "     ", "█████", "     ", "     "],
    " ": ["     "] * 5,
}
BIG_TEXT_COLS = 31          # "+0.00" at scale 1: 4 x 5 + 3 + 4 x 2 gaps
TEXT_LINES = 7              # the normal-size lines around the two big numbers


def big(text: str, scale: int) -> list[str]:
    """text as 5 * scale rows of block characters, each pixel scale x scale characters."""
    rows = []
    for r in range(5):
        row = "  ".join(_FONT[c][r] for c in text)
        row = "".join(ch * scale for ch in row)
        rows += [row] * scale
    return rows


class ForceView:
    """Keeps the last --window seconds of forces and turns them into the screen's numbers."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.finger = FINGERS.index(args.finger)
        self.t: collections.deque[float] = collections.deque()
        self.f: collections.deque[np.ndarray] = collections.deque()
        self.phase = -1
        self.last_rx = -1e9         # wall clock of the last datagram
        self.packets = 0

    def add(self, t: float, f: np.ndarray, phase: int, wall: float) -> None:
        if self.t and t < self.t[-1] - 1.0:    # the recorder restarted (new clock): start over
            self.t.clear()
            self.f.clear()
        self.t.append(t)
        self.f.append(f)
        self.phase = phase
        self.last_rx = wall
        self.packets += 1
        while self.t and self.t[-1] - self.t[0] > self.args.window:
            self.t.popleft()
            self.f.popleft()

    def numbers(self) -> dict | None:
        """now, hold level and rise per finger, and how long the shown finger has been up."""
        if len(self.t) < 3:
            return None
        t = np.asarray(self.t)
        F = np.asarray(self.f)                              # (n, 5)
        dt = max(float(np.median(np.diff(t))), 1e-3)
        n = max(1, int(round(self.args.smooth / dt)))
        if len(t) <= n:
            return None
        k = np.ones(n) / n
        S = np.stack([np.convolve(F[:, i], k, mode="valid") for i in range(F.shape[1])], 1)
        ts = t[n - 1:]
        now = S[-1]
        level = np.full(F.shape[1], np.nan)
        for i in range(F.shape[1]):
            on = S[:, i] > self.args.contact
            if on.sum() >= n:
                level[i] = np.percentile(S[on, i], 20)
        rise = now - level
        up_s = 0.0
        if np.isfinite(level[self.finger]):
            above = S[:, self.finger] - level[self.finger] >= self.args.target[0]
            if above[-1]:
                j = len(above) - 1
                while j > 0 and above[j - 1]:
                    j -= 1
                up_s = float(ts[-1] - ts[j])
        return {"now": now, "level": level, "rise": rise, "up_s": up_s,
                "contact": now > self.args.contact}


def render(view: ForceView, cols: int, rows: int, live: bool, wall: float) -> list[str]:
    a = view.args
    name = a.finger.upper()
    if live and wall - view.last_rx > 0.5:
        msg = "waiting for record_real.py" if view.packets == 0 else "no data for 0.5 s (recorder stopped?)"
        return [f"{BOLD}{name}{RESET}", "", f"{YELLOW}{msg}{RESET}  (listening on {HOST}:{a.port})"]
    nums = view.numbers()
    phase = PHASES.get(view.phase, "?")
    if nums is None:
        return [f"{BOLD}{name}{RESET}   {phase}", "", "collecting..."]
    scale = a.scale or max(1, min((cols - 4) // BIG_TEXT_COLS, (rows - TEXT_LINES) // 10))
    i = view.finger
    lo, hi = a.target
    lines = [f"{BOLD}{name} force [N]{RESET}   {phase}"]
    if nums["contact"][i]:
        lines += big(f"{nums['now'][i]:4.2f}", scale)
    else:
        lines += [GREY + r + RESET for r in big(" -.--", scale)]
    level, rise = nums["level"][i], nums["rise"][i]
    if np.isfinite(level) and nums["contact"][i]:
        colour = GREY if rise < lo else (GREEN if rise <= hi else RED)
        tag = "pull more" if rise < lo else ("GOOD" if rise <= hi else "too hard")
        lines += ["", f"{BOLD}above its hold level ({level:.2f} N){RESET}   target +{lo:g} .. +{hi:g}   "
                      f"{colour}{tag}{RESET}"]
        sign = "+" if rise >= 0 else "-"
        lines += [colour + r + RESET for r in big(f"{sign}{abs(rise):4.2f}", scale)]
        lines += ["", f"up for {nums['up_s']:.1f} s" if nums["up_s"] > 0 else ""]
    else:
        lines += ["", "no contact" if not nums["contact"][i] else "hold level: collecting...", ""]
    others = []
    for j in (0, 1, 2):
        if j == i:
            continue
        r = nums["rise"][j]
        shown = np.isfinite(r) and nums["contact"][j]
        others.append(f"{FINGERS[j]} {nums['now'][j]:.2f} N" + (f" ({r:+.2f})" if shown else ""))
    lines += ["", "   ".join(others)]
    return lines


def draw(lines: list[str], cols: int, out=sys.stdout) -> None:
    out.write(HOME + "".join(f"  {ln}\033[K\n" for ln in lines) + CLEAR_TO_END)
    out.flush()


def live(view: ForceView, a: argparse.Namespace) -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((HOST, a.port))
    except OSError as exc:
        print(f"cannot listen on {HOST}:{a.port}: {exc} (another force_display running?)")
        return 1
    sock.setblocking(False)
    sys.stdout.write(HIDE + "\033[2J")
    next_draw = 0.0
    try:
        while True:
            wall = time.monotonic()
            while True:
                try:
                    data = sock.recv(64)
                except BlockingIOError:
                    break
                p = unpack(data)
                if p is not None:
                    view.add(*p, wall)
            if wall >= next_draw:
                cols, rows = shutil.get_terminal_size((120, 40))
                draw(render(view, cols, rows, True, wall), cols)
                next_draw = wall + 1.0 / a.rate
            time.sleep(0.005)
    except KeyboardInterrupt:
        return 0
    finally:
        sys.stdout.write(SHOW + RESET + "\n")
        sock.close()


def replay(view: ForceView, a: argparse.Namespace) -> int:
    with np.load(a.replay, allow_pickle=True) as z:
        t, F, ph = z["t"] - z["t"][0], z["force"].astype(float), z["phase"].astype(int)
    if a.at is not None:                         # one frame, printed (no screen control)
        stop = int(np.searchsorted(t, a.at))
        for k in range(max(0, stop - int(a.window * 130)), stop):
            view.add(t[k], F[k], ph[k], 0.0)
        for ln in render(view, a.cols, a.rows, False, 0.0):
            print(ln if a.colour else _plain(ln))
        return 0
    sys.stdout.write(HIDE + "\033[2J")
    start = time.monotonic() - a.start / a.speed
    k = int(np.searchsorted(t, a.start))
    try:
        while k < len(t):
            now = (time.monotonic() - start) * a.speed
            while k < len(t) and t[k] <= now:
                view.add(t[k], F[k], ph[k], 0.0)
                k += 1
            cols, rows = shutil.get_terminal_size((120, 40))
            lines = render(view, cols, rows, False, 0.0)
            lines.insert(0, f"{GREY}replay {a.replay.name}  t = {now:6.1f} s{RESET}")
            draw(lines, cols)
            time.sleep(1.0 / a.rate)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(SHOW + RESET + "\n")
    return 0


def _plain(line: str) -> str:
    import re
    return re.sub(r"\033\[[0-9;?]*[A-Za-z]", "", line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="as record_real.py --force-port")
    ap.add_argument("--finger", choices=FINGERS, default="index", help="the finger shown large")
    ap.add_argument("--target", type=float, nargs=2, default=(0.5, 1.5), metavar=("LO", "HI"),
                    help="pull size band above the hold level [N] (green inside)")
    ap.add_argument("--window", type=float, default=3.0, help="hold-level window [s]")
    ap.add_argument("--smooth", type=float, default=0.2, help="moving mean of the shown force [s]")
    ap.add_argument("--contact", type=float, default=0.3, help="in contact above this [N] (as the recording)")
    ap.add_argument("--scale", type=int, default=0, help="digit size (0: fill the window)")
    ap.add_argument("--rate", type=float, default=10.0, help="screen updates per second")
    ap.add_argument("--replay", type=Path, default=None, help="a record_real.py --log tick log instead of live")
    ap.add_argument("--start", type=float, default=0.0, help="replay from this time [s]")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    ap.add_argument("--at", type=float, default=None, help="replay: print the one frame at this time [s] and exit")
    ap.add_argument("--cols", type=int, default=120, help="--at: screen width")
    ap.add_argument("--rows", type=int, default=40, help="--at: screen height")
    ap.add_argument("--colour", action="store_true", help="--at: keep the colours")
    a = ap.parse_args()
    if not 0 <= a.target[0] < a.target[1]:
        ap.error("--target needs 0 <= LO < HI")
    view = ForceView(a)
    return replay(view, a) if a.replay is not None else live(view, a)


if __name__ == "__main__":
    sys.exit(main())