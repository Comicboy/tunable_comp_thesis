"""The fingertip forces of every servo tick, sent to a local display (scripts/real/force_display.py).

Added 2026-12-10 (Balázs, for the perturbation recordings): the person pulling the string needs to
see the index force from where he stands, larger than the status line's "F[N] I1.2". The display
runs in its own terminal so it can be made full-screen with a large font, and so nothing on the
recording's own terminal changes.

One UDP datagram per tick to 127.0.0.1:<port>: the session's clock [s], the five calibrated
fingertip forces [N] (thumb, index, middle, ring, little) and the episode phase code (session.py
PHASE_CODE). Never K. Sending costs a few microseconds and never blocks: with no display listening
the datagrams are simply dropped, and a send error is ignored (the recording must not stop for a
display).
"""

from __future__ import annotations

import socket
import struct

import numpy as np

#: t [s] (float64), forces thumb..little [N] (5 x float32), phase code (uint8)
PACKET = struct.Struct("<d5fB")
DEFAULT_PORT = 5599
HOST = "127.0.0.1"


class ForceSender:
    """Non-blocking UDP sender of (t, forces, phase); port 0 disables it."""

    def __init__(self, port: int = DEFAULT_PORT, host: str = HOST) -> None:
        self.address = (host, int(port))
        self.sent = 0
        self.errors = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def send(self, t: float, force: np.ndarray, phase: int) -> None:
        f = np.asarray(force, dtype=np.float64).reshape(-1)
        try:
            self._sock.sendto(PACKET.pack(float(t), *(float(v) for v in f[:5]), int(phase) & 0xFF),
                              self.address)
            self.sent += 1
        except OSError:          # buffer full, nobody listening (reported by some systems): ignore
            self.errors += 1

    def close(self) -> None:
        self._sock.close()


def unpack(data: bytes) -> tuple[float, np.ndarray, int] | None:
    """(t, forces (5,), phase) from one datagram, or None if it is not one of ours."""
    if len(data) != PACKET.size:
        return None
    t, *f, phase = PACKET.unpack(data)
    return t, np.asarray(f, dtype=np.float64), int(phase)