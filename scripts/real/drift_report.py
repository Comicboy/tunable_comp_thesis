#!/usr/bin/env python3
"""How much the arm and the hand drift while the operator holds still. Reads a tick log.

    python scripts/real/record_real.py --stiffness inf --show-k --hand-current 1.0 \\
        --wrist-offset 0.013 --time-limit 300 --log logs/real/tests/drift.npz
    python scripts/real/drift_report.py logs/real/tests/drift.npz [--min-s 10] [--figure drift.png]

The log (record_real.py --log) holds every 8 ms tick. This script cuts it into stretches of at
least --min-s seconds of one kind:
  home       waiting at home, arm disengaged: the robot holds by itself (its own drift);
  following  in an episode, clutch on: the robot follows the operator's hand;
  frozen     in an episode, left pinch held: the arm holds, the fingers still follow.
For each stretch, side by side, input (the operator) and output (the robot):
  drift   = the mean of the last 1 s minus the mean of the first 1 s (position: mm, rotation: deg);
  max dev = the largest distance from the first-second mean;
  jitter  = RMS around a straight line through the stretch (fast wobble, without the slow drift).
Arm: operator wrist (XR) -> commanded TCP -> measured TCP, and the following error (measured minus
commanded). Fingers, per finger over its three flexion joints, the largest drift: reference after
retargeting (input) and measured angle (output), plus the mean |command - measured| (how far the
soft finger drives sit from their command, e.g. sagging). Fingertip forces should stay ~0.
Reading it: robot drift with a still operator input -> the robot; robot drift equal to the input
drift -> the tracking (Quest) or retargeting; in 'frozen' the arm's drift is its own.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FINGERS = ("thumb", "index", "middle", "ring", "little")
FLEX = (0, 2, 3)          # joints per finger that flex (j1, j3, j4); j2 = abduction (thumb: cmc_abd)
KINDS = ("home", "following", "frozen")


def segments(log: dict, min_s: float) -> list[tuple[str, int, int]]:
    """(kind, start, stop) of every stretch of one kind lasting at least min_s."""
    phase, clutch, pinch, engaged = (log[k] for k in ("phase", "clutch", "gate_pinch", "engaged"))
    kind = np.full(len(phase), "", dtype=object)
    kind[phase == 0] = "home"
    kind[(phase == 1) & (clutch == 1)] = "following"
    kind[(phase == 1) & (clutch == 0) & (pinch == 1) & (engaged == 1)] = "frozen"
    out, start = [], 0
    for i in range(1, len(kind) + 1):
        if i == len(kind) or kind[i] != kind[start]:
            if kind[start] and log["t"][i - 1] - log["t"][start] >= min_s:
                out.append((kind[start], start, i))
            start = i
    return out


def _ends(t: np.ndarray, x: np.ndarray, window: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    first, last = t <= t[0] + window, t >= t[-1] - window
    return np.nanmean(x[first], axis=0), np.nanmean(x[last], axis=0)


def position_stats(t: np.ndarray, p: np.ndarray) -> tuple[float, float, float] | None:
    """drift, max deviation, jitter [mm] of positions (n, 3) in m; None without data."""
    ok = np.all(np.isfinite(p), axis=1)
    if ok.sum() < 10:
        return None
    t, p = t[ok], p[ok]
    a, b = _ends(t, p)
    dev = np.linalg.norm(p - a, axis=1)
    fit = np.polynomial.polynomial.polyfit(t - t[0], p, 1)
    resid = p - (fit[0] + np.outer(t - t[0], fit[1]))
    return 1000 * float(np.linalg.norm(b - a)), 1000 * float(dev.max()), 1000 * float(np.sqrt(np.mean(np.sum(resid ** 2, 1))))


def rotation_stats(t: np.ndarray, r: Rotation, ok: np.ndarray) -> tuple[float, float] | None:
    """drift, max deviation [deg] of rotations."""
    if ok.sum() < 10:
        return None
    t, r = t[ok], r[ok]
    first, last = t <= t[0] + 1.0, t >= t[-1] - 1.0
    r0, r1 = r[np.where(first)[0]].mean(), r[np.where(last)[0]].mean()
    return float(np.degrees((r1 * r0.inv()).magnitude())), float(np.degrees((r * r0.inv()).magnitude()).max())


def _rot_from_rotvec(x: np.ndarray) -> tuple[Rotation, np.ndarray]:
    ok = np.all(np.isfinite(x), axis=1)
    safe = np.where(ok[:, None], x, 0.0)
    return Rotation.from_rotvec(safe), ok


def _rot_from_quat(x: np.ndarray) -> tuple[Rotation, np.ndarray]:
    ok = np.all(np.isfinite(x), axis=1) & (np.linalg.norm(np.nan_to_num(x), axis=1) > 0.5)
    safe = np.where(ok[:, None], x, [0.0, 0.0, 0.0, 1.0])
    return Rotation.from_quat(safe), ok


def _fmt(stats, unit: str) -> str:
    if stats is None:
        return "   (no data)"
    return "  ".join(f"{v:6.1f}" for v in stats) + f"  {unit}"


def report(log: dict, min_s: float = 10.0) -> list[str]:
    lines = []
    segs = segments(log, min_s)
    if not segs:
        return [f"No stretch of at least {min_s:g} s of one kind (home / following / frozen) in the log."]
    for kind, a, b in segs:
        t = log["t"][a:b]
        lines.append(f"\n== {kind}: {t[-1] - t[0]:.1f} s (ticks {a}-{b}) ==")
        lines.append("  ARM                          drift  maxdev  jitter")
        rows = [("operator wrist (XR)", log["wrist_pos"][a:b], log["wrist_quat"][a:b], _rot_from_quat),
                ("TCP commanded", log["tcp_target"][a:b, :3], log["tcp_target"][a:b, 3:], _rot_from_rotvec),
                ("TCP measured", log["tcp_pose"][a:b, :3], log["tcp_pose"][a:b, 3:], _rot_from_rotvec)]
        for name, pos, rot, conv in rows:
            r, ok = conv(rot)
            lines.append(f"    {name:24s}{_fmt(position_stats(t, pos), 'mm')}")
            rs = rotation_stats(t, r, ok)
            lines.append(f"    {'':24s}{_fmt(rs, 'deg') if rs is None else '  '.join(f'{v:6.2f}' for v in rs) + '          deg'}")
        err = np.linalg.norm(log["tcp_pose"][a:b, :3] - log["tcp_target"][a:b, :3], axis=1)
        err = err[np.isfinite(err)]
        if len(err):
            lines.append(f"    following error (measured - commanded): mean {1000 * err.mean():.2f} mm, "
                         f"max {1000 * err.max():.2f} mm")
        lines.append("  FINGERS (largest over the flexion joints)   ref drift  meas drift  |cmd-meas| mean")
        for f, name in enumerate(FINGERS):
            idx = [4 * f + j for j in FLEX]
            ref, meas, cmd = (log[k][a:b][:, idx] for k in ("hand_q_ref", "hand_q", "hand_q_cmd"))
            r0, r1 = _ends(t, ref)
            m0, m1 = _ends(t, meas)
            gap = np.nanmean(np.abs(cmd - meas), axis=0)
            lines.append(f"    {name:8s}{'':36s}{np.degrees(np.nanmax(np.abs(r1 - r0))):6.2f}  "
                         f"{np.degrees(np.nanmax(np.abs(m1 - m0))):10.2f}  {np.degrees(np.nanmax(gap)):12.2f}  deg")
        force = log["force"][a:b]
        lines.append("  fingertip forces, mean / max per finger: " + "  ".join(
            f"{n[0].upper()} {np.nanmean(force[:, i]):.2f}/{np.nanmax(force[:, i]):.2f}" for i, n in enumerate(FINGERS)))
        tracked = log["hand_tracked"][a:b]
        lines.append(f"  right hand tracked {100 * np.nanmean(tracked):.0f} % of the stretch; "
                     f"tick interval mean {1000 * np.nanmean(log['tick_interval'][a:b]):.2f} ms")
    return lines


def figure(log: dict, segs, path: Path) -> None:
    import matplotlib  # noqa: PLC0415 -- only for --figure
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(len(segs), 2, figsize=(12, 3.2 * len(segs)), squeeze=False)
    for row, (kind, a, b) in enumerate(segs):
        t = log["t"][a:b] - log["t"][a]
        ax = axes[row, 0]
        for key, label in (("wrist_pos", "operator wrist"), ("tcp_target", "TCP commanded"), ("tcp_pose", "TCP measured")):
            p = log[key][a:b, :3]
            ax.plot(t, 1000 * np.linalg.norm(p - np.nanmean(p[t <= 1.0], axis=0), axis=1), label=label)
        ax.set_title(f"{kind}: distance from the first second")
        ax.set_xlabel("s"), ax.set_ylabel("mm"), ax.legend(fontsize=8)
        ax = axes[row, 1]
        for f, name in enumerate(FINGERS):
            idx = [4 * f + j for j in FLEX]
            for key, style in (("hand_q_ref", "--"), ("hand_q", "-")):
                q = log[key][a:b][:, idx].mean(axis=1)
                ax.plot(t, np.degrees(q - np.nanmean(q[t <= 1.0])), style, color=f"C{f}",
                        label=name if key == "hand_q" else None)
        ax.set_title("mean flexion per finger vs first second (dashed: reference, solid: measured)")
        ax.set_xlabel("s"), ax.set_ylabel("deg"), ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--min-s", type=float, default=10.0, help="shortest stretch reported [s]")
    ap.add_argument("--figure", type=Path, default=None, help="PNG of every stretch")
    args = ap.parse_args()
    with np.load(args.log) as z:
        log = {k: z[k] for k in z.files}
    print(f"{args.log}: {len(log['t'])} ticks, {log['t'][-1] - log['t'][0]:.1f} s")
    for line in report(log, args.min_s):
        print(line)
    if args.figure is not None:
        figure(log, segments(log, args.min_s), args.figure)
        print(f"\nfigure -> {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())