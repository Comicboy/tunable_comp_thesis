#!/usr/bin/env python3
"""Hold the hand in a fixed pose and log every tick while fingertips are pressed on a scale.

    python scripts/real/press_session.py --log logs/real/calib/press_glove.npz --no-hand
    python scripts/real/press_session.py --log logs/real/calib/press_neutral.npz
    python scripts/real/press_session.py --log logs/real/calib/press_flex035.npz --pose flexed --flex 0.35

--no-hand (2026-12-07, glove factors): the hand is switched off and not connected; you bend each
finger down by hand onto a scale on a stable surface and press on the back of its last segment.
Only the glove is read, through the same processing; joint angles and currents are logged as not
measured (nan), so calibrate_fingertip.py fits the glove factors only. Procedure per finger: move
the other fingers out of the way, select the finger (keys 1 thumb .. 5 little, 0 none), hands off
the glove, g (relearn the rest), wait for "glove ready", then the presses: hold each steady while
reading the scale, release the pressure but leave the finger resting on the scale, write the level
down, press SPACE, and only then lift the finger (2026-12-07: the mark says "a press just ended";
scripts/real/calibrate_glove.py finds the hold before it and pairs the reading with the glove, also
when the glove reads 0 at a light press). The selection is logged
and calibrate_fingertip.py only counts presses of the selected finger, so a finger that lights up
while the others are moved by hand is not taken for a press.

The recording tool for the fingertip calibration (scripts/real/calibrate_fingertip.py reads its log):
hand and glove only (no arm, no Quest), so nothing moves except the fingers to the held pose. Put
the arm at home first (his scripts/go_home.py): palm down, fingertip pads facing down and free.

  1. the fingers ramp to the pose over 2 s: --pose neutral (his park pose, ~11 deg per joint) or
     --pose flexed (fingers 2-5: joints 1, 3, 4 at --flex rad, spread 0; the thumb at its grasp pose,
     --thumb-pose grasp: base flexion 45, opposition -20, MCP 5, IP 5 deg = the median thumb angles while
     lifted in the fingertip-grip lifts lifts_v5 (47, -19, 1, 5 deg), MCP/IP kept off the 0 command
     floor; 2026-12-08, so the thumb's drive stiffness is measured where it grasps);
  2. the glove learns its rest: touch nothing for 2 s;
  3. press, read, release: the terminal shows each fingertip's force, its lit cells, the largest
     motor current of its joints (A; the limit is --hand-current per joint) and how far its bend
     joints have been pushed from the pose (deg, most deflected joint), so a press can be seen to
     land on one fingertip only, a drive at its current limit shows as ~1.5 A, and a joint at its
     stop as a deflection that no longer grows with the force;
  4. q (or Ctrl+C) saves the log; g relearns the glove rest (hands off first).

The glove runs exactly as during demos (his ContactFilter, our fingertip map, noise floor and
calibration file, the same TactileFingertipAdmittance with K = inf: the pose is passed through to the
drives unchanged). The hand holds the pose with its own MIT impedance (k_p 3), current limit
--hand-current (1.5 A as in the recordings): presses deflect the fingers, which is what the drive
stiffness part of the calibration measures. The log has the fields of record_real.py --log that
calibrate_fingertip.py needs (t, force, hand_q, hand_q_cmd, hand_current, raw glove frames), plus the
calibration factors used (meta), so the glove sums can be recovered whatever calibration ran.

Pad tilt: printed at the start for fingers 2-5, the angle between each pad's normal at the pose
and with straight fingers (= the palm normal): hold the scale's platform perpendicular to the pad,
i.e. tilted by about that angle, and tare it in that orientation.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

from tunable_comp_real.hand_model import FINGERS, HandModel

RED, YELLOW, GREEN, BOLD, RESET = "\033[31m", "\033[33m", "\033[32m", "\033[1m", "\033[0m"

#: Block digits for the live readout of the selected finger (2026-12-08, Balázs: readable from the
#: scale / the hand without leaning over the screen). 5 rows each.
_DIGITS = {
    "0": [" ██ ", "█  █", "█  █", "█  █", " ██ "], "1": ["  █ ", " ██ ", "  █ ", "  █ ", " ███"],
    "2": ["███ ", "   █", " ██ ", "█   ", "████"], "3": ["███ ", "   █", " ██ ", "   █", "███ "],
    "4": ["█  █", "█  █", "████", "   █", "   █"], "5": ["████", "█   ", "███ ", "   █", "███ "],
    "6": [" ██ ", "█   ", "███ ", "█  █", " ██ "], "7": ["████", "   █", "  █ ", " █  ", " █  "],
    "8": [" ██ ", "█  █", " ██ ", "█  █", " ██ "], "9": [" ██ ", "█  █", " ███", "   █", " ██ "],
    ".": ["  ", "  ", "  ", "  ", "██"], "-": ["    ", "    ", "████", "    ", "    "],
    "N": ["█   █", "██  █", "█ █ █", "█  ██", "█   █"], "A": [" ███ ", "█   █", "█████", "█   █", "█   █"],
    " ": ["  "] * 5,
}


def big_digits(text: str) -> list[str]:
    """text (characters of _DIGITS only) as 5 rows of block characters."""
    return [" ".join(_DIGITS[c][r] for c in text) for r in range(5)]


def current_colour(amp: float) -> str:
    """Green below 1.0 A, yellow up to the 1.2 A guard of the protocol, red from there."""
    return GREEN if amp < 1.0 else (YELLOW if amp < 1.2 else RED)
DT = 0.008
RAMP_S = 2.0


def _load_supervisor_common():
    from quest_teleop2.config import REPO_ROOT as QT2_ROOT
    path = QT2_ROOT / "scripts" / "_common.py"
    spec = importlib.util.spec_from_file_location("quest_teleop2_scripts_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NoHand:
    """Stands in for the hand with --no-hand (hand switched off): the filter reads the glove as
    usual; it gets the neutral pose as "measured" angles (only used by the law, which is off at
    K = inf), commands go nowhere, currents are not measured."""

    def __init__(self, model: HandModel) -> None:
        self.model = model
        self.neutral_pose = model.to_normalised(np.clip(np.full(20, np.radians(11.0)), model.command_lower, model.upper))

    def state(self) -> np.ndarray:
        return self.neutral_pose

    def to_radians(self, u: np.ndarray) -> np.ndarray:
        return self.model.to_radians(u)

    def to_normalised(self, q: np.ndarray) -> np.ndarray:
        return self.model.to_normalised(q)

    def command(self, u: np.ndarray) -> None:
        pass

    def currents(self) -> None:
        return None


#: Thumb grasp pose [deg] (base flexion, opposition, MCP, IP): the median thumb angles while lifted in
#: the fingertip-grip lifts (lifts_v5, 2026-12-08: 47, -19, 1, 5), MCP/IP lifted to 5 deg so their
#: commands stay off the 0 rad floor (joints at the ends of the command range are not fitted).
THUMB_GRASP_DEG = (45.0, -20.0, 5.0, 5.0)


def held_pose(model: HandModel, neutral_u: np.ndarray, pose: str, flex: float,
              thumb_pose: str = "grasp") -> np.ndarray:
    """The pose to hold, 0..1."""
    q = model.to_radians(neutral_u)
    if pose == "flexed":
        for f in FINGERS[1:]:
            sl = model.finger_slice(f)
            qf = q[sl]
            qf[[0, 2, 3]] = flex
            qf[1] = 0.0
            q[sl] = qf
        if thumb_pose == "grasp":
            q[model.finger_slice("thumb")] = np.radians(THUMB_GRASP_DEG)
    return model.to_normalised(np.clip(q, model.command_lower, model.upper))


def pad_tilt_deg(model: HandModel, q: np.ndarray) -> dict[str, float]:
    """Fingers 2-5: angle between the pad normal at q and with the finger straight."""
    straight = np.clip(np.zeros(20), model.command_lower, model.upper)
    out = {}
    for f in FINGERS[1:]:
        n1, n0 = model.finger(q, f).pad_normal, model.finger(straight, f).pad_normal
        out[f] = float(np.degrees(np.arccos(np.clip(n1 @ n0, -1, 1))))
    return out


def main() -> int:
    common = _load_supervisor_common()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, required=True, help="tick log written at the end (npz)")
    ap.add_argument("--pose", choices=("neutral", "flexed"), default="neutral")
    ap.add_argument("--flex", type=float, default=0.5, help="--pose flexed: bend-joint angle of fingers 2-5 [rad]")
    ap.add_argument("--thumb-pose", choices=("grasp", "neutral"), default="grasp",
                    help="--pose flexed: the thumb at its grasp pose (THUMB_GRASP_DEG) or at neutral")
    ap.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"))
    ap.add_argument("--noise-floor", type=Path, default=Path("config/real/glove_noise_v3_pf.npz"))
    ap.add_argument("--calibration", type=Path, default=Path("config/real/glove_calibration.yaml"),
                    help="glove units -> N (used if the file exists; the log keeps the factors either way)")
    ap.add_argument("--glove-python", type=Path, default=None)
    ap.add_argument("--hand-cutoff", type=float, default=0.0, help="the driver's command low-pass [Hz]; 0 = off")
    ap.add_argument("--serial", default="")
    ap.add_argument("--max-minutes", type=float, default=20.0, help="stop and save after this long")
    ap.add_argument("--no-hand", action="store_true",
                    help="glove only: the hand is off and not connected (fingers moved by hand); --pose ignored")
    common.add_hand_args(ap)
    common.add_common_args(ap, robot=False)
    ap.set_defaults(hand_current=1.5)
    args = ap.parse_args()
    common.setup_logging(args.verbose)

    from quest_teleop2.keyboard import KeyboardReader
    from quest_teleop2.tactile.contact import FingerRegions
    from quest_teleop2.tactile.glove import GloveClient
    from quest_teleop2.teleop.hand_retarget import urdf_limits
    from tunable_comp_real.admittance import AdmittanceParams
    from tunable_comp_real.hand_driver import MeasuredWujiHand2
    from tunable_comp_real.tactile_admittance import GloveCalibration, TactileFingertipAdmittance
    from tunable_comp_real.ticklog import TickLog

    floor = None if str(args.noise_floor).lower() == "none" else args.noise_floor
    if floor is not None and not Path(floor).is_file():
        print(f"{RED}--noise-floor {floor} not found ('none' for no floor){RESET}")
        return 1
    if not args.regions.is_file():
        print(f"{RED}fingertip map {args.regions} not found{RESET}")
        return 1
    urdf = common.hand_urdf(args)
    limits = urdf_limits(urdf)
    model = HandModel(urdf)
    calibration = GloveCalibration.load(args.calibration)
    gripper = (NoHand(model) if args.no_hand else
               MeasuredWujiHand2(limits=limits, serial_number=args.serial, handedness=common.hand_side(args),
                                 cutoff_hz=args.hand_cutoff, effort_limit_a=float(args.hand_current)))
    glove = GloveClient(**({"python": args.glove_python} if args.glove_python else {}))
    log = TickLog()
    keyboard = KeyboardReader()
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *a: stop.__setitem__("now", True))
    try:
        if args.no_hand:
            u_pose = np.asarray(gripper.neutral_pose, float)
            q_pose = model.to_radians(u_pose)
            print("Glove only (--no-hand): the hand is not connected; bend the fingers by hand.")
        else:
            if not common.connect_hand(gripper):
                return 1
            u_pose = held_pose(model, np.asarray(gripper.neutral_pose, float), args.pose, args.flex,
                               args.thumb_pose)
            q_pose = model.to_radians(u_pose)
            print(f"Hand connected ({args.hand_current:g} A). Fingers to the {args.pose} pose"
                  + (f" (bend joints {args.flex:g} rad, thumb {args.thumb_pose}: "
                     + ", ".join(f"{v:.0f}" for v in np.degrees(q_pose[model.finger_slice('thumb')])) + " deg)"
                     if args.pose == "flexed" else "") + "...")
            gripper.ramp_to(u_pose, seconds=RAMP_S)
        glove.start()                               # after the hand (see record_real.py)
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end and glove.frames < 50 and not glove.lost:
            time.sleep(0.05)
        if glove.lost or glove.frames < 50:
            print(f"{RED}the glove is not streaming ({glove.frames} frames){RESET}")
            return 1
        filt = TactileFingertipAdmittance(glove, gripper, model, FingerRegions.load(args.regions),
                                          AdmittanceParams(), dt=DT, calibration=calibration,
                                          regions_path=args.regions, floor_path=floor, ticks_per_record=5)
        filt.set_stiffness(math.inf)
        log.meta.update({"tool": "press_session", "no_hand": bool(args.no_hand),
                         "pose": "by hand" if args.no_hand else args.pose, "flex_rad": float(args.flex),
                         "thumb_pose": "by hand" if args.no_hand else args.thumb_pose,
                         "q_pose": q_pose, "force_unit": calibration.unit, "glove_calibration": calibration.path,
                         "glove_calibration_factors": calibration.factors, "regions": str(args.regions),
                         "noise_floor": str(floor or ""), "hand_current_a": float(args.hand_current),
                         "hand_cutoff_hz": float(args.hand_cutoff), "hand_urdf": str(urdf)})
        if not args.no_hand:
            tilt = pad_tilt_deg(model, q_pose)
            print("Pad tilt from the palm normal: " + ", ".join(f"{f} {v:.0f} deg" for f, v in tilt.items())
                  + "; the thumb by eye.\nHold the platform perpendicular to the pad, tare it in that orientation.")
        print(f"{BOLD}Touch nothing: the glove learns its rest (2 s).{RESET}\n  Keys: 1-5 select the finger "
              "(thumb..little, 0 none), g relearn the rest (hands off), SPACE after a press (released, finger "
              "still resting on the scale, level written down; lift it afterwards), q save + quit")
        filt.learn_rest()
        keyboard.start()
        t0, last_print, n = time.monotonic(), 0.0, 0
        next_t = t0
        was_ready = False
        selected = None                             # index into FINGERS, or None
        marks = {}                                  # finger -> number of SPACE marks
        mark_next = 0.0                             # SPACE: 1 on the next logged tick
        big_lines = 0                               # lines of the block readout on screen (redrawn in place)
        while not stop["now"] and time.monotonic() - t0 < 60 * args.max_minutes:
            u = filt.step(u_pose)
            gripper.command(u)
            cur = gripper.currents()                # his driver: (5, 4) A, None before the first frame
            cur = None if cur is None else np.asarray(cur, float).reshape(-1)   # device order, 20 joints
            hand = not args.no_hand
            log.add(t=time.monotonic(), phase=0, engaged=0, clutch=0,
                    hand_q_ref=filt.law.q_ref if hand else None, hand_q_cmd=filt.law.q_cmd if hand else None,
                    hand_q=filt.q if hand else None, hand_current=cur, force=filt.force,
                    glove=filt.pressure, glove_seq=filt._seq, tick_interval=filt.tick_interval,
                    selected=selected, mark=mark_next)
            mark_next = 0.0
            keys = keyboard.poll()
            if keys:
                big_lines = 0                       # messages follow: the next readout starts below them
            if "q" in keys:
                break
            if " " in keys:
                if selected is None:
                    print(f"\n{YELLOW}mark ignored: select a finger first (1-5){RESET}")
                else:
                    mark_next = 1.0
                    marks[selected] = marks.get(selected, 0) + 1
                    print(f"\n{GREEN}press {marks[selected]} on {FINGERS[selected]} marked{RESET}: "
                          "now lift the finger; next press when it reads 0")
            for k in keys:
                if k in "012345" and len(k) == 1:
                    selected = None if k == "0" else int(k) - 1
                    name = "none" if selected is None else FINGERS[selected]
                    print(f"\n{BOLD}selected: {name}{RESET}" + ("" if selected is None else
                          "  (hands off the glove, then g; presses count only on this finger)"))
            if "g" in keys:
                mark_next = 2.0                     # logged: the rest is relearned from here (replay)
                filt.learn_rest()
                print(f"\n{YELLOW}relearning the glove rest: touch nothing{RESET}")
            if filt.ready and not was_ready:
                big_lines = 0
                print(f"\n{GREEN}glove ready: press{RESET}")
            was_ready = filt.ready
            now = time.monotonic()
            if now - last_print > 0.2 and filt.ready:
                last_print = now
                defl = np.degrees(filt.q - q_pose)
                parts = []
                for i, f in enumerate(FINGERS):
                    sl = model.finger_slice(f)
                    mark = "*" if filt.force[i] > 0.02 else " "
                    name = f[:2].upper() if i == selected else f[:2]
                    if args.no_hand:
                        parts.append(f"{mark}{name} {filt.force[i]:5.2f} ({int(filt.contact_cells[i]):2d}c)")
                        continue
                    bend = defl[sl][[0, 2, 3]] if f != "thumb" else defl[sl][[1, 2, 3]]
                    amp = np.abs(np.asarray(cur, float)[sl]).max() if cur is not None else float("nan")
                    parts.append(f"{mark}{name} {filt.force[i]:5.2f} ({int(filt.contact_cells[i]):2d}c "
                                 f"{amp:3.1f}A {np.min(bend):+5.1f}d)")
                small = "  " + "  ".join(parts) + f"  [{calibration.unit}]"
                if selected is None:
                    print("\r" + small, end="", flush=True)
                    big_lines = 0
                else:
                    # the selected finger's force (and its largest joint current) in block digits,
                    # redrawn in place: cursor up over the previous readout, each line cleared
                    i = selected
                    unit = calibration.unit
                    text = (f"{filt.force[i]:4.1f} N" if unit == "N" else f"{filt.force[i]:4.2f}")
                    rows = big_digits(text)
                    if not args.no_hand:
                        amp = float(np.abs(np.asarray(cur, float)[model.finger_slice(FINGERS[i])]).max())
                        col = current_colour(amp)
                        rows = [f"{r}      {col}{a}{RESET}" for r, a in zip(rows, big_digits(f"{amp:3.1f} A"))]
                    lines = [f"{BOLD}{FINGERS[i].upper()}{RESET}" + ("" if args.no_hand else
                             "   force | largest joint current (guard 1.2 A)")] + [f"  {r}" for r in rows] + [small]
                    out = (f"\033[{big_lines}F" if big_lines else "\n")
                    out += "".join(f"\033[2K{ln}\n" for ln in lines)
                    sys.stdout.write(out)
                    sys.stdout.flush()
                    big_lines = len(lines)
            n += 1
            next_t += DT
            time.sleep(max(0.0, next_t - time.monotonic()))
        print()
        return 0
    finally:
        keyboard.stop()
        if len(log):
            print(f"Log: {len(log)} ticks -> {log.save(args.log)}")
            print(f"Next: python scripts/real/calibrate_fingertip.py {args.log} --dry-run   (lists the presses)")
        if not args.no_hand:
            try:
                gripper.disconnect()
            except Exception as exc:  # noqa: BLE001
                print(f"{RED}hand disconnect failed: {exc}{RESET}")
        glove.close()


if __name__ == "__main__":
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    sys.exit(main())