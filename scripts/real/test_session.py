#!/usr/bin/env python3
"""Offline run of RealTeleopSession inside the supervisor's real TeleopSession loop.

    python scripts/real/test_session.py

No robot, hand, glove or headset: a fake arm (the TCP follows the servo command), the Quest's
DualHandInput fed with made-up hands, a fake keyboard and HUD, the glove and hand-stream fakes of
test_tactile_admittance.py. His session loop, safety limiter, wrist retargeter and recorder, and
our hand filter, success check and recorders are the real ones; h5py writes to a temp folder.
A scripted operator goes through whole episodes:

  1. at home: SPACE ignored, a 0.22 s pinch flicker (seen on the robot 2026-12-01) does not start,
     a held pinch alone does not start, pinch held >= 0.5 s + release engages without recording;
     the glove rest is relearned at the operator's pose after the ease-in + settle_s, then
     recording starts (rest_at_start, 2026-12-01); a lost hand or r while settling goes home;
  2. grasp + 17 cm lift -> saved by itself after 3 s; the file holds the demo with our keys;
  3. d deletes it; h homes; s mid-episode saves it as a manual success (2026-12-06), d deletes
     that too; r mid-episode discards and homes;
  4. the time limit and a tracking loss discard and home;
  5. two more successes reach one demo per K -> finished; q quits;
  6. K never appears on the status line;
  7. the tick log (--log): one row per tick, all fields (incl. the raw glove frame, float16, and
     the motor currents), the settling phase, and drift_report reads it.
Prints PASS / FAIL per check; exit code 1 if any fails.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import logging
import shutil
import tempfile
import socket
import threading
import time
from pathlib import Path

import h5py
import numpy as np

from quest_teleop2.config import RobotCfg, TaskCfg, TeleopCfg
from quest_teleop2.quest.quest_input import DualHandInput
from quest_teleop2.robot.rtde_io import ENABLE_SERVO
from quest_teleop2.tactile.contact import FingerRegions
from quest_teleop2.tactile.glove import TactileFrame
from tunable_comp_real.admittance import AdmittanceParams
from tunable_comp_real.force_stream import unpack
from tunable_comp_real.episodes import (FORMAT, DeletableRecorder, StiffnessRecorders, SuccessDetector,
                                        SuccessParams, demo_path)
from tunable_comp_real.hand_driver import MeasuredWujiHand2
from tunable_comp_real.hand_model import HandModel
from tunable_comp_real.session import DONE, FINISHED, RECORDING, SETTLING, WAITING, RealTeleopSession
from tunable_comp_real.tactile_admittance import TactileFingertipAdmittance
from tunable_comp_real.ticklog import DTYPES, FIELDS, TickLog

DT = 0.008
HOME = np.array([0.40, 0.0, 0.25, 0.0, 0.0, 0.0])    # TCP pose inside his default workspace box
results: list[tuple[bool, str]] = []


def check(ok: bool, text: str) -> None:
    results.append((bool(ok), text))


# ------------------------------------------------------------------------------------------------ #
# fakes
# ------------------------------------------------------------------------------------------------ #

class Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


class State:
    """The fields of RobotState the session and the limiter read."""

    def __init__(self, tcp: np.ndarray, t: float) -> None:
        self.actual_q = np.zeros(6)
        self.actual_qd = np.zeros(6)
        self.target_q = np.zeros(6)
        self.actual_tcp_pose = tcp.copy()
        self.actual_tcp_speed = np.zeros(6)
        self.timestamp = t
        self.is_faulted = False
        self.robot_mode = 7
        self.mode_name = "RUNNING"
        self.safety_flags = []


class Operator:
    """What the scripted operator does this tick."""

    def __init__(self) -> None:
        self.pinch = False          # left hand
        self.press = False          # something presses the thumb and index fingertips
        self.lift_y = 0.0           # right wrist height above its start, XR y = base z
        self.tracked = True         # right hand tracked
        self.keys: list[str] = []


def hand_joints(wrist: np.ndarray, pinch: bool) -> np.ndarray:
    j = np.zeros((25, 3)) + wrist
    j[9] = j[4] + np.array([0.01 if pinch else 0.10, 0.0, 0.0])   # thumb tip (4) to index tip (9)
    return j


class FakeArm:
    """TCP follows every servo pose command; receive() advances the clock and the operator."""

    def __init__(self, clock: Clock, quest: DualHandInput, op: Operator) -> None:
        self.clock, self.quest, self.op = clock, quest, op
        self.tcp = HOME.copy()
        self.rehomes = 0
        self.script = None
        self._servo_running = True

    def receive(self) -> State:
        self.clock.t += DT
        if self.script is not None:
            try:
                next(self.script)
            except StopIteration:
                self.script = None
                self.op.keys.append("q")
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        if self.op.tracked:
            self.quest.update_hand("right", hand_joints(np.array([0.0, self.op.lift_y, 0.0]), False), quat)
        else:
            self.quest.clear_hand("right")
            self.op.tracked = True
        self.quest.update_hand("left", hand_joints(np.array([0.3, 0.0, 0.0]), self.op.pinch), quat)
        return State(self.tcp, self.clock.t)

    def command(self, pose, enable) -> None:
        if enable == ENABLE_SERVO:
            self.tcp = np.asarray(pose, dtype=float).copy()

    def hold(self) -> None:
        pass

    def rehome(self) -> State:
        self.tcp = HOME.copy()
        self.rehomes += 1
        return State(self.tcp, self.clock.t)

    def stop_servo(self) -> None:
        self._servo_running = False

    def start_servo(self) -> None:
        self._servo_running = True


class FakeServer:
    def __init__(self) -> None:
        self.banners: list[str] = []

    def banner(self, text, kind="info") -> None:
        self.banners.append(text)

    def update_hud(self, **kw) -> None:
        pass

    def haptic(self, *a) -> None:
        pass


class FakeKeyboard:
    def __init__(self, op: Operator) -> None:
        self.op = op

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def drain(self) -> list[str]:
        return []

    def poll(self) -> list[str]:
        keys, self.op.keys = self.op.keys, []
        return keys


class FakeGlove:
    """A new frame every call; `press` adds pressure on the thumb, index and middle fingertips
    (index + middle make a grasp since 2026-12-07)."""

    def __init__(self, tips: FingerRegions, op: Operator) -> None:
        self.info = {"rate_hz": 117.0, "serial": "FAKE"}
        self.lost = False
        self.op = op
        self.rng = np.random.default_rng(0)
        self.base = self.rng.uniform(0.05, 0.2, (24, 32)).astype(np.float32)
        self.grip = np.zeros((24, 32), np.float32)
        for name in ("thumb", "index", "middle"):
            self.grip[tips.masks[tips.names.index(name)]] = 0.15
        self.seq = 0

    def latest(self) -> TactileFrame:
        self.seq += 1
        p = self.base + (self.grip if self.op.press else 0) + self.rng.normal(0, 0.0005, (24, 32)).astype(np.float32)
        return TactileFrame(p, self.seq, 0, time.monotonic())


class FakeStreamHand(MeasuredWujiHand2):
    """Dry-run driver whose measured angles are the last command (a perfect hand)."""

    def __init__(self, limits) -> None:
        super().__init__(limits, dry_run=True)

    def _read_positions(self):
        return np.asarray(self.to_radians(self._value)).reshape(5, 4)


# ------------------------------------------------------------------------------------------------ #
# the scripted operator
# ------------------------------------------------------------------------------------------------ #

def operator(sess: RealTeleopSession, op: Operator, arm: FakeArm, files, clock: Clock, u_ref: np.ndarray):
    def wait(cond, limit=3000):
        for _ in range(limit):
            if cond():
                return
            yield
        raise TimeoutError("operator script waited too long")

    def ticks(n):
        for _ in range(n):
            yield

    def gate():
        yield from wait(lambda: sess.phase == WAITING and sess.hand_filter.ready)
        op.pinch = True
        yield from ticks(80)                          # 0.64 s, longer than the 0.5 s minimum
        op.pinch = False
        yield from wait(lambda: sess.phase == RECORDING, limit=1000)   # ease, settle, glove rest

    def lift():
        op.press = True
        yield from ticks(25)
        for i in range(300):                          # wrist up 17 cm over 2.4 s
            op.lift_y = 0.17 * (i + 1) / 300
            yield
        yield from wait(lambda: sess.phase != RECORDING, limit=1500)

    def put_down():
        op.press = False
        for i in range(100):
            op.lift_y = 0.17 * (1 - (i + 1) / 100)
            yield

    # 1. at home
    yield from ticks(20)
    check(sess.phase == WAITING and not sess.engaged and not sess.hand_filter.ready,
          "at home: waiting, disengaged, glove learning its rest")
    op.keys.append(" ")
    yield from ticks(10)
    check(not sess.engaged, "SPACE while waiting is ignored")
    yield from wait(lambda: sess.hand_filter.ready)
    neutral = np.asarray(sess.gripper.neutral_pose)
    check(np.allclose(sess.gripper._value, neutral, atol=1e-6), "at home the hand holds the neutral pose")
    op.pinch = True                                   # the flicker from the robot log: 0.22 s
    yield from ticks(28)
    op.pinch = False
    yield from ticks(20)
    check(sess.phase == WAITING and not sess.recording, "a 0.22 s pinch flicker + release: not started")
    op.pinch = True
    yield from ticks(80)
    check(sess.phase == WAITING and not sess.recording, "pinch held 0.64 s: not started yet")
    op.pinch = False
    yield from ticks(5)
    check(sess.phase == SETTLING and sess.engaged and not sess.recording and sess.hand_filter.ready,
          "... released: engaged, settling, not recording yet")
    t_engage = clock.t
    yield from wait(lambda: sess.hand_filter.learning, limit=400)
    waited = clock.t - t_engage
    at_rest = np.asarray(sess.gripper._value).copy()
    check(abs(waited - (sess.ENGAGE_EASE_S + sess.settle_s)) < 0.05 and not sess.recording
          and np.allclose(at_rest, u_ref, atol=1e-6) and not np.allclose(at_rest, neutral, atol=1e-3),
          f"rest relearned {waited:.2f} s after the release, at the operator's pose (not neutral)")
    yield from wait(lambda: sess.phase == RECORDING, limit=400)
    rest_s = clock.t - t_engage - waited
    check(sess.recording and sess.engaged and sess.hand_filter.ready and 1.5 < rest_s < 2.5,
          f"... glove ready after {rest_s:.2f} s of rest: recording")

    # 2. a successful lift
    yield from lift()
    check(sess.phase == DONE and sess.recorder.n_saved == 1, "grasp + lift 17 cm: saved by itself")
    k1 = sess.k
    with h5py.File(demo_path(files, k1), "r") as f:
        d = f["data/demo_0"]
        T = int(d.attrs["num_samples"])
        ok = (d["actions"].shape == (T, 26) and d["obs/fingertip_force"].shape == (T, 5)
              and d["extra/hand_q_cmd_ticks"].shape == (T, 5, 20)
              and float(d.attrs["max_lift_m"]) >= 0.15 and np.allclose(d.attrs["stiffness"], k1)
              and abs(float(d.attrs["duration_s"]) - T * 0.04) < 0.2)
        dur = float(d.attrs["duration_s"])
    check(ok, f"the demo: {T} samples ({dur:.1f} s), actions (T, 26), per-tick extra, K and max lift stored")
    yield from put_down()

    # 3. d, h, r, s
    op.keys.append("d")
    yield from ticks(5)
    check(sess.recorder.n_saved == 0, "d: the demo deleted")
    rehomes = arm.rehomes
    op.keys.append("h")
    yield from ticks(5)
    check(arm.rehomes == rehomes + 1 and sess.phase == WAITING, "h: homed, waiting for the next episode")
    yield from gate()
    yield from ticks(250)                    # 2 s recorded: his recorder refuses < 10 frames
    op.keys.append("s")
    yield from ticks(5)
    saved = sess.phase == DONE and sess.recorder.n_saved == 1
    with h5py.File(demo_path(files, sess.k), "r") as f:
        a = f["data/demo_0"].attrs
        src, grasped = str(a.get("success_source", "")), bool(a.get("success_grasped_at_save", True))
    check(saved and src == "manual" and not grasped,
          "s during an episode: saved as a manual success (source and grasp state stored)")
    op.keys.append("d")
    yield from ticks(5)
    op.keys.append("h")
    yield from ticks(5)
    check(sess.recorder.n_saved == 0 and sess.phase == WAITING and arm.rehomes == rehomes + 2,
          "d deletes the manual demo, h homes")
    yield from gate()
    op.keys.append("r")
    yield from ticks(5)
    check(sess.phase == WAITING and arm.rehomes == rehomes + 3 and sess.recorder.n_saved == 0
          and not sess.recording, "r: discarded and homed")

    # settling interrupted: r, then a lost right hand -> home, nothing recorded
    for how in ("r", "lost"):
        yield from wait(lambda: sess.phase == WAITING and sess.hand_filter.ready)
        op.pinch = True
        yield from ticks(80)
        op.pinch = False
        yield from ticks(100)
        before = arm.rehomes
        in_settle = sess.phase == SETTLING
        if how == "r":
            op.keys.append("r")
        else:
            op.tracked = False
        yield from ticks(5)
        check(in_settle and sess.phase == WAITING and arm.rehomes == before + 1 and not sess.recording
              and sess.recorder.n_saved == 0, f"settling interrupted ({how}): home, nothing recorded")
    rehomes = arm.rehomes - 2

    # 4. time limit, tracking loss
    yield from gate()
    yield from wait(lambda: sess.phase != RECORDING, limit=int(sess.time_limit_s / DT) + 50)
    check(sess.phase == WAITING and arm.rehomes == rehomes + 3 and sess.recorder.n_saved == 0,
          f"time limit ({sess.time_limit_s:g} s): discarded and homed")
    yield from gate()
    yield from ticks(20)
    op.tracked = False
    yield from ticks(3)
    check(sess.phase == WAITING and arm.rehomes == rehomes + 4 and sess.recorder.n_saved == 0,
          "right hand's tracking lost: discarded and homed")

    # 5. two successes: one demo per K
    yield from gate()
    yield from lift()
    yield from put_down()
    op.keys.append("h")
    yield from ticks(5)
    yield from gate()
    yield from lift()
    check(sess.phase == FINISHED and sess.recorder.counts == {150.0: 1, 500.0: 1},
          f"one demo per K: finished ({sess.recorder.counts})")
    yield from put_down()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"))
    ap.add_argument("--urdf", type=Path, default=None)
    ap.add_argument("--keep", type=Path, default=None, metavar="DIR",
                    help="copy the demo files and the tick log here (e.g. to try inspect_real.py on them)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)
    model = HandModel(args.urdf)
    regions = args.regions
    tips = FingerRegions.load(regions)
    op = Operator()
    clock = Clock()
    quest = DualHandInput(TeleopCfg().gripper, pinch_freezes=True, drive_side="right")
    arm = FakeArm(clock, quest, op)
    gripper = FakeStreamHand((model.lower, model.upper))
    filt = TactileFingertipAdmittance(FakeGlove(tips, op), gripper, model, tips, AdmittanceParams(),
                                      regions_path=regions, ticks_per_record=5)
    task = TaskCfg(name="real_lift", starts=["home"], goals=["lift"])
    u_ref = model.to_normalised(np.tile([0.4, 0.0, 0.4, 0.4], 5))
    out = io.StringIO()
    # force display stream (force_stream.py, 2026-12-10): a listener as scripts/real/force_display.py
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.2)
    rx_port = rx.getsockname()[1]
    received: list = []
    rx_stop = threading.Event()

    def listen() -> None:
        while not rx_stop.is_set():
            try:
                received.append(unpack(rx.recv(64)))
            except socket.timeout:
                pass

    rx_thread = threading.Thread(target=listen, daemon=True)
    rx_thread.start()
    with tempfile.TemporaryDirectory() as tmp:
        files = Path(tmp)
        rec = StiffnessRecorders({k: DeletableRecorder(
            demo_path(files, k), task, {"format": FORMAT, "split": "train", "stiffness": k, "task": "real_lift"},
            action_hz=25.0, more_obs_keys=filt.OBS_KEYS, more_extra_keys=filt.EXTRA_KEYS)
            for k in (150.0, 500.0)}, target_per_k=1)
        sess = RealTeleopSession(
            arm=arm, quest=quest, server=FakeServer(), robot_cfg=RobotCfg(), teleop_cfg=TeleopCfg(),
            task_cfg=task, gripper=gripper, recorder=rec, hand_retargeter=lambda joints: u_ref,
            hand_filter=filt, k_values=[150.0, 500.0], success=SuccessDetector(SuccessParams(0.5)),
            rng=np.random.default_rng(0), time_limit_s=8.0, park_s=0.02,
            episode_attrs={"cube_spot": "test"}, clock=clock, tick_log=TickLog(), force_port=rx_port)
        sess.keyboard = FakeKeyboard(op)
        arm.script = operator(sess, op, arm, files, clock, u_ref)
        sess.prepare()
        with contextlib.redirect_stdout(out):
            sess.run()
        log_path = sess.tick_log.save(files / "ticks.npz")
        if args.keep is not None:
            args.keep.mkdir(parents=True, exist_ok=True)
            for src in files.iterdir():
                shutil.copy2(src, args.keep / src.name)
        with np.load(log_path) as z:
            log = {k: z[k] for k in z.files}
    time.sleep(0.3)
    rx_stop.set()
    rx_thread.join()
    rx.close()
    text = out.getvalue()
    status_lines = [s.split("\n")[0] for s in text.split("\r") if s.startswith("[")]
    check(len(status_lines) > 0 and not any("150" in s or "500" in s or "K =" in s for s in status_lines),
          f"K never on the status line ({len(status_lines)} lines checked)")
    n = len(log["t"])
    check(n > 1000 and all(log[k].shape == (n, *shape) for k, shape in FIELDS.items())
          and all(log[k].dtype == dt for k, dt in DTYPES.items()),
          f"tick log: {n} ticks, every field with its shape (glove {log['glove'].dtype})")
    check(np.all(np.diff(log["t"]) > 0) and set(np.unique(log["phase"])) == {0, 1, 2, 3, 4},
          "tick log: time increasing, phases 0-4 (4 = settling)")
    seq = log["glove_seq"][np.isfinite(log["glove_seq"])]
    check(np.all(np.diff(seq) >= 0) and np.isfinite(log["glove"][-1]).all(),
          "tick log: raw glove frames with their sequence numbers")
    by_t = {p[0]: p for p in received if p is not None}
    matched = [i for i, t in enumerate(log["t"]) if t in by_t]
    same = all(np.allclose(by_t[log["t"][i]][1], log["force"][i], atol=1e-5)
               and by_t[log["t"][i]][2] == log["phase"][i] for i in matched)
    check(len(received) == len(by_t) and len(matched) >= 0.95 * n and same,
          f"force display stream: {len(matched)}/{n} ticks received, forces and phase as in the tick log")
    spec = importlib.util.spec_from_file_location("drift_report", Path(__file__).with_name("drift_report.py"))
    drift = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drift)
    kinds = {k for k, _, _ in drift.segments(log, 1.0)}
    lines = drift.report(log, 1.0)
    check({"home", "following"} <= kinds and any("TCP measured" in line for line in lines),
          f"drift_report reads the log (stretches: {sorted(kinds)})")
    print("RealTeleopSession in his TeleopSession loop, scripted operator:")
    for ok, msg in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    failures = sum(not ok for ok, _ in results)
    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) FAILED'}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())