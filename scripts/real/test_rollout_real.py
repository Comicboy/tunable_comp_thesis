#!/usr/bin/env python3
"""Offline checks of scripts/real/rollout_real.py (no robot, no hand, no glove, no GPU).

    python scripts/real/test_rollout_real.py --urdf <right.urdf> [--demos /tmp/demos_t]

Fakes: a joint-space arm (the TCP height follows shoulder_lift), the session test's glove and hand
(test_session.py: the glove presses thumb + index while the hand is commanded closed), his real
JointLimiter, our real TactileFingertipAdmittance with K = inf, and a fake policy server on a real
TCP socket speaking policy_server.py's protocol (images as base64 JPEG, decoded and checked).

  1. AsyncPolicy: one request at a time, the reply taken once, a server error comes back as a reply;
  2. episode 0 (K = 150): home, SPACE, the hand eased to the demos' start pose (2026-12-11; no
     policy call before GO), glove rest relearned, the policy lifts -> automatic success; the server saw the 38-number state with
     log10 K last, the TCP position, the wrist image at its size; the hand got exactly the
     policy's command (K = inf passes it through); the arm never moved faster than the limiter
     allows; episode_0.npz written;
  3. episode 1 (K = 500): the server fails mid-episode -> aborted with the reason, arm held;
     with --redo-aborted 1 (2026-12-11) the slot is repeated at once with the same K: episode 2
     (K = 500): f -> failure;
  4. episode 3 (K = 150): f -> failure; then q -> results.json with four episodes;
  5. offline mode (--demos: files from test_session.py --keep) runs and compares.
Prints PASS / FAIL per check; exit code 1 if any fails.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import io
import json
import logging
import socket
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from quest_teleop2.config import SafetyCfg
from quest_teleop2.robot.rtde_io import ENABLE_HOLD, ENABLE_SERVO_JOINT
from quest_teleop2.robot.safety import JointLimiter
from quest_teleop2.tactile.contact import FingerRegions
from tunable_comp_real.admittance import AdmittanceParams
from tunable_comp_real.episodes import SuccessDetector, SuccessParams
from tunable_comp_real.hand_model import HandModel
from tunable_comp_real.policy_io import STATE_DIM
from tunable_comp_real.tactile_admittance import TactileFingertipAdmittance

HERE = Path(__file__).resolve().parent
DT = 0.008
HOME_Q = np.array([0.0, -1.6, 2.1, -0.5, 1.57, 0.0])
IMG = (48, 64, 3)
START_U = np.full(20, 0.1)      # the demos' start pose given to the episodes (0..1)
results: list[tuple[bool, str]] = []


def check(ok: bool, text: str) -> None:
    results.append((bool(ok), text))


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


roll = load("rollout_real")
ts = load("test_session")          # its fakes: Clock, Operator, FakeGlove, FakeStreamHand


# ------------------------------------------------------------------------------------------------ #
# fakes
# ------------------------------------------------------------------------------------------------ #

class State:
    def __init__(self, q: np.ndarray, t: float) -> None:
        self.actual_q = q.copy()
        self.actual_qd = np.zeros(6)
        self.target_q = q.copy()
        self.actual_tcp_pose = np.array([0.5, 0.1, 0.30 + (q[1] - HOME_Q[1]), 0, 3.14, 0])
        self.timestamp = t
        self.is_faulted = False
        self.safety_flags = []


class FakeArm:
    """Joint targets are reached at once; receive() advances the clock and the script."""

    def __init__(self, clock, op, gripper) -> None:
        self.clock, self.op, self.gripper = clock, op, gripper
        self.q = HOME_Q.copy()
        self.script = None
        self.homes = self.holds = 0
        self.sent: list[np.ndarray] = []
        self.segments: list[list[np.ndarray]] = []

    def receive(self) -> State:
        self.clock.t += DT
        if self.script is not None:
            try:
                next(self.script)
            except StopIteration:
                self.script = None
        self.op.press = float(np.mean(self.gripper._value)) > 0.5      # a closed hand presses the glove
        return State(self.q, self.clock.t)

    def command(self, q, enable) -> None:
        if enable == ENABLE_SERVO_JOINT:
            self.q = np.asarray(q, float).copy()
            self.sent.append(self.q.copy())
        elif enable == ENABLE_HOLD:
            self.hold()

    def hold(self) -> None:
        self.holds += 1

    def move_home(self) -> None:
        self.q = HOME_Q.copy()
        self.homes += 1
        self.segments.append(self.sent)       # servo targets between two homings
        self.sent = []

    def stop_servo(self) -> None:
        pass

    def start_servo(self) -> None:
        pass


class FakeRig:
    names = ["static", "wrist"]

    def grab(self):
        rng = np.random.default_rng(int(time.monotonic() * 1e6) % 1000)
        return [rng.integers(0, 255, IMG, dtype=np.uint8) for _ in self.names], 0.01


class FakeKeyboard:
    def __init__(self, op) -> None:
        self.op = op

    def poll(self) -> list[str]:
        keys, self.op.keys = self.op.keys, []
        return keys


class FakeServer:
    """policy_server.py's protocol on a real socket. The policy: hand closes, then the arm lifts
    (shoulder_lift +0.2 rad = TCP +20 cm over 2 s); `fail_at` = an error on that act call."""

    def __init__(self, model: HandModel) -> None:
        self.model = model
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.calls, self.requests, self.fail_at = 0, [], None
        self.closed_u = np.full(20, 0.7)
        threading.Thread(target=self._serve, daemon=True).start()

    def action(self) -> list[float]:
        c = self.calls
        arm = HOME_Q + np.array([0, 0.2 * min(1.0, max(0, c - 25) / 50), 0, 0, 0, 0])
        hand = self.model.to_radians(self.closed_u if c >= 10 else np.full(20, 0.2))
        return np.concatenate([arm, hand]).tolist()

    def _serve(self) -> None:
        conn, _ = self.srv.accept()
        with conn, conn.makefile("rw", encoding="utf-8") as f:
            for line in f:
                req = json.loads(line)
                if req["cmd"] == "info":
                    rep = {"policy": "fake", "checkpoint": "/x/run1/checkpoints/last/pretrained_model",
                           "state_dim": STATE_DIM, "env_state_dim": 3, "images": {"wrist": [3, IMG[0], IMG[1]]},
                           "action_dim": 26, "chunk_size": 100, "temporal_ensemble_coeff": 0.01}
                elif req["cmd"] == "reset":
                    self.calls = 0
                    rep = {"ok": True}
                else:
                    import cv2
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(req["images"]["wrist"]), np.uint8), cv2.IMREAD_COLOR)
                    self.requests.append({"state": req["state"], "env": req.get("env_state"),
                                          "img": None if img is None else img.shape, "cams": sorted(req["images"])})
                    self.calls += 1
                    if self.fail_at is not None and self.calls == self.fail_at:
                        rep = {"error": "RuntimeError: CUDA out of memory (fake)"}
                    else:
                        rep = {"action": self.action(), "infer_ms": 3.0, "replanned": True}
                f.write(json.dumps(rep) + "\n")
                f.flush()


class SyncPolicy(roll.AsyncPolicy):
    """AsyncPolicy's interface, answered within the same tick (the fake clock does not run in real
    time, so a real worker thread would look late). AsyncPolicy itself: section 1."""

    def __init__(self, client) -> None:
        self.client, self._reply, self._busy = client, None, False

    def submit(self, req, frames=None) -> bool:
        req = dict(req)
        if frames:
            req["images"] = {c: roll.jpeg_b64(f) for c, f in frames.items()}
        try:
            self._reply = self.client.call(**req)
        except RuntimeError as exc:
            self._reply = {"error": str(exc)}
        self._reply["round_trip_ms"] = 0.5
        return True

    def take(self):
        rep, self._reply = self._reply, None
        return rep

    def close(self) -> None:
        self.client.close()


# ------------------------------------------------------------------------------------------------ #

def async_policy(model) -> None:
    print("1. AsyncPolicy")
    server = FakeServer(model)
    client = roll.PolicyClient(f"127.0.0.1:{server.port}")
    p = roll.AsyncPolicy(client)
    req = {"cmd": "act", "state": [0.0] * STATE_DIM, "env_state": [0.0] * 3}
    frames = {"wrist": np.zeros(IMG, np.uint8)}
    ok1 = p.submit(req, frames)
    ok2 = p.submit(req, frames)
    check(ok1 and not ok2, "a second request while one runs is refused")
    rep = None
    for _ in range(200):
        rep = p.take()
        if rep is not None:
            break
        time.sleep(0.005)
    check(rep is not None and len(rep["action"]) == 26 and p.take() is None and not p.busy,
          f"the reply arrives once ({rep and round(rep['round_trip_ms'], 1)} ms round trip)")
    check(server.requests[-1]["img"] == IMG and server.requests[-1]["cams"] == ["wrist"],
          "the frame went as a JPEG the server decodes, at its size")
    server.fail_at = server.calls + 1
    p.submit(req, frames)
    for _ in range(200):
        rep = p.take()
        if rep is not None:
            break
        time.sleep(0.005)
    check(rep is not None and "error" in rep and "CUDA" in rep["error"], "a server error comes back as a reply")
    p.close()


def start_pose() -> None:
    print("0. start pose from demo files")
    import h5py
    with tempfile.TemporaryDirectory() as tmp:
        files = {"lift_K100.hdf5": (0.1, 0.2), "lift_K300.hdf5": (0.6,)}
        for name, firsts in files.items():
            with h5py.File(Path(tmp) / name, "w") as f:
                for j, u0 in enumerate(firsts):
                    a = np.zeros((10, 26))
                    a[0, 6:] = u0              # first sample: the start pose
                    a[1:, 6:] = 0.9            # later samples: closed (must not count)
                    f.create_dataset(f"data/demo_{j}/actions", data=a)
        u, n, _ = roll.demo_start_pose(sorted(Path(tmp).glob("lift_K*.hdf5")))
    check(n == 3 and u.shape == (20,) and np.allclose(u, 0.2),
          f"start pose = per joint the median first hand command over all files ({n} demos -> {u[0]:.2f})")
    try:
        roll.demo_start_pose([])
        refused = False
    except ValueError:
        refused = True
    check(refused, "no demo files -> refused")


def episodes(args, model) -> None:
    print("2-4. episodes on fake hardware")
    op, clock = ts.Operator(), ts.Clock()
    tips = FingerRegions.load(args.regions)
    gripper = ts.FakeStreamHand((model.lower, model.upper))
    filt = TactileFingertipAdmittance(ts.FakeGlove(tips, op), gripper, model, tips, AdmittanceParams(),
                                      regions_path=args.regions, ticks_per_record=5)
    filt.set_stiffness(np.inf)
    server = FakeServer(model)
    client = roll.PolicyClient(f"127.0.0.1:{server.port}")
    info = client.call(cmd="info")
    arm = FakeArm(clock, op, gripper)
    limiter = JointLimiter(SafetyCfg(), DT)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "run"
        r = roll.Rollout(arm=arm, gripper=gripper, hand_filter=filt, limiter=limiter, policy=SyncPolicy(client),
                         keyboard=FakeKeyboard(op), rig=FakeRig(), cameras=list(info["images"]), env_kind="tcp",
                         success=SuccessDetector(SuccessParams()), time_limit_s=20.0, settle_s=0.2,
                         ticks_per_record=5, dt=DT, out_dir=out, late_limit_s=1.0, start_u=START_U,
                         park_s=0.01, clock=clock)
        seen = {}

        def script():
            def wait(cond, limit=6000):
                for _ in range(limit):
                    if cond():
                        return
                    yield
                raise TimeoutError("script waited too long")
            # episode 0: SPACE, then the policy lifts by itself
            yield from wait(lambda: r.phase == "waiting")
            seen["rest_ready_at_home"] = filt.ready
            op.keys.append(" ")
            yield from wait(lambda: r.phase == "running")
            seen["calls_before_go"] = len(server.requests)
            seen["u_at_go"] = r.u_hand.copy()
            yield from wait(lambda: r.phase == "done")
            seen["sent_last"] = gripper._value.copy()
            for _ in range(5):
                yield
            op.keys.append("h")
            # episode 1: the server fails on its 30th call
            yield from wait(lambda: r.phase == "waiting")
            server.fail_at = 30
            op.keys.append(" ")
            yield from wait(lambda: r.phase == "done")
            seen["holds_after_abort"] = arm.holds
            server.fail_at = None
            op.keys.append("h")
            # episode 2: the aborted slot again (same K), f after 1 s
            yield from wait(lambda: r.phase == "waiting")
            op.keys.append(" ")
            yield from wait(lambda: r.phase == "running")
            for _ in range(125):
                yield
            op.keys.append("f")
            yield from wait(lambda: r.phase == "done")
            for _ in range(5):
                yield
            op.keys.append("h")
            # episode 3: f after 1 s
            yield from wait(lambda: r.phase == "waiting")
            op.keys.append(" ")
            yield from wait(lambda: r.phase == "running")
            for _ in range(125):
                yield
            op.keys.append("f")
            yield from wait(lambda: r.phase == "done")
            for _ in range(5):
                yield
            op.keys.append("q")

        arm.script = script()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r.run([150.0, 500.0, 150.0], {"test": True}, redo_aborted=1)
        res = r.results
        check([x["outcome"] for x in res] == ["success", "aborted", "failure", "failure"],
              f"outcomes {[x['outcome'] for x in res]} (success, aborted, failure, failure)")
        check([x["stiffness"] for x in res] == [150.0, 500.0, 500.0, 150.0] and [x["episode"] for x in res] == [0, 1, 2, 3],
              "the aborted slot repeated at once with the same K (--redo-aborted), episodes numbered by run order")
        e0 = res[0]
        check(e0["success_source"] == "auto" and e0["max_lift_m"] >= 0.15 and 3.0 < e0["duration_s"] < 12.0,
              f"episode 0: automatic success, lift {100 * e0['max_lift_m']:.1f} cm after {e0['duration_s']:.1f} s")
        reqs = server.requests
        st = np.array([q["state"] for q in reqs])
        check(st.shape[1] == STATE_DIM and np.allclose(st[: e0["samples"], -1], np.log10(150.0)),
              f"the server got the 38-number state with log10 K = {st[0, -1]:.3f} last")
        check(all(q["img"] == IMG and q["cams"] == ["wrist"] for q in reqs) and all(len(q["env"]) == 3 for q in reqs),
              "every request: the wrist frame (decoded at its size, the static camera not sent) and the TCP position")
        u_policy = model.to_normalised(np.asarray(server.action()[6:]))
        check(np.allclose(seen["sent_last"], u_policy, atol=1e-9),
              "the hand got exactly the policy's command (K = inf passes it through)")
        steps = np.concatenate([np.abs(np.diff(np.array(seg), axis=0)).max(axis=1)
                                for seg in arm.segments + [arm.sent] if len(seg) > 1])
        check(steps.max() <= SafetyCfg().max_joint_speed * DT + 1e-9,
              f"arm never faster than the limiter allows ({steps.max() / DT:.2f} rad/s max)")
        check(seen.get("rest_ready_at_home") and seen.get("calls_before_go", -1) == 0,
              "glove rest learned at home; no policy call before GO")
        check(np.allclose(seen.get("u_at_go", np.nan), START_U),
              "at GO the hand command is the demos' start pose (eased in from the parking pose)")
        z = np.load(out / "episode_0.npz")
        n = int(e0["samples"])
        check(z["sample_state"].shape == (n, STATE_DIM) and z["sample_action"].shape == (n, 26)
              and z["sample_env"].shape == (n, 3) and len(z["tick_t"]) >= 5 * n - 5,
              f"episode_0.npz: {n} samples (state, env, action), {len(z['tick_t'])} ticks")
        check(abs(n - e0["duration_s"] * 25) <= 3, f"25 Hz policy steps ({n} in {e0['duration_s']:.2f} s)")
        e1 = res[1]
        check("CUDA" in e1["reason"] and seen["holds_after_abort"] > 0, f"episode 1 aborted: {e1['reason']!r}, arm held")
        check(res[2]["reason"] == "f" and res[3]["reason"] == "f", "episodes 2 and 3: f -> failure")
        saved = json.loads((out / "results.json").read_text())
        check(len(saved["episodes"]) == 4 and saved["settings"]["test"], "results.json: settings and 4 episodes")
        check(arm.homes == 4, f"homed before every episode ({arm.homes})")
        text = buf.getvalue()
        check("HOLD STILL" in text or "█" in text, "HOLD STILL / GO shown")


def offline_mode(args, model) -> None:
    if args.demos is None:
        return
    print("5. offline mode")
    files = sorted(Path(args.demos).glob("lift_K*.hdf5"))
    server = FakeServer(model)
    client = roll.PolicyClient(f"127.0.0.1:{server.port}")
    info = client.call(cmd="info")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = roll.offline(files, _NoImageClient(client), info, "tcp", [], None)
    except Exception as exc:  # noqa: BLE001
        rc, buf = 1, io.StringIO(str(exc))
    text = buf.getvalue()
    check(rc == 0 and text.count("samples") == len(files) and "mean over" in text,
          f"offline: {len(files)} demos compared ({text.strip().splitlines()[-1] if text.strip() else 'no output'})")


class _NoImageClient:
    """Adds a dummy frame to each act request (the fake server always wants the wrist image)."""

    def __init__(self, client) -> None:
        self.client = client
        self.img = roll.jpeg_b64(np.zeros(IMG, np.uint8))

    def call(self, **req):
        if req.get("cmd") == "act":
            req["images"] = {"wrist": self.img}
        return self.client.call(**req)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"))
    ap.add_argument("--demos", type=Path, default=None, help="folder with test_session.py --keep files")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)
    model = HandModel(args.urdf)
    start_pose()
    async_policy(model)
    episodes(args, model)
    offline_mode(args, model)
    for ok, msg in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    failures = sum(not ok for ok, _ in results)
    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) FAILED'}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())