#!/usr/bin/env python3
"""Runs a trained policy on the real UR5e + Wuji Hand 2 (or offline on recorded demos).

    # 1. the policy server (lerobot env; on this PC, or a GPU PC with --host 0.0.0.0):
    python scripts/il/policy_server.py --policy <run>/checkpoints/last/pretrained_model --temporal_ensemble 0.01
    # 2a. offline first: the policy on recorded validation demos, no robot (does the chain agree?)
    python scripts/real/rollout_real.py --offline logs/real/demos_val/lift_K*.hdf5
    # 2b. on the robot: 5 episodes per K, K in random order, K given to the policy
    python scripts/real/rollout_real.py --stiffness 100 175 300 --episodes 5 --dataset logs/real/datasets/k2_tcp

The real counterpart of scripts/il/rollout_policy.py. As in simulation, the policy performs the
admittance itself: its hand action is the command q_cmd, sent to the drives with no law underneath
(our hand filter runs with K = inf, so it only reads the glove and the measured hand and passes the
command through, clipped to the command range). K reaches the policy only as log10 K in its state.

What the policy sees and outputs: tunable_comp_real/policy_io.py, the same functions the converter
used, so training and robot build the state identically: arm q, q_dot (RTDE), measured hand q
(rad), fingertip force (glove -> map -> floor -> calibration, as recorded), log10 K; the TCP
position as environment state and the camera frames (JPEG, quality 90, as recorded) if the policy
was trained with them (read from the server's info).

State kind (2026-12-08): the server's state length says which layout the policy was trained on,
full (38, with the 5 fingertip forces) or noforce (33, without them; convert_real_to_lerobot.py
--state noforce); --dataset also checks it against conversion.json. The glove is read, logged and
used for the success rule in both: a noforce policy only does not get the force in its state, so
its forces are measured exactly as the others' and the demos'.

Timing (as recorded): the servo loop runs at 125 Hz, the policy at 25 Hz (every 5th tick). The
observation of a record tick goes to the server on a worker thread, so the servo loop never waits
for the network or the GPU; the reply's arm target is approached by linear interpolation over the
next 5 ticks (as his replay_demo.py), its hand command is sent from the tick it arrives (1-2 ticks
later than during recording). A record tick whose previous request is still running is skipped and
counted; --late-limit seconds of that stops the episode.

Safety (on top of the pendant and the e-stop): his JointLimiter on every arm target (speed,
acceleration, jump rejection; a policy's far target is approached at the speed cap), his
UR5eArm (workspace box on the targets, measured-TCP and force guards on every tick); the episode
stops (arm held, fingers keep their last command) on the time limit, a lost glove, a server error
or too many late replies. Keys: s success, f failure, r stop (not counted), SPACE stop too,
h next episode (fingers park, arm homes), q quit. The hand has no e-stop: before h or q take the
object out of the hand.

Episode (mirrors the recording, notes_real_setup.md section 8):
  1. home: fingers park, arm to home_q, glove rest learned (touch nothing);
  2. place the object on its marked spot, SPACE;
  3. the hand is eased over 0.8 s from the parking pose to the demos' start pose (the median hand
     command of the first recorded sample over the --start-demos files: the operator's open hand,
     where every demo started after the settling), the glove rest is relearned there after
     --settle s (as rest_at_start in the recording: HOLD STILL); the policy's first request is
     the first record tick after GO, from the state every demo started in.
     (Until 2026-12-11 the hand was eased to the policy's answer at the parking pose instead; that
     pose, 0.20 rad on every flexion joint, never occurs at home in the demos (fingers 2-5 started
     at 0.04-0.05 rad), the policy answered with about half the grip, the hand closed during HOLD
     STILL and the arm lifted an empty hand: 0/40. scripts/real/start_pose_check.py.)
  4. the policy runs from the first record tick; success = the recorder's rule (index in contact,
     0.3 N, TCP 15 cm above the episode's lowest point for 3 s), or s; failure on f or the time
     limit;
  5. the arm holds, the fingers hold their last command: take the object, then h.

Output (--out, default logs/real/rollouts/<tag>_<time>/): results.json (settings, one entry per
episode: K, outcome, how it ended, duration, lift, hold forces, late replies, inference times) and
episode_<i>.npz (every sample: state, environment state, action, inference time; every tick: arm
q, target sent, TCP, hand command and measured q, forces, limiter flags).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import importlib.util
import json
import logging
import math
import socket
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np

from tunable_comp_real.episodes import SuccessDetector, SuccessParams, k_name
from tunable_comp_real.hand_model import FINGERS
from tunable_comp_real.policy_io import (ENV_STATES, STATE_KINDS, JointRange, action_arrays, env_state_arrays,
                                         env_state_now, split_action, state_arrays, state_dim, state_kind_from_dim,
                                         state_now)

RED, YELLOW, GREEN, BOLD, RESET = "\033[31m", "\033[33m", "\033[32m", "\033[1m", "\033[0m"
ENGAGE_EASE_S = 0.8        # as his TeleopSession.ENGAGE_EASE_S
PARK_S = 1.0               # as record_real.PARK_S
JPEG_QUALITY = 90          # his EpisodeRecorder's default, used for every recorded frame


# ------------------------------------------------------------------------------------------------ #
# the start pose
# ------------------------------------------------------------------------------------------------ #

def demo_start_pose(files: list[Path]) -> tuple[np.ndarray, int, np.ndarray]:
    """The hand pose every demo started from: per joint the median of the hand command (0..1, as
    sent to the drives) at the first recorded sample, over all demos in `files`. Returns (u (20,),
    the number of demos, the interquartile range per joint)."""
    first = []
    for path in files:
        with h5py.File(path, "r") as f:
            for name in (k for k in f["data"] if k.startswith("demo_")):
                a = np.asarray(f["data"][name]["actions"][0], float)
                first.append(a[-20:])
    if not first:
        raise ValueError(f"no demos in {[str(p) for p in files]}")
    U = np.stack(first)
    q25, q75 = np.percentile(U, [25, 75], axis=0)
    return np.clip(np.median(U, axis=0), 0.0, 1.0), len(U), q75 - q25


# ------------------------------------------------------------------------------------------------ #
# the policy server
# ------------------------------------------------------------------------------------------------ #

class PolicyClient:
    """scripts/il/policy_server.py: one JSON object per line, request -> reply."""

    def __init__(self, address: str, timeout: float = 10.0) -> None:
        host, port = address.rsplit(":", 1)
        self._sock = socket.create_connection((host, int(port)), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._f = self._sock.makefile("rw", encoding="utf-8")

    def call(self, **req) -> dict:
        self._f.write(json.dumps(req) + "\n")
        self._f.flush()
        line = self._f.readline()
        if not line:
            raise ConnectionError("the policy server closed the connection")
        rep = json.loads(line)
        if "error" in rep:
            raise RuntimeError(f"policy server: {rep['error']}")
        return rep

    def close(self) -> None:
        try:
            self._f.close()
            self._sock.close()
        except OSError:
            pass


def jpeg_b64(frame_rgb: np.ndarray) -> str:
    """An RGB camera frame as the recorder stores it (BGR JPEG, quality 90), base64."""
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(frame_rgb), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class AsyncPolicy:
    """One request at a time on a worker thread, so the servo loop never waits for the server.
    JPEG encoding happens on the worker too."""

    def __init__(self, client: PolicyClient) -> None:
        self.client = client
        self._cv = threading.Condition()
        self._job: dict | None = None
        self._reply: dict | None = None
        self._busy = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="policy", daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._busy

    def submit(self, req: dict, frames: dict[str, np.ndarray] | None = None) -> bool:
        """Queue a request (frames: camera -> RGB, encoded on the worker); False if one is running."""
        with self._cv:
            if self._busy:
                return False
            self._busy, self._reply = True, None
            self._job = {"req": req, "frames": frames or {}, "t": time.monotonic()}
            self._cv.notify()
            return True

    def take(self) -> dict | None:
        """The finished reply, once (None while running or idle)."""
        with self._cv:
            rep, self._reply = self._reply, None
            return rep

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job, self._job = self._job, None
            try:
                req = dict(job["req"])
                if job["frames"]:
                    req["images"] = {c: jpeg_b64(f) for c, f in job["frames"].items()}
                rep = self.client.call(**req)
            except Exception as exc:  # noqa: BLE001 -- reported to the loop, which stops the episode
                rep = {"error": f"{type(exc).__name__}: {exc}"}
            rep["round_trip_ms"] = 1000 * (time.monotonic() - job["t"])
            with self._cv:
                self._reply, self._busy = rep, False

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self.client.close()


# ------------------------------------------------------------------------------------------------ #
# the rollout on the robot
# ------------------------------------------------------------------------------------------------ #

class Stop(Exception):
    """Quit requested."""


class Rollout:
    """Episodes on the robot. Hardware injected (arm, gripper, hand_filter with K = inf, limiter,
    rig, keyboard, clock), so scripts/real/test_rollout_real.py can drive it with fakes."""

    def __init__(self, *, arm, gripper, hand_filter, limiter, policy: AsyncPolicy, keyboard, rig,
                 cameras: list[str], env_kind: str, success: SuccessDetector, time_limit_s: float,
                 settle_s: float, ticks_per_record: int, dt: float, out_dir: Path, late_limit_s: float,
                 start_u: np.ndarray, park_s: float = PARK_S, clock=time.monotonic,
                 state_kind: str = "full") -> None:
        self.arm, self.gripper, self.filt, self.limiter = arm, gripper, hand_filter, limiter
        self.policy, self.keyboard, self.rig, self.cameras = policy, keyboard, rig, cameras
        self.env_kind, self.success, self.time_limit_s, self.settle_s = env_kind, success, time_limit_s, settle_s
        self.state_kind = state_kind          # full or noforce: what the state sent to the policy holds
        self.n, self.dt, self.out_dir, self.park_s, self.clock = ticks_per_record, dt, out_dir, park_s, clock
        self.late_limit = max(1, int(round(late_limit_s / (ticks_per_record * dt))))
        self.model = hand_filter.model
        self.u_hand = np.asarray(gripper.neutral_pose, float).copy()   # hand command, 0..1
        #: the demos' start pose (0..1): the hand is eased there before every episode
        self.start_u = np.clip(np.asarray(start_u, float).reshape(-1), 0.0, 1.0).copy()
        if self.start_u.shape != self.u_hand.shape:
            raise ValueError(f"start pose: {self.start_u.size} joints, the hand has {self.u_hand.size}")
        self.results: list[dict] = []
        #: home, waiting, ease, settle, running, done (status and tests)
        self.phase = "home"

    # -- ticks ----------------------------------------------------------------------------------- #

    def _tick(self) -> tuple[object, list[str]]:
        state = self.arm.receive()
        if getattr(state, "is_faulted", False):
            from quest_teleop2.robot.safety import SafetyAbort
            raise SafetyAbort(f"robot faulted: {', '.join(state.safety_flags)}")
        return state, self.keyboard.poll()

    def _hand(self) -> np.ndarray:
        u = self.filt.step(self.u_hand)          # K = inf: reads glove + hand, passes the command
        self.gripper.command(u)
        return u

    def _hold_until(self, done, status: str = "", quit_ok: bool = True):
        """Arm held, fingers at u_hand, until done(state, keys) returns something (returned)."""
        last = 0.0
        while True:
            state, keys = self._tick()
            self.arm.hold()
            self._hand()
            if quit_ok and "q" in keys:
                raise Stop
            out = done(state, keys)
            if out is not None:
                return out
            if status and self.clock() - last > 0.5:
                last = self.clock()
                print(f"\r  {status}{self.filt.status()}   ", end="", flush=True)

    # -- episode phases ---------------------------------------------------------------------------- #

    def home(self) -> None:
        self.phase = "home"
        print("\n  parking the fingers, arm to home...", end="", flush=True)
        self.arm.stop_servo()
        self.gripper.ramp_to(self.gripper.neutral_pose, seconds=self.park_s)
        self.u_hand = np.asarray(self.gripper.neutral_pose, float).copy()
        self.arm.move_home()
        self.arm.start_servo()
        self.filt.learn_rest()
        print(" done")
        self._hold_until(lambda s, k: True if self.filt.ready else None, "glove: touch nothing ")

    def _request(self, K: float, state) -> dict:
        req = {"cmd": "act", "state": state_now(state.actual_q, state.actual_qd, self.filt.q,
                                                self.filt.force, K, self.state_kind).tolist()}
        if self.env_kind != "none":
            req["env_state"] = env_state_now(state.actual_tcp_pose, self.env_kind).tolist()
        return req

    def _frames(self) -> dict[str, np.ndarray]:
        if not self.cameras:
            return {}
        frames, _age = self.rig.grab()
        named = dict(zip(self.rig.names, frames))
        return {c: named[c] for c in self.cameras}

    def episode(self, index: int, K: float) -> dict:
        print(f"\n{BOLD}episode {index}: K = {k_name(K)} N/m{RESET}. Place the object on its spot, "
              "hands away, then SPACE (q quits).")
        self.phase = "waiting"
        self._hold_until(lambda s, k: True if " " in k else None, "waiting for SPACE ")
        # ease the hand to the demos' start pose (as the recording eased it to the operator's open
        # hand), then relearn the glove rest there
        u1, u0 = self.start_u, self.u_hand.copy()
        self.phase = "ease"
        n_ease = max(1, int(round(ENGAGE_EASE_S / self.dt)))
        for i in range(n_ease):
            self.u_hand = u0 + (u1 - u0) * (i + 1) / n_ease
            self._tick()
            self.arm.hold()
            self._hand()
        self.phase = "settle"
        print(f"\n{big('HOLD STILL')}")
        t_rest = self.clock() + self.settle_s
        self._hold_until(lambda s, k: True if self.clock() >= t_rest else None, "settling ")
        self.filt.learn_rest()
        self._hold_until(lambda s, k: True if self.filt.ready else None, "glove rest at the start pose ")
        self.policy.submit({"cmd": "reset"})
        self._hold_until(lambda s, k: self.policy.take(), "")
        print(f"\n{big('GO')}")
        return self._run_policy(index, K)

    def _run_policy(self, index: int, K: float) -> dict:
        self.phase = "running"
        self.success.reset()
        state, _ = self._tick()
        self.limiter.reset(state.actual_q)
        arm_from = arm_to = np.asarray(state.actual_q, float).copy()
        seg = self.n                                  # ticks into the current arm segment
        t0 = self.clock()
        samples, ticks = [], []
        pending: dict | None = None                   # the request in flight (its sample record)
        late = late_run = 0
        outcome = source = None
        why = ""
        tick = 0
        while outcome is None:
            if tick > 0:
                state, keys = self._tick()
            else:
                keys = []
            now = self.clock()
            # a reply: new targets
            rep = self.policy.take()
            if rep is not None:
                if "error" in rep:
                    outcome, why = "aborted", rep["error"]
                    break
                try:
                    arm_t, _, u = split_action(rep["action"], self.model)
                except ValueError as exc:
                    outcome, why = "aborted", f"policy action: {exc}"
                    break
                arm_from, arm_to, seg = (self.limiter.last_command if self.limiter.last_command is not None
                                         else arm_to), arm_t, 0
                self.u_hand = u
                if pending is not None:
                    pending.update(action=np.asarray(rep["action"], np.float32), infer_ms=rep.get("infer_ms", math.nan),
                                   round_trip_ms=rep.get("round_trip_ms", math.nan), t_reply=now - t0)
                    samples.append(pending)
                    pending = None
            # the arm
            seg = min(seg + 1, self.n)
            desired = arm_from + (arm_to - arm_from) * seg / self.n
            verdict = self.limiter.filter(desired, state, True)
            self.arm.command(verdict.command, verdict.enable)
            # the hand
            u_sent = self._hand()
            # the observation of a record tick
            if tick % self.n == 0:
                if self.policy.busy:
                    late += 1
                    late_run += 1
                    if late_run >= self.late_limit:
                        outcome, why = "aborted", f"no policy reply for {late_run} record ticks"
                else:
                    late_run = 0
                    req = self._request(K, state)
                    self.policy.submit(req, self._frames())
                    pending = {"t": now - t0, "state": np.asarray(req["state"], np.float32),
                               "env": np.asarray(req.get("env_state", []), np.float32)}
            ticks.append((now - t0, np.asarray(state.actual_q, float), np.asarray(verdict.command, float),
                          np.asarray(state.actual_tcp_pose, float), u_sent.copy(), self.filt.q.copy(),
                          self.filt.force.copy(), bool(getattr(verdict, "speed_limited", False)),
                          bool(getattr(verdict, "accel_limited", False)), bool(getattr(verdict, "rejected_jump", False))))
            # how it ends
            if self.success.update(self.filt.force, float(state.actual_tcp_pose[2]), now):
                outcome, source = "success", "auto"
            elif "s" in keys:
                outcome, source = "success", "manual"
            elif "f" in keys:
                outcome, why = "failure", "f"
            elif "r" in keys or " " in keys:
                outcome, why = "aborted", "stopped by the operator"
            elif "q" in keys:
                outcome, why = "aborted", "quit"
            elif now - t0 > self.time_limit_s:
                outcome, why = "failure", f"time limit {self.time_limit_s:g} s"
            elif getattr(self.filt.glove, "lost", False):
                outcome, why = "aborted", "glove lost"
            elif tick % 62 == 0:
                print(f"\r  running {now - t0:5.1f} s{self.success.status()}{self.filt.status()}   ",
                      end="", flush=True)
            tick += 1
        # the arm holds where it is, the fingers keep the last command
        self.phase = "done"
        self.arm.hold()
        result = self._result(index, K, outcome, source, why, ticks, samples, late)
        colour = GREEN if outcome == "success" else YELLOW if outcome == "aborted" else RED
        print(f"\n  {colour}{outcome.upper()}{RESET} ({source or why}) after {result['duration_s']:.1f} s, "
              f"lift {100 * result['max_lift_m']:.1f} cm, {result['samples']} policy steps, "
              f"{late} late; take the object, then h (q quits)")
        if "q" in keys:
            raise Stop
        return result

    def _result(self, index, K, outcome, source, why, ticks, samples, late) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cols = list(zip(*ticks)) if ticks else [[]] * 10
        tick_arrays = {name: np.asarray(c) for name, c in zip(
            ("tick_t", "arm_q", "arm_target", "tcp_pose", "hand_u_sent", "hand_q", "force",
             "speed_limited", "accel_limited", "rejected_jump"), cols)}
        S = {k: np.asarray([s[k] for s in samples]) for k in ("t", "state", "env", "action", "infer_ms",
                                                               "round_trip_ms", "t_reply")} if samples else {}
        np.savez_compressed(self.out_dir / f"episode_{index}.npz", stiffness=K, outcome=outcome,
                            **{f"sample_{k}": v for k, v in S.items()}, **tick_arrays)
        F = tick_arrays["force"]
        n_hold = max(1, int(round(self.success.p.hold_s / self.dt)))
        result = {
            "episode": index, "stiffness": K, "outcome": outcome, "success_source": source, "reason": why,
            "duration_s": float(tick_arrays["tick_t"][-1]) if len(ticks) else 0.0,
            "max_lift_m": float(self.success.max_lift), "samples": len(samples), "late_replies": late,
            "infer_ms_median": float(np.median(S["infer_ms"])) if samples else math.nan,
            "round_trip_ms_p95": float(np.percentile(S["round_trip_ms"], 95)) if samples else math.nan,
            "end_force": np.median(F[-n_hold:], axis=0).tolist() if len(F) else [],
            "speed_limited_share": float(np.mean(tick_arrays["speed_limited"])) if len(ticks) else math.nan,
        }
        self.results.append(result)
        return result

    def run(self, schedule: list[float], settings: dict, redo_aborted: int = 0) -> list[dict]:
        """The episodes of the schedule in order. With redo_aborted > 0 an aborted episode (r / SPACE, a
        server error, a lost glove, too many late replies: causes outside the policy) is repeated at once with
        the same K, up to that many times per slot, so that every K gets its full number of counted episodes
        and the K sequence stays the same across networks (2026-12-11). Episode files are numbered by run order."""
        n = 0
        try:
            for slot, K in enumerate(schedule):
                for attempt in range(redo_aborted + 1):
                    self.home()
                    res = self.episode(n, K)
                    n += 1
                    self._write(settings)
                    self._hold_until(lambda s, k: True if "h" in k else None, "take the object, then h ")
                    if res["outcome"] != "aborted":
                        break
                    if attempt < redo_aborted:
                        print(f"  {YELLOW}aborted: slot {slot + 1}/{len(schedule)} again, same K{RESET}")
            print(f"\n  all {len(schedule)} slots done ({n} episodes run)")
        except Stop:
            print("\n  quit")
        self._write(settings)
        return self.results

    def _write(self, settings: dict) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "results.json").write_text(json.dumps({"settings": settings, "episodes": self.results},
                                                              indent=1, default=float))


def big(text: str) -> str:
    """HOLD STILL / GO in the session's block letters (same font as the recording)."""
    try:
        from tunable_comp_real.session import YELLOW as Y, GREEN as G, big_text
        return big_text(text, G if text == "GO" else Y)
    except ImportError:
        return f"  *** {text} ***"


def summarise(results: list[dict]) -> None:
    by_k: dict[float, list[dict]] = {}
    for r in results:
        by_k.setdefault(r["stiffness"], []).append(r)
    print(f"\n{BOLD}Results{RESET} (aborted episodes not counted)")
    for k in sorted(by_k):
        rs = [r for r in by_k[k] if r["outcome"] != "aborted"]
        n_ok = sum(r["outcome"] == "success" for r in rs)
        auto = sum(r["success_source"] == "auto" for r in rs)
        print(f"  K = {k_name(k):>5}: {n_ok}/{len(rs)} success ({auto} auto), "
              f"{len(by_k[k]) - len(rs)} aborted")


# ------------------------------------------------------------------------------------------------ #
# offline: the policy on recorded demos
# ------------------------------------------------------------------------------------------------ #

def offline(files: list[Path], client: PolicyClient, info: dict, env_kind: str, cameras: list[str],
            k_override: float | None, state_kind: str = "full") -> int:
    """Feeds every sample of every demo to the policy, in order (as the robot would), and compares
    its action with the recorded one. Checks the whole chain (recording -> policy_io -> server)
    without the robot; with --k, the same states at another K (a first K-swap look)."""
    print(f"\n{BOLD}Offline: the policy on recorded demos{RESET}" + (f", K forced to {k_override:g}" if k_override else ""))
    rows = []
    for path in files:
        with h5py.File(path, "r") as f:
            names = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = f["data"][name]
                a = d.attrs
                obs = {k: np.asarray(d["obs"][k][()]) for k in ("joint_pos", "joint_vel", "hand_q", "fingertip_force", "stiffness")}
                K = float(obs["stiffness"].flat[0])
                S = state_arrays(obs, k_override or K, state_kind)
                E = env_state_arrays({"tcp_pose": np.asarray(d["extra"]["tcp_pose"][()])}, env_kind)
                A = action_arrays(np.asarray(d["actions"][()]), JointRange.from_attrs(a))
                blobs = {c: d["obs"]["images"][c] for c in cameras}
                client.call(cmd="reset")
                P, ms = [], []
                for t in range(len(S)):
                    req = {"cmd": "act", "state": S[t].tolist()}
                    if env_kind != "none":
                        req["env_state"] = E[t].tolist()
                    if cameras:
                        req["images"] = {c: base64.b64encode(np.asarray(blobs[c][t]).tobytes()).decode("ascii")
                                         for c in cameras}
                    rep = client.call(**req)
                    P.append(rep["action"])
                    ms.append(rep.get("infer_ms", math.nan))
                P = np.asarray(P)
                arm = 1e3 * np.mean(np.abs(P[:, :6] - A[:, :6]))
                hand = 1e3 * np.mean(np.abs(P[:, 6:] - A[:, 6:]).reshape(len(P), len(FINGERS), 4), axis=(0, 2))
                rows.append((K, arm, hand))
                print(f"  {path.name}:{name}  K {K:g}, {len(S)} samples: |a - recorded| arm {arm:6.1f} mrad, "
                      f"hand (thumb..little) " + " ".join(f"{v:5.1f}" for v in hand)
                      + f" mrad; inference {np.nanmedian(ms):.1f} ms")
    if rows:
        print(f"  mean over {len(rows)} demos: arm {np.mean([r[1] for r in rows]):.1f} mrad, hand "
              + " ".join(f"{v:.1f}" for v in np.mean([r[2] for r in rows], axis=0)) + " mrad")
    return 0


# ------------------------------------------------------------------------------------------------ #
# main: build the real hardware
# ------------------------------------------------------------------------------------------------ #

def _load_supervisor_common():
    from quest_teleop2.config import REPO_ROOT as QT2_ROOT
    path = QT2_ROOT / "scripts" / "_common.py"
    spec = importlib.util.spec_from_file_location("quest_teleop2_scripts_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args(common) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("policy")
    g.add_argument("--server", default="127.0.0.1:9880", help="policy_server.py address host:port")
    g.add_argument("--dataset", type=Path, default=None,
                   help="the policy's training dataset (convert_real_to_lerobot.py --root): its conversion.json "
                        "is checked against this run's glove processing and the server's inputs")
    g.add_argument("--offline", type=Path, nargs="+", default=None, metavar="HDF5",
                   help="no robot: run the policy on these recorded demos and compare with their actions")
    g.add_argument("--k", type=float, default=None, help="--offline only: give the policy this K instead of the demo's")
    g = ap.add_argument_group("episodes")
    g.add_argument("--stiffness", type=float, nargs="+", default=None, metavar="K", help="K values [N/m] given to the policy")
    g.add_argument("--episodes", type=int, default=5, help="episodes per K")
    g.add_argument("--order", choices=("random", "blocked"), default="random")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--tag", default=None, help="name of the run (default: the checkpoint's run folder)")
    g.add_argument("--out", type=Path, default=None, help="output folder (default logs/real/rollouts/<tag>_<time>)")
    g.add_argument("--time-limit", type=float, default=60.0, help="an episode running longer is a failure [s]")
    g.add_argument("--redo-aborted", type=int, default=0, metavar="N",
                   help="repeat an aborted episode (r / SPACE, server error, lost glove) with the same K, up to N "
                        "times per slot, so every K gets its full count (0: move on, as before)")
    g.add_argument("--late-limit", type=float, default=1.0, help="stop after this long without policy replies [s]")
    g.add_argument("--settle", type=float, default=1.0, help="s between the ease-in and relearning the glove rest")
    g.add_argument("--start-demos", type=Path, nargs="+", default=None, metavar="HDF5",
                   help="demo files whose first recorded hand command (median) is the start pose "
                        "(default: logs/real/demos/lift_K*.hdf5, the training set)")
    g.add_argument("--contact-threshold", type=float, default=0.3, help="as record_real.py")
    g.add_argument("--grasp-fingers", default="index", help="as record_real.py")
    g.add_argument("--lift", type=float, default=0.15)
    g.add_argument("--hold", type=float, default=3.0)
    g = ap.add_argument_group("glove and hand (must match the recording)")
    g.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"))
    g.add_argument("--noise-floor", type=Path, default=Path("config/real/glove_noise_v3_pf.npz"))
    g.add_argument("--calibration", type=Path, default=Path("config/real/glove_calibration.yaml"))
    g.add_argument("--glove-python", type=Path, default=None)
    g.add_argument("--hand-cutoff", type=float, default=0.0, help="the driver's command low-pass [Hz]; 0 = off")
    g.add_argument("--serial", default="")
    g.add_argument("--yes", action="store_true", help="skip the confirmation before the arm moves")
    common.add_hand_args(ap)
    common.add_common_args(ap)
    ap.set_defaults(hand_current=1.5)
    return ap.parse_args()


def check_dataset(root: Path, info: dict, env_kind: str, cameras: list[str], calibration, regions: Path,
                  floor, state_kind: str = "full") -> list[str]:
    """Differences between the policy's training data and this run; [] if none."""
    conv = json.loads((root / "conversion.json").read_text())
    problems = []
    trained_kind = conv.get("state", "full")          # datasets converted before 2026-12-08: full
    if trained_kind != state_kind:
        problems.append(f"state: trained {trained_kind}, server expects {state_kind}")
    if conv.get("env_state") != env_kind:
        problems.append(f"environment state: trained {conv.get('env_state')}, server expects {env_kind}")
    if sorted(conv.get("images", [])) != sorted(cameras):
        problems.append(f"images: trained {conv.get('images')}, server expects {cameras}")
    m = conv.get("matched_attrs", {})
    if "force_unit" in m and str(m["force_unit"]) != calibration.unit:
        problems.append(f"force unit: trained {m['force_unit']}, now {calibration.unit}")
    if "glove_calibration_factors" in m and not np.allclose(m["glove_calibration_factors"], calibration.factors):
        problems.append(f"calibration factors: trained {m['glove_calibration_factors']}, now {calibration.factors.tolist()}")
    sha = hashlib.sha1(regions.read_bytes()).hexdigest()[:12] if regions.is_file() else ""
    if "glove_regions_sha1" in m and str(m["glove_regions_sha1"]) != sha:
        problems.append(f"fingertip map: trained {m['glove_regions_sha1']}, now {sha} ({regions})")
    if "glove_noise_floor" in m and Path(str(m["glove_noise_floor"])).name != (Path(str(floor)).name if floor else ""):
        problems.append(f"noise floor: trained {m['glove_noise_floor']}, now {floor}")
    return problems


def main() -> int:
    common = _load_supervisor_common()
    args = parse_args(common)
    common.setup_logging(args.verbose)
    try:
        client = PolicyClient(args.server)
        info = client.call(cmd="info")
    except (OSError, ConnectionError, RuntimeError) as exc:
        print(f"{RED}No policy server at {args.server}: {exc}{RESET}\n  start scripts/il/policy_server.py first")
        return 1
    env_kind = {v: k for k, v in ENV_STATES.items()}.get(int(info.get("env_state_dim", 0)))
    state_kind = state_kind_from_dim(int(info.get("state_dim", 0)))
    cameras = list(info.get("images", {}))
    print(f"Policy: {info.get('policy')} {info.get('checkpoint')}\n  state {info.get('state_dim')} ({state_kind}), "
          f"env state {info.get('env_state_dim')} ({env_kind}), images {cameras or 'none'}, "
          f"action {info.get('action_dim')}, chunk {info.get('chunk_size')}, "
          f"ensembling {info.get('temporal_ensemble_coeff')}")
    if state_kind is None or info.get("action_dim") != 26 or env_kind is None:
        sizes = ", ".join(f"{state_dim(k)} {k}" for k in STATE_KINDS)
        print(f"{RED}not a policy of the real layout (state {sizes}; action 26; env state 0 or 3){RESET}")
        return 1
    if args.offline:
        try:
            return offline(args.offline, client, info, env_kind, cameras, args.k, state_kind)
        finally:
            client.close()

    from quest_teleop2.robot.safety import JointLimiter, SafetyAbort
    from quest_teleop2.robot.ur5e_arm import UR5eArm
    from quest_teleop2.tactile.contact import FingerRegions
    from quest_teleop2.tactile.glove import GloveClient
    from quest_teleop2.teleop.hand_retarget import urdf_limits
    from tunable_comp_real.admittance import AdmittanceParams
    from tunable_comp_real.hand_driver import MeasuredWujiHand2
    from tunable_comp_real.hand_model import HandModel
    from tunable_comp_real.tactile_admittance import GloveCalibration, TactileFingertipAdmittance

    if not args.stiffness or any(not math.isfinite(k) or k <= 0 for k in args.stiffness):
        print(f"{RED}--stiffness: finite positive K values for the policy{RESET}")
        return 1
    floor = None if str(args.noise_floor).lower() == "none" else args.noise_floor
    if floor is not None and not Path(floor).is_file():
        print(f"{RED}--noise-floor {floor} not found{RESET}")
        return 1
    calibration = GloveCalibration.load(args.calibration)
    if args.dataset is not None:
        problems = check_dataset(args.dataset, info, env_kind, cameras, calibration, args.regions, floor,
                                 state_kind)
        if problems:
            print(f"{RED}This run differs from the policy's training data:{RESET}\n  " + "\n  ".join(problems))
            return 1
        print(f"Training data {args.dataset}: state, env state, images, force unit, calibration, map, floor agree")
    else:
        print(f"{YELLOW}No --dataset: the glove processing is not checked against the training data{RESET}")

    start_files = args.start_demos or sorted(Path("logs/real/demos").glob("lift_K*.hdf5"))
    try:
        start_u, n_start, start_iqr = demo_start_pose(start_files)
    except (OSError, KeyError, ValueError) as exc:
        print(f"{RED}start pose from {[str(p) for p in start_files] or 'logs/real/demos/lift_K*.hdf5 (none found)'}: "
              f"{exc}{RESET}")
        return 1
    print(f"Start pose: median first hand command of {n_start} demos ({', '.join(p.name for p in start_files)}); "
          f"largest interquartile range {start_iqr.max():.3f} (0..1)")

    robot_cfg, _, _ = common.load_configs(args)
    dt_ = robot_cfg.control.dt
    rng = np.random.default_rng(args.seed)
    schedule = [float(k) for k in args.stiffness for _ in range(args.episodes)]
    if args.order == "random":
        schedule = [schedule[i] for i in rng.permutation(len(schedule))]
    ckpt = Path(str(info.get("checkpoint", "policy")))
    tag = args.tag or (ckpt.parents[2].name if len(ckpt.parents) > 2 else ckpt.name)
    out = args.out or Path("logs/real/rollouts") / f"{tag}_{dt.datetime.now():%Y-%m-%d_%H-%M-%S}"
    settings = {"server": args.server, "info": info, "schedule": schedule, "seed": args.seed,
                "state": state_kind, "env_state": env_kind, "cameras": cameras, "dataset": str(args.dataset or ""),
                "time_limit_s": args.time_limit, "redo_aborted": args.redo_aborted, "success": {"contact_threshold": args.contact_threshold,
                "grasp_fingers": args.grasp_fingers, "lift_m": args.lift, "hold_s": args.hold},
                "force_unit": calibration.unit, "glove_calibration_factors": calibration.factors.tolist(),
                "regions": str(args.regions), "noise_floor": str(floor or ""), "hand_current_a": args.hand_current,
                "start_pose_u": start_u.tolist(), "start_pose_demos": [str(p) for p in start_files],
                "start_pose_n": n_start}
    print(f"\n{BOLD}Rollout{RESET}: {len(schedule)} episodes, K order {' '.join(k_name(k) for k in schedule)}\n"
          f"  output {out}\n  keys: SPACE start, s success, f failure, r / SPACE stop, h next, q quit")
    if not args.yes and not common.confirm("The fingers will park and the arm will go home. Proceed?"):
        return 1

    rig = None
    if cameras:
        rig, _ = common.build_camera_rig(",".join(cameras))
    urdf = common.hand_urdf(args)
    limits = urdf_limits(urdf)
    hand_kwargs = {"serial_number": args.serial, "handedness": common.hand_side(args), "cutoff_hz": args.hand_cutoff,
                   "effort_limit_a": float(args.hand_current)}
    gripper = MeasuredWujiHand2(limits=limits, **hand_kwargs)
    model = HandModel(urdf)
    arm = UR5eArm(robot_cfg)
    glove = GloveClient(**({"python": args.glove_python} if args.glove_python else {}))
    policy = AsyncPolicy(client)
    from quest_teleop2.keyboard import KeyboardReader
    keyboard = KeyboardReader()
    try:
        if rig is not None:
            rig.start(lock=True)
        info_arm = arm.connect()
        print(f"Connected. PolyScope {info_arm['polyscope']}, {info_arm['safety_status']}.")
        if not common.connect_hand(gripper):
            return 1
        glove.start()                       # after the hand (see record_real.py)
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end and glove.frames < 50 and not glove.lost:
            time.sleep(0.05)
        if glove.lost or glove.frames < 50:
            raise RuntimeError("the glove is not streaming")
        hand_filter = TactileFingertipAdmittance(
            glove, gripper, model, FingerRegions.load(args.regions), AdmittanceParams(), dt=dt_,
            calibration=calibration, regions_path=args.regions, floor_path=floor,
            ticks_per_record=robot_cfg.control.record_decimation)
        hand_filter.set_stiffness(math.inf)          # no law: the policy's command passes through
        roll = Rollout(arm=arm, gripper=gripper, hand_filter=hand_filter,
                       limiter=JointLimiter(robot_cfg.safety, dt_), policy=policy, keyboard=keyboard, rig=rig,
                       cameras=cameras, env_kind=env_kind,
                       success=SuccessDetector(SuccessParams(contact_threshold=args.contact_threshold,
                                                             grasp_fingers=tuple(args.grasp_fingers.split(",")),
                                                             lift_m=args.lift, hold_s=args.hold)),
                       time_limit_s=args.time_limit, settle_s=args.settle,
                       ticks_per_record=robot_cfg.control.record_decimation, dt=dt_, out_dir=out,
                       late_limit_s=args.late_limit, start_u=start_u, state_kind=state_kind)
        keyboard.start()
        roll.run(schedule, settings, redo_aborted=args.redo_aborted)
        summarise(roll.results)
        return 0
    except SafetyAbort as exc:
        print(f"\n{RED}SAFETY ABORT:{RESET} {exc}")
        return 1
    except (RuntimeError, TimeoutError, OSError) as exc:
        print(f"\n{RED}{exc}{RESET}")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        keyboard.stop()
        try:
            gripper.disconnect()             # hand first: no e-stop, and arm shutdown can block
        except Exception as exc:  # noqa: BLE001
            print(f"{RED}hand disconnect failed: {exc}{RESET}")
        arm.close()
        if rig is not None:
            rig.stop()
        glove.close()
        policy.close()
        print(f"Results: {out / 'results.json'}\nDisconnected.")


if __name__ == "__main__":
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    sys.exit(main())