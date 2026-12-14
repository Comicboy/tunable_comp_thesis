#!/usr/bin/env python3
"""Replay recorded demos -- or recorded policy rollouts -- open-loop on the robot, with the glove read
and logged exactly as in a rollout.

    # 1. choose (no robot): demos (HDF5) or rollout folders, with K, grasp height and hold pad forces
    python scripts/real/replay_real.py --list logs/real/demos_val/lift_K100.hdf5 logs/real/rollouts/<run folder>
    # 2. replay them (each --demo SOURCE:INDEX, --repeat times, in the order given); SOURCE is a demo
    #    file (INDEX = demo number) or a rollout folder (INDEX = episode number)
    python scripts/real/replay_real.py --demo logs/real/demos_val/lift_K100.hdf5:3 \
        --demo logs/real/rollouts/<run folder>:7 --repeat 2 --tag replay_K100
    # 3. the same with the hand command frozen from 2.5 s after the index closed (the arm keeps going)
    python scripts/real/replay_real.py --demo logs/real/rollouts/<run folder>:7 --freeze-hand-after 2.5

Teleop env, PYTHONPATH=$HIS, no policy server. Added 2026-12-13 (notes 10.17).
  Demos: at K = 100 the policies' index pad read ~0 in the hold although their hand command, posture
  and grasp height matched demos that loaded the pad. The replays of three demos loaded it (setup
  fine, depth ruled out).
  Rollouts (added the same evening): aligned to the closure, the k2_tcp_kh_s1000 K = 100 rollouts load
  the pad at the grasp and in the lift and lose it ~3.8 s after the closure, while the policy relaxes
  the index fingertip joint (0.47 -> 0.39 rad) and the thumb's joint 2 (0.12 -> 0.03 rad); the arm path
  lies within the demo replays' range. Replaying a rollout episode open-loop asks whether its commands
  alone unload the pad again; --freeze-hand-after asks whether it stays loaded without the relaxation.

What happens per replay -- the rollout's episode, with the recorded actions in place of the policy:
  home (fingers park, arm home, glove rest), SPACE after placing the prism on its spot, the hand is
  eased to the source's start hand command (a demo: its first recorded command; a rollout: the start
  pose that rollout used), HOLD STILL (glove rest relearned), GO; then at every record tick (25 Hz) the
  next recorded action is "the reply": arm target interpolated over 5 ticks through his JointLimiter,
  hand command sent as recorded (K = inf, no law on top). After the last recorded action the last one
  is held. --freeze-hand-after S: from S seconds after the source's index closed (mean flexion of the
  index > 0.25 rad, measured, as grasp_pose_compare.py) every hand command is the one of that moment;
  the arm part is unchanged. Ends: the recorder's success rule, s / f, or the time limit (the source's
  duration + --extra). The arm starts from home; a demo started from where the operator's hand had
  drifted during HOLD STILL (a few mm): the first recorded targets bring it there.

Output: the rollout format (results.json + episode_<i>.npz in logs/real/rollouts/<tag>_<time>/), so
grasp_pose_compare.py and the other rollout tools read it; each result also holds the source's name
(with the freeze, if any) and its recorded values. Printed after each replay: hold pad forces (mean of
the last 5 s) replayed vs recorded.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
RATE_HZ = 25.0
INDEX_FLEX = [4, 6, 7]
GRASP_RAD = 0.25
HOLD_S = 5.0


def _load_rollout():
    spec = importlib.util.spec_from_file_location("rollout_real", HERE / "rollout_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_rollout()


# ------------------------------------------------------------------------------------------------ #
# the demos
# ------------------------------------------------------------------------------------------------ #

def demo_names(path: Path) -> list[str]:
    with h5py.File(path, "r") as f:
        return sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))


def _recorded(tcp_z_m: np.ndarray, closure: np.ndarray, t: np.ndarray, force: np.ndarray) -> dict:
    """Grasp height and time (first index closure > GRASP_RAD) and the hold pad forces (last 5 s)."""
    g = np.flatnonzero(closure > GRASP_RAD)
    hold = t >= t[-1] - HOLD_S
    return {"grasp_z_mm": float(1e3 * tcp_z_m[g[0]]) if len(g) else math.nan,
            "grasp_t_s": float(t[g[0]] - t[0]) if len(g) else math.nan,
            "hold_force_mean": force[hold].mean(axis=0).tolist()}


def read_demo(path: Path, index: int) -> dict:
    """One demo: the actions as the policy would answer them (arm rad, hand rad), the start hand
    command (0..1), K, duration, the action index at which the index closed, and the recorded values
    the replay is compared with."""
    with h5py.File(path, "r") as f:
        name = f"demo_{index}"
        if name not in f["data"]:
            raise SystemExit(f"{name} not in {path} (has {', '.join(demo_names(path))})")
        d = f["data"][name]
        raw = np.asarray(d["actions"][()], float)
        action = R.action_arrays(raw, R.JointRange.from_attrs(d.attrs)).astype(np.float64)
        K = float(np.asarray(d["obs"]["stiffness"][()]).flat[0])
        force = np.asarray(d["obs"]["fingertip_force"][()], float)
        hand = np.asarray(d["obs"]["hand_q"][()], float)
        tcp = np.asarray(d["extra"]["tcp_pose"][()], float)
    clo = hand[:, INDEX_FLEX].mean(axis=1)
    g = np.flatnonzero(clo > GRASP_RAD)
    t = np.arange(len(force)) / RATE_HZ
    return {"name": f"{path.parent.name}/{path.name}:{index}", "K": K, "action": action,
            "start_u": np.clip(raw[0, 6:], 0.0, 1.0), "duration_s": len(action) / RATE_HZ,
            "close_i": int(g[0]) if len(g) else None,
            "recorded": _recorded(tcp[:, 2], clo, t, force)}


def rollout_episodes(folder: Path) -> list[int]:
    res = json.loads((folder / "results.json").read_text())
    return [int(e["episode"]) for e in res["episodes"]]


def read_rollout(folder: Path, index: int) -> dict:
    """One rollout episode: the policy's replies in order (sample_action, joint units = what
    split_action turned into the arm target and the hand command), the start pose that rollout
    used, K, duration, the reply index at which the measured index closed, the recorded values."""
    res = json.loads((folder / "results.json").read_text())
    ep = next((e for e in res["episodes"] if int(e["episode"]) == index), None)
    if ep is None:
        raise SystemExit(f"episode {index} not in {folder} (has {rollout_episodes(folder)})")
    z = np.load(folder / f"episode_{index}.npz")
    if "sample_action" not in z.files or len(z["sample_action"]) == 0:
        raise SystemExit(f"{folder}:{index} has no policy replies")
    action = np.asarray(z["sample_action"], float)
    t, st = np.asarray(z["tick_t"], float), np.asarray(z["sample_t"], float)
    clo = np.asarray(z["hand_q"], float)[:, INDEX_FLEX].mean(axis=1)
    g = np.flatnonzero(clo > GRASP_RAD)
    start = res.get("settings", {}).get("start_pose_u")
    start_u = np.asarray(start, float) if start is not None else np.asarray(z["hand_u_sent"][0], float)
    return {"name": f"{folder.name}:{index}", "K": float(ep["stiffness"]), "action": action,
            "start_u": np.clip(start_u, 0.0, 1.0), "duration_s": float(st[-1]) if len(st) else len(action) / RATE_HZ,
            "close_i": int(np.searchsorted(st, t[g[0]])) if len(g) else None,
            "recorded": _recorded(np.asarray(z["tcp_pose"], float)[:, 2], clo, t, np.asarray(z["force"], float))}


def read_source(spec: str) -> dict:
    """SOURCE:INDEX -> a demo (SOURCE an HDF5 file) or a rollout episode (SOURCE a rollout folder)."""
    path, _, idx = spec.rpartition(":")
    if not path or not idx.isdigit():
        raise SystemExit(f"--demo {spec}: expected SOURCE:INDEX")
    src = Path(path)
    return read_rollout(src, int(idx)) if src.is_dir() else read_demo(src, int(idx))


def freeze_hand(item: dict, after_s: float) -> dict:
    """A copy whose hand commands stay at their value `after_s` seconds after the index closed."""
    if item["close_i"] is None:
        raise SystemExit(f"{item['name']}: the index never closed, nothing to freeze after")
    k = min(len(item["action"]) - 1, item["close_i"] + int(round(after_s * RATE_HZ)))
    action = item["action"].copy()
    action[k:, 6:] = action[k, 6:]
    out = dict(item, action=action, freeze_i=k)
    out["name"] = f"{item['name']} (hand frozen from +{after_s:g} s)"
    return out


def list_sources(paths: list[Path]) -> int:
    print("source                                          K     duration  grasp height  grasp time  pad forces, mean of the last 5 s [N]")
    print("                                                       [s]       [mm]          [s]         thumb index middle ring little")
    for path in paths:
        if path.is_dir():
            items = [read_rollout(path, i) for i in rollout_episodes(path)]
        else:
            items = [read_demo(path, int(n.split("_")[1])) for n in demo_names(path)]
        for d in items:
            r = d["recorded"]
            print(f"{d['name']:46s} {d['K']:5g}   {d['duration_s']:6.1f}   {r['grasp_z_mm']:8.1f}      "
                  f"{r['grasp_t_s']:6.2f}      " + " ".join(f"{v:5.2f}" for v in r["hold_force_mean"]))
    return 0


# ------------------------------------------------------------------------------------------------ #
# the recorded actions in place of the policy
# ------------------------------------------------------------------------------------------------ #

class ReplayPolicy:
    """AsyncPolicy's interface (busy / submit / take / close); the i-th "act" request of an episode is
    answered with the i-th recorded action (the last one once the recording is over)."""

    busy = False

    def __init__(self) -> None:
        self.actions: np.ndarray | None = None
        self.i = 0
        self._reply: dict | None = None

    def load(self, actions: np.ndarray) -> None:
        self.actions, self.i = np.asarray(actions, float), 0

    def submit(self, req: dict, frames=None) -> bool:
        if req.get("cmd") == "reset":
            self.i, self._reply = 0, {"ok": True}
            return True
        a = self.actions[min(self.i, len(self.actions) - 1)]
        self.i += 1
        self._reply = {"action": a.tolist(), "infer_ms": 0.0, "round_trip_ms": 0.0}
        return True

    def take(self) -> dict | None:
        rep, self._reply = self._reply, None
        return rep

    def close(self) -> None:
        pass


class ReplayRollout(R.Rollout):
    """The rollout's episodes, one recorded demo per episode."""

    def __init__(self, *, extra_s: float, **kw) -> None:
        super().__init__(**kw)
        self.extra_s = extra_s

    def replay(self, items: list[dict], settings: dict) -> list[dict]:
        n = 0
        try:
            for it in items:
                self.home()
                self.policy.load(it["action"])
                self.start_u = it["start_u"].copy()
                self.time_limit_s = it["duration_s"] + self.extra_s
                rec = it["recorded"]
                print(f"\n{R.BOLD}replay {it['name']}{R.RESET} (K = {it['K']:g}, {it['duration_s']:.1f} s; recorded: "
                      f"grasp {rec['grasp_z_mm']:.1f} mm at {rec['grasp_t_s']:.2f} s, hold index "
                      f"{rec['hold_force_mean'][1]:.2f} N)")
                res = self.episode(n, it["K"])
                n += 1
                res["demo"], res["recorded"] = it["name"], rec
                ep = np.load(self.out_dir / f"episode_{res['episode']}.npz")
                t, F = ep["tick_t"], ep["force"]
                hold = t >= t[-1] - HOLD_S if len(t) else np.zeros(0, bool)
                res["hold_force_mean"] = F[hold].mean(axis=0).tolist() if hold.any() else []
                if res["hold_force_mean"]:
                    print("  pad forces, mean of the last 5 s [N]  thumb index middle ring little\n"
                          "    replayed  " + " ".join(f"{v:5.2f}" for v in res["hold_force_mean"]) +
                          "\n    recorded  " + " ".join(f"{v:5.2f}" for v in rec["hold_force_mean"]))
                self._write(settings)
                self._hold_until(lambda s, k: True if "h" in k else None, "take the object, then h ")
        except R.Stop:
            print("\n  quit")
        self._write(settings)
        return self.results


# ------------------------------------------------------------------------------------------------ #
# main: the rollout's hardware, no policy server
# ------------------------------------------------------------------------------------------------ #

def parse_args(common) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, nargs="+", default=None, metavar="SOURCE",
                    help="list the demos (HDF5 files) or rollout episodes (rollout folders), no robot")
    ap.add_argument("--demo", action="append", default=[], metavar="SOURCE:INDEX",
                    help="a demo (FILE.hdf5:demo) or a rollout episode (FOLDER:episode) to replay (repeatable)")
    ap.add_argument("--freeze-hand-after", type=float, default=None, metavar="S",
                    help="hold the hand command from S seconds after the source's index closed (the arm goes on)")
    ap.add_argument("--repeat", type=int, default=1, help="replays of each --demo (in a row)")
    ap.add_argument("--extra", type=float, default=5.0, help="s after the recording before the time limit")
    ap.add_argument("--tag", default="replay")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--contact-threshold", type=float, default=0.3)
    ap.add_argument("--grasp-fingers", default="index")
    ap.add_argument("--lift", type=float, default=0.15)
    ap.add_argument("--hold", type=float, default=3.0)
    g = ap.add_argument_group("glove and hand (must match the recording; as rollout_real.py)")
    g.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"))
    g.add_argument("--noise-floor", type=Path, default=Path("config/real/glove_noise_v3_pf.npz"))
    g.add_argument("--calibration", type=Path, default=Path("config/real/glove_calibration.yaml"))
    g.add_argument("--glove-python", type=Path, default=None)
    g.add_argument("--hand-cutoff", type=float, default=0.0)
    g.add_argument("--serial", default="")
    g.add_argument("--yes", action="store_true")
    common.add_hand_args(ap)
    common.add_common_args(ap)
    ap.set_defaults(hand_current=1.5)
    return ap.parse_args()


def main() -> int:
    common = R._load_supervisor_common()
    args = parse_args(common)
    common.setup_logging(args.verbose)
    if args.list:
        return list_sources(args.list)
    if not args.demo:
        print(f"{R.RED}give --demo SOURCE:INDEX (see --list){R.RESET}")
        return 1
    items = []
    for spec in args.demo:
        it = read_source(spec)
        if args.freeze_hand_after is not None:
            it = freeze_hand(it, args.freeze_hand_after)
        items += [it] * max(1, args.repeat)

    from quest_teleop2.robot.safety import JointLimiter, SafetyAbort
    from quest_teleop2.robot.ur5e_arm import UR5eArm
    from quest_teleop2.tactile.contact import FingerRegions
    from quest_teleop2.tactile.glove import GloveClient
    from quest_teleop2.teleop.hand_retarget import urdf_limits
    from tunable_comp_real.admittance import AdmittanceParams
    from tunable_comp_real.episodes import SuccessDetector, SuccessParams
    from tunable_comp_real.hand_driver import MeasuredWujiHand2
    from tunable_comp_real.hand_model import HandModel
    from tunable_comp_real.tactile_admittance import GloveCalibration, TactileFingertipAdmittance

    floor = None if str(args.noise_floor).lower() == "none" else args.noise_floor
    if floor is not None and not Path(floor).is_file():
        print(f"{R.RED}--noise-floor {floor} not found{R.RESET}")
        return 1
    calibration = GloveCalibration.load(args.calibration)
    robot_cfg, _, _ = common.load_configs(args)
    dt_ = robot_cfg.control.dt
    out = args.out or Path("logs/real/rollouts") / f"{args.tag}_{dt.datetime.now():%Y-%m-%d_%H-%M-%S}"
    settings = {"replay": [it["name"] for it in items], "repeat": args.repeat, "extra_s": args.extra,
                "freeze_hand_after_s": args.freeze_hand_after,
                "success": {"contact_threshold": args.contact_threshold, "grasp_fingers": args.grasp_fingers,
                            "lift_m": args.lift, "hold_s": args.hold},
                "force_unit": calibration.unit, "glove_calibration_factors": calibration.factors.tolist(),
                "regions": str(args.regions), "noise_floor": str(floor or ""), "hand_current_a": args.hand_current}
    print(f"\n{R.BOLD}Replay{R.RESET}: {len(items)} episodes: " + ", ".join(it["name"] for it in items) +
          f"\n  output {out}\n  keys: SPACE start, s success, f failure, r / SPACE stop, h next, q quit")
    if not args.yes and not common.confirm("The fingers will park and the arm will go home. Proceed?"):
        return 1

    urdf = common.hand_urdf(args)
    limits = urdf_limits(urdf)
    gripper = MeasuredWujiHand2(limits=limits, serial_number=args.serial, handedness=common.hand_side(args),
                                cutoff_hz=args.hand_cutoff, effort_limit_a=float(args.hand_current))
    model = HandModel(urdf)
    arm = UR5eArm(robot_cfg)
    glove = GloveClient(**({"python": args.glove_python} if args.glove_python else {}))
    policy = ReplayPolicy()
    from quest_teleop2.keyboard import KeyboardReader
    keyboard = KeyboardReader()
    try:
        info_arm = arm.connect()
        print(f"Connected. PolyScope {info_arm['polyscope']}, {info_arm['safety_status']}.")
        if not common.connect_hand(gripper):
            return 1
        glove.start()
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end and glove.frames < 50 and not glove.lost:
            time.sleep(0.05)
        if glove.lost or glove.frames < 50:
            raise RuntimeError("the glove is not streaming")
        hand_filter = TactileFingertipAdmittance(
            glove, gripper, model, FingerRegions.load(args.regions), AdmittanceParams(), dt=dt_,
            calibration=calibration, regions_path=args.regions, floor_path=floor,
            ticks_per_record=robot_cfg.control.record_decimation)
        hand_filter.set_stiffness(math.inf)          # no law: the recorded command passes through
        roll = ReplayRollout(arm=arm, gripper=gripper, hand_filter=hand_filter,
                             limiter=JointLimiter(robot_cfg.safety, dt_), policy=policy, keyboard=keyboard, rig=None,
                             cameras=[], env_kind="none",
                             success=SuccessDetector(SuccessParams(contact_threshold=args.contact_threshold,
                                                                   grasp_fingers=tuple(args.grasp_fingers.split(",")),
                                                                   lift_m=args.lift, hold_s=args.hold)),
                             time_limit_s=60.0, settle_s=args.settle,
                             ticks_per_record=robot_cfg.control.record_decimation, dt=dt_, out_dir=out,
                             late_limit_s=1.0, start_u=items[0]["start_u"], extra_s=args.extra)
        keyboard.start()
        roll.replay(items, settings)
        R.summarise(roll.results)
        return 0
    except SafetyAbort as exc:
        print(f"\n{R.RED}SAFETY ABORT:{R.RESET} {exc}")
        return 1
    except (RuntimeError, TimeoutError, OSError) as exc:
        print(f"\n{R.RED}{exc}{R.RESET}")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        keyboard.stop()
        try:
            gripper.disconnect()             # hand first: no e-stop, and arm shutdown can block
        except Exception as exc:  # noqa: BLE001
            print(f"{R.RED}hand disconnect failed: {exc}{R.RESET}")
        arm.close()
        glove.close()
        print(f"Results: {out / 'results.json'}\nDisconnected.")


if __name__ == "__main__":
    sys.exit(main())