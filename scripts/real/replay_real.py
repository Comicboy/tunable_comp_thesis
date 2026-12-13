#!/usr/bin/env python3
"""Replay recorded demos open-loop on the robot, with the glove read and logged exactly as in a rollout.

    # 1. choose demos (no robot): every demo of the files with K, grasp height and recorded pad forces
    python scripts/real/replay_real.py --list logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5
    # 2. replay them (each --demo FILE:INDEX, --repeat times, in the order given)
    python scripts/real/replay_real.py --demo logs/real/demos_val/lift_K100.hdf5:3 \
        --demo logs/real/demos_val/lift_K100.hdf5:7 --repeat 3 --tag replay_K100

Teleop env, PYTHONPATH=$HIS, no policy server. Added 2026-12-13 (notes 10.17): at K = 100 the
policies' index pad reads ~0 in the hold (k2_tcp_kh_s1000: 0.17 N) although their hand command, the
measured hand posture and even the grasp height match validation demos that loaded the pad
(0.81 N at 100.8 mm). Question: does the setup still produce the demos' pad force when it gets
exactly the demos' commands? If a replayed K = 100 demo loads the pad, the setup is fine and the
difference lies in the policies' closed loop (next suspects: the thumb, where the hand closes);
if it does not, something changed since the demos (sensor, calibration, prism) and no policy can fix it.

What happens per replay -- the rollout's episode, with the recorded actions in place of the policy:
  home (fingers park, arm home, glove rest), SPACE after placing the prism on its spot, the hand is
  eased to THIS demo's first recorded hand command, HOLD STILL (glove rest relearned), GO; then at
  every record tick (25 Hz) the next recorded action is "the reply": arm target interpolated over 5
  ticks through his JointLimiter, hand command sent as recorded (the demo's command already contains
  the law's reaction to its own forces; our filter runs with K = inf, no law on top). After the last
  recorded action the last one is held. Ends: the recorder's success rule, s / f, or the time limit
  (the demo's duration + --extra). The arm starts from home, the demo from where the operator's hand
  had drifted during HOLD STILL (a few mm, notes 10.17): the first recorded targets bring it there.

Output: the rollout format (results.json + episode_<i>.npz in logs/real/rollouts/<tag>_<time>/), so
grasp_pose_compare.py and the other rollout tools read it; each result also holds the demo's name
and its recorded values for comparison. Printed after each replay: hold pad forces (mean of the last
5 s) replayed vs recorded.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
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


def read_demo(path: Path, index: int) -> dict:
    """One demo: the actions as the policy would answer them (arm rad, hand rad), the start hand
    command (0..1), K, duration and the recorded values the replay is compared with."""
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
    hold = np.arange(len(force)) >= len(force) - int(HOLD_S * RATE_HZ)
    return {"name": f"{path.name}:{index}", "K": K, "action": action, "start_u": np.clip(raw[0, 6:], 0.0, 1.0),
            "duration_s": len(action) / RATE_HZ,
            "recorded": {"grasp_z_mm": float(1e3 * tcp[g[0], 2]) if len(g) else math.nan,
                         "grasp_t_s": float(g[0] / RATE_HZ) if len(g) else math.nan,
                         "hold_force_mean": force[hold].mean(axis=0).tolist()}}


def list_demos(files: list[Path]) -> int:
    print("demo                      K     duration  grasp height  grasp time  pad forces, mean of the last 5 s [N]")
    print("                                 [s]       [mm]          [s]         thumb index middle ring little")
    for path in files:
        for name in demo_names(path):
            d = read_demo(path, int(name.split("_")[1]))
            r = d["recorded"]
            print(f"{d['name']:24s} {d['K']:5g}   {d['duration_s']:6.1f}   {r['grasp_z_mm']:8.1f}      "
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
    ap.add_argument("--list", type=Path, nargs="+", default=None, metavar="HDF5", help="list the demos, no robot")
    ap.add_argument("--demo", action="append", default=[], metavar="FILE:INDEX", help="a demo to replay (repeatable)")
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
        return list_demos(args.list)
    if not args.demo:
        print(f"{R.RED}give --demo FILE:INDEX (see --list){R.RESET}")
        return 1
    items = []
    for spec in args.demo:
        path, _, idx = spec.rpartition(":")
        if not path or not idx.isdigit():
            print(f"{R.RED}--demo {spec}: expected FILE:INDEX{R.RESET}")
            return 1
        it = read_demo(Path(path), int(idx))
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