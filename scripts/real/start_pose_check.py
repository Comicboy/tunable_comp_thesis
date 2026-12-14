#!/usr/bin/env python3
"""Why does the policy close the hand at the home pose? (2026-12-11: k2_tcp_s2000 rollouts 0/40:
the probe at the home state returned a closed grip, the hand closed during HOLD STILL, then the arm
lifted an empty hand.)

    python scripts/real/start_pose_check.py \
        --demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5 \
        [--rollout logs/real/rollouts/<run>_<time>] [--server 127.0.0.1:9880]

Teleop env (h5py, numpy, our package); the policy server must be running. No robot.

For the first sample of every demo the policy is asked (after a server reset, i.e. exactly the probe
rollout_real.py makes before the ease-in) with
  A. the state as recorded: arm at home, hand at the operator's open pose (what training saw);
  B. the same state with the measured hand angles replaced by the gripper's neutral pose (0.20 rad
     on every flexion joint, abduction 0 rad): the hand pose rollout_real.py starts from.
Its hand command is compared with two recorded references of the same demo: the command at its
first sample ("open") and the median command in its hold (last 3 s, "grip").
  closure = mean commanded flexion of a finger's three flexion joints [rad];
  share   = (closure - open) / (grip - open): 0 = the demo's open hand, 1 = the demo's grip.
Also printed: the measured hand at the demos' first sample vs the neutral pose (how far apart the
two start poses are).

With --rollout, the first live sample of every rollout episode (after the ease-in, so its hand is
not compared) is compared term by term with the demos' first samples: arm q, q_dot, fingertip
force, log10 K, TCP position. A large difference there would mean the live state is built
differently from the recorded one.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

from tunable_comp_real.hand_model import FINGERS
from tunable_comp_real.policy_io import (ENV_STATES, N_ARM, N_HAND, JointRange, action_arrays, env_state_arrays,
                                         state_arrays, state_kind_from_dim)

HERE = Path(__file__).resolve().parent
NEUTRAL_FLEXION_RAD = 0.20      # his gripper.NEUTRAL_FLEXION_RAD
ABDUCTION_JOINT = 1             # his gripper.ABDUCTION_JOINT (opposition on the thumb)
FLEX = [j for j in range(4) if j != ABDUCTION_JOINT]
HAND0 = 2 * N_ARM               # the hand angles in the state: after arm q and arm q_dot
RATE_HZ = 25
HOLD_S = 3.0


def load_rollout_module():
    spec = importlib.util.spec_from_file_location("rollout_real", HERE / "rollout_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def closure(q_hand: np.ndarray) -> np.ndarray:
    """(5,) mean flexion of each finger's three flexion joints [rad]; hand angles finger-major."""
    return np.asarray(q_hand, float).reshape(len(FINGERS), 4)[:, FLEX].mean(axis=1)


def neutral_hand(rng: JointRange) -> np.ndarray:
    pose = np.full((len(FINGERS), 4), NEUTRAL_FLEXION_RAD)
    pose[:, ABDUCTION_JOINT] = 0.0
    return np.clip(pose.reshape(N_HAND), rng.command_lower, rng.upper)


def fmt(v) -> str:
    return " ".join(f"{x:6.2f}" for x in v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=Path, nargs="+", required=True)
    ap.add_argument("--rollout", type=Path, default=None, help="a rollout_real.py output folder")
    ap.add_argument("--server", default="127.0.0.1:9880")
    args = ap.parse_args()

    rr = load_rollout_module()
    client = rr.PolicyClient(args.server)
    info = client.call(cmd="info")
    kind = state_kind_from_dim(int(info["state_dim"]))
    env_kind = {v: k for k, v in ENV_STATES.items()}.get(int(info.get("env_state_dim", 0)))
    cameras = list(info.get("images", {}))
    if kind is None or env_kind is None:
        print(f"unexpected server layout: {info}")
        return 1
    print(f"policy: state {kind} ({info['state_dim']}), env state {env_kind}, images {cameras or 'none'}")

    rows, starts = [], []
    for path in args.demos:
        with h5py.File(path, "r") as f:
            names = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = f["data"][name]
                obs = {k: np.asarray(d["obs"][k][()]) for k in
                       ("joint_pos", "joint_vel", "hand_q", "fingertip_force", "stiffness")}
                K = float(obs["stiffness"].flat[0])
                rng = JointRange.from_attrs(d.attrs)
                S = state_arrays(obs, K, kind)
                E = env_state_arrays({"tcp_pose": np.asarray(d["extra"]["tcp_pose"][()])}, env_kind)
                A = action_arrays(np.asarray(d["actions"][()]), rng)
                n_hold = int(round(HOLD_S * RATE_HZ))
                ref_open = closure(A[0, N_ARM:])
                ref_grip = closure(np.median(A[-n_hold:, N_ARM:], axis=0))
                images = ({c: base64.b64encode(np.asarray(d["obs"]["images"][c][0]).tobytes()).decode("ascii")
                           for c in cameras} if cameras else None)
                out = {}
                for case in ("A", "B"):
                    s = S[0].copy()
                    if case == "B":
                        s[HAND0:HAND0 + N_HAND] = neutral_hand(rng)
                    req = {"cmd": "act", "state": s.tolist()}
                    if env_kind != "none":
                        req["env_state"] = E[0].tolist()
                    if images:
                        req["images"] = images
                    client.call(cmd="reset")
                    out[case] = closure(np.asarray(client.call(**req)["action"], float)[N_ARM:])
                span = np.where(np.abs(ref_grip - ref_open) > 1e-3, ref_grip - ref_open, np.nan)
                rows.append(dict(K=K, demo=f"{path.name}:{name}", open=ref_open, grip=ref_grip,
                                 A=out["A"], B=out["B"], shareA=(out["A"] - ref_open) / span,
                                 shareB=(out["B"] - ref_open) / span))
                starts.append(dict(arm_q=S[0, :N_ARM], arm_qd=S[0, N_ARM:HAND0],
                                   hand_q=closure(obs["hand_q"][0]),
                                   force=np.asarray(obs["fingertip_force"][0], float),
                                   logK=np.log10(K), tcp=E[0] if env_kind != "none" else np.zeros(0),
                                   neutral=closure(neutral_hand(rng))))
    client.close()

    med = lambda key: np.nanmedian(np.stack([r[key] for r in rows]), axis=0)
    print(f"\n{len(rows)} demos; per finger (thumb, index, middle, ring, little), median over demos\n")
    print("start pose, MEASURED hand at the demos' first sample vs neutral [rad, mean flexion]")
    print(f"  demos' first sample        {fmt(np.median([s['hand_q'] for s in starts], axis=0))}")
    print(f"  neutral (rollout start)    {fmt(starts[0]['neutral'])}")
    print("\nhand COMMAND [rad, mean flexion]")
    print(f"  recorded, first sample     {fmt(med('open'))}   (open)")
    print(f"  recorded, hold             {fmt(med('grip'))}   (grip)")
    print(f"  policy, A: state as recorded   {fmt(med('A'))}   share {fmt(med('shareA'))}")
    print(f"  policy, B: hand at neutral     {fmt(med('B'))}   share {fmt(med('shareB'))}")
    print("  (share: 0 = the demo's open hand, 1 = the demo's grip)")
    print("\nper demo, share A -> B, index and middle")
    for r in rows:
        print(f"  {r['demo']:28s} K {r['K']:5g}: index {r['shareA'][1]:5.2f} -> {r['shareB'][1]:5.2f}, "
              f"middle {r['shareA'][2]:5.2f} -> {r['shareB'][2]:5.2f}")

    if args.rollout:
        files = sorted(args.rollout.glob("episode_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
        demo = {k: np.stack([s[k] for s in starts]) for k in ("arm_q", "arm_qd", "force", "logK", "tcp")}
        print(f"\nrollout {args.rollout}: first live sample of {len(files)} episodes vs the demos' first samples")
        live = {k: [] for k in demo}
        for p in files:
            z = np.load(p)
            if "sample_state" not in z or len(z["sample_state"]) == 0:
                continue
            s = z["sample_state"][0]
            live["arm_q"].append(s[:N_ARM])
            live["arm_qd"].append(s[N_ARM:HAND0])
            if kind == "full":
                live["force"].append(s[HAND0 + N_HAND:HAND0 + N_HAND + len(FINGERS)])
            live["logK"].append(s[-1])
            live["tcp"].append(z["sample_env"][0] if len(z["sample_env"]) else np.zeros(0))
        for k, v in live.items():
            if not v:
                continue
            L = np.stack(v).reshape(len(v), -1)
            D = np.asarray(demo[k]).reshape(len(demo[k]), -1)
            if L.shape[1] == 0:
                continue
            print(f"  {k:7s} live median {fmt(np.median(L, axis=0))}")
            print(f"  {'':7s} demo median {fmt(np.median(D, axis=0))}   demo range "
                  f"[{fmt(D.min(axis=0))}] .. [{fmt(D.max(axis=0))}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())