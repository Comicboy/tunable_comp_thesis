#!/usr/bin/env python3
"""Checks of act_ktoken's k_hand_only (2026-12-12): the arm's outputs must not depend on K.

    export PYTHONPATH="$PWD/third_party/quest_teleop_2${PYTHONPATH:+:$PYTHONPATH}"
    python scripts/il/k_hand_only_check.py --policy logs/real/train/<run>/checkpoints/last/pretrained_model \
        --demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5 [--k 100 300]
    python scripts/il/k_hand_only_check.py --compare OLD/kswap.h5 NEW/kswap.h5

lerobot env (torch, LeRobot 0.6.1, our package); the policy is loaded and run exactly as kswap_real.py
(= policy_server.py) does. No robot.

Mode 1 (--policy): every state of the given demos is put to the policy at both K (log10 K replaced in
the state), first with k_hand_only off and then on (toggled in the loaded config: the switch adds no
weights, so any act_ktoken checkpoint can be run both ways; a checkpoint trained with it on should be
run with it on). Reported, over all states and all 50 chunk elements:
  1. off: how much the arm's command changes with K (a vanilla network: nonzero; information);
  2. on:  the same -> must be 0 (PASS if <= 1e-6 rad: the arm's half never sees K);
  3. on vs off, the hand at the same K: identical inputs, the hand comes from the half with the real K
     -> equal up to float noise of a different batch size (PASS if <= 1e-4 rad);
  4. on: how much the hand changes with K (as in 1 for the hand: must stay nonzero, information).
Mode 2 (--compare): the arrays of two kswap.h5 files of the same policy and demos (e.g. one written
before and one after the 2026-12-12 change of modeling_act_ktoken.py, k_hand_only off) must agree:
the regression check of the refactored forward pass (PASS if every array agrees to 1e-5).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
N_ARM = 6


def load_kswap():
    spec = importlib.util.spec_from_file_location("kswap_real", HERE.parent / "real" / "kswap_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(ok: bool, text: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    return ok


def compare(old: Path, new: Path) -> int:
    print(f"compare {old}\n     vs {new}")
    worst, ok = 0.0, True
    with h5py.File(old, "r") as a, h5py.File(new, "r") as b:
        names = sorted(a["demos"])
        if names != sorted(b["demos"]):
            print("  [FAIL] the two files hold different demos")
            return 1
        for name in names:
            for key in a["demos"][name]:
                x, y = np.asarray(a["demos"][name][key][()], float), np.asarray(b["demos"][name][key][()], float)
                if x.shape != y.shape:
                    print(f"  [FAIL] {name}/{key}: shapes {x.shape} vs {y.shape}")
                    ok = False
                    continue
                both = np.isfinite(x) & np.isfinite(y)
                if not np.array_equal(np.isfinite(x), np.isfinite(y)):
                    print(f"  [FAIL] {name}/{key}: NaN pattern differs")
                    ok = False
                if both.any():
                    worst = max(worst, float(np.max(np.abs(x[both] - y[both]))))
    ok &= check(worst <= 1e-5, f"largest difference over all arrays {worst:.2e} (rad / m / N)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy")
    ap.add_argument("--demos", type=Path, nargs="+", default=[])
    ap.add_argument("--k", type=float, nargs=2, default=[100.0, 300.0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--compare", type=Path, nargs=2, metavar=("OLD", "NEW"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not args.policy or not args.demos:
        ap.error("give --policy and --demos, or --compare OLD NEW")

    ks = load_kswap()
    from tunable_comp_real.policy_io import env_state_arrays, state_arrays, state_kind_from_dim

    policy = ks.Policy(args.policy, args.device, args.batch)
    cfg = policy.policy.config
    if getattr(cfg, "k_hand_only", None) is None:
        print("this checkpoint's plugin has no k_hand_only (old act_ktoken files on this machine?)")
        return 1
    trained_with = bool(cfg.k_hand_only)
    kind = state_kind_from_dim(policy.state_dim)
    print(f"policy {args.policy}: {cfg.type}, state {kind}, env {policy.env_dim}, cameras {list(policy.cameras) or 'none'},"
          f" trained with k_hand_only = {trained_with}, arm = first {cfg.k_free_action_dims} action entries")

    # every state of every demo, at both K
    S = {K: [] for K in args.k}
    E, I = [], {cam: [] for cam in policy.cameras}
    for path in args.demos:
        with h5py.File(path, "r") as f:
            for name in sorted(k for k in f["data"] if k.startswith("demo_")):
                d = f["data"][name]
                obs = {k: np.asarray(d["obs"][k][()]) for k in
                       ("joint_pos", "joint_vel", "hand_q", "fingertip_force", "stiffness")}
                for K in args.k:
                    S[K].append(state_arrays(obs, K, kind))
                if policy.env_dim:
                    E.append(env_state_arrays({"tcp_pose": np.asarray(d["extra"]["tcp_pose"][()])}, "tcp"))
                for cam in policy.cameras:
                    I[cam].append(np.stack([ks.decode_jpeg(b) for b in d["obs"]["images"][cam][()]]))
    S = {K: np.concatenate(v).astype(np.float32) for K, v in S.items()}
    env = np.concatenate(E).astype(np.float32) if E else None
    imgs = {cam: np.concatenate(v) for cam, v in I.items()}
    k0, k1 = args.k
    print(f"{len(S[k0])} states from {len(args.demos)} files, K = {k0:g} and {k1:g}\n")

    out = {}
    for mode in (False, True):
        cfg.k_hand_only = mode
        for K in args.k:
            out[mode, K] = policy.chunks(S[K], env, imgs)          # (N, H, 26) in joint units
    cfg.k_hand_only = trained_with

    arm, hand = slice(0, cfg.k_free_action_dims), slice(cfg.k_free_action_dims, None)
    d_arm_off = np.abs(out[False, k0][..., arm] - out[False, k1][..., arm])
    d_arm_on = np.abs(out[True, k0][..., arm] - out[True, k1][..., arm])
    d_hand_same = max(float(np.max(np.abs(out[True, K][..., hand] - out[False, K][..., hand]))) for K in args.k)
    d_hand_on = np.abs(out[True, k0][..., hand] - out[True, k1][..., hand])
    d_hand_off = np.abs(out[False, k0][..., hand] - out[False, k1][..., hand])

    ok = True
    print(f"  1. off: arm change with K, median {1e3 * np.median(d_arm_off.max(-1)):.2f} mrad, "
          f"max {1e3 * d_arm_off.max():.1f} mrad (largest joint; information)")
    ok &= check(float(d_arm_on.max()) <= 1e-6, f"2. on: arm change with K, max {d_arm_on.max():.2e} rad (must be 0)")
    ok &= check(d_hand_same <= 1e-4, f"3. on vs off, hand at the same K: max difference {d_hand_same:.2e} rad")
    ok &= check(float(np.median(d_hand_on.max(-1))) > 0,
                f"4. on: hand change with K, median {1e3 * np.median(d_hand_on.max(-1)):.2f} mrad "
                f"(off: {1e3 * np.median(d_hand_off.max(-1)):.2f} mrad; must stay nonzero)")
    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())