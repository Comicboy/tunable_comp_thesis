#!/usr/bin/env python3
"""Does the policy copy its own hand position, and does its arm read the hand as a progress signal?

    python scripts/il/hand_copy_check.py --policy logs/real/train/<run>/checkpoints/last/pretrained_model \
        --demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5

lerobot env (torch, LeRobot 0.6.1, our package); the policy is loaded and run exactly as kswap_real.py
(= policy_server.py) does. No robot, a few minutes on the GPU.

Added 2026-12-12 (notes 10.17). In the rollouts the state-only networks' hand does not close
gradually on the way down as in the demos (index command at 115 mm: 0.07-0.13 rad vs 0.21 in the
demos), and the arm goes ~6 mm deeper before the hand closes; the wrist network's hand keeps up.
Hypothesis: the network reads its hand command off its own measured hand position (in the demos the
command is the measured position plus a small lead), so in closed loop the hand only creeps forward;
and the arm uses the hand's posture as a "how far along am I" signal. Two tests on the validation
demos, on the descent only (from 100 mm above the grasp height to the grasp; grasp = the index's
mean flexion > 0.25 rad, as grasp_pose_compare.py), each demo at its own K:

  A. copy test: the measured index flexion joints (and, separately, all 20 hand joints) are shifted
     by +delta and -delta in the state; everything else unchanged.
     ratio = (command(+delta) - command(-delta)) / (2 delta), same joints, chunk element 0 and 12
     (0.5 s ahead). ~1: the command follows the measured hand one to one (copying);
     ~0: the command ignores where the hand is and follows the rest of the state (height, ...).
  B. earlier-hand test: the whole measured hand is replaced by the hand of --back s earlier in the
     same demo (a more open hand, as in the rollouts); arm state, TCP, force, K and the image are kept.
     hand: ratio = change of the index command / change of the measured index flexion (element 0);
     arm:  change of the commanded TCP height [mm] at chunk elements 0 / 12 / 25 / 49 (0 / 0.5 / 1 / 2 s),
           base frame, through the UR5e forward kinematics. Negative = the arm aims lower when the hand
           looks less far along. (For the wrist network the image still shows the current hand.)
Printed: median [25 %, 75 %] over samples.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
RATE_HZ = 25.0
INDEX_FLEX = [4, 6, 7]          # index joints 0, 2, 3 in the finger-major order (thumb 0-3, index 4-7, ...)
GRASP_RAD = 0.25
ABOVE_MM = 100.0
ELEMENTS = (0, 12, 25, 49)

# UR5e nominal DH, the numbers of his quest_teleop2/robot/kinematics.py (copied: his module imports scipy,
# which the lerobot env may not have); pendant TCP 150 mm along the flange axis (notes 5.1).
DH_A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
DH_D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
DH_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
TOOL_Z = 0.150


def tcp_z(q: np.ndarray) -> np.ndarray:
    """(..., 6) arm joints -> (...) TCP height [m] in the base frame."""
    q = np.asarray(q, float)
    shape = q.shape[:-1]
    q = q.reshape(-1, 6)
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    c, s = np.cos(q), np.sin(q)
    ca, sa = np.cos(DH_ALPHA), np.sin(DH_ALPHA)
    for i in range(6):
        M = np.zeros((len(q), 4, 4))
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 0, 3] = c[:, i], -s[:, i] * ca[i], s[:, i] * sa[i], DH_A[i] * c[:, i]
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = s[:, i], c[:, i] * ca[i], -c[:, i] * sa[i], DH_A[i] * s[:, i]
        M[:, 2, 1], M[:, 2, 2], M[:, 2, 3], M[:, 3, 3] = sa[i], ca[i], DH_D[i], 1.0
        T = T @ M
    return (T[:, 2, 3] + TOOL_Z * T[:, 2, 2]).reshape(shape)


def load_kswap():
    spec = importlib.util.spec_from_file_location("kswap_real", HERE.parent / "real" / "kswap_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def q3(a) -> str:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return "(no samples)"
    return f"{np.median(a):6.2f} [{np.percentile(a, 25):6.2f}, {np.percentile(a, 75):6.2f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--demos", type=Path, nargs="+", required=True)
    ap.add_argument("--delta", type=float, default=0.05, help="shift of the measured hand joints, test A [rad]")
    ap.add_argument("--back", type=float, default=1.0, help="how much earlier the hand comes from, test B [s]")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    ks = load_kswap()
    from tunable_comp_real.policy_io import STATE_TERMS, env_state_arrays, state_arrays, state_kind_from_dim

    policy = ks.Policy(args.policy, args.device, args.batch)
    kind = state_kind_from_dim(policy.state_dim)
    hand0 = sum(n for name, n in STATE_TERMS[:STATE_TERMS.index(("hand_joint_pos", 20))])  # 12: after arm q, q_dot
    back = int(round(args.back * RATE_HZ))
    print(f"policy {args.policy}: state {kind}, env {policy.env_dim}, cameras {list(policy.cameras) or 'none'}, "
          f"k_hand_only = {getattr(policy.policy.config, 'k_hand_only', None)}")

    S, E, I, S_back, meta = [], [], {c: [] for c in policy.cameras}, [], []
    z_err = []
    for path in args.demos:
        with h5py.File(path, "r") as f:
            for name in sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1])):
                d = f["data"][name]
                K = ks.demo_stiffness(d.attrs)
                obs = {k: np.asarray(d["obs"][k][()]) for k in ("joint_pos", "joint_vel", "hand_q", "fingertip_force")}
                tcp = np.asarray(d["extra"]["tcp_pose"][()], float)
                z_err.append(np.abs(tcp_z(obs["joint_pos"]) - tcp[:, 2]).max())
                clo = obs["hand_q"][:, INDEX_FLEX].mean(axis=1)
                above = np.flatnonzero(clo > GRASP_RAD)
                if len(above) == 0:
                    continue
                g = int(above[0])
                t = np.arange(len(clo))
                sel = np.flatnonzero((t < g) & (1e3 * (tcp[:, 2] - tcp[g, 2]) <= ABOVE_MM) & (t >= back))
                if len(sel) == 0:
                    continue
                st = state_arrays(obs, K, kind).astype(np.float32)
                S.append(st[sel])
                sb = st[sel].copy()
                sb[:, hand0:hand0 + 20] = obs["hand_q"][sel - back]
                S_back.append(sb)
                if policy.env_dim:
                    E.append(env_state_arrays({"tcp_pose": tcp}, "tcp")[sel])
                for cam in policy.cameras:
                    blobs = d["obs"]["images"][cam]
                    I[cam].append(np.stack([ks.decode_jpeg(blobs[i]) for i in sel]))
                meta += [(K, float(clo[i] - clo[i - back])) for i in sel]
    if not S:
        print("no descent samples found")
        return 1
    print(f"copied UR5e kinematics vs recorded TCP height: max error {1e3 * max(z_err):.2f} mm (should be < 2 mm)")
    S, S_back = np.concatenate(S), np.concatenate(S_back)
    env = np.concatenate(E).astype(np.float32) if E else None
    imgs = {c: np.concatenate(v) for c, v in I.items()}
    Ks = np.array([m[0] for m in meta])
    dclo = np.array([m[1] for m in meta])
    print(f"{len(S)} descent samples from {len(args.demos)} files (K: " +
          ", ".join(f"{k:g} {np.sum(Ks == k)}" for k in np.unique(Ks)) + ")\n")

    def shifted(cols, sign):
        s = S.copy()
        s[:, [hand0 + c for c in cols]] += sign * args.delta
        return s

    base = policy.chunks(S, env, imgs)                                  # (N, H, 26) joint units
    print(f"A. copy test (shift of the measured hand joints by +/-{args.delta:g} rad)")
    for label, cols in (("index flexion joints", INDEX_FLEX), ("all 20 hand joints", list(range(20)))):
        up = policy.chunks(shifted(cols, +1), env, imgs)
        dn = policy.chunks(shifted(cols, -1), env, imgs)
        r = (up[..., [6 + c for c in INDEX_FLEX]] - dn[..., [6 + c for c in INDEX_FLEX]]).mean(-1) / (2 * args.delta)
        print(f"   {label:22s} index command / shift: element 0 {q3(r[:, 0])}   element 12 {q3(r[:, 12])}")
        if cols == list(range(20)):
            rh = (up[..., 6:] - dn[..., 6:]) / (2 * args.delta)
            print(f"   {'':22s} all hand joints (own joint): element 0 {q3(rh[:, 0].ravel())}")

    print(f"\nB. earlier-hand test (the measured hand of {args.back:g} s earlier, everything else kept)")
    bk = policy.chunks(S_back, env, imgs)
    d_cmd = (bk[:, 0, [6 + c for c in INDEX_FLEX]] - base[:, 0, [6 + c for c in INDEX_FLEX]]).mean(-1)
    moved = np.abs(dclo) > 0.02
    print(f"   samples where the index was > 0.02 rad less closed {args.back:g} s earlier: {moved.sum()} of {len(S)}"
          f" (median change {q3(-dclo[moved])} rad)")
    print(f"   hand: index command change / measured index change, element 0: {q3(d_cmd[moved] / -dclo[moved])}")
    dz = 1e3 * (tcp_z(bk[:, :, :6]) - tcp_z(base[:, :, :6]))          # (N, H) mm
    for K in np.unique(Ks):
        m = moved & (Ks == K)
        parts = "   ".join(f"{e / RATE_HZ:.1f} s {q3(dz[m, e])}" for e in ELEMENTS)
        print(f"   arm, K = {K:g}: change of the commanded TCP height [mm]   {parts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())