#!/usr/bin/env python3
"""The whole descent in closed loop, offline: does the policy grasp too deep and too late on its own?

    python scripts/il/free_loop_check.py --policy logs/real/train/<run>/checkpoints/last/pretrained_model \
        --demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5

lerobot env (torch, LeRobot 0.6.1, our package). No robot, a few minutes on the GPU. State-only
(TCP / no-force) networks only: an image cannot be simulated.

Added 2026-12-13 (notes 10.17). On the robot the state-only networks grasp ~6 mm below the demos and
close ~1 s late. hand_loop_check.py (arm replayed from the demo, hand in closed loop) showed that the
hand command feeds on the hand's own state, but that with the demo's arm the hand still closes on
time -- so the late, deep grasp needs the arm and the hand in the loop together. Up to the grasp
nothing is touched (fingertip forces 0), so the whole descent can be simulated:

  start   each validation demo's state at GO (arm joints, hand), run at every --k;
  policy  state = [arm q, arm q_dot, simulated hand, forces 0, log10 K], environment state = TCP from
          the UR5e forward kinematics of the simulated arm; chunk -> temporal ensembling (--ens, as the
          server) -> arm joint targets + hand commands;
  arm     follows its targets as a per-joint delay + first-order lag, fitted on the demos (recorded
          targets vs measured joints; the UR's speed / acceleration limits of rollout_real.py are not
          modelled); q_dot from the step;
  hand    the drive model of hand_loop_check.py, fitted on the demos' free motion ("fit": the hand
          reaches only part of each command, as the real one) or "ideal" (reaches every command);
  stop    grasp = index mean flexion > 0.25 rad (as grasp_pose_compare.py), or --max-s.

Printed per K and drive model, median [25 %, 75 %] over runs, next to the demos and the robot:
TCP height at the grasp and the lowest before it (absolute, mm), time of the grasp, time of passing
109 mm and the gap between the two, and the index at 200 / 150 / 125 / 115 / 110 mm. If the loop
grasps deep and late with the fitted drive, the offline loop reproduces the robot and can test
remedies; if not, the cause is something it leaves out (e.g. the real arm's limits).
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
DT = 1.0 / RATE_HZ
HEIGHTS_MM = (200, 150, 125, 115, 110)
PASS_MM = 109.0
ARM_TAUS_MS = (0, 20, 40, 60, 80, 120, 160)
ARM_DELAYS = (0, 1, 2, 3)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HC = load("hand_copy_check", HERE / "hand_copy_check.py")      # UR5e nominal DH (his numbers)
HL = load("hand_loop_check", HERE / "hand_loop_check.py")      # hand drive model, its fit, q3


def tcp_xyz(q: np.ndarray) -> np.ndarray:
    """(N, 6) arm joints -> (N, 3) TCP position [m], base frame (pendant TCP 150 mm along the flange)."""
    q = np.atleast_2d(np.asarray(q, float))
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    c, s = np.cos(q), np.sin(q)
    ca, sa = np.cos(HC.DH_ALPHA), np.sin(HC.DH_ALPHA)
    for i in range(6):
        M = np.zeros((len(q), 4, 4))
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 0, 3] = c[:, i], -s[:, i] * ca[i], s[:, i] * sa[i], HC.DH_A[i] * c[:, i]
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = s[:, i], c[:, i] * ca[i], -c[:, i] * sa[i], HC.DH_A[i] * s[:, i]
        M[:, 2, 1], M[:, 2, 2], M[:, 2, 3], M[:, 3, 3] = sa[i], ca[i], HC.DH_D[i], 1.0
        T = T @ M
    return T[:, :3, 3] + HC.TOOL_Z * T[:, :3, 2]


class Arm:
    """q follows the target delayed by `delay` samples with a first-order lag (time constant tau)."""

    def __init__(self, tau_ms: float, delay: int):
        self.alpha = 1.0 if tau_ms <= 0 else 1.0 - np.exp(-DT / (tau_ms / 1e3))
        self.delay = delay


def fit_arm(demos: list[dict]) -> Arm:
    best = None
    for tau in ARM_TAUS_MS:
        for delay in ARM_DELAYS:
            arm = Arm(tau, delay)
            err = []
            for d in demos:
                tgt, q = d["arm_cmd"], d["arm_q"]
                sim = np.empty_like(q)
                cur, hist = q[0].copy(), [q[0].copy()] * delay + list(tgt)
                for t in range(len(q)):
                    sim[t] = cur
                    cur = cur + arm.alpha * (hist[t] - cur)
                err.append(1e3 * (tcp_xyz(sim) - tcp_xyz(q)))
            e = float(np.sqrt(np.mean(np.concatenate(err) ** 2)))
            if best is None or e < best[0]:
                best = (e, tau, delay)
    e, tau, delay = best
    print(f"arm model: delay {delay * 40} ms, time constant {tau} ms; the demos' own targets through it vs the "
          f"measured TCP: rms {e:.1f} mm per axis")
    return Arm(tau, delay)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--demos", type=Path, nargs="+", required=True)
    ap.add_argument("--k", type=float, nargs="+", default=[100.0, 300.0])
    ap.add_argument("--ens", type=float, default=0.01)
    ap.add_argument("--drive", choices=("fit", "ideal", "both"), default="both")
    ap.add_argument("--max-s", type=float, default=15.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    ks = HL.load_kswap()
    from tunable_comp_real.policy_io import JointRange, action_arrays, log10_stiffness, state_kind_from_dim

    policy = ks.Policy(args.policy, args.device, args.batch)
    if policy.cameras:
        print("this network uses images; the free-motion loop cannot simulate them")
        return 1
    if policy.env_dim not in (0, 3):
        print(f"unexpected environment state size {policy.env_dim}")
        return 1
    kind = state_kind_from_dim(policy.state_dim)
    with_force = kind == "full"
    H = policy.chunk_size
    print(f"policy {args.policy}: state {kind}, env {policy.env_dim}, ensembling {args.ens:g}, K {args.k}")

    demos, ref = [], {"z_grasp": [], "t_grasp": [], "gap": []}
    for path in args.demos:
        with h5py.File(path, "r") as f:
            for name in sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1])):
                d = f["data"][name]
                hand = np.asarray(d["obs"]["hand_q"][()], float)
                force = np.asarray(d["obs"]["fingertip_force"][()], float)
                acts = action_arrays(np.asarray(d["actions"][()]), JointRange.from_attrs(d.attrs)).astype(float)
                tcp = np.asarray(d["extra"]["tcp_pose"][()], float)
                touch = np.flatnonzero(force.max(axis=1) > HL.TOUCH)
                clo = hand[:, HL.INDEX_FLEX].mean(axis=1)
                g = np.flatnonzero(clo > HL.GRASP_RAD)
                demos.append({"hand": hand, "cmd": acts[:, 6:], "arm_cmd": acts[:, :6],
                              "arm_q": np.asarray(d["obs"]["joint_pos"][()], float),
                              "free": int(touch[0]) if len(touch) else len(hand)})
                if len(g):
                    z = 1e3 * tcp[:, 2]
                    p = np.flatnonzero(z <= PASS_MM)
                    ref["z_grasp"].append(z[g[0]])
                    ref["t_grasp"].append(g[0] * DT)
                    ref["gap"].append((g[0] - p[0]) * DT if len(p) and p[0] <= g[0] else 0.0)
    print(f"{len(demos)} demos; their own grasp: height {HL.q3(ref['z_grasp'])} mm, time {HL.q3(ref['t_grasp'])} s, "
          f"passing {PASS_MM:g} mm -> grasp {HL.q3(ref['gap'])} s")
    fitted, ideal, _, _ = HL.fit_drive(demos)
    arm = fit_arm(demos)
    drives = {"fit": [("fitted hand drive", fitted)], "ideal": [("ideal hand drive", ideal)],
              "both": [("fitted hand drive", fitted), ("ideal hand drive", ideal)]}[args.drive]
    w = np.exp(-args.ens * np.arange(H))
    steps = int(args.max_s * RATE_HZ)

    for label, drive in drives:
        runs = [(K, i) for K in args.k for i in range(len(demos))]
        n = len(runs)
        q = np.stack([demos[i]["arm_q"][0] for _, i in runs])
        qd = np.zeros_like(q)
        arm_hist = [[q[r].copy()] * arm.delay for r in range(n)]
        sim = [drive.start(demos[i]["hand"][0]) for _, i in runs]
        logk = np.array([float(log10_stiffness(K)) for K, _ in runs], np.float32)
        buf = [[] for _ in range(n)]
        done = np.zeros(n, bool)
        z_hist = [[] for _ in range(n)]
        clo_hist = [[] for _ in range(n)]
        out = [None] * n
        for t in range(steps):
            act = np.flatnonzero(~done)
            if len(act) == 0:
                break
            hand = np.stack([drive.measured(sim[r]) for r in act])
            parts = [q[act], qd[act], hand]
            if with_force:
                parts.append(np.zeros((len(act), 5)))
            parts.append(logk[act, None])
            S = np.concatenate(parts, axis=1).astype(np.float32)
            xyz = tcp_xyz(q[act])
            E = xyz.astype(np.float32) if policy.env_dim else None
            ch = policy.chunks(S, E, {})
            for k, r in enumerate(act):
                z = 1e3 * xyz[k, 2]
                c = float(hand[k, HL.INDEX_FLEX].mean())
                z_hist[r].append(z)
                clo_hist[r].append(c)
                if c > HL.GRASP_RAD:
                    done[r] = True
                    out[r] = t
                    continue
                buf[r].append((t, ch[k]))
                buf[r] = buf[r][-H:]
                preds = [(s, cc) for s, cc in buf[r] if 0 <= t - s < H]
                ww = w[:len(preds)]
                a = sum(wi * cc[t - s] for wi, (s, cc) in zip(ww, preds)) / ww.sum()
                arm_hist[r].append(a[:6].copy())
                target = arm_hist[r].pop(0)
                q_new = q[r] + arm.alpha * (target - q[r])
                qd[r] = (q_new - q[r]) / DT
                q[r] = q_new
                drive.step(sim[r], a[6:])

        print(f"\n== {label} (arm and hand in closed loop, forces 0)")
        for K in args.k:
            ids = [r for r in range(n) if runs[r][0] == K]
            zg, zl, tg, gap, never = [], [], [], [], 0
            at = {h: [] for h in HEIGHTS_MM}
            for r in ids:
                z = np.asarray(z_hist[r])
                c = np.asarray(clo_hist[r])
                for h in HEIGHTS_MM:
                    k = np.flatnonzero(z <= h)
                    at[h].append(c[k[0]] if len(k) else np.nan)
                if out[r] is None:
                    never += 1
                    zl.append(z.min())
                    continue
                g = out[r]
                zg.append(z[g])
                zl.append(z[:g + 1].min())
                tg.append(g * DT)
                p = np.flatnonzero(z <= PASS_MM)
                gap.append((g - p[0]) * DT if len(p) and p[0] <= g else np.nan)
            print(f"  K = {K:g} ({len(ids)} runs{f', {never} not closed within {args.max_s:g} s' if never else ''})")
            print(f"    grasp height {HL.q3(zg)} mm   lowest {HL.q3(zl)} mm   grasp time {HL.q3(tg)} s   "
                  f"passing {PASS_MM:g} mm -> grasp {HL.q3(gap)} s")
            print("    index at " + "   ".join(f"{h} mm {HL.q3(at[h])}" for h in HEIGHTS_MM))
    print("\nfor comparison, robot (kh networks, 12-12, ensembling 0.01): grasp height 102.0-104.2 mm, grasp time "
          "6.3-7.8 s, passing 109 mm -> grasp 0.9-1.0 s; demos ~108.5 mm, ~5.4 s, ~0 s")
    return 0


if __name__ == "__main__":
    sys.exit(main())