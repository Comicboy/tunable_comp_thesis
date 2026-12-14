#!/usr/bin/env python3
"""Where and when does the hand close on the prism, per K: demos vs rollouts.

    python scripts/real/grasp_pose_compare.py \
        --demos logs/real/demos/lift_K100.hdf5 logs/real/demos/lift_K300.hdf5 \
        --rollouts logs/real/rollouts/k2_tcp_s2000_2026-12-11_20-20-01 [more rollout folders]

Teleop env (h5py, numpy); no robot, no policy server. Added 2026-12-11 after the first valid
rollout of k2_tcp_s2000: at K = 100 the policy closed the hand 1.4 s earlier and ~7 mm lower than at
K = 300, and the index pad never registered a force in the hold (0/20 automatic successes; the
prism was held, by eye, by parts the glove does not sense). Question: do the demos also grasp lower
and earlier at K = 100 (an operator difference the policy copied), or is it the policy's own use of
K as a label?

Per episode (demos: every sample, 25 Hz; rollouts: every servo tick, 125 Hz; both start at GO):
  closure  the index's mean flexion over its three flexion joints, measured [rad];
  grasp    the first moment it exceeds --closure (default 0.25 rad; open hand ~0.05, grip ~0.40);
  t_grasp  time from GO [s];
  TCP      position at the grasp relative to the start [mm] (base frame x, y, z) and its rotation
           relative to the start [deg]; lowest TCP z relative to the start [mm];
  hold     the last 3 s: median index force [N], share of the time with index > 0.3 N.
Printed per source and K: median [25 %, 75 %] over episodes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

INDEX = 1                      # finger order thumb, index, middle, ring, little
FLEX = [0, 2, 3]               # flexion joints within a finger (1 = abduction)
HOLD_S = 3.0
CONTACT_N = 0.3


def rotvec_to_R(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def episode_stats(t: np.ndarray, hand_q: np.ndarray, tcp: np.ndarray, force: np.ndarray,
                  closure_rad: float) -> dict | None:
    """t (T,) s from GO; hand_q (T, 20) rad; tcp (T, 6) [x y z rx ry rz]; force (T, 5) N."""
    clo = hand_q[:, 4 * INDEX:4 * INDEX + 4][:, FLEX].mean(axis=1)
    above = np.flatnonzero(clo > closure_rad)
    if len(above) == 0:
        return None
    i = int(above[0])
    R0, Ri = rotvec_to_R(tcp[0, 3:]), rotvec_to_R(tcp[i, 3:])
    cosang = np.clip((np.trace(R0.T @ Ri) - 1) / 2, -1, 1)
    hold = t >= t[-1] - HOLD_S
    return {"t_grasp": float(t[i] - t[0]),
            "x": 1e3 * float(tcp[i, 0] - tcp[0, 0]), "y": 1e3 * float(tcp[i, 1] - tcp[0, 1]),
            "z": 1e3 * float(tcp[i, 2] - tcp[0, 2]), "rot": float(np.degrees(np.arccos(cosang))),
            "z_low": 1e3 * float(tcp[:, 2].min() - tcp[0, 2]),
            "F_hold": float(np.median(force[hold, INDEX])),
            "on_hold": float(np.mean(force[hold, INDEX] > CONTACT_N))}


def from_demos(files: list[Path], closure_rad: float, rate_hz: float = 25.0) -> dict[float, list[dict]]:
    out: dict[float, list[dict]] = {}
    for path in files:
        with h5py.File(path, "r") as f:
            for name in sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1])):
                d = f["data"][name]
                hq = np.asarray(d["obs"]["hand_q"][()], float)
                st = episode_stats(np.arange(len(hq)) / rate_hz, hq, np.asarray(d["extra"]["tcp_pose"][()], float),
                                   np.asarray(d["obs"]["fingertip_force"][()], float), closure_rad)
                K = float(np.asarray(d["obs"]["stiffness"][()]).flat[0])
                if st is not None:
                    out.setdefault(K, []).append(st)
    return out


def from_rollout(folder: Path, closure_rad: float) -> dict[float, list[dict]]:
    res = json.loads((folder / "results.json").read_text())
    out: dict[float, list[dict]] = {}
    for e in res["episodes"]:
        if e["outcome"] == "aborted":
            continue
        z = np.load(folder / f"episode_{e['episode']}.npz")
        st = episode_stats(z["tick_t"], z["hand_q"], z["tcp_pose"], z["force"], closure_rad)
        if st is not None:
            out.setdefault(float(e["stiffness"]), []).append(st)
    return out


def show(label: str, data: dict[float, list[dict]]) -> None:
    def q(v):
        a = np.asarray(v, float)
        return f"{np.median(a):7.1f} [{np.percentile(a, 25):6.1f}, {np.percentile(a, 75):6.1f}]"
    def q2(v):
        a = np.asarray(v, float)
        return f"{np.median(a):5.2f} [{np.percentile(a, 25):4.2f}, {np.percentile(a, 75):4.2f}]"
    print(f"\n{label}")
    for K in sorted(data):
        r = data[K]
        col = lambda k: [x[k] for x in r]
        print(f"  K = {K:g} ({len(r)} episodes)")
        print(f"    t_grasp [s]       {q2(col('t_grasp'))}")
        print(f"    TCP at grasp [mm] x {q(col('x'))}   y {q(col('y'))}   z {q(col('z'))}")
        print(f"    TCP rotation [deg] {q(col('rot'))}   lowest z [mm] {q(col('z_low'))}")
        print(f"    hold: index force [N] {q2(col('F_hold'))}   share > {CONTACT_N} N {q2(col('on_hold'))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", type=Path, nargs="*", default=[])
    ap.add_argument("--rollouts", type=Path, nargs="*", default=[])
    ap.add_argument("--closure", type=float, default=0.25, help="index mean flexion that counts as closed [rad]")
    args = ap.parse_args()
    if not args.demos and not args.rollouts:
        ap.error("give --demos and/or --rollouts")
    if args.demos:
        show("demos (" + ", ".join(p.name for p in args.demos) + ")", from_demos(args.demos, args.closure))
    for folder in args.rollouts:
        show(f"rollout {folder.name}", from_rollout(folder, args.closure))
    return 0


if __name__ == "__main__":
    sys.exit(main())