#!/usr/bin/env python3
"""In which direction does K move the policy's arm command, at the same demo state?

    PYTHONPATH="$PWD/third_party/quest_teleop_2" python scripts/real/kswap_arm_direction.py \
        logs/real/eval/kswap/k2_tcp_s2000_val/kswap.h5 [more kswap.h5 files]

Teleop env (h5py, numpy, scipy for his kinematics); reads the arrays kswap_real.py saved; no policy,
no robot. Added 2026-12-12: in the rollouts all three vanilla networks grasped the prism 2.5-7 mm
LOWER at K = 100 than at K = 300, while the demos grasp at the same height at both K. Question:
is "lower at K = 100" already in the network's single-step answer (same state, only K changed), or
does it only build up in closed loop?

For every validation-demo sample, kswap.h5 holds the policy's first chunk action and its ensembled
action at each given K. The arm part is put through the UR5e forward kinematics (his nominal DH,
pendant TCP 150 mm along the flange axis) and the TCP of the command at the lowest K is compared
with the one at the highest K: Delta = TCP(K_lo) - TCP(K_hi), base frame, mm. Printed per phase:
  approach      before the first contact sample (forces 0; the law's change is 0 here);
  last 1 s      the last second before contact (where the grasp height is decided);
  contact       from the first contact sample on.
median [25 %, 75 %] over samples of all demos, x / y / z, and |Delta|.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    from quest_teleop2.robot.kinematics import flange
except ImportError as exc:      # his package (third_party/quest_teleop_2) must be on PYTHONPATH
    sys.exit(f"his kinematics not importable ({exc}); export PYTHONPATH=\"$PWD/third_party/quest_teleop_2\"")

N_ARM = 6
TOOL = np.eye(4)
TOOL[2, 3] = 0.150              # pendant TCP: 150 mm along the flange axis (notes 5.1)
RATE_HZ = 25.0


def tcp(q_arm: np.ndarray) -> np.ndarray:
    return (flange(np.asarray(q_arm, float)) @ TOOL)[..., :3, 3]


def stats(rows: list[np.ndarray]) -> str:
    if not rows:
        return "(no samples)"
    D = 1e3 * np.concatenate(rows)                  # (n, 3) mm
    q = lambda a: f"{np.median(a):6.1f} [{np.percentile(a, 25):6.1f}, {np.percentile(a, 75):6.1f}]"
    return (f"x {q(D[:, 0])}  y {q(D[:, 1])}  z {q(D[:, 2])}  |D| {np.median(np.linalg.norm(D, axis=1)):5.1f}"
            f"   ({len(D)} samples)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+", help="kswap.h5 written by kswap_real.py")
    args = ap.parse_args()
    for path in args.files:
        with h5py.File(path, "r") as f:
            ks = [float(k) for k in json.loads(f.attrs["K_given"])]
            lo, hi = int(np.argmin(ks)), int(np.argmax(ks))
            print(f"\n{path}  (policy {f.attrs.get('policy', '?')})")
            print(f"  Delta = TCP of the arm command at K = {ks[lo]:g} minus at K = {ks[hi]:g}, same state [mm]")
            for key in ("first_act", "ens_act"):
                phases = {"approach": [], "last 1 s": [], "contact": []}
                for name, g in f["demos"].items():
                    A = np.asarray(g[key][()], float)                   # (T, nK, 26)
                    first = int(g.attrs["first"])
                    delta = tcp(A[:, lo, :N_ARM]) - tcp(A[:, hi, :N_ARM])
                    ok = np.all(np.isfinite(delta), axis=1)
                    t = np.arange(len(delta))
                    phases["approach"].append(delta[ok & (t < first)])
                    phases["last 1 s"].append(delta[ok & (t < first) & (t >= first - RATE_HZ)])
                    phases["contact"].append(delta[ok & (t >= first)])
                label = "first chunk action" if key == "first_act" else "ensembled action"
                print(f"  {label}")
                for ph, rows in phases.items():
                    print(f"    {ph:9s} {stats(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())