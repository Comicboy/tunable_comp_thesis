"""How much does the index oscillate after the grasp, in the demos and in the rollouts? One measure for both.

2026-12-16 (notes_real_setup.md 10.17). The wrist Sobolev network at hand ensembling -0.2 makes the index swing
back and forth from the grasp on (~2.7 Hz). Decision (Balazs): chatter disqualifies a setting like a stall. Before
judging a setting, compare with the demos: if the demos (operator + law, recorded the same way) oscillate as much,
the policy only copies them.

Per episode, at 25 Hz, from 0.5 s after the index's first contact (index force > --contact N) to the end of the
recording (the success hold ends both demos and rollouts):
  - the slow movement is removed with a 1 s moving average (grasp, lift, slow drift), the ends trimmed;
  - measured index j3: peak-to-peak (5th-95th percentile) of the fast part  -> how much the finger really moves;
  - commanded index flexion j1 + j3 + j4: the same, and its dominant frequency (Hann window, >= 0.3 Hz);
    (demos: the law's command extra/hand_q_cmd; rollouts: the policy's action)
  - index force: peak-to-peak of the fast part, and in the hold (TCP >= 145 mm above its lowest point, from 0.5 s
    after reaching it) the minimum and the share of samples below 0.05 N.
Per source and K: medians and the largest episode value. The proposed chatter mark (12-16): measured index j3
peak-to-peak <= 20 mrad and the K = 100 hold force never at 0.

Rollouts need numpy only; demos also need h5py. Run from the repo root (teleop or lerobot env):
    python scripts/real/hand_chatter.py \\
        --demos logs/real/demos/lift_K100.hdf5 logs/real/demos/lift_K300.hdf5 \\
        --val-demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5 \\
        --rollouts logs/real/rollouts/<folder> [<folder> ...]
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)   # medians of empty groups print as nan

INDEX = 1                          # finger index in the 5 fingertip forces
INDEX_FLEX = [4, 6, 7]             # hand joints: index j1, j3, j4 (finger-major, j2 = spread)
INDEX_J3 = 6
RATE_HZ = 25.0
SMOOTH = 25                        # samples in the moving average that defines the slow part (1 s)
AFTER_CONTACT_S = 0.5
HOLD_M, HOLD_DELAY_S = 0.145, 0.5
MIN_FREQ_HZ = 0.3


def fast_part(x: np.ndarray) -> np.ndarray:
    """x minus its 1 s moving average, with half a window trimmed at each end (the average is biased there)."""
    slow = np.convolve(x, np.ones(SMOOTH) / SMOOTH, mode="same")
    h = SMOOTH // 2
    return (x - slow)[h:-h]


def p2p(x: np.ndarray) -> float:
    return float(np.percentile(x, 95) - np.percentile(x, 5)) if len(x) else np.nan


def dominant_hz(x: np.ndarray) -> float:
    if len(x) < 2 * SMOOTH:
        return np.nan
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freq = np.fft.rfftfreq(len(x), 1.0 / RATE_HZ)
    ok = freq >= MIN_FREQ_HZ
    return float(freq[ok][np.argmax(spec[ok])])


def episode_stats(z: np.ndarray, force: np.ndarray, cmd: np.ndarray, q: np.ndarray, contact_n: float) -> dict | None:
    """z: TCP height [m]; force (T, 5) [N]; cmd, q (T, 20) [rad]; all at 25 Hz from the episode's start."""
    f = force[:, INDEX]
    hit = np.flatnonzero(f > contact_n)
    if not len(hit):
        return None
    start = hit[0] + int(round(AFTER_CONTACT_S * RATE_HZ))
    if len(z) - start < 3 * SMOOTH:                 # too short after contact to say anything
        return None
    sl = slice(start, len(z))
    flex = cmd[sl][:, INDEX_FLEX].sum(axis=1)
    out = {
        "q_j3_p2p": p2p(fast_part(q[sl, INDEX_J3])),
        "cmd_p2p": p2p(fast_part(flex)),
        "cmd_hz": dominant_hz(fast_part(flex)),
        "f_p2p": p2p(fast_part(f[sl])),
    }
    low = int(np.argmin(z))
    above = np.flatnonzero((z - z[low] >= HOLD_M) & (np.arange(len(z)) > low))
    if len(above):
        h0 = above[0] + int(round(HOLD_DELAY_S * RATE_HZ))
        fh = f[h0:]
        out["hold_min"] = float(fh.min()) if len(fh) else np.nan
        out["hold_zero"] = float(np.mean(fh < 0.05)) if len(fh) else np.nan
    else:
        out["hold_min"] = out["hold_zero"] = np.nan
    return out


def read_demos(paths: list[Path], contact_n: float) -> dict:
    import h5py                                     # only needed for demos
    per_k = {}
    for path in paths:
        with h5py.File(path, "r") as fh:
            names = sorted((k for k in fh["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = fh["data"][name]
                K = float(np.asarray(d.attrs["stiffness"]).reshape(-1)[0])
                s = episode_stats(np.asarray(d["extra"]["tcp_pose"][()], float)[:, 2],
                                  np.asarray(d["obs"]["fingertip_force"][()], float),
                                  np.asarray(d["extra"]["hand_q_cmd"][()], float),
                                  np.asarray(d["obs"]["hand_q"][()], float), contact_n)
                if s is not None:
                    per_k.setdefault(K, []).append(s)
    return per_k


def read_rollouts(folder: Path, contact_n: float) -> dict:
    res = json.loads((folder / "results.json").read_text())
    per_k = {}
    for e in res["episodes"]:
        if e.get("outcome") != "success":
            continue
        z_ = np.load(folder / f"episode_{e['episode']}.npz")
        t = np.asarray(z_["sample_t"], float)
        tick_t = np.asarray(z_["tick_t"], float)
        ti = np.clip(np.searchsorted(tick_t, t), 0, len(tick_t) - 1)
        s = episode_stats(np.asarray(z_["tcp_pose"], float)[ti, 2],      # tick log: works without env state
                          np.asarray(z_["force"], float)[ti],              # tick log: works without forces in the state
                          np.asarray(z_["sample_action"], float)[:, 6:],
                          np.asarray(z_["sample_state"], float)[:, 12:32], contact_n)
        if s is not None:
            per_k.setdefault(float(e["stiffness"]), []).append(s)
    return per_k


def report(label: str, per_k: dict) -> None:
    if not per_k:
        print(f"\n=== {label}: nothing read")
        return
    print(f"\n=== {label} ===")
    print("  K      n | index j3 measured p2p [mrad] | command j1+j3+j4 p2p [mrad] | command freq [Hz] | "
          "force p2p [N] | hold min [N] | hold < 0.05 N")
    print("           |        median (max)          |        median (max)         |      median       | "
          "median (max) | median (min) |  median (max)")
    for K in sorted(per_k):
        v = per_k[K]
        a = lambda key: np.array([x[key] for x in v], float)
        print(f"  {K:5g} {len(v):3d} | {np.nanmedian(a('q_j3_p2p')) * 1e3:13.0f} ({np.nanmax(a('q_j3_p2p')) * 1e3:4.0f})"
              f"          | {np.nanmedian(a('cmd_p2p')) * 1e3:12.0f} ({np.nanmax(a('cmd_p2p')) * 1e3:4.0f})"
              f"          | {np.nanmedian(a('cmd_hz')):11.2f}       | {np.nanmedian(a('f_p2p')):5.2f} ({np.nanmax(a('f_p2p')):4.2f})"
              f" | {np.nanmedian(a('hold_min')):5.2f} ({np.nanmin(a('hold_min')):4.2f})"
              f" | {np.nanmedian(a('hold_zero')) * 100:5.0f} % ({np.nanmax(a('hold_zero')) * 100:3.0f} %)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demos", nargs="*", type=Path, default=[], help="training demo files")
    ap.add_argument("--val-demos", nargs="*", type=Path, default=[], help="validation demo files")
    ap.add_argument("--rollouts", nargs="*", type=Path, default=[], help="rollout folders (each reported on its own)")
    ap.add_argument("--contact", type=float, default=0.3, help="[N] index force of the first contact (success rule)")
    args = ap.parse_args()
    if args.demos:
        report("training demos", read_demos(args.demos, args.contact))
    if args.val_demos:
        report("validation demos", read_demos(args.val_demos, args.contact))
    for folder in args.rollouts:
        report(f"rollouts {folder.name}", read_rollouts(folder, args.contact))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())