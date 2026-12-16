"""Does the index grip lose force during the lift, in the demos and in the rollouts? Per K, side by side.

2026-12-14 (notes_real_setup.md 10.17). In the rollouts of k2_tcp_kh_sobtr0.457_s1000 the index holds 1.3-1.8 N
after the grasp at K = 100 but only 0.6-1.0 N in the hold (K = 300 keeps its ~2.1 N); the demos' hold is 1.13 N.
Question: do the demos lose force during the lift as well (physics, the law, the glove's coverage), or only the
policy? Prints only; no GPU, no robot (h5py + numpy).

For every demo (HDF5 files) and every rollout episode (rollout folders), at 25 Hz:
  - the phases after the index's first contact (index force > --contact N), by the TCP height above its lowest
    point: grasped (< 10 mm), lift 10-50 mm, 50-100 mm, 100-145 mm, hold (>= 145 mm, from 0.5 s after reaching it);
    the index force in each phase (mean);
  - the drives' deflection in the hold: commanded minus measured index flexion (j1 + j3 + j4), ~ the grip torque
    (demos: the law's command extra/hand_q_cmd; rollouts: the policy's action);
  - the TCP height at contact.
Per source and K: medians over the episodes, the hold/grasped force ratio, the hold ratio between the two K, and
the correlation of hold force with contact height.

Closing (added 2026-12-14 22:30): the index's commanded flexion (j1 + j3 + j4) from the first sample: when it has
risen by 0.06 rad (onset) and by 0.75 rad (closed), both relative to the first contact, and the duration between;
per K the quartiles and how many episodes close gradually (> --slow s) or quickly. In the rollouts at K = 100 the
policy closes gradually (~3 s), at K = 300 quickly (~1.5 s): is that in the demos too?

Run from the repo root on the robot PC (teleop env; demos and rollouts are both there):
    python scripts/real/grip_through_lift.py \\
        --demos logs/real/demos/lift_K100.hdf5 logs/real/demos/lift_K300.hdf5 \\
        --val-demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5 \\
        --rollouts logs/real/rollouts/k2_tcp_kh_sobtr0.457_s1000_arm0.01_hand-0.2_2026-12-14_19-27-58
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import warnings

import h5py
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)   # medians of empty groups print as nan

INDEX = 1                         # finger index in the 5 fingertip forces
INDEX_FLEX = [4, 6, 7]            # hand joints: index j1, j3, j4 (finger-major, j2 = spread)
PHASES = [("grasped", 0.0, 0.010), ("lift 10-50", 0.010, 0.050), ("lift 50-100", 0.050, 0.100),
          ("lift 100-145", 0.100, 0.145)]
HOLD_M, HOLD_DELAY_S, RATE_HZ = 0.145, 0.5, 25.0
TOP = [("top 0-1 s", 0.0, 1.0), ("hold 1-2 s", 1.0, 2.0), ("hold 2-3 s", 2.0, 3.0), ("hold 3+ s", 3.0, 1e9)]
SLOW_S = 2.5


ONSET_RAD, CLOSED_RAD = 0.06, 0.75      # rise of the summed index flexion command (3 joints) from its first value


def closing(t, cmd, t_contact) -> tuple[float, float, float]:
    """(onset - contact, closed - contact, closed - onset) [s] of the index flexion command, NaN if not reached."""
    x = cmd[:, INDEX_FLEX].sum(axis=1)
    x = x - x[0]
    on, cl = np.flatnonzero(x > ONSET_RAD), np.flatnonzero(x > CLOSED_RAD)
    t_on = t[on[0]] if len(on) else np.nan
    t_cl = t[cl[0]] if len(cl) else np.nan
    return t_on - t_contact, t_cl - t_contact, t_cl - t_on


def episode_stats(t, z, force, cmd, q, contact_n) -> dict | None:
    """t (T,) s, z (T,) m TCP height, force (T, 5) N, cmd / q (T, 20) rad -> per-phase index force etc."""
    f = force[:, INDEX]
    touch = np.flatnonzero(f > contact_n)
    if len(touch) == 0:
        return None
    c = touch[0]
    low_i = c + int(np.argmin(z[c:]))                    # the lowest TCP point after the first contact
    low = z[low_i]
    out = {"contact_z_mm": 1000 * z[c]}
    out["onset_rel"], out["closed_rel"], out["closing_s"] = closing(t, cmd, t[c])
    after = np.arange(len(t)) >= c
    above = z - low
    flex = cmd[:, INDEX_FLEX].sum(axis=1)
    defl_all = flex - q[:, INDEX_FLEX].sum(axis=1)
    reach = np.flatnonzero(after & (above >= HOLD_M))
    t_top = t[reach[0]] if len(reach) else np.inf
    sels = {}
    for name, lo, hi in PHASES:
        sel = after & (above >= lo) & (above < hi) & (t < t_top)
        if name == "grasped":
            # from contact until the lift starts (no sample after the TCP first leaves the 10 mm band)
            first_out = np.flatnonzero(after & (np.arange(len(t)) > low_i) & (above >= hi))
            end = first_out[0] if len(first_out) else len(t)
            sel = after & (np.arange(len(t)) < end)
        sels[name] = sel
        out[name] = float(f[sel].mean()) if sel.any() else np.nan
    for name, lo, hi in TOP:
        sels[name] = (t >= t_top + lo) & (t < t_top + hi)
    for name, sel in sels.items():               # force, command and deflection along the whole sequence
        out["F:" + name] = float(f[sel].mean()) if sel.any() else np.nan
        out["cmd:" + name] = float(flex[sel].mean()) if sel.any() else np.nan
        out["defl:" + name] = float(defl_all[sel].mean()) if sel.any() else np.nan
    if len(reach):
        h = after & (above >= HOLD_M) & (t >= t[reach[0]] + HOLD_DELAY_S)
        out["hold"] = float(f[h].mean()) if h.any() else np.nan
        defl = (cmd[:, INDEX_FLEX] - q[:, INDEX_FLEX]).sum(axis=1)
        out["deflection"] = float(defl[h].mean()) if h.any() else np.nan
    else:
        out["hold"] = out["deflection"] = np.nan
    return out


def read_demos(paths: list[Path], contact_n: float) -> dict:
    per_k = {}
    for path in paths:
        with h5py.File(path, "r") as f:
            names = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = f["data"][name]
                K = float(np.asarray(d.attrs["stiffness"]).reshape(-1)[0])
                force = np.asarray(d["obs"]["fingertip_force"][()], float)
                q = np.asarray(d["obs"]["hand_q"][()], float)
                cmd = np.asarray(d["extra"]["hand_q_cmd"][()], float)
                z = np.asarray(d["extra"]["tcp_pose"][()], float)[:, 2]
                t = np.arange(len(z)) / RATE_HZ
                s = episode_stats(t, z, force, cmd, q, contact_n)
                if s is not None:
                    per_k.setdefault(K, []).append(s)
    return per_k


def read_rollouts(folders: list[Path], contact_n: float) -> dict:
    per_k = {}
    for folder in folders:
        res = json.loads((folder / "results.json").read_text())
        for e in res["episodes"]:
            if e.get("outcome") != "success":
                continue
            z_ = np.load(folder / f"episode_{e['episode']}.npz")
            st = np.asarray(z_["sample_state"], float)
            t = np.asarray(z_["sample_t"], float) - float(z_["sample_t"][0])
            # the fingertip forces from the tick log at the sample times (the state holds them only for
            # policies with forces; the no-force state has 33 entries), the measured hand from the state (12-31)
            tick_t = np.asarray(z_["tick_t"], float) - float(z_["sample_t"][0])
            ti = np.clip(np.searchsorted(tick_t, t), 0, len(tick_t) - 1)
            force, q = np.asarray(z_["force"], float)[ti], st[:, 12:32]
            cmd = np.asarray(z_["sample_action"], float)[:, 6:]
            # the TCP height from the tick log at the sample times (the wrist networks have no environment
            # state, so sample_env is empty for them; for the TCP networks the two agree)
            z = np.asarray(z_["tcp_pose"], float)[ti, 2]
            s = episode_stats(t, z, force, cmd, q, contact_n)
            if s is not None:
                per_k.setdefault(float(e["stiffness"]), []).append(s)
    return per_k


def report(label: str, per_k: dict) -> None:
    if not per_k:
        print(f"\n=== {label}: nothing read")
        return
    cols = [p[0] for p in PHASES] + ["hold"]
    print(f"\n=== {label} ===")
    print("  K      n   index force [N], medians: " + " | ".join(f"{c:>12s}" for c in cols)
          + " | hold/grasped | deflection [rad] | contact TCP [mm] | r(hold, contact height)")
    holds = {}
    for K in sorted(per_k):
        v = per_k[K]
        med = {c: np.nanmedian([x[c] for x in v]) for c in cols + ["deflection", "contact_z_mm"]}
        ratio = np.nanmedian([x["hold"] / x["grasped"] for x in v if x["grasped"] > 0])
        hz = np.array([(x["hold"], x["contact_z_mm"]) for x in v if np.isfinite(x["hold"])])
        r = np.corrcoef(hz[:, 0], hz[:, 1])[0, 1] if len(hz) > 2 and hz[:, 0].std() > 0 and hz[:, 1].std() > 0 else np.nan
        holds[K] = med["hold"]
        print(f"  {K:5g} {len(v):3d}   " + " " * 22 + " | ".join(f"{med[c]:12.2f}" for c in cols)
              + f" | {ratio:12.2f} | {med['deflection']:16.3f} | {med['contact_z_mm']:16.1f} | {r:+.2f}")
    ks = sorted(holds)
    if len(ks) >= 2:
        print("  hold ratio " + ", ".join(f"K{k:g}/K{ks[-1]:g} {holds[k] / holds[ks[-1]]:.2f}" for k in ks[:-1]))
    seq = [p[0] for p in PHASES] + [p[0] for p in TOP]
    print("  through the lift (from reaching 145 mm: top / hold windows), medians: index force [N] / index command "
          "j1+j3+j4 [rad] / deflection = command - measured [rad]")
    print("    K      " + " | ".join(f"{c:>17s}" for c in seq))
    for K in sorted(per_k):
        v = per_k[K]
        cells = []
        for c in seq:
            m = [np.nanmedian([x[f"{k}:{c}"] for x in v]) for k in ("F", "cmd", "defl")]
            cells.append(f"{m[0]:4.2f}/{m[1]:5.3f}/{m[2]:5.3f}")
        print(f"    {K:5g}  " + " | ".join(f"{c:>17s}" for c in cells))
    print(f"  closing of the index command (+{ONSET_RAD} rad onset, +{CLOSED_RAD} rad closed; times relative to the first contact):")
    for K in sorted(per_k):
        v = per_k[K]
        d = np.array([x["closing_s"] for x in v], float)
        on = np.array([x["onset_rel"] for x in v], float)
        cl = np.array([x["closed_rel"] for x in v], float)
        q = lambda a: f"{np.nanpercentile(a, 25):+.2f} / {np.nanmedian(a):+.2f} / {np.nanpercentile(a, 75):+.2f}"
        slow = int(np.sum(d > SLOW_S))
        print(f"    K {K:5g}: duration quartiles {q(d)} s, slow (> {SLOW_S:g} s) {slow}/{np.isfinite(d).sum()}; "
              f"onset {q(on)} s; closed {q(cl)} s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demos", nargs="*", type=Path, default=[], help="training demo files")
    ap.add_argument("--val-demos", nargs="*", type=Path, default=[], help="validation demo files")
    ap.add_argument("--rollouts", nargs="*", type=Path, default=[], help="rollout folders (each reported on its own)")
    ap.add_argument("--contact", type=float, default=0.3, help="[N] index force of the first contact (success rule)")
    ap.add_argument("--slow", type=float, default=2.5, help="[s] a closing longer than this counts as gradual")
    args = ap.parse_args()
    global SLOW_S
    SLOW_S = args.slow
    if args.demos:
        report("training demos", read_demos(args.demos, args.contact))
    if args.val_demos:
        report("validation demos", read_demos(args.val_demos, args.contact))
    for folder in args.rollouts:
        report(f"rollouts {folder.name}", read_rollouts([folder], args.contact))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())