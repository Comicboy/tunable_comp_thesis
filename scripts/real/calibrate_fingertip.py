#!/usr/bin/env python3
"""Fingertip force calibration: glove units -> newtons per finger, from presses on a kitchen scale.
Also a first estimate of the drive stiffness at each fingertip and of motor current vs force.

    python scripts/real/calibrate_fingertip.py logs/real/glove/calib_press.npz \
        --grams thumb=100,250,400,600 --grams index=100,200,350,500 \
        --grams middle=100,200,350,500 --grams ring=100,200,300,400 \
        --figure logs/real/glove/calib_press.png

Recording (record_real.py --log, nothing else): the recorder waits at home, K = inf, so the hand holds
its neutral pose under its own drives and the glove runs exactly as during demos (rest, noise floor,
fingertip map). Press the scale's platform squarely onto one fingertip pad at a time, hold each
force steady for 2-3 s, release fully for 2 s, and note the scale's reading in grams, in order.

Why the glove needs this: the glove reports unitless pressure 0..1 per cell (Wuji documents no
conversion to force; its own "tactile calibration" only trains contact detection), and our
fingertip force is the sum over a fingertip's cells after rest and noise floor, so the factor has to
be measured through exactly this processing. The law treats the force as newtons: only after this
calibration does K in N/m mean N/m (2026-12-06).

What it does:
  1. per tick, the glove sum of each fingertip (the logged force divided by the calibration factors
     the run used, if any);
  2. finds the presses: stretches where one fingertip's sum stays above --on for at least
     --min-press s (the finger with the largest sum in the stretch is the pressed one);
  3. in each press, the steadiest --plateau s window: its median glove sum, finger angles, motor
     currents; and the finger angles just before the press;
  4. pairs each finger's presses in time order with its --grams values (a count mismatch stops with
     the list of detected presses, so the readings can be matched by hand);
  5. per finger: the factor F = a * S through the origin (least squares; what the hand filter uses),
     its R^2 and residuals, and a power law F = c * S^b as a linearity check;
  6. drive stiffness at the fingertip: the contact point (distal link's centre of mass, as in the
     law) moves by dx along the pad normal between before and during the press (measured joints,
     hand model): K_drv = F / dx. The admittance acts in series, K_r = (1/K + 1/K_drv)^-1, so K well
     below K_drv is where K matters;
  7. motor current vs force (sum of |current| over the finger's joints, minus before the press);
  7b. joint stiffness (the drive "system identification", 2026-12-06): per press the joint torques
     tau = J^T (-F n) at the pressed pose (J: the contact point's Jacobian, n: the outward pad
     normal) and the measured deflections dq give k_j = tau_j / dq_j for every joint that moved
     (|dq| > --min-dq, same sign, not at the command range's ends); medians per finger and joint.
     From them the fingertip stiffness at any pose, K_drv = (n^T J K_q^-1 J^T n)^-1: at the pressed
     pose (a cross-check of the slope of step 6) and at a grasp-like pose (bend joints at --grasp-flex
     rad), which is where K has to be compared with K_drv. The glove, its bands and joint friction
     are part of what is measured, as they are in a grasp;
  8. writes config/real/glove_calibration.yaml (`unit: N`, `factor:` per finger, plus the fit details,
     which the loader ignores) and, with --figure, a picture of the fits.

A finger without presses (e.g. the little finger, which has no usable pad signal) gets the median
factor of the others, marked as assumed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import yaml

from tunable_comp_real.hand_model import FINGERS, HandModel

G = 9.80665e-3          # N per gram


def parse_grams(items: list[str]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for item in items:
        finger, sep, values = item.partition("=")
        finger = finger.strip().lower()
        if not sep or finger not in FINGERS:
            raise SystemExit(f"--grams {item!r}: expected <finger>=g1,g2,... with finger in {FINGERS}")
        out[finger] = [float(v) for v in values.split(",") if v.strip()]
    return out


def find_presses(t, S, on, min_press, gap):
    """[(i0, i1, finger index)]: stretches where the largest fingertip sum exceeds `on`."""
    top = S.max(axis=1)
    active = top > on
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if t[i] - t[prev] > gap:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    presses = []
    for i0, i1 in runs:
        if t[i1 - 1] - t[i0] < min_press:
            continue
        presses.append((i0, i1, int(np.argmax(S[i0:i1].mean(axis=0)))))
    return presses


def steadiest(t, x, i0, i1, length):
    """(j0, j1) of the window of `length` s inside [i0, i1) with the smallest std of x."""
    dt_ = np.median(np.diff(t))
    n = max(int(round(length / dt_)), 3)
    if i1 - i0 <= n:
        return i0, i1
    best, best_j = np.inf, i0
    for j in range(i0, i1 - n + 1, max(n // 10, 1)):
        s = np.std(x[j:j + n])
        if s < best:
            best, best_j = s, j
    return best_j, best_j + n


def joint_stiffness(model: HandModel, finger: str, rows: list[dict], F: np.ndarray, min_dq: float) -> np.ndarray:
    """(4,) median k_j = tau_j / dq_j over the finger's presses [Nm/rad]; nan where no press moved
    the joint by more than min_dq in the direction of its torque."""
    sl = model.finger_slice(finger)
    est = [[] for _ in range(4)]
    for r, force in zip(rows, F):
        if "q_on" not in r:
            continue
        q_on, dq = r["q_on"], (r["q_on"] - r["q_pre"])[sl]
        J = model.jacobian(q_on, finger, model.distal_com[finger])
        n = model.finger(q_on, finger).pad_normal
        tau = J.T @ (-force * n)                         # the object pushes the pad inwards
        lo, hi = model.command_lower[sl], model.upper[sl]
        for j in range(4):
            at_end = min(q_on[sl][j] - lo[j], hi[j] - q_on[sl][j]) < 0.01
            if abs(dq[j]) > min_dq and tau[j] * dq[j] > 0 and not at_end:
                est[j].append(tau[j] / dq[j])
    return np.array([np.median(e) if e else np.nan for e in est])


def fingertip_stiffness(model: HandModel, q: np.ndarray, finger: str, k_joint: np.ndarray) -> float:
    """K_drv = (n^T J K^-1 J^T n)^-1 along the pad normal [N/m]; joints without an estimate are
    taken as rigid (their compliance unknown, so this is an upper bound then)."""
    J = model.jacobian(q, finger, model.distal_com[finger])
    n = model.finger(q, finger).pad_normal
    c = np.where(np.isfinite(k_joint) & (k_joint > 0), 1.0 / np.where(np.isfinite(k_joint) & (k_joint > 0), k_joint, 1.0), 0.0)
    g = J.T @ n
    compliance = float(g @ (c * g))
    return float(1.0 / compliance) if compliance > 0 else float("inf")


def grasp_pose(model: HandModel, finger: str, flex: float) -> np.ndarray:
    """All joints at the lower end of their command range, the finger's bend joints at `flex`
    (fingers 2-5: joints 1, 3, 4; the thumb: its curl joints 3, 4), clipped to the range."""
    q = model.command_lower.copy()
    sl = model.finger_slice(finger)
    bend = (2, 3) if finger == "thumb" else (0, 2, 3)
    qf = q[sl]
    for j in bend:
        qf[j] = flex
    q[sl] = qf
    return np.clip(q, model.command_lower, model.upper)


def contact_point(model: HandModel, q: np.ndarray, finger: str):
    pose = model.fk(q)[finger]
    return pose.tip_pos + pose.tip_R @ model.distal_com[finger], pose.pad_normal


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path, help="tick log of record_real.py --log with the presses")
    ap.add_argument("--grams", action="append", default=[], metavar="FINGER=G1,G2,...",
                    help="scale readings in grams, in the order of that finger's presses (repeatable)")
    ap.add_argument("--out", type=Path, default=Path("config/real/glove_calibration.yaml"))
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--urdf", type=Path, default=None, help="Hand 2 URDF (default: the one in his repo)")
    ap.add_argument("--on", type=float, default=0.02, help="a press starts above this glove sum")
    ap.add_argument("--min-press", type=float, default=1.0, help="shortest press counted [s]")
    ap.add_argument("--gap", type=float, default=0.15, help="dropouts shorter than this join a press [s]")
    ap.add_argument("--plateau", type=float, default=1.0, help="length of the steady window [s]")
    ap.add_argument("--pre", type=float, default=0.5, help="window before a press for the rest angles [s]")
    ap.add_argument("--dry-run", action="store_true", help="list the presses only, write nothing")
    ap.add_argument("--min-dq", type=float, default=0.005, help="smallest joint deflection used for k_j [rad]")
    ap.add_argument("--grasp-flex", type=float, default=0.6,
                    help="bend-joint angle of the grasp-like pose where K_drv is predicted [rad]")
    args = ap.parse_args()

    grams = parse_grams(args.grams)
    log = np.load(args.log, allow_pickle=True)
    t = log["t"] - log["t"][0]
    force = log["force"]
    factors = (np.asarray(log["meta_glove_calibration_factors"], float)
               if "meta_glove_calibration_factors" in log.files else np.ones(len(FINGERS)))
    S = np.nan_to_num(force / factors)                          # glove units per fingertip
    q, q_cmd = log["hand_q"], log["hand_q_cmd"]
    current = np.abs(log["hand_current"]) if "hand_current" in log.files else None
    engaged = log["engaged"] > 0.5
    model = HandModel(args.urdf) if args.urdf else HandModel()

    presses = find_presses(t, S, args.on, args.min_press, args.gap)
    print(f"{args.log}: {t[-1]:.0f} s, {len(presses)} presses (glove sum > {args.on:g} for >= {args.min_press:g} s)")
    rows = []
    for i0, i1, fi in presses:
        f = FINGERS[fi]
        j0, j1 = steadiest(t, S[:, fi], i0, i1, args.plateau)
        pre = (t >= t[i0] - args.pre - 0.3) & (t < t[i0] - 0.3)
        s_val = float(np.median(S[j0:j1, fi]))
        others = np.delete(S[j0:j1].mean(axis=0), fi)
        row = dict(finger=f, t0=t[i0], t1=t[i1 - 1], S=s_val, S_cv=float(np.std(S[j0:j1, fi]) / max(s_val, 1e-9)),
                   crosstalk=float(others.max() / max(s_val, 1e-9)), engaged=bool(engaged[i0:i1].any()))
        if pre.any():
            q_pre, q_on = np.median(q[pre], axis=0), np.median(q[j0:j1], axis=0)
            p0, n0 = contact_point(model, q_pre, f)
            p1, _ = contact_point(model, q_on, f)
            row["dx"] = float(-(p1 - p0) @ n0)                 # pushed in = against the outward pad normal
            row["q_pre"], row["q_on"] = q_pre, q_on
            if current is not None:
                sl = slice(4 * fi, 4 * fi + 4)
                row["dI"] = float(np.median(current[j0:j1, sl].sum(axis=1)) - np.median(current[pre][:, sl].sum(axis=1)))
                row["I_max"] = float(current[j0:j1, sl].max())
        rows.append(row)
        print(f"  {f:6s} {row['t0']:6.1f}-{row['t1']:6.1f} s  glove sum {s_val:6.3f} (steadiness {row['S_cv'] * 100:4.1f} %)"
              f"  others/this {row['crosstalk'] * 100:4.0f} %" + ("  ENGAGED" if row["engaged"] else ""))
    if any(r["engaged"] for r in rows):
        print("  note: some presses happened while teleoperating; the calibration wants the hand holding at home")

    by_finger = {f: [r for r in rows if r["finger"] == f] for f in FINGERS}
    mismatch = [f for f in grams if len(grams[f]) != len(by_finger[f])]
    if mismatch:
        for f in mismatch:
            print(f"  {f}: {len(by_finger[f])} presses detected, {len(grams[f])} readings given")
        print("Match the readings to the presses listed above (drop a reading, or raise --on / --min-press).")
        return 1
    if args.dry_run:
        return 0

    result, assumed = {}, []
    for f in FINGERS:
        if f not in grams or not grams[f]:
            continue
        Sv = np.array([r["S"] for r in by_finger[f]])
        F = np.array(grams[f]) * G
        a = float(F @ Sv / (Sv @ Sv))                                   # through the origin
        res = F - a * Sv
        r2 = float(1 - (res @ res) / ((F - F.mean()) @ (F - F.mean()))) if len(F) > 1 else float("nan")
        b, logc = np.polyfit(np.log(Sv), np.log(F), 1) if len(F) > 1 else (np.nan, np.nan)
        entry = {"n": len(F), "factor": a, "r2": r2, "max_rel_residual": float(np.max(np.abs(res) / F)),
                 "power_law_exponent": float(b), "force_N": F.round(3).tolist(), "glove_sum": Sv.round(4).tolist()}
        dx = np.array([r.get("dx", np.nan) for r in by_finger[f]])
        ok = np.isfinite(dx) & (dx > 0.2e-3)
        if ok.sum() >= 2:
            entry["drive_stiffness_N_per_m"] = float(F[ok] @ dx[ok] / (dx[ok] @ dx[ok]))   # F = K dx, origin
            entry["deflection_mm"] = (dx * 1000).round(2).tolist()
        ks = joint_stiffness(model, f, [r for r in by_finger[f]], F, args.min_dq)
        if np.isfinite(ks).any():
            entry["joint_stiffness_Nm_per_rad"] = [None if not np.isfinite(k) else round(float(k), 4) for k in ks]
            on = [r["q_on"] for r in by_finger[f] if "q_on" in r]
            if on:
                entry["drive_stiffness_model_N_per_m"] = fingertip_stiffness(model, np.median(on, axis=0), f, ks)
        dI = np.array([r.get("dI", np.nan) for r in by_finger[f]])
        if np.isfinite(dI).sum() >= 2:
            k = np.isfinite(dI)
            entry["current_A_per_N"] = float(F[k] @ dI[k] / (F[k] @ F[k]))
            entry["current_max_A"] = float(np.nanmax([r.get("I_max", np.nan) for r in by_finger[f]]))
        result[f] = entry

    if not result:
        print("No --grams given: nothing to fit.")
        return 1
    median_factor = float(np.median([e["factor"] for e in result.values()]))
    factor = {}
    for f in FINGERS:
        if f in result:
            factor[f] = round(result[f]["factor"], 4)
        else:
            factor[f] = round(median_factor, 4)
            assumed.append(f)

    print("\nper finger: factor [N per glove unit], fit, linearity, drive stiffness, current")
    for f, e in result.items():
        lin = e["power_law_exponent"]
        flag = "" if not np.isfinite(lin) or 0.8 <= lin <= 1.25 else "  <-- not linear: consider more presses / a curve"
        print(f"  {f:6s} {e['factor']:7.2f} N/g.u.  R^2 {e['r2']:.3f}  max residual {e['max_rel_residual'] * 100:4.0f} %"
              f"  F ~ S^{lin:.2f}{flag}"
              + (f"  K_drv {e['drive_stiffness_N_per_m']:6.0f} N/m" if "drive_stiffness_N_per_m" in e else "")
              + (f"  {e['current_A_per_N']:.3f} A/N (max {e['current_max_A']:.2f} A)" if "current_A_per_N" in e else ""))
    for f in assumed:
        print(f"  {f:6s} {factor[f]:7.2f} N/g.u.  ASSUMED (median of the measured fingers; no presses)")
    joints = {f: e["joint_stiffness_Nm_per_rad"] for f, e in result.items() if "joint_stiffness_Nm_per_rad" in e}
    if joints:
        print("\njoint stiffness k_j [Nm/rad] (joints 1-4; - = did not move enough), fingertip K_drv [N/m]:")
        grasp = {}
        for f, ks in joints.items():
            k_arr = np.array([np.nan if k is None else k for k in ks], float)
            qg = grasp_pose(model, f, args.grasp_flex)
            grasp[f] = fingertip_stiffness(model, qg, f, k_arr)
            e = result[f]
            print(f"  {f:6s} " + " ".join("     -" if k is None else f"{k:6.3f}" for k in ks)
                  + f"   at the pressed pose: model {e.get('drive_stiffness_model_N_per_m', float('nan')):6.0f}"
                  f" / measured {e.get('drive_stiffness_N_per_m', float('nan')):6.0f}"
                  f"   at bend {args.grasp_flex:g} rad: {grasp[f]:6.0f}")
            e["drive_stiffness_grasp_pose_N_per_m"] = grasp[f]
            e["grasp_pose_flex_rad"] = args.grasp_flex
        print("  K well below K_drv is where the admittance shapes the fingertip: K_r = (1/K + 1/K_drv)^-1")

    header = (f"# Fingertip force calibration: glove units -> N per finger (F = factor * glove sum).\n"
              f"# Written by scripts/real/calibrate_fingertip.py on {dt.date.today()} from {args.log}\n"
              f"# (presses on a kitchen scale, hand holding at home, K = inf; map and floor as in that run).\n"
              f"# Only `unit` and `factor` are read by the hand filter; the rest documents the fit.\n")
    meta = {k: str(log[f"meta_{k}"]) for k in ("regions", "noise_floor") if f"meta_{k}" in log.files}
    doc = {"unit": "N", "factor": factor, "assumed": assumed, "source_log": str(args.log), "run": meta,
           "fit": result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + yaml.safe_dump(doc, sort_keys=False))
    print(f"\nwrote {args.out}")

    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for f, e in result.items():
            Sv, F = np.array(e["glove_sum"]), np.array(e["force_N"])
            line = axes[0].plot(Sv, F, "o", label=f)[0]
            xs = np.linspace(0, Sv.max() * 1.1, 20)
            axes[0].plot(xs, e["factor"] * xs, "-", color=line.get_color(), lw=1.5)
            if "deflection_mm" in e:
                axes[1].plot(e["deflection_mm"], F, "o-", color=line.get_color(), label=f)
        axes[0].set(xlabel="glove sum on the fingertip [glove units]", ylabel="scale force [N]",
                    title="Glove calibration (line: factor through the origin)")
        axes[1].set(xlabel="fingertip pushed in along the pad normal [mm]", ylabel="scale force [N]",
                    title="Drive stiffness at the fingertip (slope)")
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend(frameon=False)
        fig.tight_layout()
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure, dpi=130)
        print(f"wrote {args.figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
