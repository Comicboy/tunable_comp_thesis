#!/usr/bin/env python3
"""Checks real demo files (record_real.py --record) before they are converted and trained on.

    python scripts/real/inspect_real.py logs/real/demos/lift_K*.hdf5
    python scripts/real/inspect_real.py logs/real/demos/lift_K150.hdf5 --demo 3 --json out.json

The real-robot counterpart of scripts/tools/inspect_demos.py. Per demo:

  1. layout: every key there with T samples (actions, obs, extra, the 5-tick histories, one image
     per sample and camera), num_samples = T;
  2. finite: actions, arm and hand angles, forces, commands (the histories may be NaN only in their
     first window, before the filter had run 5 ticks);
  3. K: constant over the demo, equal to the demo's and the file's K, finite (the policy gets
     log10 K);
  4. the action is what was sent: actions[:, 6:] (0..1) = the recorded command q_cmd in 0..1, and
     the last tick of each history = the sample's own values;
  5. the law, re-run exactly: the recorded 125 Hz force, reference and measured angles go through
     a fresh FingertipAdmittance (the demo's own parameters, K, URDF), tick by tick; its offsets e
     and commands must equal the recorded ones (the law is reset when K is drawn at home and the
     glove reads 0 until something is touched, so a fresh law starts in the same state);
  6. timing: 25 Hz samples, gaps, late servo ticks (> 12 ms); arm: the largest per-tick joint step
     (his servo rejects > 0.05 rad), tracking of the arm targets;
  7. contents, in the hold (the last success_hold_s seconds): fingertip force per finger, |e|, the
     steady-state law K|e| / F (1 until the clamp), |e| at the clamp, hand commands at a joint
     limit; how the demo was saved (auto / manual), its lift, duration.

Then a table per K (medians over its demos) with the hold force relative to the stiffest K (the
sim's demos: K150 / K500 = 0.57; the drives in series compress this), and warnings when files mix
force units, calibration factors, fingertip maps or floors.

Exit code 1 if any check fails. Needs the hand URDF (default: the one stored in the demo, then
--urdf). No robot, no h5py beyond reading.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from tunable_comp_real.admittance import AdmittanceParams, FingertipAdmittance
from tunable_comp_real.hand_model import FINGERS, HandModel
from tunable_comp_real.policy_io import log10_stiffness

RED, YELLOW, GREEN, BOLD, RESET = "\033[31m", "\033[33m", "\033[32m", "\033[1m", "\033[0m"
OBS = ("joint_pos", "joint_vel", "gripper", "tactile", "fingertip_force", "stiffness", "hand_q")
EXTRA = ("tcp_pose", "timestamp", "hand_q_ref", "hand_q_cmd", "hand_dq", "tip_offset", "tip_force")
TICKS = ("fingertip_force_ticks", "hand_q_ref_ticks", "hand_q_ticks", "hand_q_cmd_ticks",
         "tip_offset_ticks", "tick_interval_ticks")
LATE_TICK_S = 0.012
SERVO_REJECT_RAD = 0.05


def read(ds) -> np.ndarray:
    return np.asarray(ds[()])


def attr(a, key, default=None):
    v = a[key] if key in a else default
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray) and v.shape == ():
        return v.item()
    return v


class Report:
    """Collects PASS / FAIL / WARN lines per demo."""

    def __init__(self, verbose: bool) -> None:
        self.verbose, self.failures, self.lines = verbose, 0, []

    def check(self, ok: bool, text: str) -> bool:
        if not ok:
            self.failures += 1
        if not ok or self.verbose:
            self.lines.append(f"    [{'PASS' if ok else RED + 'FAIL' + RESET}] {text}")
        return ok

    def warn(self, text: str) -> None:
        self.lines.append(f"    [{YELLOW}WARN{RESET}] {text}")

    def flush(self) -> None:
        print("\n".join(self.lines))
        self.lines = []


def law_rerun(d, a, model: HandModel, K: float) -> dict[str, float]:
    """Runs the recorded ticks through a fresh law; max deviations of e [m] and q_cmd [rad]."""
    ticks = {k: read(d["extra"][k]) for k in TICKS}
    T, n = ticks["hand_q_cmd_ticks"].shape[:2]
    flat = {k: v.reshape(T * n, *v.shape[2:]) for k, v in ticks.items()}
    params = AdmittanceParams(law=str(attr(a, "admittance_law", "dynamic")),
                              mass=float(attr(a, "admittance_mass", AdmittanceParams.mass)),
                              damping_ratio=float(attr(a, "admittance_damping_ratio", 1.0)),
                              max_offset=float(attr(a, "admittance_max_offset", AdmittanceParams.max_offset)),
                              force_filter_alpha=float(attr(a, "admittance_force_filter_alpha", 1.0)),
                              ik_damping=float(attr(a, "admittance_ik_damping", AdmittanceParams.ik_damping)),
                              contact_point=str(attr(a, "admittance_contact_point", "com")))
    law = FingertipAdmittance(model, params, float(attr(a, "admittance_dt", 1 / 125)))
    law.set_stiffness(K)
    de, dq, used = 0.0, 0.0, 0
    for i in range(T * n):
        f, qr, q = flat["fingertip_force_ticks"][i], flat["hand_q_ref_ticks"][i], flat["hand_q_ticks"][i]
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(qr)) and np.all(np.isfinite(q))):
            continue                       # the filter's first window (fewer than 5 ticks run)
        q_cmd = law.step(qr, q, f)
        de = max(de, float(np.max(np.abs(law.offset - flat["tip_offset_ticks"][i]))))
        dq = max(dq, float(np.max(np.abs(q_cmd - flat["hand_q_cmd_ticks"][i]))))
        used += 1
    return {"law_max_de_m": de, "law_max_dq_rad": dq, "law_ticks": used}


def inspect_demo(name: str, d, file_k: float, rep: Report, args, models: dict) -> dict | None:
    a = d.attrs
    out: dict[str, object] = {"demo": name}
    # 1. layout
    if not rep.check("actions" in d and "obs" in d and "extra" in d, "actions, obs, extra present"):
        return None
    actions = read(d["actions"])
    T = len(actions)
    out["T"] = T
    rep.check(actions.shape == (T, 26), f"actions {actions.shape}")
    rep.check(int(attr(a, "num_samples", -1)) == T, f"num_samples {attr(a, 'num_samples')} = {T}")
    missing = [k for k in OBS if k not in d["obs"]] + [k for k in EXTRA + TICKS if k not in d["extra"]]
    if not rep.check(not missing, f"keys present{'' if not missing else ': missing ' + ', '.join(missing)}"):
        return None
    obs = {k: read(d["obs"][k]) for k in OBS}
    extra = {k: read(d["extra"][k]) for k in EXTRA}
    tp = int(attr(a, "ticks_per_record", 5))
    bad = [k for k, v in obs.items() if len(v) != T] + [k for k, v in extra.items() if len(v) != T]
    bad += [k for k in TICKS if d["extra"][k].shape[:2] != (T, tp)]
    rep.check(not bad, f"every key has T = {T} samples ({tp} ticks per history)"
              + (f": not {', '.join(bad)}" if bad else ""))
    cams = list(d["obs"]["images"]) if "images" in d["obs"] else []
    counts = {c: d["obs"]["images"][c].shape[0] for c in cams}
    rep.check(all(n == T for n in counts.values()), f"images per camera {counts or 'none'}")
    out["cameras"] = cams
    if cams and args.decode:
        try:
            import cv2
            img = cv2.imdecode(np.frombuffer(np.asarray(d["obs"]["images"][cams[0]][T - 1]).tobytes(), np.uint8),
                               cv2.IMREAD_COLOR)
            rep.check(img is not None and img.ndim == 3, f"{cams[0]} frame decodes ({None if img is None else img.shape})")
        except ImportError:
            rep.warn("cv2 missing: images not decoded")

    # 2. finite
    finite = {k: bool(np.all(np.isfinite(v))) for k, v in
              [("actions", actions), ("joint_pos", obs["joint_pos"]), ("hand_q", obs["hand_q"]),
               ("fingertip_force", obs["fingertip_force"]), ("hand_q_cmd", extra["hand_q_cmd"]),
               ("hand_q_ref", extra["hand_q_ref"]), ("tip_offset", extra["tip_offset"])]}
    rep.check(all(finite.values()), "finite: " + ", ".join(k for k, ok in finite.items() if not ok) if not all(finite.values())
              else "actions, angles, forces, commands finite")
    hist = read(d["extra"]["hand_q_cmd_ticks"])
    nan_rows = np.where(~np.all(np.isfinite(hist.reshape(T, -1)), axis=1))[0]
    rep.check(len(nan_rows) == 0 or (len(nan_rows) == 1 and nan_rows[0] == 0),
              f"histories finite{'' if len(nan_rows) == 0 else ' except the first window' if list(nan_rows) == [0] else f' (NaN in samples {nan_rows[:5].tolist()}...)'}")

    # 3. K
    k_obs = obs["stiffness"]
    k_attr = np.asarray(attr(a, "stiffness", np.nan), float).reshape(-1)
    K = float(k_obs.flat[0])
    out["K"] = K
    rep.check(bool(np.all(k_obs == K)) and bool(np.all(k_attr == K)) and K == file_k,
              f"K = {K:g} N/m everywhere (per tick, demo, file)")
    try:
        log10_stiffness(K)
        rep.check(True, "K finite and positive")
    except ValueError:
        rep.check(False, f"K = {K}: the policy needs a finite K")

    # model: the URDF the demo was recorded with, else --urdf
    urdf = Path(str(attr(a, "hand_urdf", ""))) if attr(a, "hand_urdf") else None
    if urdf is None or not urdf.is_file():
        urdf = args.urdf
    if urdf is None or not Path(urdf).is_file():
        rep.check(False, f"hand URDF not found ({attr(a, 'hand_urdf')}); pass --urdf")
        return out
    model = models.setdefault(str(urdf), HandModel(urdf))

    # 4. action = what was sent; histories end at the sample
    u = np.stack([model.to_normalised(q) for q in extra["hand_q_cmd"]])
    du = float(np.max(np.abs(actions[:, 6:] - u)))
    rep.check(du < 1e-4, f"hand action = recorded q_cmd in 0..1 (max diff {du:.1e})")
    dl = float(np.nanmax(np.abs(hist[:, -1] - extra["hand_q_cmd"])))
    rep.check(dl < 1e-5, f"last history tick = the sample's q_cmd (max diff {dl:.1e})")
    rep.check(bool(np.allclose(obs["hand_q"], read(d["extra"]["hand_q_ticks"])[:, -1], atol=1e-5, equal_nan=True)),
              "last history tick = the sample's measured hand q")

    # 5. the law re-run
    if not args.no_law:
        law = law_rerun(d, a, model, K)
        out.update(law)
        rep.check(law["law_max_de_m"] < args.law_tol_m and law["law_max_dq_rad"] < args.law_tol_rad,
                  f"law re-run over {law['law_ticks']} ticks: max |de| {1e3 * law['law_max_de_m']:.3f} mm, "
                  f"max |dq_cmd| {1e3 * law['law_max_dq_rad']:.3f} mrad")

    # 6. timing and arm
    ts = extra["timestamp"].reshape(-1)
    step = np.diff(ts)
    if len(step):
        out["sample_dt_median"] = float(np.median(step))
        rep.check(abs(np.median(step) - 0.04) < 0.004, f"sample period median {1e3 * np.median(step):.1f} ms (25 Hz)")
        if step.max() > 0.1:
            rep.warn(f"largest gap between samples {1e3 * step.max():.0f} ms")
    ti = read(d["extra"]["tick_interval_ticks"]).reshape(-1)
    late = int(np.sum(ti[np.isfinite(ti)] > LATE_TICK_S))
    out["late_ticks"] = late
    if late > 0.01 * len(ti):
        rep.warn(f"{late} of {len(ti)} servo ticks late (> 12 ms), longest {1e3 * np.nanmax(ti):.1f} ms")
    arm = actions[:, :6]
    per_tick = float(np.max(np.abs(np.diff(arm, axis=0)))) / tp if T > 1 else 0.0
    rep.check(per_tick < SERVO_REJECT_RAD, f"largest arm step {per_tick:.4f} rad per servo tick (< 0.05)")
    if T > 1:
        track = float(np.max(np.abs(obs["joint_pos"][1:] - arm[:-1])))
        out["arm_track_max_rad"] = track
        if track > 0.05:
            rep.warn(f"arm lags its target by up to {track:.3f} rad")

    # 7. contents in the hold
    dur = float(attr(a, "duration_s", T * 0.04))
    hold_s = float(attr(a, "success_hold_s", 3.0))
    n_hold = min(T, max(1, int(round(hold_s / 0.04))))
    F = obs["fingertip_force"][-n_hold:]
    e = np.linalg.norm(extra["tip_offset"][-n_hold:], axis=-1)
    e_max = float(attr(a, "admittance_max_offset", 0.03))
    lo, hi = model.command_lower, model.upper
    qc = extra["hand_q_cmd"][-n_hold:]
    at_limit = (np.isclose(qc, lo, atol=1e-6) | np.isclose(qc, hi, atol=1e-6)).reshape(n_hold, len(FINGERS), 4)
    ratio = []
    for i in range(len(FINGERS)):
        m = F[:, i] > args.min_force
        ratio.append(float(np.median(K * e[m, i] / F[m, i])) if m.sum() >= 5 else math.nan)
    out.update({
        "success_source": str(attr(a, "success_source", "auto")), "duration_s": dur,
        "max_lift_m": float(attr(a, "max_lift_m", math.nan)),
        "hold_force": np.median(F, axis=0).tolist(), "hold_e_mm": (1e3 * np.median(e, axis=0)).tolist(),
        "hold_law_ratio": ratio, "hold_e_at_clamp": np.mean(e >= 0.99 * e_max, axis=0).tolist(),
        "hold_cmd_at_limit": np.mean(np.any(at_limit, axis=2), axis=0).tolist(),
        "force_unit": str(attr(a, "force_unit", "?")),
    })
    if out["success_source"] == "manual" and not bool(attr(a, "success_grasped_at_save", True)):
        rep.warn("saved by hand (s) while the glove saw no grasp")
    if out["max_lift_m"] < 0.15 and out["success_source"] == "auto":
        rep.check(False, f"auto success with a lift of only {100 * out['max_lift_m']:.1f} cm")
    return out


def describe(o: dict) -> str:
    f = " ".join(f"{v:5.2f}" for v in o["hold_force"])
    e = " ".join(f"{v:4.1f}" for v in o["hold_e_mm"])
    return (f"  {o['demo']:>8}  T {o['T']:4d} ({o['duration_s']:5.1f} s)  {o['success_source']:6}  "
            f"lift {100 * o['max_lift_m']:4.1f} cm  F [{f}] {o['force_unit']}  |e| [{e}] mm")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--demo", type=int, default=None, help="only this demo index")
    ap.add_argument("--urdf", type=Path, default=None, help="hand URDF if the stored path does not exist here")
    ap.add_argument("--no-law", action="store_true", help="skip the law re-run (slow: ~1 s per 10 s of demo)")
    ap.add_argument("--law-tol-m", type=float, default=1e-5, help="re-run tolerance on e [m]")
    ap.add_argument("--law-tol-rad", type=float, default=1e-4, help="re-run tolerance on q_cmd [rad]")
    ap.add_argument("--min-force", type=float, default=0.05,
                    help="force above which a fingertip counts in the law check, force unit")
    ap.add_argument("--decode", action="store_true", help="also decode one image per demo (needs cv2)")
    ap.add_argument("--json", type=Path, default=None, help="write every demo's numbers here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print passing checks too")
    args = ap.parse_args()

    rep, models, results = Report(args.verbose), {}, []
    file_meta = {}
    for path in args.files:
        with h5py.File(path, "r") as f:
            fa = f["data"].attrs
            file_k = float(attr(fa, "stiffness", math.nan))
            print(f"\n{BOLD}{path}{RESET}: K = {file_k:g} N/m, split {attr(fa, 'split')}, "
                  f"format {attr(fa, 'format')}, {len(f['data'])} demos, {attr(fa, 'total')} samples")
            names = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            if args.demo is not None:
                names = [n for n in names if n == f"demo_{args.demo}"]
            for name in names:
                d = f["data"][name]
                o = inspect_demo(name, d, file_k, rep, args, models)
                if o is not None and "hold_force" in o:
                    o["file"] = str(path)
                    results.append(o)
                    print(describe(o))
                    a = d.attrs
                    file_meta.setdefault(str(path), set()).add((
                        str(attr(a, "force_unit", "?")),
                        tuple(np.round(np.asarray(attr(a, "glove_calibration_factors", [np.nan] * 5), float), 6)),
                        str(attr(a, "glove_regions_sha1", "?")), str(attr(a, "glove_noise_floor", "?")),
                        str(attr(a, "admittance_law", "?")), float(attr(a, "admittance_max_offset", math.nan))))
                elif o is None:
                    print(f"  {name}: unreadable")
                rep.flush()

    # consistency across demos and files
    combos = set().union(*file_meta.values()) if file_meta else set()
    if len(combos) > 1:
        print(f"\n{YELLOW}The demos differ in force unit / calibration / map / floor / law / e_max:{RESET}")
        for c in sorted(combos, key=str):
            print(f"  unit {c[0]}, factors {list(c[1])}, map {c[2]}, floor {c[3]}, law {c[4]}, e_max {c[5]}")
        print("  forces and K are only comparable within one combination")

    # per K
    by_k = defaultdict(list)
    for o in results:
        by_k[o["K"]].append(o)
    if by_k:
        print(f"\n{BOLD}Per K (medians over demos; hold = the last success_hold_s){RESET}")
        k_ref = max(by_k)
        ref = np.median([o["hold_force"] for o in by_k[k_ref]], axis=0)
        print(f"  {'K':>6} {'n':>3} {'auto/man':>8} {'dur s':>6}   hold force (thumb..little)          "
              f"F / F(K={k_ref:g})          K|e|/F            e at clamp  cmd at limit")
        for k in sorted(by_k):
            os_ = by_k[k]
            F = np.median([o["hold_force"] for o in os_], axis=0)
            with warnings.catch_warnings():       # a finger never above --min-force: NaN
                warnings.simplefilter("ignore")
                r = np.nanmedian(np.array([o["hold_law_ratio"] for o in os_], float), axis=0)
            clamp = np.mean([o["hold_e_at_clamp"] for o in os_], axis=0)
            lim = np.mean([o["hold_cmd_at_limit"] for o in os_], axis=0)
            n_auto = sum(o["success_source"] == "auto" for o in os_)
            rel = np.where(ref > 1e-9, F / np.where(ref > 1e-9, ref, 1), np.nan)
            print(f"  {k:6g} {len(os_):3d} {n_auto:4d}/{len(os_) - n_auto:<3d} "
                  f"{np.median([o['duration_s'] for o in os_]):6.1f}   "
                  + " ".join(f"{v:5.2f}" for v in F) + "   " + " ".join(f"{v:4.2f}" for v in rel)
                  + "   " + " ".join(f"{v:4.2f}" for v in r) + "   "
                  + " ".join(f"{100 * v:3.0f}" for v in clamp) + "  " + " ".join(f"{100 * v:3.0f}" for v in lim))
        print("  K|e|/F: 1 = the law at rest (below the clamp); e at clamp / cmd at limit: % of the hold")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1, default=float))
        print(f"\nnumbers per demo -> {args.json}")
    print(f"\n{GREEN + 'all checks passed' + RESET if rep.failures == 0 else RED + f'{rep.failures} check(s) FAILED' + RESET}")
    return 1 if rep.failures else 0


if __name__ == "__main__":
    sys.exit(main())