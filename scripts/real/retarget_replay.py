#!/usr/bin/env python3
"""Replay a tick log's tracked hand through the finger retargeter with config variants: how close do
the robot's thumb and fingertips come in the operator's pinches? Nothing moves; no robot needed.

    python scripts/real/retarget_replay.py logs/real/glove/pinch_air_v2.npz \
        --hand-calibration config/real/hand_calibration_balazs.yaml \
        --variant w_pos=3 --variant w_dir=0.5 --variant "w_pos=3,w_dir=0.5" \
        --variant "pinch_thresholds.index.d2=6,pinch_thresholds.middle.d2=6" \
        --variant "thumb_offset_cm=[0,1,0]"

Why: with the supervisor's retargeting, the robot's thumb and finger tips stay 1-1.5 cm apart when
the operator's tips touch (2026-12-05). The vendor's adaptive solver (wuji_retargeting,
opt/adaptive_analytical.py) only matches each robot fingertip to the operator's, relative to the
wrist (pinch mode weight alpha <= 0.7) plus the fingertip direction and, with 1 - alpha, the
wrist -> PIP/DIP/tip vectors; nothing pulls the robot thumb tip towards its finger tip. Which of its
settings closes the gap is tested here offline instead of by trial and error on the robot.

What it does:
  1. reads the tick log's `hand_joints` (all 25 tracked joints, record_real.py --log, since
     2026-12-05), `clutch` and the logged finger reference `hand_q_ref`;
  2. builds the retargeter exactly as record_real.py does (his HandRetargeter, his adaptive Hand 2
     config, the given operator calibration) and feeds it the logged joints on every tick where the
     session called it (right hand tracked and clutch in), in order, so its warm start and low-pass
     state evolve as online; then the driver's 0..1 normalisation (floors, limits) as online;
  3. checks that the unmodified config reproduces the logged reference (it must, or the comparison
     means nothing);
  4. repeats with each --variant: the same yaml with some `retarget.` keys changed (a copy in a
     temporary folder, paths made absolute; his file is not touched; tunable_comp_real.retarget_config,
     the same merge record_real.py --retarget-overrides uses);
  5. finds the operator's pinches (thumb tip within --pinch-cm of the index / middle tip, for at
     least --min-s) and reports per pinch and variant the robot's closest approach: tip to tip, and
     distal segment to distal segment (centre lines; the surfaces touch when this is about the sum of
     the two fingertips' half-thicknesses);
  6. reports what each variant does outside pinches (how far it moves the joints from the baseline).

Variant syntax: comma-separated key=value; keys are under `retarget.` (dots for nesting, e.g.
pinch_thresholds.index.d1); a key starting with `optimizer.` is taken as is; values are YAML
(numbers, [lists]). Runs in the teleop env on the robot PC (needs wuji_retargeting, as record_real.py).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from quest_teleop2.config import REPO_ROOT as QT2_ROOT
from quest_teleop2.quest.quest_input import JOINT_NAMES
from quest_teleop2.teleop.hand_retarget import HandRetargeter, urdf_limits
from tunable_comp_real.hand_model import HandModel
from tunable_comp_real.retarget_config import load_overrides, merged_config


def _load_supervisor_common():
    """His scripts/_common.py, by file path (as record_real.py)."""
    path = QT2_ROOT / "scripts" / "_common.py"
    spec = importlib.util.spec_from_file_location("quest_teleop2_scripts_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = _load_supervisor_common()

THUMB_TIP = JOINT_NAMES.index("thumb-tip")
TIP = {"index": JOINT_NAMES.index("index-finger-tip"), "middle": JOINT_NAMES.index("middle-finger-tip")}
#: Ticks after a clutch rising edge that his session blends from the previous command (0.8 s ease).
EASE_TICKS = 100


# ---- variants --------------------------------------------------------------------------------------

def parse_variant(text: str) -> dict[str, object]:
    """'w_pos=3,thumb_offset_cm=[0,1,0]' -> {'retarget.w_pos': 3, 'retarget.thumb_offset_cm': [0, 1, 0]}."""
    out, depth, cur = {}, 0, ""
    parts = []
    for ch in text:                                   # split on commas outside [...]
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    for part in filter(None, (p.strip() for p in parts)):
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"variant {text!r}: expected key=value, got {part!r}")
        key = key.strip()
        if not key.startswith(("retarget.", "optimizer.")):
            key = "retarget." + key
        out[key] = yaml.safe_load(value)
    return out


# ---- geometry --------------------------------------------------------------------------------------

def segment_distance(p1, q1, p2, q2) -> float:
    """Shortest distance between segments p1-q1 and p2-q2 (closest points, clamped)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


def robot_gaps(model: HandModel, q: np.ndarray) -> dict[str, tuple[float, float]]:
    """{finger: (tip-to-tip, distal segment-to-segment)} to the thumb, metres."""
    fk = model.fk(q)
    th = fk["thumb"]
    out = {}
    for f in ("index", "middle"):
        fp = fk[f]
        out[f] = (float(np.linalg.norm(fp.tip_pos - th.tip_pos)),
                  segment_distance(th.joint_pos[3], th.tip_pos, fp.joint_pos[3], fp.tip_pos))
    return out


# ---- replay ----------------------------------------------------------------------------------------

def make_retargeter(args, config: Path) -> HandRetargeter:
    """As record_real.py builds it."""
    return HandRetargeter(optimizer="adaptive", limits=urdf_limits(common.hand_urdf(args)), config=config,
                          hand_side=common.solve_side(args), mirror=common.mirror_left(args),
                          human_limits=common.human_limits(args), calibration=args.hand_calibration)


def replay(retargeter, model: HandModel, joints: np.ndarray, active: np.ndarray) -> np.ndarray:
    """(T, 20) rad finger references on the active ticks (nan elsewhere), as the session commands them."""
    out = np.full((len(joints), 20), np.nan)
    for i in np.flatnonzero(active):
        q = np.asarray(retargeter(joints[i]), dtype=float).reshape(20)
        out[i] = model.to_radians(model.to_normalised(q))      # the driver's 0..1 contract, as online
    return out


def pinch_events(t, joints, active, finger, max_cm, min_s):
    """[(i0, i1, operator's closest tip distance in cm)] where the operator pinches thumb and finger."""
    d = np.full(len(t), np.inf)
    ok = active & np.isfinite(joints[:, THUMB_TIP, 0])
    d[ok] = np.linalg.norm(joints[ok, THUMB_TIP] - joints[ok, TIP[finger]], axis=1) * 100.0
    on = (d < max_cm).astype(int)
    edges = np.diff(np.r_[0, on, 0])
    events = []
    for i0, i1 in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if t[i1 - 1] - t[i0] >= min_s:
            events.append((i0, i1, float(d[i0:i1].min())))
    return events


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path, help="tick log of record_real.py --log, with hand_joints")
    ap.add_argument("--variant", action="append", default=[], metavar="KEY=VALUE[,...]",
                    help="config changes to test (repeatable); the unchanged config always runs first")
    ap.add_argument("--hand-calibration", type=Path, default=None, metavar="YAML",
                    help="operator calibration, as in record_real.py (default: his file)")
    ap.add_argument("--retarget-config", type=Path, default=None, metavar="YAML",
                    help="solver config to start from (default: his adaptive Hand 2 config)")
    ap.add_argument("--retarget-overrides", type=Path, default=None, metavar="YAML",
                    help="overrides file as record_real.py --retarget-overrides: applied to the baseline and "
                         "under every variant (use the one the log was recorded with)")
    ap.add_argument("--pinch-cm", type=float, default=2.0,
                    help="operator's thumb-finger tip distance below which a tick counts as pinching [cm]")
    ap.add_argument("--min-s", type=float, default=0.3, help="shortest pinch counted [s]")
    ap.add_argument("--save", type=Path, default=None, metavar="NPZ", help="also save the replayed references")
    common.add_hand_args(ap)
    args = ap.parse_args()

    log = np.load(args.log, allow_pickle=True)
    if "hand_joints" not in log.files:
        print("This log has no hand_joints: record it with the record_real.py of 2026-12-05 or later.")
        return 1
    t = log["t"] - log["t"][0]
    joints = log["hand_joints"]
    tracked = np.isfinite(joints).all(axis=(1, 2))
    active = tracked & (log["clutch"] > 0.5)                 # the session calls the retargeter only then
    logged = log["hand_q_ref"]
    logged_cal = str(log["meta_hand_calibration"]) if "meta_hand_calibration" in log.files else "?"
    used_cal = str(args.hand_calibration) if args.hand_calibration else "his"
    print(f"{args.log}: {len(t)} ticks, {t[-1]:.0f} s; retargeter active on {active.sum()} ticks "
          f"({active.mean() * 100:.0f} %)")
    if logged_cal != used_cal:
        print(f"  note: the log was recorded with calibration {logged_cal}, this replay uses {used_cal}")

    base_yaml = Path(args.retarget_config or common.retarget_config(args)).resolve()
    model = HandModel(common.hand_urdf(args))
    base = load_overrides(args.retarget_overrides) if args.retarget_overrides else {}
    variants = [("baseline", base)] + [(v, {**base, **parse_variant(v)}) for v in args.variant]
    if "meta_retarget_overrides" in log.files and str(log["meta_retarget_overrides"]) != str(args.retarget_overrides or ""):
        print(f"  note: the log was recorded with retarget overrides '{log['meta_retarget_overrides']}', "
              f"this replay uses '{args.retarget_overrides or ''}'")

    events = [(f, ev) for f in ("index", "middle")
              for ev in pinch_events(t, joints, active, f, args.pinch_cm, args.min_s)]
    events.sort(key=lambda fe: fe[1][0])
    print(f"operator pinches (tips < {args.pinch_cm:g} cm for >= {args.min_s:g} s): "
          + (", ".join(f"{f} {t[i0]:.1f}-{t[i1 - 1]:.1f} s" for f, (i0, i1, _) in events) or "none"))

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, (name, overrides) in enumerate(variants):
            cfg = merged_config(base_yaml, overrides, tmp, f"v{k}")
            print(f"  replaying {name} ...", flush=True)
            results[name] = replay(make_retargeter(args, cfg), model, joints, active)

    # 3. the baseline must reproduce what the session commanded (outside the 0.8 s ease-ins)
    rising = np.flatnonzero(np.diff(np.r_[0, active.astype(int)]) == 1)
    steady = active.copy()
    for i in rising:
        steady[i:i + EASE_TICKS] = False
    err = np.degrees(np.abs(results["baseline"][steady] - logged[steady]))
    print(f"\nbaseline vs logged reference (steady ticks): median {np.nanmedian(err):.2f} deg, "
          f"99 % {np.nanpercentile(err, 99):.2f} deg, max {np.nanmax(err):.2f} deg"
          + ("" if np.nanpercentile(err, 99) < 1.0 else
             "  <-- larger than expected: check the calibration / config match the recording"))

    # 5. closest approach per pinch
    if events:
        print("\nclosest approach of the robot's thumb, per operator pinch [mm]: tip-tip / distal segments")
        header = f"{'pinch':22s} {'op. cm':>6s}  " + "  ".join(f"{n[:22]:>22s}" for n, _ in variants)
        print(header)
        for f, (i0, i1, dmin) in events:
            cells = []
            for name, _ in variants:
                q = results[name]
                g = np.array([robot_gaps(model, q[i])[f] for i in range(i0, i1) if np.isfinite(q[i]).all()])
                cells.append(f"{1000 * g[:, 0].min():9.1f} / {1000 * g[:, 1].min():9.1f}" if len(g) else f"{'-':>22s}")
            print(f"{f + f' {t[i0]:.1f}-{t[i1 - 1]:.1f}s':22s} {dmin:6.1f}  " + "  ".join(f"{c:>22s}" for c in cells))

    # 6. what each variant does outside pinches
    pinching = np.zeros(len(t), bool)
    for _, (i0, i1, _) in events:
        pinching[i0:i1] = True
    calm = steady & ~pinching
    if len(variants) > 1 and calm.any():
        print("\noutside pinches, change vs baseline per tick (largest joint) [deg]: median / 95 %")
        for name, _ in variants[1:]:
            dq = np.degrees(np.nanmax(np.abs(results[name][calm] - results["baseline"][calm]), axis=1))
            print(f"  {name:40s} {np.nanmedian(dq):6.1f} / {np.nanpercentile(dq, 95):6.1f}")

    if args.save:
        np.savez_compressed(args.save, t=t, active=active, logged=logged,
                            **{f"q_{k}": results[n] for k, (n, _) in enumerate(variants)},
                            names=np.array([n for n, _ in variants]))
        print(f"\nwrote {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())