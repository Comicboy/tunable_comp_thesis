#!/usr/bin/env python3
"""Glove calibration (part A): glove units -> newtons per fingertip, from several press runs.

    python scripts/real/calibrate_glove.py \
        --run logs/real/calib/glove_run1.npz logs/real/calib/glove_run1.txt \
        --run logs/real/calib/glove_run2.npz logs/real/calib/glove_run2.txt \
        --run logs/real/calib/glove_run3.npz logs/real/calib/glove_run3.txt \
        --figure logs/real/calib/glove.png                      # analysis only
    ... --model slope                                           # also write config/real/glove_calibration.yaml

Recording (2026-12-07, Balázs): scripts/real/press_session.py --no-hand (hand off, glove only), the
scale on a stable surface, per finger: the others out of the way, select it (keys 1-5), hands off,
g, then presses. Each press: push on the back of the last segment, ramp up and hold the scale
reading in a narrow band around a level you can keep (e.g. 490-510 g); release the pressure but leave
the finger resting on the scale, note the level you held (the middle of the band), press SPACE (the
mark: "a press just ended"), and only then lift the finger (lifting changes the finger's posture,
which moves the pad signal as much as a press; after SPACE it does not matter).
Levels spread from light to heavy (~50 to ~1000 g); no exact targets needed. Wait until the finger
reads 0 again before the next press. Three runs, e.g. ascending, descending, ascending (hysteresis
shows as a difference).

Readings file, one per run (plain text, '#' comments): one line per finger, the held levels in grams
in the order of the presses, e.g.

    # run 2, descending
    index  980 700 480 260 120 50
    middle 1000 650 400 210 100 60
    ring   900 600 350 200 90
    thumb  800 500 300 150 70

What it does, per run:
  1. the glove sum per fingertip and tick: the logged force divided by the calibration factors the
     run used (identity before any calibration); or, with --replay, recomputed from the raw glove
     frames with the supervisor's ContactFilter and a chosen floor (--floor-file, --floor-scale),
     the rest learned exactly when the run learned it (at the start and after every g, logged);
  2. the presses: with SPACE marks (2026-12-07), one per mark, of the finger selected at the mark.
     The hold is found on the finger's RAW pad signal (sum of its fingertip cells minus the rest, no
     floor: it shows even light presses): the release = the steepest drop between the previous mark
     and this one (at most --lookback s), the hold = the stretch before the release where the raw signal stays within +-plateau-tol
     of the press amplitude (at least +-abs-tol) of its level at the release, up to 10 s. The
     glove value is the median of the processed (or replayed) glove sum over that hold, also when it
     is 0 (a light press inside the floor's knee is a real data point: "at this force the glove
     reads nothing"). Without marks (older logs): stretches where the selected finger's sum stays
     above --on for at least --min-press s, valued over their longest steady stretch;
  3. reported per press: the glove value, the steady stretch's length (a mark with less than
     --min-plateau s around it is flagged and left out) and its drift (last vs first 0.5 s: creep);
  4. pairs each finger's presses in time order with its readings (a count mismatch skips that
     finger in that run and lists its presses, so the file can be corrected).
Then per finger, all runs pooled: F = a S through the origin, and F = F0 + b S with an intercept
(F0 > 0: the glove under-reads small forces, the noise floor's knee); R^2, residuals, per-run
slopes (repeatability) and the table of points. With --model origin|slope the factors (a or b) go
to --out in the hand filter's format (unit N, factor per finger; the little finger and any finger
without presses get the median factor, marked assumed); F0 is stored as documentation (with the
slope model the filter's force is the force above F0).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import deque
from pathlib import Path

import numpy as np
import yaml

FINGERS = ("thumb", "index", "middle", "ring", "little")
G = 9.80665e-3                                     # N per gram


def read_readings(path: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        finger = parts[0].lower()
        if finger not in FINGERS:
            raise SystemExit(f"{path}:{n}: unknown finger {parts[0]!r} (one of {', '.join(FINGERS)})")
        out[finger] = [float(v) for v in parts[1:]]
    return out


def find_presses(t, S, on, min_press, gap):
    """[(i0, i1, finger)]: stretches where the largest fingertip sum exceeds `on`."""
    top = S.max(axis=1)
    idx = np.flatnonzero(top > on)
    if idx.size == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if t[i] - t[prev] > gap:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    return [(i0, i1, int(np.argmax(S[i0:i1].mean(axis=0)))) for i0, i1 in runs if t[i1 - 1] - t[i0] >= min_press]


def plateau(x: np.ndarray, tol: float, abs_tol: float = 0.0) -> tuple[int, int]:
    """(j0, j1) of the longest stretch of x whose max - min stays within 2 * max(tol * its mean,
    abs_tol) (two pointers with monotone deques, O(n))."""
    n = len(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    qmax, qmin = deque(), deque()
    best, lo = (0, 0), 0
    for hi in range(n):
        while qmax and x[qmax[-1]] <= x[hi]:
            qmax.pop()
        qmax.append(hi)
        while qmin and x[qmin[-1]] >= x[hi]:
            qmin.pop()
        qmin.append(hi)
        while lo <= hi:
            mean = (cs[hi + 1] - cs[lo]) / (hi + 1 - lo)
            if x[qmax[0]] - x[qmin[0]] <= 2 * max(tol * mean, abs_tol):
                break
            lo += 1
            if qmax[0] < lo:
                qmax.popleft()
            if qmin[0] < lo:
                qmin.popleft()
        if hi + 1 - lo > best[1] - best[0]:
            best = (lo, hi + 1)
    return best


def replay_sums(log, t, presses, floor_file: Path | None, floor_scale: float, regions_file: Path) -> np.ndarray:
    """Glove sums recomputed from the raw frames: his ContactFilter with the given floor, the rest
    learned from the 2 s before each press (0.4 s gap). Rows outside presses stay 0."""
    from quest_teleop2.tactile.contact import ContactFilter, FingerRegions, load_floor
    tips = FingerRegions.load(regions_file)
    floor = load_floor(floor_file) if floor_file else None
    floor = None if floor is None else floor * floor_scale
    frames, seq = log["glove"].astype(np.float64), log["glove_seq"]
    new = np.r_[True, np.diff(seq) != 0]
    out = np.zeros((len(t), len(FINGERS)))
    for i0, i1, _ in presses:
        a, b = t[i0], t[i1 - 1]
        rest = (t > a - 2.4) & (t <= a - 0.4) & new
        if rest.sum() < 20:
            continue
        cf = ContactFilter(rate_hz=117.0, floor=floor)
        cf.calibrate(list(frames[rest]))
        w = np.flatnonzero((t > a - 0.4) & (t <= b))
        last = np.zeros(len(FINGERS))
        for k in w:
            if new[k]:
                lit, d = cf.update(frames[k])
                last = tips.forces(d, lit)[:len(FINGERS)]
            out[k] = last
    return out


def replay_segments(log, t, floor_file: Path | None, floor_scale: float, regions_file: Path) -> np.ndarray:
    """Glove sums for the whole run, recomputed from the raw frames as the live filter computed them:
    the rest learned over the 2 s after the start and after every logged g (mark = 2), then every new
    frame through his ContactFilter with the given floor. Rows while the rest is being learned: 0."""
    from quest_teleop2.tactile.contact import ContactFilter, FingerRegions, load_floor
    tips = FingerRegions.load(regions_file)
    floor = load_floor(floor_file) if floor_file else None
    floor = None if floor is None else floor * floor_scale
    frames, seq = log["glove"].astype(np.float64), log["glove_seq"]
    new = np.r_[True, np.diff(seq) != 0]
    starts = [0] + [int(k) for k in np.flatnonzero(log["mark"] == 2)]
    out = np.zeros((len(t), len(FINGERS)))
    for n, k0 in enumerate(starts):
        k_end = starts[n + 1] if n + 1 < len(starts) else len(t)
        learn = np.flatnonzero((t >= t[k0]) & (t < t[k0] + 2.0) & new)
        learn = learn[learn < k_end]
        if len(learn) < 20:
            continue
        cf = ContactFilter(rate_hz=117.0, floor=floor)
        cf.calibrate(list(frames[learn]))
        last = np.zeros(len(FINGERS))
        for k in range(learn[-1] + 1, k_end):
            if new[k]:
                lit, d = cf.update(frames[k])
                last = tips.forces(d, lit)[:len(FINGERS)]
            out[k] = last
    return out


def raw_pads(log, t, regions_file: Path) -> np.ndarray | None:
    """(T, 5) raw pad signal: per fingertip the sum of its cells minus that sum averaged over the
    rest window (2 s after the start and after every logged g). No floor, no contact logic: for
    finding presses and releases, not for the force. None without raw frames (synthetic logs)."""
    if "glove" not in log.files:
        return None
    from quest_teleop2.tactile.contact import FingerRegions
    tips = FingerRegions.load(regions_file)
    frames = np.nan_to_num(log["glove"].astype(np.float64))
    sums = np.stack([(frames * m).sum(axis=(1, 2)) for m in tips.masks[:len(FINGERS)]], axis=1)
    starts = [0] + ([int(k) for k in np.flatnonzero(log["mark"] == 2)] if "mark" in log.files else [])
    out = np.zeros_like(sums)
    for n, k0 in enumerate(starts):
        k1 = starts[n + 1] if n + 1 < len(starts) else len(t)
        rest = (t >= t[k0]) & (t < t[k0] + 2.0)
        rest[:k0] = False
        rest[k1:] = False
        base = sums[rest].mean(axis=0) if rest.any() else sums[k0]
        out[k0:k1] = sums[k0:k1] - base
    return out


def before_mark(t, r, k: int, k_prev: int, tol: float, abs_tol: float,
                lookback: float = 60.0, skip_lift_s: float = 0.0) -> tuple[int, int, float]:
    """(j0, j1, amplitude): the hold of the press that ended before mark k, on the raw pad signal r
    of the marked finger, searched after the previous mark k_prev (at most `lookback` s back).
    Release = the steepest drop over 0.2 s. Letting go takes a moment (the signal sags before the
    steepest drop), so the hold level is the median from 1.0 to 0.3 s before the release; the hold
    ends where the signal last was within max(tol * amplitude, abs_tol) of that level and extends
    back while it stays there (up to 10 s). amplitude = hold level minus the level after release."""
    dt_ = float(np.median(np.diff(t)))
    n02, n03, n05, n10 = (max(1, int(x / dt_)) for x in (0.2, 0.3, 0.5, 1.0))
    w = max(1, int(0.1 / dt_))
    rs = np.convolve(r, np.ones(w) / w, mode="same")               # 0.1 s moving average
    lo = max(int(np.searchsorted(t, t[k] - lookback)), k_prev + 1)
    hi = k - n02
    if skip_lift_s > 0 and hi - lo > n10:
        # the previous mark was a SPACE of this finger: the finger was lifted right after it, and lifting
        # changes the posture, which drops the pad signal like a release (2026-12-07, run 3). Start the
        # search after the steepest drop in the first skip_lift_s after that mark.
        end = min(int(np.searchsorted(t, t[lo] + skip_lift_s)), hi)
        if end - lo > n02:
            d_lift = rs[lo + n02:end + n02] - rs[lo:end]
            j = int(np.argmin(d_lift))
            if d_lift[j] < -abs_tol:
                lo = min(lo + j + n02 + n05, hi)
    if hi - lo < n10:
        return k, k, 0.0
    drop = rs[lo + n02:hi + n02] - rs[lo:hi]
    rel = lo + int(np.argmin(drop))                                 # the steepest part of the release
    a, b = max(rel - n10, lo), max(rel - n03, lo + 1)
    level = float(np.median(rs[a:b]))
    after = float(np.median(rs[rel + n02:min(rel + n02 + n05, len(rs))]))
    amp = level - after
    band = max(tol * abs(amp), abs_tol)
    j1 = rel
    while j1 > lo and abs(rs[j1 - 1] - level) > band:               # back over the sagging release
        j1 -= 1
    j0 = j1
    while j0 > lo and t[j1] - t[j0 - 1] <= 10.0 and abs(rs[j0 - 1] - level) <= band:
        j0 -= 1
    return j0, j1, amp


def analyse_run(log_path: Path, readings: dict[str, list[float]], args, run_no: int) -> list[dict]:
    log = np.load(log_path, allow_pickle=True)
    t = log["t"] - log["t"][0]
    factors = (np.asarray(log["meta_glove_calibration_factors"], float)
               if "meta_glove_calibration_factors" in log.files else np.ones(len(FINGERS)))
    force = np.nan_to_num(np.asarray(log["force"], float))
    S = np.divide(force, factors, out=np.zeros_like(force), where=factors > 0)   # factor 0 = not sensed
    sel = log["selected"] if "selected" in log.files else None
    S_det = S
    if sel is not None and np.isfinite(sel).any():
        S_det = np.zeros_like(S)
        for i in range(len(FINGERS)):
            S_det[sel == i, i] = S[sel == i, i]
    marks = np.flatnonzero(log["mark"] == 1) if "mark" in log.files else np.array([], int)
    use_marks = len(marks) > 0 and not args.ignore_marks
    presses = [] if use_marks else find_presses(t, S_det, args.on, args.min_press, args.gap)
    if args.replay:
        floor_file = args.floor_file or (Path(str(log["meta_noise_floor"])) if "meta_noise_floor" in log.files
                                         and str(log["meta_noise_floor"]) else None)
        S = (replay_segments(log, t, floor_file, args.floor_scale, args.regions) if use_marks
             else replay_sums(log, t, presses, floor_file, args.floor_scale, args.regions))
    if use_marks:
        R = raw_pads(log, t, args.regions)
        rests = np.flatnonzero(log["mark"] == 2)
        k_prev = -1
        for k in marks:
            fi = int(sel[k]) if sel is not None and np.isfinite(sel[k]) else -1
            if fi < 0:
                continue
            # search only within this finger's block: after its selection, after its last g (+2 s of
            # rest learning) and after the previous mark
            other = np.flatnonzero(sel[:k] != fi)
            k_from = max(k_prev, int(other[-1]) if len(other) else -1)
            g_before = rests[rests < k]
            if len(g_before):
                k_from = max(k_from, int(np.searchsorted(t, t[g_before[-1]] + 2.0)))
            after_space = k_prev >= 0 and k_from == k_prev and int(sel[k_prev]) == fi
            j0, j1, amp = before_mark(t, (R if R is not None else S)[:, fi], int(k), k_from, args.plateau_tol,
                                      args.abs_tol, args.lookback, args.skip_lift if after_space else 0.0)
            k_prev = int(k)
            if amp < 2 * args.abs_tol:                              # no release found: a mark without a press
                j1 = j0
            presses.append((j0, j1, fi, int(k)))
    print(f"\nrun {run_no}: {log_path} ({t[-1]:.0f} s, {len(presses)} " + ("marks" if use_marks else "presses") + ")"
          + (f", replayed with floor {args.floor_scale:g} x {args.floor_file or 'the floor of the run'}" if args.replay else ""))
    rows = []
    for press in presses:
        i0, i1, fi = press[:3]
        x = S[i0:i1, fi]
        j0, j1 = (0, i1 - i0) if use_marks else plateau(x, args.plateau_tol, args.abs_tol)
        dur = t[i0 + j1 - 1] - t[i0 + j0] if j1 > j0 else 0.0
        seg, tt = x[j0:j1], t[i0 + j0:i0 + j1]
        med = float(np.median(seg)) if len(seg) else float("nan")
        head, tail = seg[tt <= tt[0] + 0.5] if len(seg) else seg, seg[tt >= tt[-1] - 0.5] if len(seg) else seg
        drift = (float((np.median(tail) - np.median(head)) / med) if len(seg) and med > 0.02
                 else float("nan"))                     # relative creep; not meaningful near 0
        others = np.delete(S[i0 + j0:i0 + j1].mean(axis=0), fi) if len(seg) else np.zeros(4)
        rows.append({"run": run_no, "finger": FINGERS[fi], "t0": float(t[i0]), "t1": float(t[i1 - 1]),
                     "S": med, "plateau_s": float(dur), "drift": drift,
                     "ok": dur >= (args.min_plateau_mark if use_marks else args.min_plateau),
                     "crosstalk": float(others.max() / med) if len(seg) and med > 0.02 else float("nan")})
    paired = []
    for f in FINGERS:
        mine = [r for r in rows if r["finger"] == f]
        grams = readings.get(f, [])
        if not mine and not grams:
            continue
        if len(mine) != len(grams):
            print(f"  {f}: {len(mine)} presses detected, {len(grams)} readings -> skipped in this run; presses:")
            for r in mine:
                print(f"      {r['t0']:6.1f}-{r['t1']:6.1f} s  glove {r['S']:.3f}  plateau {r['plateau_s']:.1f} s")
            continue
        for r, g in zip(mine, grams):
            r["grams"] = g
            r["F"] = g * G
            paired.append(r)
            flag = "" if r["ok"] else "  NO PLATEAU (left out)"
            print(f"  {f:6s} {r['t0']:6.1f}-{r['t1']:6.1f} s  {g:6.0f} g = {r['F']:5.2f} N  glove {r['S']:.3f}"
                  f"  plateau {r['plateau_s']:4.1f} s  drift {100 * r['drift']:+5.1f} %"
                  + (f"  others {100 * r['crosstalk']:3.0f} %" if np.isfinite(r["crosstalk"]) else "  others   - ")
                  + flag)
    return paired


def fit(rows: list[dict]) -> dict:
    S = np.array([r["S"] for r in rows])
    F = np.array([r["F"] for r in rows])
    a = float(F @ S / (S @ S)) if (S @ S) > 0 else float("nan")              # through the origin
    res0 = F - a * S
    ss = float((F - F.mean()) @ (F - F.mean()))
    out = {"n": len(rows), "origin_factor": a, "origin_r2": 1 - float(res0 @ res0) / ss if ss > 0 else float("nan"),
           "origin_max_abs_residual_N": float(np.max(np.abs(res0)))}
    pos = S > 1e-3
    if pos.sum() >= 3 and np.ptp(S[pos]) > 0:
        b, F0 = np.polyfit(S[pos], F[pos], 1)
        res1 = F[pos] - (F0 + b * S[pos])
        ss1 = float((F[pos] - F[pos].mean()) @ (F[pos] - F[pos].mean()))
        out.update({"slope_factor": float(b), "slope_F0_N": float(F0),
                    "slope_r2": 1 - float(res1 @ res1) / ss1 if ss1 > 0 else float("nan"),
                    "slope_max_abs_residual_N": float(np.max(np.abs(res1)))})
    runs = sorted({r["run"] for r in rows})
    per_run = {}
    for k in runs:
        rr = [r for r in rows if r["run"] == k and r["S"] > 1e-3]
        if len(rr) >= 2:
            s_, f_ = np.array([r["S"] for r in rr]), np.array([r["F"] for r in rr])
            per_run[k] = float(np.polyfit(s_, f_, 1)[0]) if len(rr) >= 3 else float(f_ @ s_ / (s_ @ s_))
    out["slope_per_run"] = per_run
    out["points"] = [[r["run"], round(r["F"], 3), round(r["S"], 4)] for r in rows]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("LOG", "READINGS"),
                    help="a press_session.py log and its readings file; repeat for several runs")
    ap.add_argument("--model", choices=("origin", "slope"), default=None,
                    help="write --out with this model's factors (default: analysis only, nothing written)")
    ap.add_argument("--out", type=Path, default=Path("config/real/glove_calibration.yaml"))
    ap.add_argument("--unsensed", default="", metavar="FINGERS",
                    help="comma-separated fingers the glove does not sense: written with factor 0, so their "
                         "force is always 0 (2026-12-08: little)")
    ap.add_argument("--figure", type=Path, default=None)
    ap.add_argument("--on", type=float, default=0.02, help="a press starts above this glove sum")
    ap.add_argument("--min-press", type=float, default=1.0, help="shortest press counted [s]")
    ap.add_argument("--gap", type=float, default=0.15, help="dropouts shorter than this join a press [s]")
    ap.add_argument("--plateau-tol", type=float, default=0.1,
                    help="steady: within +- this share of the mean (no marks) or of the press amplitude (marks)")
    ap.add_argument("--min-plateau", type=float, default=1.5, help="shortest usable plateau without marks [s]")
    ap.add_argument("--min-plateau-mark", type=float, default=1.0,
                    help="shortest hold found before a SPACE mark [s]")
    ap.add_argument("--abs-tol", type=float, default=0.01,
                    help="steadiness band at least +- this many glove units (light presses near 0)")
    ap.add_argument("--lookback", type=float, default=60.0,
                    help="how far back from a SPACE mark the release is searched (never past the previous mark) [s]")
    ap.add_argument("--skip-lift", type=float, default=8.0,
                    help="after a SPACE of the same finger, skip the lift: the release is searched after the "
                         "steepest drop within this many s of that mark (0 = off) [s]")
    ap.add_argument("--ignore-marks", action="store_true", help="detect presses from the glove even if marked")
    ap.add_argument("--replay", action="store_true", help="recompute the glove sums from the raw frames (see --floor-*)")
    ap.add_argument("--floor-file", type=Path, default=None, help="--replay: noise floor npz (default: the run's)")
    ap.add_argument("--floor-scale", type=float, default=1.0, help="--replay: multiply the floor by this")
    ap.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"),
                    help="fingertip map (raw pad signal for the marks; --replay)")
    args = ap.parse_args()

    rows = []
    for k, (log_path, readings_path) in enumerate(args.run, 1):
        rows += analyse_run(Path(log_path), read_readings(Path(readings_path)), args, k)
    use = [r for r in rows if r["ok"]]
    if not use:
        print("\nno usable presses")
        return 1
    result = {}
    print(f"\nper finger, {len(args.run)} run(s) pooled; F in N, S in glove units")
    print("  finger   n   through 0: a [N/gu]  R^2  max|res|    with intercept: b [N/gu]  F0 [N]  R^2  max|res|"
          "    slope per run")
    for f in FINGERS:
        rr = [r for r in use if r["finger"] == f]
        if len(rr) < 2:
            continue
        e = fit(rr)
        result[f] = e
        line = (f"  {f:6s} {e['n']:3d}   {e['origin_factor']:8.2f}       {e['origin_r2']:5.3f} {e['origin_max_abs_residual_N']:5.2f} N")
        if "slope_factor" in e:
            line += (f"     {e['slope_factor']:8.2f}        {e['slope_F0_N']:+5.2f}  {e['slope_r2']:5.3f}"
                     f" {e['slope_max_abs_residual_N']:5.2f} N")
        line += "    " + " ".join(f"r{k}: {v:.1f}" for k, v in e["slope_per_run"].items())
        print(line)
    drift = np.array([r["drift"] for r in use])
    drift = drift[np.isfinite(drift)]
    if len(drift):
        print(f"\ndrift within the steady stretches: median {100 * np.median(drift):+.1f} %, 90 % within "
              f"{100 * np.percentile(np.abs(drift), 90):.1f} % (glove creep at a held force)")
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fs = [f for f in FINGERS if f in result]
        fig, axes = plt.subplots(1, len(fs), figsize=(4.2 * len(fs), 4), squeeze=False)
        for ax, f in zip(axes[0], fs):
            e = result[f]
            pts = np.array(e["points"])
            for k in sorted(set(pts[:, 0])):
                m = pts[:, 0] == k
                ax.plot(pts[m, 2], pts[m, 1], "o", label=f"run {int(k)}")
            xs = np.linspace(0, pts[:, 2].max() * 1.1, 50)
            ax.plot(xs, e["origin_factor"] * xs, "k--", lw=1, label="through 0")
            if "slope_factor" in e:
                ax.plot(xs, e["slope_F0_N"] + e["slope_factor"] * xs, "k-", lw=1, label="with intercept")
            ax.set(title=f, xlabel="glove sum [g.u.]", ylabel="scale force [N]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure, dpi=110)
        print(f"figure: {args.figure}")
    if args.model is None:
        print("\nanalysis only: pass --model origin|slope to write the calibration")
        return 0
    key = "origin_factor" if args.model == "origin" else "slope_factor"
    unsensed = [f for f in (args.unsensed.split(",") if args.unsensed else []) if f]
    bad = [f for f in unsensed if f not in FINGERS]
    if bad:
        print(f"--unsensed: unknown finger(s) {bad}, expected {FINGERS}")
        return 1
    have = {f: e[key] for f, e in result.items()
            if f not in unsensed and key in e and np.isfinite(e[key]) and e[key] > 0}
    if not have:
        print(f"no finger has a {args.model} factor")
        return 1
    med = float(np.median(list(have.values())))
    factor = {f: 0.0 if f in unsensed else round(float(have.get(f, med)), 4) for f in FINGERS}
    assumed = [f for f in FINGERS if f not in have and f not in unsensed]
    header = (f"# Fingertip force calibration: glove units -> N per finger (force = factor * glove sum).\n"
              f"# Written by scripts/real/calibrate_glove.py on {dt.date.today()}, model {args.model}"
              f" ({'line through 0' if args.model == 'origin' else 'slope of the line with intercept: the force is the force above F0'}).\n"
              f"# Only `unit` and `factor` are read by the hand filter; the rest documents the fit.\n"
              f"# factor 0 = a finger the glove does not sense (--unsensed): its force is always 0.\n")
    doc = {"unit": "N", "factor": factor, "assumed": assumed, "unsensed": unsensed, "model": args.model,
           "deadband_F0_N": {f: round(e["slope_F0_N"], 3) for f, e in result.items() if "slope_F0_N" in e},
           "runs": [{"log": a, "readings": b} for a, b in args.run],
           "replay": {"floor_file": str(args.floor_file or ""), "floor_scale": args.floor_scale} if args.replay else None,
           "fit": result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + yaml.safe_dump(doc, sort_keys=False))
    print(f"\nwrote {args.out}: factors {factor}" + (f", assumed {assumed}" if assumed else "")
          + (f", not sensed (0) {unsensed}" if unsensed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())