"""Does the hand's command depend on K before contact, and where from: the demos or the network?

2026-12-14 (notes_real_setup.md 10.17). In the 12-12 rollouts of k2_tcp_kh_sobtr0.457_s1000 the force input is
exactly 0 until the first contact, yet the thumb's j2 starts opening ~0.25 s earlier at K = 100 than at K = 300
(0.16 rad apart at 2 s); through the measured hand this reaches the K-free arm (start 70 ms later at K = 100) and
decides which K stalls at ensembling -0.1. The law gives no K dependence at F = 0, the Sobolev term only fixes
d pi / d F, so a K-only offset b(s, K) is free: it can copy a difference between the K groups of the demos (rule
(b) before contact) or come from the network alone. This script separates the two. Prints only.

Part 1, the demos (no GPU; --demos, the training files, and --val-demos if given):
  per K, aligned at GO (the first recorded sample), only samples before the demo's first contact: the hand
  command at 0, 0.5, ... 3 s (mean, spread, the K difference with +-2 standard errors) for the thumb's j2 and
  the joints with the largest standardised K difference; when the TCP is 20 mm below its start and when the
  first contact comes; and the recording sessions (recorded_at, a gap > --session-gap min starts a new one):
  demos per K per session and the thumb's j2 at 1.5 s per session (a session effect next to the K effect).

Part 2, the networks (--policy, one or more; GPU):
  (a) the plan: from each demo's GO state, the predicted chunk (2 s) at both K, open loop: hand difference at
      plan steps 0, 0.5, 1, 1.5, 2 s, the arm's difference (0 for k_hand_only networks);
  (b) along the demos: the first action at both K at every pre-contact demo state, the thumb's j2 difference
      per 0.5 s bin after GO.
  If (a)/(b) show an earlier thumb opening at K = 100 and part 1 does too, the network copies the demos; if
  only the network does, the K dependence comes from the network.

Run from the repo root, lerobot env (as kswap_real.py):
    export PYTHONPATH="$PWD/third_party/quest_teleop_2${PYTHONPATH:+:$PYTHONPATH}"
    python scripts/real/precontact_k_check.py \\
        --demos logs/real/demos/lift_K100.hdf5 logs/real/demos/lift_K300.hdf5 \\
        --val-demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5 \\
        --policy logs/real/train/k2_tcp_kh_sobtr0.457_s1000/checkpoints/last/pretrained_model \\
                 logs/real/train/k2_tcp_kh_s1000/checkpoints/last/pretrained_model
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kswap_real as KS  # noqa: E402  (Policy, reading helpers, the contact threshold)

from tunable_comp_real.hand_model import FINGERS  # noqa: E402
from tunable_comp_real.policy_io import (N_ARM, JointRange, action_arrays, env_state_arrays,  # noqa: E402
                                         state_arrays, state_kind_from_dim)

RATE_HZ = 25.0                       # recording and policy rate
TIMES = np.arange(0.0, 3.01, 0.5)    # [s] after GO
PLAN_S = (0.0, 0.5, 1.0, 1.5, 2.0)   # [s] steps of the predicted chunk
THUMB_J2 = 1                         # hand joint index (finger-major: finger f joint j -> 4 f + j)
NAMES = [f"{f}_j{j + 1}" for f in FINGERS for j in range(4)]
DOWN_M = 0.02                        # [m] "the arm has started": TCP this far below its start


# ---------------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------------
def read_demos(paths: list[Path], ks: tuple[float, float]) -> list[dict]:
    out = []
    for path in paths:
        with h5py.File(path, "r") as f:
            names = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = f["data"][name]
                a = d.attrs
                K = KS.demo_stiffness(a)
                if K not in ks:
                    continue
                obs = {k: KS.read(d["obs"][k]).astype(float) for k in ("joint_pos", "joint_vel", "hand_q", "fingertip_force")}
                tcp = KS.read(d["extra"]["tcp_pose"]).astype(float)
                jr = JointRange.from_attrs(a)
                cmd = action_arrays(KS.read(d["actions"]), jr)[:, N_ARM:].astype(float)
                touch = np.flatnonzero(obs["fingertip_force"].max(axis=1) > KS.TOUCH_N)
                contact = int(touch[0]) if len(touch) else len(tcp)
                down = np.flatnonzero(tcp[:, 2] < tcp[0, 2] - DOWN_M)
                when = str(KS.attr(a, "recorded_at", "") or "")
                out.append({"name": f"{path.parent.name}/{path.name}:{name.split('_')[1]}", "path": path, "demo": name,
                            "K": K, "obs": obs, "tcp": tcp, "jr": jr, "cmd": cmd, "contact": contact,
                            "go_s": down[0] / RATE_HZ if len(down) else np.nan, "when": when})
    return out


def parse_time(s: str):
    try:
        return dt.datetime.fromisoformat(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------------------
# part 1: the demos
# ---------------------------------------------------------------------------------------------------
def at_times(demos: list[dict], joint: int, times=TIMES) -> np.ndarray:
    """(n_demos, n_times) command of one joint at the given times after GO, NaN where the demo is already in
    contact (or over)."""
    v = np.full((len(demos), len(times)), np.nan)
    for i, d in enumerate(demos):
        for j, t in enumerate(times):
            s = int(round(t * RATE_HZ))
            if s < d["contact"]:
                v[i, j] = d["cmd"][s, joint]
    return v


def diff_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int, int]:
    """mean(a) - mean(b) and its standard error, NaNs dropped; counts."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, len(a), len(b)
    return a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)), len(a), len(b)


def joint_table(groups: dict, ka: float, kb: float, joint: int) -> None:
    va, vb = at_times(groups[ka], joint), at_times(groups[kb], joint)
    print(f"  {NAMES[joint]} command [rad]   K = {ka:g}: mean (sd)    K = {kb:g}: mean (sd)    difference +- 2 SE   (n)")
    for j, t in enumerate(TIMES):
        a, b = va[:, j], vb[:, j]
        m, se, na, nb = diff_stats(a, b)
        if na == 0 or nb == 0:
            print(f"    {t:4.1f} s   (all in contact)")
            continue
        flag = "  *" if np.isfinite(se) and abs(m) > 2 * se else ""
        print(f"    {t:4.1f} s   {np.nanmean(a):+.3f} ({np.nanstd(a):.3f})        {np.nanmean(b):+.3f} ({np.nanstd(b):.3f})"
              f"        {m:+.3f} +- {2 * se:.3f}   ({na}/{nb}){flag}")


def part1(label: str, demos: list[dict], ka: float, kb: float, top: int, gap_min: float) -> None:
    groups = {K: [d for d in demos if d["K"] == K] for K in (ka, kb)}
    print(f"\n=== Part 1, {label}: {len(groups[ka])} demos at K = {ka:g}, {len(groups[kb])} at K = {kb:g} "
          f"(aligned at GO; samples before the first contact only) ===")
    for K in (ka, kb):
        g = groups[K]
        print(f"  K = {K:g}: TCP 20 mm down after {np.nanmedian([d['go_s'] for d in g]):.2f} s "
              f"(range {np.nanmin([d['go_s'] for d in g]):.2f}-{np.nanmax([d['go_s'] for d in g]):.2f}), "
              f"first contact after {np.median([d['contact'] for d in g]) / RATE_HZ:.2f} s")
    print("  (* = difference larger than 2 standard errors)")
    joint_table(groups, ka, kb, THUMB_J2)
    # the joints with the largest standardised K difference at any time
    scores = []
    for joint in range(len(NAMES)):
        va, vb = at_times(groups[ka], joint), at_times(groups[kb], joint)
        z = []
        for j in range(len(TIMES)):
            m, se, _, _ = diff_stats(va[:, j], vb[:, j])
            if np.isfinite(se) and se > 0:
                z.append(abs(m) / se)
        if z:
            scores.append((max(z), joint))
    scores.sort(reverse=True)
    print(f"  largest standardised K differences (|difference| / SE, max over the times): "
          + ", ".join(f"{NAMES[j]} {s:.1f}" for s, j in scores[:top]))
    for s, joint in scores[:top]:
        if joint != THUMB_J2 and s > 2:
            joint_table(groups, ka, kb, joint)

    # sessions
    stamped = [(parse_time(d["when"]), d) for d in demos]
    if any(t is None for t, _ in stamped):
        print("  sessions: some demos have no recorded_at, skipped")
        return
    stamped.sort(key=lambda x: x[0])
    sessions, last = [], None
    for t, d in stamped:
        if last is None or (t - last).total_seconds() > 60 * gap_min:
            sessions.append([])
        sessions[-1].append(d)
        last = t
    print(f"  sessions (a gap > {gap_min:g} min starts a new one):")
    for i, s in enumerate(sessions):
        n = {K: sum(d["K"] == K for d in s) for K in (ka, kb)}
        th = at_times(s, THUMB_J2, times=[1.5])[:, 0]
        start = parse_time(s[0]["when"])
        print(f"    {i + 1}: {start:%Y-%m-%d %H:%M}  K = {ka:g}: {n[ka]:2d}, K = {kb:g}: {n[kb]:2d}   "
              f"thumb_j2 at 1.5 s {np.nanmean(th):+.3f} rad (sd {np.nanstd(th):.3f}, n {np.isfinite(th).sum()})")


# ---------------------------------------------------------------------------------------------------
# part 2: the networks
# ---------------------------------------------------------------------------------------------------
def images(d: dict, idx: np.ndarray, cameras: dict) -> dict:
    if not cameras:
        return {}
    with h5py.File(d["path"], "r") as f:
        g = f["data"][d["demo"]]["obs"]["images"]
        return {cam: np.stack([KS.decode_jpeg(g[cam][i]) for i in idx]) for cam in cameras}


def first_actions(policy, d: dict, idx: np.ndarray, K: float, kind: str, whole: bool = False) -> np.ndarray:
    obs = {k: v[idx] for k, v in d["obs"].items()}
    st = state_arrays(obs, K, kind)
    env = env_state_arrays({"tcp_pose": d["tcp"][idx]}, "tcp") if policy.env_dim == 3 else None
    ch = policy.chunks(st, env, images(d, idx, policy.cameras))                   # (n, H, 26)
    hand = np.clip(ch[..., N_ARM:], d["jr"].command_lower, d["jr"].upper)        # as split_action on the robot
    ch = np.concatenate([ch[..., :N_ARM], hand], axis=-1)
    return ch if whole else ch[:, 0]


def part2(path: str, demos: list[dict], ka: float, kb: float, device: str, batch: int) -> None:
    policy = KS.Policy(path, device, batch)
    kind = state_kind_from_dim(policy.state_dim)
    if kind is None or policy.env_dim not in (0, 3):
        raise SystemExit(f"not a policy of the real layout (state {policy.state_dim}, env state {policy.env_dim})")
    parts = Path(path).parts
    run = parts[parts.index("train") + 1] if "train" in parts[:-1] else Path(path).name
    print(f"\n=== Part 2, {run} (state {kind}, images {list(policy.cameras) or 'none'}), K = {ka:g} minus K = {kb:g} ===")

    # (a) the plan from the GO state
    steps = [min(int(round(s * RATE_HZ)), policy.chunk_size - 1) for s in PLAN_S]
    da, arm = [], []
    for d in demos:
        idx = np.array([0])
        ca, cb = first_actions(policy, d, idx, ka, kind, True)[0], first_actions(policy, d, idx, kb, kind, True)[0]
        da.append(ca[steps, N_ARM:] - cb[steps, N_ARM:])                      # (steps, 20)
        arm.append(np.abs(ca[:, :N_ARM] - cb[:, :N_ARM]).max())
    da = np.array(da)                                                          # (demos, steps, 20)
    print(f"  (a) plan from the {len(demos)} GO states (open loop): arm difference max {max(arm) * 1000:.2f} mrad")
    m = da.mean(axis=0)
    big = np.argsort(-np.abs(m).max(axis=0))[:3]
    print("      plan step [s]        " + "  ".join(f"{s:6.1f}" for s in PLAN_S))
    for j in [THUMB_J2] + [int(b) for b in big if b != THUMB_J2]:
        sd = da[:, :, j].std(axis=0)
        print(f"      {NAMES[j]:10s} [mrad] " + "  ".join(f"{1000 * v:+6.1f}" for v in m[:, j])
              + "   (sd over demos " + " ".join(f"{1000 * v:.1f}" for v in sd) + ")")

    # (b) the first action along the pre-contact demo states
    bins = list(zip(TIMES[:-1], TIMES[1:]))
    acc = {b: [] for b in bins}
    for d in demos:
        idx = np.arange(d["contact"])
        if len(idx) == 0:
            continue
        diff = first_actions(policy, d, idx, ka, kind)[:, N_ARM + THUMB_J2] - first_actions(policy, d, idx, kb, kind)[:, N_ARM + THUMB_J2]
        t = idx / RATE_HZ
        for b in bins:
            sel = (t >= b[0]) & (t < b[1])
            if sel.any():
                acc[b].append(diff[sel].mean())
    print("  (b) first action at both K along the pre-contact demo states, thumb_j2 difference [mrad] per bin after GO:")
    for b in bins:
        v = np.array(acc[b])
        if len(v):
            print(f"      {b[0]:.1f}-{b[1]:.1f} s: {1000 * v.mean():+6.1f} (sd over demos {1000 * v.std():.1f}, n {len(v)})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demos", nargs="+", type=Path, required=True, help="training demo files (one per K)")
    ap.add_argument("--val-demos", nargs="+", type=Path, default=None, help="validation demo files (part 1 again; part 2 uses them)")
    ap.add_argument("--policy", nargs="+", default=[], help="checkpoint folders (part 2); none = part 1 only")
    ap.add_argument("--k", nargs=2, type=float, default=[100.0, 300.0], help="the two K compared (first minus second)")
    ap.add_argument("--top", type=int, default=4, help="joints listed by their K difference")
    ap.add_argument("--session-gap", type=float, default=30.0, help="[min] a longer gap between demos starts a new session")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    ka, kb = args.k
    train = read_demos(args.demos, (ka, kb))
    part1("training demos", train, ka, kb, args.top, args.session_gap)
    val = read_demos(args.val_demos, (ka, kb)) if args.val_demos else []
    if val:
        part1("validation demos", val, ka, kb, args.top, args.session_gap)
    for path in args.policy:
        part2(path, val or train, ka, kb, args.device, args.batch)
    if args.policy:
        print(f"\n  part 2 used the {'validation' if val else 'training'} demos' states")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())