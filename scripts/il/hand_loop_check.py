#!/usr/bin/env python3
"""Give the policy a perfect arm: does its own hand close on time when it drives itself?

    python scripts/il/hand_loop_check.py --policy logs/real/train/<run>/checkpoints/last/pretrained_model \
        --demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K300.hdf5

lerobot env (torch, LeRobot 0.6.1, our package, cv2 for images); the policy is loaded and run exactly as
kswap_real.py (= policy_server.py) does. No robot, a few minutes on the GPU.

Added 2026-12-13 (notes 10.17). In the rollouts the state-only networks' index barely closes on the way
down (command at 115 mm 0.07-0.13 rad vs 0.21 in the demos) and the arm goes ~6 mm deeper. Hypothesis:
the network takes its hand command mainly from where its hand already is, so once the hand is behind
it stays behind. This test checks that without any slope metric and without the real arm:

  every validation demo is replayed from GO to 0.5 s after its grasp (index mean flexion > 0.25 rad,
  as grasp_pose_compare.py). Arm joints and velocities, TCP, fingertip forces, K and the image come
  from the recording at every step -- the arm is perfect. The 20 measured hand joints do NOT: they
  come from a model of the hand drive fed with the policy's own hand commands (temporal ensembling
  as on the robot, --ens). Two runs in one pass:
    forced  the policy sees the demo's real hand (what it commands when its hand is right);
    loop    the policy sees its own simulated hand (closed loop for the hand only).
  Drive models (--drive): "fit" -- fitted here on the same demos' free-motion part (before any
  fingertip force), per joint  q = g_j * y + b_j  with y the command delayed by d and low-pass
  filtered with time constant tau (grid search, least squares); "ideal" -- the same delay and tau
  with g = 1, b = 0 (the hand reaches every command). The fit quality is printed: the demos' own
  commands through the model against the measured hand.

Printed per K (median [25 %, 75 %] over demos): the index (mean of its three flexion joints) at the
moments the demo's TCP first reaches 200 / 150 / 125 / 115 / 110 / 106 mm -- demo measured, forced
command, loop command, loop simulated hand -- and the delay of the loop's index closure (> 0.25 rad)
behind the demo's. If the loop hand falls behind the demo hand while the forced command keeps up,
the lag comes from the policy feeding on its own hand. Caveats: forces after contact are the demo's;
the wrist network's image still shows the demo's hand (its loop result is optimistic).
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
INDEX_FLEX = [4, 6, 7]          # index joints 0, 2, 3 in the finger-major order (thumb 0-3, index 4-7, ...)
GRASP_RAD = 0.25
AFTER_S = 0.5
HEIGHTS_MM = (200, 150, 125, 115, 110, 106)
TOUCH = 0.05                    # any fingertip force above this ends the free-motion part (drive fit)
TAUS_MS = (0, 40, 80, 120, 160, 200, 300, 400)
DELAYS = (0, 1, 2, 3, 4)        # samples of 40 ms


def load_kswap():
    spec = importlib.util.spec_from_file_location("kswap_real", HERE.parent / "real" / "kswap_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def q3(a) -> str:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return "      (none)        "
    return f"{np.median(a):5.2f} [{np.percentile(a, 25):5.2f}, {np.percentile(a, 75):5.2f}]"


class Drive:
    """Per-joint hand drive: y follows the command delayed by `delay` samples with a first-order lag
    (time constant tau); measured q = g * y + b, clipped to the measured range seen in the demos."""

    def __init__(self, tau_ms: float, delay: int, g: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray):
        self.alpha = 1.0 if tau_ms <= 0 else 1.0 - np.exp(-DT / (tau_ms / 1e3))
        self.delay, self.g, self.b, self.lo, self.hi = delay, g, b, lo, hi

    def filter(self, cmd: np.ndarray, y0: np.ndarray) -> np.ndarray:
        """(T, 20) commands -> (T, 20) filtered y (y[t] is what the joint shows at t)."""
        y = np.empty_like(cmd)
        hist = [y0.copy()] * self.delay + list(cmd)
        cur = y0.copy()
        for t in range(len(cmd)):
            y[t] = cur
            cur = cur + self.alpha * (hist[t] - cur)
        return y

    def start(self, q0: np.ndarray) -> dict:
        y0 = (q0 - self.b) / self.g
        return {"y": y0.copy(), "hist": [y0.copy() for _ in range(self.delay)]}

    def measured(self, st: dict) -> np.ndarray:
        return np.clip(self.g * st["y"] + self.b, self.lo, self.hi)

    def step(self, st: dict, cmd: np.ndarray) -> None:
        st["hist"].append(cmd.copy())
        target = st["hist"].pop(0)
        st["y"] = st["y"] + self.alpha * (target - st["y"])


def fit_drive(demos: list[dict]) -> tuple[Drive, Drive, float, float]:
    """Grid over (tau, delay); per joint least squares for (g, b) on the free-motion samples."""
    lo = np.min([d["hand"].min(0) for d in demos], axis=0)
    hi = np.max([d["hand"].max(0) for d in demos], axis=0)
    best = None
    for tau in TAUS_MS:
        for delay in DELAYS:
            tmp = Drive(tau, delay, np.ones(20), np.zeros(20), lo, hi)
            Y, Q = [], []
            for d in demos:
                n = d["free"]
                if n < 10:
                    continue
                Y.append(tmp.filter(d["cmd"][:n], d["cmd"][0])[5:])
                Q.append(d["hand"][:n][5:])
            Y, Q = np.concatenate(Y), np.concatenate(Q)
            g, b, err = np.ones(20), np.zeros(20), 0.0
            for j in range(20):
                if np.ptp(Y[:, j]) < 1e-3:
                    b[j] = float(np.median(Q[:, j] - Y[:, j]))
                    continue
                A = np.c_[Y[:, j], np.ones(len(Y))]
                g[j], b[j] = np.linalg.lstsq(A, Q[:, j], rcond=None)[0]
            g = np.clip(g, 0.2, 1.5)
            err_fit = float(np.sqrt(np.mean((g * Y + b - Q) ** 2)))
            err_ideal = float(np.sqrt(np.mean((Y - Q) ** 2)))
            if best is None or err_fit < best[0]:
                best = (err_fit, err_ideal, tau, delay, g.copy(), b.copy())
    err_fit, err_ideal, tau, delay, g, b = best
    print(f"drive model: delay {delay * 40} ms, time constant {tau} ms; index gain g = "
          f"{np.round(g[INDEX_FLEX], 2)}, offset b = {np.round(b[INDEX_FLEX], 3)} rad")
    print(f"  demos' own commands through the model vs measured hand (free motion, all joints): "
          f"rms {1e3 * err_fit:.1f} mrad fitted, {1e3 * err_ideal:.1f} mrad ideal (g = 1, b = 0)")
    return (Drive(tau, delay, g, b, lo, hi), Drive(tau, delay, np.ones(20), np.zeros(20), lo, hi), err_fit, err_ideal)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--demos", type=Path, nargs="+", required=True)
    ap.add_argument("--ens", type=float, default=0.01, help="temporal ensembling coefficient, as the server's")
    ap.add_argument("--drive", choices=("fit", "ideal", "both"), default="both")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    ks = load_kswap()
    from tunable_comp_real.policy_io import (STATE_TERMS, JointRange, action_arrays, env_state_arrays, state_arrays,
                                             state_kind_from_dim)

    policy = ks.Policy(args.policy, args.device, args.batch)
    kind = state_kind_from_dim(policy.state_dim)
    hand0 = sum(n for name, n in STATE_TERMS[:STATE_TERMS.index(("hand_joint_pos", 20))])
    H = policy.chunk_size
    print(f"policy {args.policy}: state {kind}, env {policy.env_dim}, cameras {list(policy.cameras) or 'none'}, "
          f"ensembling {args.ens:g}")

    demos = []
    for path in args.demos:
        with h5py.File(path, "r") as f:
            for name in sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1])):
                d = f["data"][name]
                K = ks.demo_stiffness(d.attrs)
                obs = {k: np.asarray(d["obs"][k][()]) for k in ("joint_pos", "joint_vel", "hand_q", "fingertip_force")}
                hand = obs["hand_q"].astype(float)
                clo = hand[:, INDEX_FLEX].mean(axis=1)
                above = np.flatnonzero(clo > GRASP_RAD)
                if len(above) == 0:
                    continue
                g = int(above[0])
                end = min(len(clo), g + int(AFTER_S * RATE_HZ) + 1)
                touch = np.flatnonzero(np.asarray(obs["fingertip_force"]).max(axis=1) > TOUCH)
                tcp = np.asarray(d["extra"]["tcp_pose"][()], float)
                demos.append({
                    "name": f"{path.stem}/{name}", "K": K, "grasp": g, "end": end, "hand": hand,
                    "free": int(touch[0]) if len(touch) else len(clo),
                    "cmd": action_arrays(np.asarray(d["actions"][()]), JointRange.from_attrs(d.attrs))[:, 6:].astype(float),
                    "state": state_arrays(obs, K, kind).astype(np.float32),
                    "env": env_state_arrays({"tcp_pose": tcp}, "tcp").astype(np.float32) if policy.env_dim else None,
                    "z": 1e3 * tcp[:, 2],
                    "jpeg": {c: np.asarray(d["obs"]["images"][c][()]) for c in policy.cameras},
                })
    if not demos:
        print("no demo with a grasp found")
        return 1
    print(f"{len(demos)} demos (K: " + ", ".join(f"{k:g} {sum(d['K'] == k for d in demos)}"
                                                 for k in sorted({d['K'] for d in demos})) + ")")
    fitted, ideal, _, _ = fit_drive(demos)
    drives = {"fit": [("fitted drive", fitted)], "ideal": [("ideal drive", ideal)],
              "both": [("fitted drive", fitted), ("ideal drive", ideal)]}[args.drive]

    w = np.exp(-args.ens * np.arange(H))        # weight of the i-th oldest prediction (i = 0 oldest)

    def ensembled(buf: list, t: int) -> np.ndarray:
        preds = [(s, c) for s, c in buf if 0 <= t - s < H]          # buf in issue order: oldest first
        ww = w[:len(preds)]
        return sum(wi * c[t - s] for wi, (s, c) in zip(ww, preds)) / ww.sum()

    for label, drive in drives:
        n = len(demos)
        sim = [drive.start(d["hand"][0]) for d in demos]
        buf_f = [[] for _ in demos]
        buf_l = [[] for _ in demos]
        cmd_f = [np.full((d["end"], 20), np.nan) for d in demos]
        cmd_l = [np.full((d["end"], 20), np.nan) for d in demos]
        hand_l = [np.full((d["end"], 20), np.nan) for d in demos]
        for t in range(max(d["end"] for d in demos)):
            act = [i for i in range(n) if t < demos[i]["end"]]
            S, E, I = [], [], {c: [] for c in policy.cameras}
            for i in act:
                d = demos[i]
                s_forced = d["state"][t].copy()
                s_loop = d["state"][t].copy()
                hand_l[i][t] = drive.measured(sim[i])
                s_loop[hand0:hand0 + 20] = hand_l[i][t]
                S += [s_forced, s_loop]
                if policy.env_dim:
                    E += [d["env"][t], d["env"][t]]
                for c in policy.cameras:
                    img = ks.decode_jpeg(d["jpeg"][c][t])
                    I[c] += [img, img]
            ch = policy.chunks(np.stack(S), np.stack(E) if E else None, {c: np.stack(v) for c, v in I.items()})
            for k, i in enumerate(act):
                buf_f[i].append((t, ch[2 * k, :, 6:]))
                buf_l[i].append((t, ch[2 * k + 1, :, 6:]))
                buf_f[i] = buf_f[i][-H:]
                buf_l[i] = buf_l[i][-H:]
                cmd_f[i][t] = ensembled(buf_f[i], t)
                cmd_l[i][t] = ensembled(buf_l[i], t)
                drive.step(sim[i], cmd_l[i][t])

        print(f"\n== {label}: index (mean of the three flexion joints) [rad] when the demo's TCP first reaches ...")
        for K in sorted({d["K"] for d in demos}):
            ids = [i for i in range(n) if demos[i]["K"] == K]
            print(f"  K = {K:g} ({len(ids)} demos)          " + "".join(f"{h:>21d} mm" for h in HEIGHTS_MM))
            rows = {"demo, measured": [], "forced, command": [], "loop, command": [], "loop, hand": []}
            for i in ids:
                d = demos[i]
                idx = []
                for h in HEIGHTS_MM:
                    k = np.flatnonzero(d["z"][:d["end"]] <= h)
                    idx.append(int(k[0]) if len(k) else -1)
                pick = lambda arr: [arr[k][INDEX_FLEX].mean() if k >= 0 else np.nan for k in idx]
                rows["demo, measured"].append(pick(d["hand"]))
                rows["forced, command"].append(pick(cmd_f[i]))
                rows["loop, command"].append(pick(cmd_l[i]))
                rows["loop, hand"].append(pick(hand_l[i]))
            for r, v in rows.items():
                v = np.asarray(v, float)
                print(f"    {r:18s}" + "".join(f"  {q3(v[:, j])}" for j in range(len(HEIGHTS_MM))))
            delay, never = [], 0
            for i in ids:
                d = demos[i]
                c = hand_l[i][:, INDEX_FLEX].mean(axis=1)
                k = np.flatnonzero(c > GRASP_RAD)
                if len(k):
                    delay.append((k[0] - d["grasp"]) * DT)
                else:
                    never += 1
            print(f"    loop index closure behind the demo's: {q3(delay)} s"
                  + (f";  {never} of {len(ids)} not closed by 0.5 s after the demo's grasp" if never else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())