"""Offline K-swap test on real demos: does the policy change its fingertip commands with K the way our admittance law does?

Runs in the lerobot env on the training PC (needs the checkpoint, torch, h5py, cv2 and our package
tunable_comp_real installed there, as for the converter). No robot. The real counterpart of the sim's
scripts/il/kswap_test.py, with two changes (2026-12-09, Balázs):

  1. The law's side is an EXACT RE-RUN of our FingertipAdmittance on each demo's recorded 125 Hz
     histories (q_ref, measured q, glove force) at every K, as inspect_real.py does, instead of the sim's
     steady-state formula min(F/K_a, e_max) - min(F/K_b, e_max). With M 0.6, zeta 2 the offset needs
     0.4-0.7 s to settle, so the steady formula would be wrong in every transient. The re-run includes
     the yield dynamics, the e_max clamp and the clipping to the command range. Check built in: at the
     demo's own K it must reproduce the recorded command.
  2. Comparison AT THE FINGERTIP, along the pad normal, in mm (the law acts there).

For every recorded state s of the given demos (use the validation demos) the policy is asked for its chunk
with log10 K set to each of --k (nothing else in the state changed). Fingertip command depth, as the
sim's delta_cmd: n the pad normal and J the fingertip Jacobian (contact point as the law's) at the
measured pose,

    d(q_cmd) = n^T J (q_cmd - q)          [into the object > 0]

and for a pair K_a < K_b, per finger,

    D_pi  = d(pi(s, K_b))       - d(pi(s, K_a))           the policy's change
    D_adm = d(q_adm(s; K_b))    - d(q_adm(s; K_a))        the law's change, q_ref, q, F as recorded

(D_adm = F (1/K_a - 1/K_b) at steady state: the stiffer K pushes deeper). The gain per finger is the
least-squares slope through the origin over the in-contact samples,

    g = sum(D_pi * D_adm) / sum(D_adm^2)

1 = the policy changes like the law, 0 = it ignores K in contact; 95 % interval by bootstrap over demos.
Like the sim's test this holds the state fixed: it measures the direct effect of the K input, not what a
closed loop would do (where a different K also changes the force).

Which K to give (Balázs, 2026-12-09): only the K values the policy was trained on. A 2-K policy
(K 100 + 300) gets --k 100 300 and still all validation demos as states (the K = 175 demos are unseen
states; the swap only uses trained K). Two trained points say nothing about the form of the function
between them, so an untrained K is not an interpolation test; --k 100 175 300 on a 2-K policy runs, but
its 175 rows are descriptive only.

Reported (index and middle are the fingers under test; thumb at its 0 deg floor, ring ~0, little not sensed):
  - fit at the demo's own K (only demos whose K is in --k): first chunk action and temporally ensembled
    (--temporal-ensemble m, as the policy server), arm [mrad], per finger the fingertip depth error [mm];
  - before contact: the law changes nothing there, so |D_pi| is K used for something else (a label);
  - in contact (recorded finger force > --contact N) and in the hold (last --hold s): per pair, per finger:
    samples, median |D_adm|, median |D_pi| [mm], g [95 %];
  - the arm: its change with K in contact (should be 0);
  - --horizon h ...: chunk element h predicted at s_t against the law's change at t + h (later actions of
    the chunk; for the perturbation windows). Default 0 = the first action only.

    python scripts/real/kswap_real.py \\
        --policy logs/real/train/k2_tcp_s1000/checkpoints/last/pretrained_model \\
        --demos logs/real/demos_val/lift_K100.hdf5 logs/real/demos_val/lift_K175.hdf5 logs/real/demos_val/lift_K300.hdf5 \\
        --k 100 300

Output (--out, default logs/real/eval/kswap/<run>_<split>/): summary.json (the printed tables) and
kswap.h5 (per demo: forces, fingertip depths of the policy and the law at every K, first and ensembled
actions, the recorded action and hand q), for plots later.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

from tunable_comp_real.admittance import AdmittanceParams, FingertipAdmittance
from tunable_comp_real.hand_model import FINGERS, HandModel
from tunable_comp_real.policy_io import (N_ARM, JointRange, env_state_arrays, log10_stiffness, state_arrays,
                                         state_kind_from_dim)

STATE, ENV_STATE, IMAGES = "observation.state", "observation.environment_state", "observation.images."
TICKS = ("fingertip_force_ticks", "hand_q_ref_ticks", "hand_q_ticks", "hand_q_cmd_ticks")
TOUCH_N = 1e-3          # [N] any recorded fingertip force above this: the demo's first contact
LAW_CHECK_RAD = 1e-4    # the re-run must reproduce the recorded command to this (inspect_real.py's tolerance;
                        # the recorder stores float32, so ~1e-5 rad is the floor)
TASK = "Lift the prism 15 cm and hold it"   # ACT ignores the task string
TO_MM, TO_MRAD = 1000.0, 1000.0


# ---------------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------------
def read(ds) -> np.ndarray:
    return np.asarray(ds[()])


def attr(a, key, default=None):
    v = a.get(key, default)
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.ndarray) and v.shape == ():
        v = v.item()
    return v


def demo_stiffness(a) -> float:
    """The demo's K: stored per finger (5,), all equal in our recordings."""
    k = np.asarray(attr(a, "stiffness"), float).reshape(-1)
    if k.size == 0 or not np.all(k == k[0]):
        raise SystemExit(f"a demo with K {k} (expected one K for all fingers)")
    return float(k[0])


def decode_jpeg(blob) -> np.ndarray:
    """A recorded JPEG -> RGB uint8 (H, W, 3), exactly as the policy server and the converter decode it
    (his recorder writes OpenCV's BGR order)."""
    import cv2
    img = cv2.imdecode(np.frombuffer(np.asarray(blob).tobytes(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("an image does not decode")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------------------------------
# the law, re-run on the recorded histories
# ---------------------------------------------------------------------------------------------------
def law_params(a) -> AdmittanceParams:
    """The demo's law parameters (as inspect_real.py's re-run)."""
    return AdmittanceParams(law=str(attr(a, "admittance_law", "dynamic")),
                            mass=float(attr(a, "admittance_mass", AdmittanceParams.mass)),
                            damping_ratio=float(attr(a, "admittance_damping_ratio", 1.0)),
                            max_offset=float(attr(a, "admittance_max_offset", AdmittanceParams.max_offset)),
                            force_filter_alpha=float(attr(a, "admittance_force_filter_alpha", 1.0)),
                            ik_damping=float(attr(a, "admittance_ik_damping", AdmittanceParams.ik_damping)),
                            contact_point=str(attr(a, "admittance_contact_point", "com")))


def law_commands(ticks: dict, model: HandModel, params: AdmittanceParams, dt: float, K: float) -> np.ndarray:
    """The law's command at every recorded sample (the last tick of its 5-tick window) at stiffness K,
    with the recorded q_ref, q and force: (T, 20) rad; NaN where the window was not run (the filter's
    first window). A fresh law, as at the episode start (K drawn at home, glove 0 until touched)."""
    T, n = ticks["hand_q_cmd_ticks"].shape[:2]
    flat = {k: v.reshape(T * n, *v.shape[2:]) for k, v in ticks.items()}
    law = FingertipAdmittance(model, params, dt)
    law.set_stiffness(K)
    out = np.full((T, 20), np.nan)
    for i in range(T * n):
        f, qr, q = flat["fingertip_force_ticks"][i], flat["hand_q_ref_ticks"][i], flat["hand_q_ticks"][i]
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(qr)) and np.all(np.isfinite(q))):
            continue
        q_cmd = law.step(qr, q, f)
        if i % n == n - 1:
            out[i // n] = q_cmd
    return out


# ---------------------------------------------------------------------------------------------------
# the fingertip
# ---------------------------------------------------------------------------------------------------
def tip_geometry(model: HandModel, q: np.ndarray, contact_point: str) -> np.ndarray:
    """Per sample and finger the row n^T J (1 x 4): pad normal times the fingertip Jacobian at the
    measured pose, at the law's contact point. (T, 5, 4)."""
    rows = np.zeros((len(q), len(FINGERS), 4))
    for t in range(len(q)):
        for i, f in enumerate(FINGERS):
            point = model.distal_com[f] if contact_point == "com" else None
            rows[t, i] = model.finger(q[t], f).pad_normal @ model.jacobian(q[t], f, point)
    return rows


def depth(rows: np.ndarray, q_cmd: np.ndarray, q: np.ndarray, model: HandModel) -> np.ndarray:
    """Fingertip command depth n^T J (q_cmd - q) per finger [m], (T, 5)."""
    dq = q_cmd - q
    return np.stack([np.einsum("tj,tj->t", rows[:, i], dq[:, model.finger_slice(f)])
                     for i, f in enumerate(FINGERS)], axis=1)


# ---------------------------------------------------------------------------------------------------
# the policy (torch / LeRobot only here)
# ---------------------------------------------------------------------------------------------------
class Policy:
    """A LeRobot checkpoint, loaded as policy_server.py does; chunks() predicts the whole chunk for a
    batch of states (no action queue, no ensembling)."""

    def __init__(self, path: str, device: str, batch: int) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "il" / "lerobot_plugins"))
        import act_ktoken  # noqa: F401  registers the plugin's policy type

        self.torch, self.batch = torch, batch
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path, cfg.device = path, device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}})
        self.device = torch.device(device)
        self.type, self.chunk_size = cfg.type, int(cfg.chunk_size)
        self.state_dim = int(cfg.input_features[STATE].shape[0])
        self.env_dim = int(cfg.input_features[ENV_STATE].shape[0]) if ENV_STATE in cfg.input_features else 0
        self.cameras = {k[len(IMAGES):]: tuple(int(v) for v in ft.shape)
                        for k, ft in cfg.input_features.items() if k.startswith(IMAGES)}   # cam -> (C, H, W)
        self._checked = False

    def _image(self, img_uint8):
        """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1], as LeRobot's prepare_observation_for_inference."""
        t = self.torch.from_numpy(np.ascontiguousarray(img_uint8)).to(self.device)
        return t.permute(0, 3, 1, 2).contiguous().float() / 255.0

    def _check_conversion(self, state, env, imgs) -> None:
        """Once: our batched conversion must equal LeRobot's single-sample one (what the server uses)."""
        from lerobot.policies.utils import prepare_observation_for_inference
        obs = {STATE: state[0].copy()}
        if self.env_dim:
            obs[ENV_STATE] = env[0].copy()
        for cam, im in imgs.items():
            obs[IMAGES + cam] = im[0].copy()
        ref = prepare_observation_for_inference(obs, self.device, TASK, "ur5_wuji")
        for cam, im in imgs.items():
            mine = self._image(im[:1])
            if not self.torch.allclose(mine, ref[IMAGES + cam].float(), atol=1e-6):
                raise SystemExit(f"image conversion differs from LeRobot's for {cam}")
        self._checked = True

    def chunks(self, states: np.ndarray, envs: np.ndarray | None, imgs: dict[str, np.ndarray]) -> np.ndarray:
        """(N, H, 26) in joint units."""
        torch = self.torch
        if imgs and not self._checked:
            self._check_conversion(states, envs, imgs)
        out = []
        with torch.inference_mode():
            for i in range(0, len(states), self.batch):
                j = min(i + self.batch, len(states))
                batch = {STATE: torch.from_numpy(states[i:j]).to(self.device),
                         "task": [TASK] * (j - i), "robot_type": "ur5_wuji"}
                if self.env_dim:
                    batch[ENV_STATE] = torch.from_numpy(envs[i:j]).to(self.device)
                for cam, im in imgs.items():
                    batch[IMAGES + cam] = self._image(im[i:j])
                chunk = self.policy.predict_action_chunk(self.pre(batch))      # (B, H, 26), normalised
                b, h, n = chunk.shape
                out.append(self.post(chunk.reshape(b * h, n)).detach().cpu().numpy().reshape(b, h, n))
        return np.concatenate(out).astype(np.float64)


def ensemble(chunks: np.ndarray, m: float) -> np.ndarray:
    """Temporal ensembling along one demo, as LeRobot's ACTTemporalEnsembler (copied from the sim's
    kswap_test.py): the action at step t averages the predictions for t made at states t - k
    (k < chunk size), weight exp(-m i) with i = 0 for the oldest. (T, H, 26) -> (T, 26)."""
    T, H, _ = chunks.shape
    w = np.exp(-m * np.arange(H))
    out = np.empty((T, chunks.shape[-1]))
    for t in range(T):
        k = np.arange(min(t + 1, H))
        wk = w[len(k) - 1 - k]
        out[t] = (wk[:, None] * chunks[t - k, k]).sum(0) / wk.sum()
    return out


# ---------------------------------------------------------------------------------------------------
# one demo
# ---------------------------------------------------------------------------------------------------
def evaluate_demo(name: str, d, a, policy, ks: list[float], horizons: list[int], args, models: dict,
                  dt_sample: float) -> dict:
    obs = {k: read(d["obs"][k]) for k in ("joint_pos", "joint_vel", "hand_q", "fingertip_force", "stiffness")}
    extra = {k: read(d["extra"][k]) for k in ("tcp_pose", "hand_q_cmd")}
    ticks = {k: read(d["extra"][k]) for k in TICKS}
    K_rec = demo_stiffness(a)
    T = len(obs["joint_pos"])
    jr = JointRange.from_attrs(a)
    urdf = Path(str(attr(a, "hand_urdf", "")))
    if not urdf.is_file():
        urdf = args.urdf
    if urdf is None or not Path(urdf).is_file():
        raise SystemExit(f"hand URDF not found ({attr(a, 'hand_urdf')}); pass --urdf")
    model = models.setdefault(str(urdf), HandModel(urdf))
    params, dt = law_params(a), float(attr(a, "admittance_dt", 1 / 125))
    q, F = obs["hand_q"].astype(float), obs["fingertip_force"].astype(float)

    # the law at every K (+ the demo's own K for the check)
    law = {K: law_commands(ticks, model, params, dt, K) for K in sorted(set(ks) | {K_rec})}
    rec = extra["hand_q_cmd"].astype(float)
    ok = np.all(np.isfinite(law[K_rec]), axis=1)
    law_err = float(np.max(np.abs(law[K_rec][ok] - rec[ok]))) if ok.any() else np.nan
    for K in ks:                                    # where the first window was not run: the recorded command
        law[K][~ok] = rec[~ok]

    rows = tip_geometry(model, q, params.contact_point)
    d_adm = {K: depth(rows, law[K], q, model) for K in ks}                       # (T, 5)

    # the policy at every K
    kind = state_kind_from_dim(policy.state_dim)
    env = env_state_arrays(extra, "tcp") if policy.env_dim == 3 else None
    imgs = {cam: np.stack([decode_jpeg(b) for b in d["obs"]["images"][cam][()]]) for cam in policy.cameras}
    for cam, (c, h, w) in policy.cameras.items():
        if imgs[cam].shape[1:] != (h, w, c):
            raise SystemExit(f"{cam} images {imgs[cam].shape[1:]}, the policy was trained on {(h, w, c)}")
    first, ens, d_pi = {}, {}, {}
    for K in ks:
        st = state_arrays(obs, K, kind)
        ch = policy.chunks(st, env, imgs)                                          # (T, H, 26)
        hand = np.clip(ch[..., N_ARM:], jr.command_lower, jr.upper)               # as split_action on the robot
        ch = np.concatenate([ch[..., :N_ARM], hand], axis=-1)
        first[K], ens[K] = ch[:, 0], ensemble(ch, args.temporal_ensemble)
        d_pi[K] = {}
        for h in horizons:
            v = np.full((T, len(FINGERS)), np.nan)
            if h < min(T, ch.shape[1]):
                # chunk element h predicted at t, compared at t + h (pose, Jacobian, force of t + h)
                v[:T - h] = depth(rows[h:], ch[:T - h, h, N_ARM:], q[h:], model)
            d_pi[K][h] = v
    touch = np.nonzero((F > TOUCH_N).any(axis=1))[0]
    return {"name": name, "model": model, "K": K_rec, "T": T, "dt": dt_sample,
            "first": int(touch[0]) if touch.size else T, "forces": F, "law_err": law_err,
            "d_adm": d_adm, "d_pi": d_pi, "first_act": first, "ens_act": ens,
            "act_rec": np.concatenate([read(d["actions"])[:, :N_ARM], rec], axis=1), "q": q, "rows": rows}


# ---------------------------------------------------------------------------------------------------
# statistics and tables
# ---------------------------------------------------------------------------------------------------
def gain(ds: list[dict], pair, f: int, mask_fn, h: int, rng, boot: int):
    """g and its 95 % bootstrap interval over demos for finger f; also the samples and medians [mm]."""
    ka, kb = pair
    num, den, ap, aa = [], [], [], []
    for d in ds:
        m = mask_fn(d, f, h)
        pi = (d["d_pi"][kb][h][:, f] - d["d_pi"][ka][h][:, f])
        adm = np.full(d["T"], np.nan)
        adm[:d["T"] - h] = (d["d_adm"][kb][h:, f] - d["d_adm"][ka][h:, f])
        m &= np.isfinite(pi) & np.isfinite(adm)
        num.append(float(np.sum(pi[m] * adm[m])))
        den.append(float(np.sum(adm[m] ** 2)))
        ap.append(np.abs(pi[m]))
        aa.append(np.abs(adm[m]))
    num, den = np.array(num), np.array(den)
    n = int(sum(len(x) for x in ap))
    if n < 20 or den.sum() <= 0:
        return None
    g = num.sum() / den.sum()
    bi = rng.integers(0, len(ds), (boot, len(ds)))
    with np.errstate(invalid="ignore", divide="ignore"):
        gb = num[bi].sum(1) / den[bi].sum(1)
    lo, hi = np.nanpercentile(gb, [2.5, 97.5])
    return {"samples": n, "median_abs_adm_mm": TO_MM * float(np.median(np.concatenate(aa))),
            "median_abs_pi_mm": TO_MM * float(np.median(np.concatenate(ap))),
            "gain": [float(g), float(lo), float(hi)]}


def main(argv=None, policy=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", required=True, help="checkpoint folder (…/checkpoints/<step>/pretrained_model)")
    ap.add_argument("--demos", nargs="+", required=True, type=Path, help="demo files (one per K; the validation set)")
    ap.add_argument("--k", nargs="+", type=float, required=True,
                    help="K values given to the policy: the ones it was trained on (2-K policy: 100 300)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--urdf", type=Path, default=None, help="hand URDF if the path stored in the demos does not exist here")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128, help="states per forward pass (lower for image policies if memory is short)")
    ap.add_argument("--contact", type=float, default=0.3, help="[N] recorded finger force above this: in contact (the success rule's 0.3)")
    ap.add_argument("--hold", type=float, default=3.0, help="[s] hold window: the last seconds of each demo (the success hold)")
    ap.add_argument("--horizon", nargs="+", type=int, default=[0], help="chunk elements to compare (0 = first action)")
    ap.add_argument("--temporal-ensemble", type=float, default=0.01, help="m of the ensembled actions (fit only)")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)

    ks = sorted(set(args.k))
    if len(ks) < 2:
        ap.error("--k needs at least two K values")
    for K in ks:
        log10_stiffness(K)                                  # finite and positive
    horizons = sorted(set(args.horizon))
    if horizons[0] < 0:
        ap.error("--horizon must be >= 0")
    if policy is None:
        policy = Policy(args.policy, args.device, args.batch)
    kind = state_kind_from_dim(policy.state_dim)
    if kind is None or policy.env_dim not in (0, 3):
        raise SystemExit(f"not a policy of the real layout (state {policy.state_dim}, env state {policy.env_dim})")
    if horizons[-1] >= policy.chunk_size:
        ap.error(f"--horizon must be below the chunk size {policy.chunk_size}")

    parts = Path(args.policy).parts
    run = parts[parts.index("train") + 1] if "train" in parts[:-1] else Path(args.policy).name
    splits, per_demo, models = set(), [], {}
    print(f"[kswap] policy {args.policy} ({policy.type}, state {kind}, env {'tcp' if policy.env_dim else 'none'}, "
          f"images {list(policy.cameras) or 'none'}, chunk {policy.chunk_size}); K given: {', '.join(f'{k:g}' for k in ks)}")
    for path in args.demos:
        with h5py.File(path, "r") as f:
            fa = f["data"].attrs                            # the recorder keeps split and env_args here
            splits.add(str(attr(fa, "split", "?")))
            env = json.loads(attr(fa, "env_args", "{}") or "{}").get("env_kwargs", {})
            dt_sample = 1.0 / float(env.get("action_hz", 25.0))
            names = sorted((k for k in f["data"].keys() if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = f["data"][name]
                per_demo.append(evaluate_demo(name, d, d.attrs, policy, ks, horizons, args, models, dt_sample))
            print(f"[kswap] {path}: {len(names)} demos at K = {per_demo[-1]['K']:g} done")
    if len(splits) > 1:
        raise SystemExit(f"demo files from different splits: {sorted(splits)}")
    split = splits.pop()
    out = args.out or Path("logs/real/eval/kswap") / f"{run}_{split}"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"policy": args.policy, "state": kind, "env_dim": policy.env_dim, "cameras": list(policy.cameras),
               "demos": [str(p) for p in args.demos], "split": split, "K_given": ks, "contact_N": args.contact,
               "hold_s": args.hold, "horizons": horizons, "temporal_ensemble": args.temporal_ensemble}

    # --- the law re-run ---------------------------------------------------------------------------
    worst = max(d["law_err"] for d in per_demo)
    print(f"\n=== law re-run at the demo's own K vs the recorded command: max |difference| {worst:.2e} rad "
          f"({'OK' if worst <= LAW_CHECK_RAD else 'MISMATCH: the law comparison below is not valid'})")
    summary["law_rerun_max_rad"] = worst
    untrained = sorted({d["K"] for d in per_demo} - set(ks))
    if untrained:
        print(f"    demos at K = {', '.join(f'{k:g}' for k in untrained)} (not given to the policy): used as states only")

    # --- fit at the demo's own K -----------------------------------------------------------------------
    print("\n=== fit at the demo's own K (demos whose K was given): median |policy - recorded|; "
          "arm [mrad, mean over joints], fingertip depth [mm]; first chunk action / ensembled")
    print(f"{'':<12}{'arm':>14}" + "".join(f"{f:>14}" for f in FINGERS))
    summary["fit"] = {}
    for K in sorted({d["K"] for d in per_demo} & set(ks)):
        ds = [d for d in per_demo if d["K"] == K]
        cells, row = [], {}
        for which in ("arm", *FINGERS):
            v = []
            for key in ("first_act", "ens_act"):
                if which == "arm":
                    e = np.concatenate([np.abs(d[key][K][:, :N_ARM] - d["act_rec"][:, :N_ARM]).mean(1) for d in ds])
                    v.append(TO_MRAD * float(np.median(e)))
                else:
                    i = FINGERS.index(which)
                    e = np.concatenate([np.abs(depth(d["rows"], d[key][K][:, N_ARM:], d["q"], d["model"])[:, i]
                                               - depth(d["rows"], d["act_rec"][:, N_ARM:], d["q"], d["model"])[:, i])
                                        for d in ds])
                    v.append(TO_MM * float(np.median(e)))
            cells.append(f"{v[0]:.1f} / {v[1]:.1f}")
            row[which] = v
        print(f"{f'K = {K:g}':<12}" + "".join(f"{c:>14}" for c in cells))
        summary["fit"][f"{K:g}"] = row

    lo, hi = ks[0], ks[-1]
    # --- before contact ---------------------------------------------------------------------------
    print(f"\n=== before contact (no force yet: the law's change is 0): policy's |D_pi| between K = {lo:g} and "
          f"{hi:g}, median / 90th percentile; fingertip [mm], arm [mrad, largest joint]")
    pre_f = [np.concatenate([np.abs(d["d_pi"][hi][0][:d["first"], i] - d["d_pi"][lo][0][:d["first"], i])
                             for d in per_demo]) for i in range(len(FINGERS))]
    pre_a = np.concatenate([np.abs(d["first_act"][hi][:d["first"], :N_ARM] - d["first_act"][lo][:d["first"], :N_ARM]).max(1)
                            for d in per_demo])
    law_pre = max(float(np.max(np.abs(d["d_adm"][hi][:d["first"]] - d["d_adm"][lo][:d["first"]]), initial=0.0))
                  for d in per_demo)
    n_pre = int(sum(d["first"] for d in per_demo))
    print(f"{'samples':<12}{n_pre:>8}   (law's change there: max {TO_MM * law_pre:.3f} mm)")
    print("".join(f"{f:>16}" for f in FINGERS) + f"{'arm':>16}")
    print("".join(f"{f'{TO_MM * np.median(v):.2f} / {TO_MM * np.percentile(v, 90):.2f}':>16}" for v in pre_f)
          + f"{f'{TO_MRAD * np.median(pre_a):.1f} / {TO_MRAD * np.percentile(pre_a, 90):.1f}':>16}")
    summary["before_contact"] = {"samples": n_pre, **{f: [TO_MM * float(np.median(v)), TO_MM * float(np.percentile(v, 90))]
                                                      for f, v in zip(FINGERS, pre_f)},
                                 "arm_mrad": [TO_MRAD * float(np.median(pre_a)), TO_MRAD * float(np.percentile(pre_a, 90))]}

    # --- in contact / hold: the gain ------------------------------------------------------------------
    rng = np.random.default_rng(0)

    def contact_mask(d, f, h):
        m = np.zeros(d["T"], bool)
        m[:d["T"] - h] = d["forces"][h:, f] > args.contact
        return m

    def hold_mask(d, f, h):
        m = contact_mask(d, f, h)
        start = d["T"] - int(round(args.hold / d["dt"]))
        m[:max(start - h, 0)] = False
        return m

    pairs = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:]]
    summary["gain"] = {}
    for h in horizons:
        for which, fn in (("in contact", contact_mask), (f"hold (last {args.hold:g} s), in contact", hold_mask)):
            label = f"{which}" + (f", chunk element {h}" if h else "")
            print(f"\n=== {label} (finger force > {args.contact:g} N): D_pi against the law's D_adm, per pair "
                  f"(fingertip depth, [mm])")
            print(f"{'pair':<12}{'finger':<8}{'samples':>8}{'med |D_adm|':>13}{'med |D_pi|':>12}{'gain g [95 %]':>26}")
            for pair in pairs:
                tag = f"{pair[0]:g}-{pair[1]:g}"
                for i, f in enumerate(FINGERS):
                    r = gain(per_demo, pair, i, fn, h, rng, args.boot)
                    if r is None:
                        print(f"{tag:<12}{f:<8}{'':>8}   (too few contact samples)")
                        continue
                    g, glo, ghi = r["gain"]
                    print(f"{tag:<12}{f:<8}{r['samples']:>8}{r['median_abs_adm_mm']:>13.2f}{r['median_abs_pi_mm']:>12.2f}"
                          f"{f'{g:+.2f} [{glo:+.2f}, {ghi:+.2f}]':>26}")
                    summary["gain"][f"h{h} {which.split(' (')[0]} {tag} {f}"] = r
                if h == 0:
                    arm = np.concatenate([np.abs(d["first_act"][pair[1]][:, :N_ARM] - d["first_act"][pair[0]][:, :N_ARM]).max(1)
                                          [np.nonzero(fn(d, 1, 0) | fn(d, 2, 0))[0]] for d in per_demo])
                    if arm.size:
                        print(f"{tag:<12}{'arm':<8}{arm.size:>8}{'0':>13}{TO_MRAD * np.median(arm):>12.1f}"
                              f"{'(mrad, largest joint; should be 0)':>38}")
                        summary["gain"][f"h0 {which.split(' (')[0]} {tag} arm_mrad"] = TO_MRAD * float(np.median(arm))

    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    save_arrays(per_demo, ks, horizons, out / "kswap.h5", {"split": split, "policy": args.policy, "state": kind,
                                                           "K_given": json.dumps(ks), "horizons": json.dumps(horizons)})
    print(f"\n[kswap] summary -> {out / 'summary.json'}, arrays -> {out / 'kswap.h5'}")
    return 0


def save_arrays(per_demo, ks, horizons, path: Path, attrs: dict) -> None:
    """/demos/K<K>_<demo>/: forces (T, 5) [N]; d_adm (T, nK, 5) and d_pi (T, nK, nH, 5) fingertip depths [m]
    (NaN where t + h is past the end); first_act, ens_act (T, nK, 26) [rad]; act_rec (T, 26); q (T, 20);
    attrs K, first (first contact sample), dt, law_err. File attrs: K_given, horizons, split, policy, state."""
    with h5py.File(path, "w") as f:
        f.attrs.update(attrs)
        g = f.create_group("demos")
        for d in per_demo:
            h = g.create_group(f"K{d['K']:g}_{d['name']}")
            h.create_dataset("forces", data=d["forces"].astype(np.float32))
            h.create_dataset("d_adm", data=np.stack([d["d_adm"][K] for K in ks], 1).astype(np.float32))
            h.create_dataset("d_pi", data=np.stack([np.stack([d["d_pi"][K][hh] for hh in horizons], 1) for K in ks], 1)
                             .astype(np.float32))
            h.create_dataset("first_act", data=np.stack([d["first_act"][K] for K in ks], 1).astype(np.float32))
            h.create_dataset("ens_act", data=np.stack([d["ens_act"][K] for K in ks], 1).astype(np.float32))
            h.create_dataset("act_rec", data=d["act_rec"].astype(np.float32))
            h.create_dataset("q", data=d["q"].astype(np.float32))
            h.attrs.update({"K": d["K"], "first": d["first"], "dt": d["dt"], "law_err": d["law_err"]})


if __name__ == "__main__":
    sys.exit(main())