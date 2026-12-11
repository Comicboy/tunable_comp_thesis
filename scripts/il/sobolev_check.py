#!/usr/bin/env python3
"""Checks of the Sobolev term (act_ktoken plugin, 2026-12-10; notes_real_setup.md 10.12) on a trained
checkpoint and a dataset converted with --law-slope, and the anchor lambda_0 for the lambda scan.

    PYTHONPATH="$PWD/scripts/il/lerobot_plugins" python scripts/il/sobolev_check.py \
        --policy logs/real/train/k2_tcp_s1000/checkpoints/last/pretrained_model \
        --root logs/real/datasets/k2_tcp_law --repo-id local/k2_tcp_law

lerobot env, GPU. What it does, on --batches random training batches (as lerobot-train draws them):

1. Derivative code: the forward-mode derivative (sobolev_method "jvp") against a central finite
   difference, on a float64 copy of the network in eval mode (deterministic, no rounding noise);
   the float32 derivative against the float64 one; and that it runs in training mode (dropout).
2. Gradient code: the Sobolev loss's gradient with respect to the weights of the state token's
   projection (where the force enters, so the derivative depends on them) against a finite difference
   along a random direction, on the float64 copy, for each method; and that the float32 loss
   reaches the weights in training mode (gradient norm > 0).
3. The anchor: L_data = the L1 loss as lerobot-train logs it (training mode: dropout, VAE latent),
   L_sob = the Sobolev loss of this (lambda = 0) policy, lambda_0 = L_data / L_sob: at lambda_0 the
   policy's wrong slope costs as much as its whole fit error (decided 2026-12-10). The scan then
   uses lambda_0 x (0.1, 0.3, 1, 3, 10).
4. What the policy does now: per finger its slope gain against the law (least-squares ratio of its
   own-joint derivative to the target; 1 = the law, 0 = ignores the force) and the cross-talk, i.e.
   how much the arm and the other fingers' commands move per newton on that finger (rad/N, median
   of the largest joint), which the own-finger term leaves free (decided 2026-12-10).
5. Cost: time of a training step's forward + backward with and without the term.

The checkpoint's own normaliser is used (its statistics must equal the dataset's for state and action:
the same demos; checked).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "lerobot_plugins"))

FINGERS = ("thumb", "index", "middle", "ring", "little")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="checkpoint folder (…/checkpoints/<step>/pretrained_model)")
    ap.add_argument("--root", required=True, type=Path, help="dataset converted with --law-slope")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--batches", type=int, default=50, help="random training batches for the averages")
    ap.add_argument("--batch-size", type=int, default=8, help="as in training")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies import get_policy_class, make_pre_post_processors
    import act_ktoken  # noqa: F401  registers the plugin's policy type

    torch.manual_seed(args.seed)
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.pretrained_path, cfg.device = args.policy, args.device
    if cfg.type != "act_ktoken":
        raise SystemExit(f"{cfg.type} checkpoint: the Sobolev term lives in the act_ktoken plugin")
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
    pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=args.policy,
                                      preprocessor_overrides={"device_processor": {"device": args.device}})
    ds_meta = LeRobotDataset(args.repo_id, root=args.root).meta
    key = policy.config.sobolev_slope_key
    if key not in ds_meta.features:
        raise SystemExit(f"{args.root} has no {key}: convert with --law-slope")
    ds = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=resolve_delta_timestamps(cfg, ds_meta))

    # the checkpoint's normaliser must be the dataset's (same demos, same state/action columns)
    norm = next(s for s in pre.steps if hasattr(s, "_tensor_stats"))
    for k in ("observation.state", "action"):
        mine = np.asarray(ds_meta.stats[k]["std"], float).reshape(-1)
        theirs = norm._tensor_stats[k]["std"].detach().cpu().numpy().reshape(-1)
        if mine.shape != theirs.shape or not np.allclose(mine, theirs, rtol=1e-4, atol=1e-7):
            raise SystemExit(f"{k}: the dataset's statistics differ from the checkpoint's normaliser "
                             "(not the same demos?)")
    policy.set_sobolev_stats(ds_meta.stats)
    sig_f = policy.sobolev_sigma_force.cpu().numpy()
    sig_a = policy.sobolev_sigma_action.cpu().numpy()
    fingers = list(policy.config.sobolev_fingers)
    off = policy.config.sobolev_action_offset
    print(f"[sobolev] {args.policy}\n[sobolev] dataset {args.root}: {ds.num_episodes} episodes, {ds.num_frames} frames; "
          f"fingers {[FINGERS[f] for f in fingers]}, force sigma {np.round(sig_f, 3).tolist()} N")

    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         generator=torch.Generator().manual_seed(args.seed), drop_last=True)
    it = iter(loader)

    def next_batch():
        nonlocal it
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        return pre(b)

    # --- 1. derivative code (float64 copy, eval) ---------------------------------------------------------
    batch = next_batch()
    to64 = lambda b: {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
    p64 = copy.deepcopy(policy).double()
    p64.set_sobolev_stats(ds_meta.stats)
    p64.sobolev_sigma_force, p64.sobolev_sigma_action = p64.sobolev_sigma_force.double(), p64.sobolev_sigma_action.double()
    b64 = to64(batch)
    p64.config.sobolev_method = "jvp"
    p64.eval()
    with torch.no_grad():
        d64 = p64.force_derivatives(b64)
    worst = 0.0
    for f in fingers:
        h = 1e-5
        st = b64["observation.state"]
        sp, sm = st.clone(), st.clone()
        sp[:, p64.config.sobolev_force_indices[f]] += h
        sm[:, p64.config.sobolev_force_indices[f]] -= h
        with torch.no_grad():
            fd = (p64.deployed_actions(b64, sp) - p64.deployed_actions(b64, sm)) / (2 * h)
        worst = max(worst, float((d64[f] - fd).abs().max()) / (float(fd.abs().max()) + 1e-300))
    print(f"[check 1] forward-mode derivative vs central finite difference (float64, eval): worst {worst:.1e} "
          f"of the largest value -> {'PASS' if worst < 1e-4 else 'FAIL'}")
    policy.config.sobolev_method = "jvp"
    policy.eval()
    with torch.no_grad():
        d32 = policy.force_derivatives(batch)
    worst32 = max(float((d32[f].double() - d64[f]).abs().max()) / (float(d64[f].abs().max()) + 1e-300) for f in fingers)
    print(f"[check 1] float32 derivative vs float64: worst {worst32:.1e} of the largest value "
          f"-> {'PASS' if worst32 < 1e-2 else 'CHECK'}")
    policy.config.sobolev_method = "fd"                  # what training uses: one-sided, step sobolev_fd_step
    with torch.no_grad():
        dfd = policy.force_derivatives(batch)
    worst_fd = max(float((dfd[f].double() - d64[f]).abs().max()) / (float(d64[f].abs().max()) + 1e-300) for f in fingers)
    print(f"[check 1] training's finite difference (float32, step {policy.config.sobolev_fd_step:g}) vs the exact "
          f"derivative: worst {worst_fd:.1e} of the largest value -> {'PASS' if worst_fd < 5e-2 else 'CHECK'}")
    policy.config.sobolev_method = "jvp"
    policy.train()
    try:
        with torch.no_grad():
            policy.force_derivatives(batch)
        print("[check 1] forward-mode derivative in training mode (dropout): runs -> PASS")
    except Exception as exc:          # noqa: BLE001
        print(f"[check 1] forward-mode derivative in training mode FAILS: {type(exc).__name__}: {exc}\n"
              "          -> train with --policy.sobolev_method=fd")

    # --- 2. gradient code (float64 copy, eval; then float32 in training mode) -----------------------------
    p0 = p64.model.encoder_robot_state_input_proj.weight          # the state token: the force enters here
    v = torch.randn_like(p0)
    for method in ("jvp", "fd"):
        p64.config.sobolev_method = method
        try:
            p64.zero_grad()
            loss = p64.sobolev_loss(b64)
            loss.backward()
            g = float((p0.grad * v).sum()) if p0.grad is not None else float("nan")
            eps = 1e-6
            with torch.no_grad():
                p0.add_(eps * v)
                lp = float(p64.sobolev_loss(b64))
                p0.sub_(2 * eps * v)
                lm = float(p64.sobolev_loss(b64))
                p0.add_(eps * v)
            num = (lp - lm) / (2 * eps)
            rel = abs(g - num) / (abs(num) + 1e-300)
            print(f"[check 2] {method}: gradient along a random direction of the state projection {g:.6e}, "
                  f"finite difference {num:.6e}, relative difference {rel:.1e} -> {'PASS' if rel < 1e-3 and g != 0 else 'FAIL'}")
        except Exception as exc:      # noqa: BLE001
            print(f"[check 2] {method}: backward FAILS: {type(exc).__name__}: {exc}")
    del p64
    policy.train()
    policy.config.sobolev_method = "fd"
    policy.zero_grad()
    policy.sobolev_loss(batch).backward()
    gn = float(torch.sqrt(sum((q.grad.double() ** 2).sum() for q in policy.parameters() if q.grad is not None)))
    print(f"[check 2] float32, training mode: the Sobolev loss's gradient reaches the weights, norm {gn:.3e} "
          f"-> {'PASS' if gn > 0 and np.isfinite(gn) else 'FAIL'}")
    policy.zero_grad()

    # --- 3. + 4. anchor, slope gains, cross-talk --------------------------------------------------------
    l1s, sobs, num_d, den_d = [], [], {f: 0.0 for f in fingers}, {f: 0.0 for f in fingers}
    cross_arm, cross_oth = {f: [] for f in fingers}, {f: [] for f in fingers}
    for _ in range(args.batches):
        b = next_batch()
        policy.train()                                   # the L1 as lerobot-train logs it
        with torch.no_grad():
            _, ld = policy.forward(b)
        l1s.append(ld["l1_loss"])
        with torch.no_grad():
            d = policy.force_derivatives(b)              # training mode, as the term will be trained
            sobs.append(float(policy.sobolev_loss(b, d)))
            T = policy.sobolev_targets(b)
        valid = (~b["action_is_pad"]).float().unsqueeze(-1)
        for f in fingers:
            cols = slice(off + 4 * f, off + 4 * f + 4)
            own = d[f][:, :, cols]
            num_d[f] += float((own * T[f][:, None, :] * valid).sum())
            den_d[f] += float((T[f][:, None, :] ** 2 * valid).sum())
            # physical units: d a_j / d F_f [rad/N] = d a_hat / d F_hat * sigma_a_j / sigma_F_f
            phys = (d[f][:, 0, :].cpu().numpy() * sig_a[None, :] / sig_f[f])          # first chunk element
            cross_arm[f].append(np.abs(phys[:, :off]).max(axis=1))
            others = np.ones(phys.shape[1], bool)
            others[:off] = False
            others[cols] = False
            cross_oth[f].append(np.abs(phys[:, others]).max(axis=1))
    L_data, L_sob = float(np.mean(l1s)), float(np.mean(sobs))
    lam0 = L_data / L_sob
    print(f"\n[anchor] L_data (L1, training mode) {L_data:.4f}, L_sob (this policy) {L_sob:.4f} "
          f"-> lambda_0 = {lam0:.3g}")
    print(f"[anchor] scan: " + ", ".join(f"{lam0 * k:.3g}" for k in (0.1, 0.3, 1, 3, 10)))
    print("\n[policy] slope gain per finger (own joints, whole chunk; 1 = the law, 0 = ignores the force) and cross-talk "
          "at the first chunk element (rad/N, median of the largest joint):")
    for f in fingers:
        gain = num_d[f] / den_d[f] if den_d[f] > 0 else float("nan")
        print(f"   {FINGERS[f]:7s} gain {gain:6.3f}   arm {np.median(np.concatenate(cross_arm[f])):.4f}   "
              f"other fingers {np.median(np.concatenate(cross_oth[f])):.4f}")

    # --- 5. cost --------------------------------------------------------------------------------------
    policy.train()
    times = {}
    policy.config.sobolev_method = "fd"
    for w in (0.0, 1.0):
        policy.config.sobolev_weight = w
        b = next_batch()
        for i in range(6):
            if i == 1:
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                t0 = time.perf_counter()
            loss, _ = policy.forward(b)
            loss.backward()
            policy.zero_grad()
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        times[w] = (time.perf_counter() - t0) / 5
    print(f"\n[cost] forward + backward per step: {times[0.0] * 1000:.1f} ms without, {times[1.0] * 1000:.1f} ms with the "
          f"term, method fd ({times[1.0] / times[0.0]:.1f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())