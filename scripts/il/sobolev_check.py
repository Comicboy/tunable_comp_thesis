#!/usr/bin/env python3
"""Checks of the Sobolev term (act_ktoken plugin, 2026-12-10; notes_real_setup.md 10.12) on a trained
checkpoint and a dataset converted with --law-slope, and the anchor lambda_0 for the lambda scan.

    PYTHONPATH="$PWD/scripts/il/lerobot_plugins" python scripts/il/sobolev_check.py \
        --policy logs/real/train/k2_tcp_s1000/checkpoints/last/pretrained_model \
        --root logs/real/datasets/k2_tcp_law --repo-id local/k2_tcp_law

lerobot env, GPU. What it does, on --batches random training batches (as lerobot-train draws them):

1. Derivative code: the exact forward-mode derivative against a central finite difference, on a
   float64 copy in eval mode (deterministic); float32 against float64; training's finite difference
   (step sobolev_fd_step) against the exact derivative; and that replaying the random state gives
   identical dropout masks in training mode (the two passes of "fd_train" must differ only in the force).
2. Gradient code: the Sobolev loss's gradient with respect to the weights of the state token's
   projection (where the force enters) against a finite difference along a random direction, on the
   float64 copy, for "fd_train" (training path, fixed latent) and "fd" (deployed path); and that in
   float32 training mode, with the latent the L1 pass drew, the gradient reaches the weights.
   (2026-12-11: training uses "fd_train"; notes_real_setup.md 10.15.)
3. The fit of both paths ([fit]: L1 on training batches, training path vs deployed path; they must
   stay close, 2026-12-11) and the anchor: L_data = the L1 as lerobot-train logs it, L_sob = the
   Sobolev loss of this policy on the training path, lambda_0 = L_data / L_sob (meaningful for a
   lambda = 0 policy; the scan uses lambda_0 x (0.1, 0.3, 1, 3, 10)).
4. What the policy does: per finger its slope gain against the law (least-squares ratio of its
   own-joint derivative to the target; 1 = the law, 0 = ignores the force) on the deployed path (what
   the robot runs) and on the training path, and the deployed path's cross-talk (how much the arm and
   the other fingers move per newton on that finger, rad/N, median of the largest joint).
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
    weight_trained = policy.config.sobolev_weight
    policy.config.sobolev_weight = 0.0        # the checks call the term themselves; forward() only gives the L1
    sig_f = policy.sobolev_sigma_force.cpu().numpy()
    sig_a = policy.sobolev_sigma_action.cpu().numpy()
    fingers = list(policy.config.sobolev_fingers)
    off = policy.config.sobolev_action_offset
    print(f"[sobolev] {args.policy}\n[sobolev] dataset {args.root}: {ds.num_episodes} episodes, {ds.num_frames} frames; "
          f"fingers {[FINGERS[f] for f in fingers]}, force sigma {np.round(sig_f, 3).tolist()} N")

    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         generator=torch.Generator().manual_seed(args.seed), drop_last=True)
    it = iter(loader)

    def with_images(b):
        """The camera list the model itself reads (ACTPolicy.forward builds it; needed where the model is
        called directly; 2026-12-14, the first image policy checked)."""
        if not policy.config.image_features:
            return b
        b = dict(b)
        b["observation.images"] = [b[k] for k in policy.config.image_features]
        return b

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
    zero = torch.zeros(batch["observation.state"].shape[0], policy.config.latent_dim,
                       device=batch["observation.state"].device)
    with torch.no_grad():                                # training's method, here in eval mode with latent 0
        dfd = policy.force_derivatives(batch, latent=zero, method="fd_train")
    worst_fd = max(float((dfd[f].double() - d64[f]).abs().max()) / (float(d64[f].abs().max()) + 1e-300) for f in fingers)
    print(f"[check 1] training's finite difference (float32, step {policy.config.sobolev_fd_step:g}) vs the exact "
          f"derivative: worst {worst_fd:.1e} of the largest value -> {'PASS' if worst_fd < 5e-2 else 'CHECK'}")
    policy.train()                                       # dropout on: replaying the random state must repeat it
    z = torch.randn_like(zero)
    st = batch["observation.state"]
    cuda = st.device.type == "cuda"
    with torch.no_grad():
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state(st.device) if cuda else None)
        a1 = policy.actions_with_latent(batch, st, z)
        torch.set_rng_state(rng[0])
        if cuda:
            torch.cuda.set_rng_state(rng[1], st.device)
        a2 = policy.actions_with_latent(batch, st, z)
        a3 = policy.actions_with_latent(batch, st, z)    # no replay: other masks
    same, other = float((a1 - a2).abs().max()), float((a1 - a3).abs().max())
    print(f"[check 1] training mode, replayed random state: max difference {same:.1e} (without replay {other:.1e}) "
          f"-> {'PASS' if same == 0.0 and other > 0 else 'FAIL'}")

    # --- 2. gradient code (float64 copy, eval; then float32 in training mode) -----------------------------
    # The proof of the gradient code needs a smooth function: the network is piecewise linear (ReLU) and
    # the loss an absolute value, and a finite difference that crosses a kink disagrees with the gradient by
    # design (a few 1e-4 of |grad||v| seen on 2026-12-11, also for the plain-autograd "fd" method). So:
    # (a) the code test: a copy of the float64 network with ReLU replaced by GELU (smooth), and a smooth
    #     stand-in for the loss, sum(R * dA/dF) with a fixed random R; it runs through exactly the same code
    #     (finite difference in the force, fixed latent, stacked batch, backward pass), so gradient and finite
    #     difference must agree to ~1e-7 of |grad||v|;
    # (b) for information, the real network and the real Sobolev loss (kinks: a few 1e-4 expected).
    # Errors relative to |grad||v| (the largest possible directional derivative), median over 5 random
    # directions of the state projection's weights (where the force enters).
    smooth_net = copy.deepcopy(p64)
    n_act = 0
    for mod in smooth_net.modules():
        if hasattr(mod, "activation") and callable(mod.activation):
            mod.activation = torch.nn.functional.gelu
            n_act += 1
    zfix = torch.randn(b64["observation.state"].shape[0], p64.config.latent_dim, dtype=torch.float64,
                       device=b64["observation.state"].device)
    gen = torch.Generator(device=b64["observation.state"].device).manual_seed(1)

    def grad_vs_fd(net, fn):
        w = net.model.encoder_robot_state_input_proj.weight
        net.zero_grad()
        fn().backward()
        grad = w.grad.detach().clone()
        errs = []
        for _ in range(5):
            v = torch.randn_like(w)
            g = float((grad * v).sum())
            eps = 1e-6
            with torch.no_grad():
                w.add_(eps * v)
                lp = float(fn())
                w.sub_(2 * eps * v)
                lm = float(fn())
                w.add_(eps * v)
            errs.append(abs(g - (lp - lm) / (2 * eps)) / (float(grad.norm()) * float(v.norm()) + 1e-300))
        return float(np.median(errs))

    for method in ("fd_train", "fd"):
        R = {}

        def stand_in(net=smooth_net, method=method, R=R):
            d = net.force_derivatives(b64, latent=zfix, method=method)
            for f in d:
                if f not in R:
                    R[f] = torch.randn(d[f].shape, generator=gen, dtype=d[f].dtype, device=d[f].device)
            return sum((R[f] * d[f]).sum() for f in d)

        try:
            e = grad_vs_fd(smooth_net, stand_in)
            print(f"[check 2] {method}, code test (smooth copy, {n_act} activations ReLU->GELU, smooth stand-in): "
                  f"median error {e:.1e} of |grad||v| -> {'PASS' if e < 1e-6 else 'FAIL'}")
        except Exception as exc:  # noqa: BLE001
            print(f"[check 2] {method}, code test: backward FAILS: {type(exc).__name__}: {exc}")
        try:
            e = grad_vs_fd(p64, lambda: p64.sobolev_loss(b64, latent=zfix, method=method))
            print(f"[check 2] {method}, real network and Sobolev loss: median error {e:.1e} of |grad||v| (kinks: info)")
        except Exception as exc:  # noqa: BLE001
            print(f"[check 2] {method}, real network: backward FAILS: {type(exc).__name__}: {exc}")
    del smooth_net
    del p64
    policy.train()
    policy.zero_grad()
    policy.model(with_images(batch))                     # an L1 pass: draws the latent from the VAE encoder
    policy.sobolev_loss(batch, latent=policy.model.last_latent, method="fd_train").backward()
    gn = float(torch.sqrt(sum((q.grad.double() ** 2).sum() for q in policy.parameters() if q.grad is not None)))
    print(f"[check 2] float32, training mode: the Sobolev loss's gradient reaches the weights, norm {gn:.3e} "
          f"-> {'PASS' if gn > 0 and np.isfinite(gn) else 'FAIL'}")
    policy.zero_grad()

    # --- 3. + 4. anchor, slope gains, cross-talk --------------------------------------------------------
    l1s, sobs = [], []
    num_d, den_d = {f: 0.0 for f in fingers}, {f: 0.0 for f in fingers}          # deployed path
    num_t, den_t = {f: 0.0 for f in fingers}, {f: 0.0 for f in fingers}          # training path
    l1_parts, dep_parts = [], []             # (all, arm, hand): training path / deployed path
    cross_arm, cross_oth = {f: [] for f in fingers}, {f: [] for f in fingers}
    for _ in range(args.batches):
        b = next_batch()
        policy.train()                                   # the L1 as lerobot-train logs it
        with torch.no_grad():
            _, ld = policy.forward(b)
        z = policy.model.last_latent.clone()             # the latent this L1 pass drew
        l1s.append(ld["l1_loss"])
        l1_parts.append((ld["l1_loss"], ld.get("l1_arm", np.nan), ld.get("l1_hand", np.nan)))
        policy.eval()                                    # the deployed path: eval mode, latent 0 (as the robot)
        with torch.no_grad():
            err = (policy.deployed_actions(b, b["observation.state"]) - b["action"]).abs()
        valid1 = (~b["action_is_pad"]).float().unsqueeze(-1)
        part = lambda e: float((e * valid1).sum() / (valid1.sum() * e.shape[-1]))
        dep_parts.append((part(err), part(err[..., :off]), part(err[..., off:])))
        with torch.no_grad():
            d = policy.force_derivatives(b, method="fd")             # deployed path (eval, latent 0)
        policy.train()
        with torch.no_grad():
            dt_ = policy.force_derivatives(b, latent=z, method="fd_train")   # training path, as trained
            sobs.append(float(policy.sobolev_loss(b, dt_)))
            T = policy.sobolev_targets(b)
        valid = (~b["action_is_pad"]).float().unsqueeze(-1)
        for f in fingers:
            cols = slice(off + 4 * f, off + 4 * f + 4)
            num_d[f] += float((d[f][:, :, cols] * T[f][:, None, :] * valid).sum())
            den_d[f] += float((T[f][:, None, :] ** 2 * valid).sum())
            num_t[f] += float((dt_[f][:, :, cols] * T[f][:, None, :] * valid).sum())
            den_t[f] += float((T[f][:, None, :] ** 2 * valid).sum())
            # physical units: d a_j / d F_f [rad/N] = d a_hat / d F_hat * sigma_a_j / sigma_F_f
            phys = (d[f][:, 0, :].cpu().numpy() * sig_a[None, :] / sig_f[f])          # first chunk element
            cross_arm[f].append(np.abs(phys[:, :off]).max(axis=1))
            others = np.ones(phys.shape[1], bool)
            others[:off] = False
            others[cols] = False
            cross_oth[f].append(np.abs(phys[:, others]).max(axis=1))
    L_data, L_sob = float(np.mean(l1s)), float(np.mean(sobs))
    tr, dp = np.nanmean(np.array(l1_parts), axis=0), np.nanmean(np.array(dep_parts), axis=0)
    print(f"\n[fit] L1 on training batches, all / arm / hand: training path (dropout, VAE latent) "
          f"{tr[0]:.4f} / {tr[1]:.4f} / {tr[2]:.4f}; deployed path (eval, latent 0, as on the robot) "
          f"{dp[0]:.4f} / {dp[1]:.4f} / {dp[2]:.4f}")
    lam0 = L_data / L_sob
    print(f"\n[anchor] L_data (L1, training mode) {L_data:.4f}, L_sob (this policy) {L_sob:.4f} "
          f"-> lambda_0 = {lam0:.3g}")
    print(f"[anchor] scan: " + ", ".join(f"{lam0 * k:.3g}" for k in (0.1, 0.3, 1, 3, 10)))
    print("\n[policy] slope gain per finger (own joints, whole chunk; 1 = the law, 0 = ignores the force), deployed / "
          "training path, and the deployed path's cross-talk at the first chunk element (rad/N, median of the largest joint):")
    for f in fingers:
        gain = num_d[f] / den_d[f] if den_d[f] > 0 else float("nan")
        gain_t = num_t[f] / den_t[f] if den_t[f] > 0 else float("nan")
        print(f"   {FINGERS[f]:7s} gain {gain:6.3f} / {gain_t:6.3f}   arm {np.median(np.concatenate(cross_arm[f])):.4f}   "
              f"other fingers {np.median(np.concatenate(cross_oth[f])):.4f}")

    # --- 5. cost --------------------------------------------------------------------------------------
    policy.train()
    times = {}
    policy.config.sobolev_method = "fd_train"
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
          f"term, method fd_train ({times[1.0] / times[0.0]:.1f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())