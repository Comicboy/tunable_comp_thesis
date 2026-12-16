#!/usr/bin/env python3
"""Checks of the K-invariance term (act_ktoken plugin, 2026-12-15; notes_real_setup.md 10.17) and its anchor
lambda_K0, on a k_hand_only checkpoint and a dataset converted with --precontact.

    PYTHONPATH="$PWD/scripts/il/lerobot_plugins" python scripts/il/invariance_check.py \\
        --policy logs/real/train/k2_tcp_kh_sobtr0.457_s1000/checkpoints/last/pretrained_model \\
        --root logs/real/datasets/k2_tcp_law_pc --repo-id local/k2_tcp_law_pc

lerobot env, GPU. What it checks (PASS / FAIL per line):

1. The mask column (whole dataset, no network): per episode, observation.precontact_steps counts down by
   one per sample to 0 and stays 0; every fingertip force is 0 while it is > 0 and some force is > 0
   where it reaches 0.
2. The mask in the batch: the values reach the loss unnormalised (whole numbers >= 0, as in the dataset),
   and the batch's mask = (k < steps) and not padded; the share of real chunk elements it covers.
3. The term (two passes on the training path with replayed dropout, 2026-12-15 second version):
   (a) eval: the reference pass (log10 K at the mean) gives exactly k_hand_only's K-free hand;
   (b) training mode: with K at the mean in the input the term is exactly 0 (both passes see the same
   dropout masks: no dropout floor; the first version had 72 %);
   (c) its gradient reaches the K token's projection (weight: the pass with K; bias: both) and the hand's
   output layer, not the arm's; (d) the term on a batch equals a direct computation.
4. The anchor, averaged over --batches batches: L1 (as lerobot-train logs it); the term on the training
   path with the real K (what training sees), with K at the mean (must be 0) and on the deployed path
   (eval, latent 0). lambda_K0 = L1 / term (meaningful for a lambda_K = 0 policy; the scan uses
   lambda_K0 x (0.1, 1, 10)).
5. Cost: a training step's forward + backward with and without the term.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "lerobot_plugins"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="k_hand_only checkpoint folder")
    ap.add_argument("--root", required=True, type=Path, help="dataset converted with --precontact")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--batches", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies import get_policy_class, make_pre_post_processors
    import act_ktoken  # noqa: F401  registers the plugin's policy type

    ok_all = True

    def verdict(ok: bool, text: str) -> None:
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")

    torch.manual_seed(args.seed)
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.pretrained_path, cfg.device = args.policy, args.device
    if cfg.type != "act_ktoken" or not getattr(cfg, "k_hand_only", False):
        raise SystemExit("needs an act_ktoken checkpoint trained with k_hand_only (the term's reference pass)")
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
    pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=args.policy,
                                      preprocessor_overrides={"device_processor": {"device": args.device}})
    key = policy.config.invariance_key
    meta = LeRobotDataset(args.repo_id, root=args.root).meta
    if key not in meta.features:
        raise SystemExit(f"{args.root} has no {key}: convert with --precontact")
    ds = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=resolve_delta_timestamps(cfg, meta))
    weight_trained = policy.config.invariance_weight
    sobolev_trained = policy.config.sobolev_weight
    policy.config.sobolev_weight = 0.0      # this check looks at the invariance term alone (the L1 is unaffected)
    print(f"[inv] {args.policy} (trained with invariance_weight {weight_trained:g}, sobolev_weight "
          f"{sobolev_trained:g}; switched off here)\n[inv] dataset {args.root}: {ds.num_episodes} episodes, {ds.num_frames} frames")

    # --- 1. the mask column ----------------------------------------------------------------------------------
    print("\n1. the mask column")
    cols = ds.hf_dataset.select_columns([key, "observation.state", "episode_index"])
    steps = np.asarray(cols[key], float).reshape(-1)
    state = np.asarray(cols["observation.state"], float)
    epi = np.asarray(cols["episode_index"]).reshape(-1)
    force_idx = list(policy.config.sobolev_force_indices)
    bad_count = bad_force = bad_touch = 0
    for e in np.unique(epi):
        s = steps[epi == e]
        f = state[epi == e][:, force_idx]
        c = int(s[0])
        expect = np.maximum(c - np.arange(len(s)), 0)
        bad_count += int(not np.array_equal(s, expect))
        bad_force += int((np.abs(f[:c]) > 0).any())
        bad_touch += int(c < len(s) and not (f[c] > 0).any())
    n_ep = len(np.unique(epi))
    verdict(bad_count == 0, f"counts down by one to 0 and stays 0 in every episode ({n_ep - bad_count}/{n_ep})")
    verdict(bad_force == 0, f"no fingertip force while > 0 ({n_ep - bad_force}/{n_ep})")
    verdict(bad_touch == 0, f"a force > 0 where it reaches 0 ({n_ep - bad_touch}/{n_ep})")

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

    # --- 2. the mask in the batch --------------------------------------------------------------------------------
    print("\n2. the mask in the batch")
    raw_ok, shares = True, []
    for _ in range(min(args.batches, 20)):
        b = next_batch()
        v = b[key].reshape(-1).double().cpu().numpy()
        raw_ok &= bool(np.all(v >= 0) and np.allclose(v, np.round(v)))
        m = policy.invariance_mask(b, b["action"].shape[1]).cpu().numpy()
        k = np.arange(m.shape[1])[None, :]
        expect = (k < v[:, None]) & ~b["action_is_pad"].cpu().numpy()
        raw_ok &= bool(np.array_equal(m, expect))
        shares.append(m.sum() / max((~b["action_is_pad"]).sum().item(), 1))
    verdict(raw_ok, "values unnormalised (whole numbers >= 0) and the mask = (k < steps) and not padded")
    print(f"        share of real chunk elements masked: {np.mean(shares) * 100:.1f} % (mean over batches)")

    # --- 3. the term ---------------------------------------------------------------------------------------------
    print("\n3. the term")
    policy.config.invariance_weight = 1.0
    n_arm = policy.config.k_free_action_dims
    k_idx = policy.model.stiffness_index

    def k_at_mean(batch):
        out = dict(batch)
        st = batch["observation.state"].clone()
        st[:, k_idx] = 0.0
        out["observation.state"] = st
        return out

    b = next_batch()
    with torch.no_grad():
        policy.train()
        policy.model(b)                                    # draws the latent as the L1 pass does
        latent = policy.model.last_latent.clone()
        policy.eval()
        free = policy.model.transformer(b, latent, k_free_copy=True)[b["observation.state"].shape[0]:, :, n_arm:]
        ref = policy.hand_with_latent(b, k_at_mean(b)["observation.state"], latent)
        rel = float((ref - free).abs().max() / free.abs().max().clamp_min(1e-12))
        verdict(rel < 1e-5, f"(a) eval: the reference pass equals k_hand_only's K-free hand (largest difference "
                            f"{rel:.1e} of the largest value)")
        policy.train()
        t0, _ = policy.invariance_loss(k_at_mean(b), latent)
        t1, _ = policy.invariance_loss(b, latent)
        verdict(float(t0) == 0.0, f"(b) training mode, K at the mean in the input: term {float(t0):.1e} (must be 0: "
                                  f"same dropout masks); with the real K {float(t1):.4f}")

    policy.train()
    policy.zero_grad(set_to_none=True)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    term, share = policy.invariance_loss(b, latent)
    term.backward()
    proj = policy.model.encoder_stiffness_input_proj
    gw = float(proj.weight.grad.abs().sum()) if proj.weight.grad is not None else 0.0
    gb = float(proj.bias.grad.abs().sum()) if proj.bias is not None and proj.bias.grad is not None else 0.0
    head = policy.model.action_head
    gh = head.weight.grad[n_arm:].abs().sum().item() if head.weight.grad is not None else 0.0
    ga = head.weight.grad[:n_arm].abs().sum().item() if head.weight.grad is not None else 0.0
    verdict(gw > 0 and gb > 0 and gh > 0 and ga == 0, f"(c) the gradient reaches the K token's projection (weight "
                                                       f"{gw:.2e}, bias {gb:.2e}) and the hand rows of the output "
                                                       f"layer ({gh:.2e}), not the arm rows ({ga:.1e})")
    policy.zero_grad(set_to_none=True)
    with torch.no_grad():
        torch.set_rng_state(cpu_rng)                       # the same draws as the term above
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        h1 = policy.hand_with_latent(b, b["observation.state"], latent)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        h0 = policy.hand_with_latent(b, k_at_mean(b)["observation.state"], latent)
        m = policy.invariance_mask(b, h1.shape[1]).to(h1.dtype)
        direct = float(((h1 - h0).abs().sum(-1) * m).sum() / (m.sum() * h1.shape[-1]))
    term = float(term.detach())
    verdict(abs(direct - term) <= 1e-5 * max(1.0, term), f"(d) the term {term:.5f} equals the direct computation {direct:.5f}")

    # --- 4. the anchor ---------------------------------------------------------------------------------------------
    print(f"\n4. the anchor ({args.batches} batches)")
    l1s, terms, floors, deployed, shares = [], [], [], [], []
    with torch.no_grad():
        for _ in range(args.batches):
            b = next_batch()
            policy.train()
            _, ld = policy.forward(b)
            l1s.append(ld["l1_loss"])
            terms.append(ld["invariance_loss"])
            shares.append(ld["precontact_share"])
            floors.append(float(policy.invariance_loss(k_at_mean(b), policy.model.last_latent)[0]))
            policy.eval()
            z = torch.zeros(b["observation.state"].shape[0], policy.config.latent_dim, device=b["observation.state"].device)
            deployed.append(float(policy.invariance_loss(b, z)[0]))
    L1, T, Fl, D = np.mean(l1s), np.mean(terms), np.mean(floors), np.mean(deployed)
    print(f"  L1 {L1:.4f}; invariance term on the training path {T:.4f} (K at the mean: {Fl:.1e}); on the deployed "
          f"path {D:.4f}; mask share {np.mean(shares) * 100:.1f} %")
    verdict(Fl == 0.0, "no dropout floor (the term with K at the mean is 0 on every batch)")
    if weight_trained == 0:
        print(f"  lambda_K0 = L1 / term = {L1 / max(T, 1e-12):.3g}  ->  scan "
              + ", ".join(f"{f:g} x = {f * L1 / max(T, 1e-12):.3g}" for f in (0.1, 1, 10)))
    else:
        print(f"  (trained with lambda_K = {weight_trained:g}: lambda_K0 only from a lambda_K = 0 policy)")

    # --- 5. cost ---------------------------------------------------------------------------------------------------
    print("\n5. cost")
    sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
    policy.train()
    b = next_batch()
    times = {}
    for w in (0.0, 1.0):
        policy.config.invariance_weight = w
        for k in range(6):
            if k == 1:
                sync()
                t0 = time.perf_counter()
            loss, _ = policy.forward(b)
            loss.backward()
            policy.zero_grad(set_to_none=True)
        sync()
        times[w] = (time.perf_counter() - t0) / 5
    policy.config.invariance_weight = weight_trained
    print(f"  forward + backward per step: without {times[0.0] * 1000:.1f} ms, with {times[1.0] * 1000:.1f} ms")

    print(f"\n[inv] {'ALL PASS' if ok_all else 'SOMETHING FAILED'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())