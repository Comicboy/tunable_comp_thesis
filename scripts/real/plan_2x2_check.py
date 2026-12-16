"""Network or closed loop? The policy's plan at rollout states, with the K input swapped (2 x 2).

2026-12-14 (notes_real_setup.md 10.17). In the rollouts of k2_tcp_kh_sobtr0.457_s1000 the index closes gradually
at K = 100 (~3 s, like the demos) and quickly at K = 300 (~1.8 s, unlike the demos), and at K = 100 the index
command opens at the top of the lift while the force falls. The two K's episodes differ only in the K input, but
by the time of the closing their states differ too. This script separates the two: it takes states from the
K = 100 and the K = 300 episodes of a rollout folder and asks the network for its plan (the whole chunk) with
K input 100 and 300 - four cells:

                          K input 100      K input 300
    state from K = 100        A                B
    state from K = 300        C                D

    effect of the K input   = mean(A - B, C - D)   (the network's own K dependence at these states)
    effect of the state     = mean(A - C, B - D)   (what the closed loop made different)

Moments: before the contact (4, 3, 2, 1 s before the index's first contact > 0.3 N) and at the top of the lift
(0, 0.5, 1 s after the TCP first reaches 145 mm above its lowest point). Quantity: the index flexion command
(j1 + j3 + j4) in the plan at 0, 0.5, 1, 1.5, 2 s ahead, relative to the measured index flexion at that state
(so \"+0.5\" = the plan closes the index 0.5 rad beyond where it is). Also: the plan's time to close by 0.5 rad,
and the largest arm difference between the K inputs (0 for k_hand_only networks). Prints only.

Self-contained (no tunable_comp_real import): runs in the lerobot env wherever the checkpoint and the rollout
folder are, e.g. on the robot PC:
    python scripts/real/plan_2x2_check.py \\
        --policy logs/real/train/k2_tcp_kh_sobtr0.457_s1000/checkpoints/100000/pretrained_model \\
        --rollout logs/real/rollouts/k2_tcp_kh_sobtr0.457_s1000_arm0.01_hand-0.2_2026-12-14_19-27-58
State-only policies (the rollouts store no images).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

STATE, ENV_STATE = "observation.state", "observation.environment_state"
TASK = "Lift the prism 15 cm and hold it"
RATE_HZ = 25.0
INDEX_F = 33                    # state: arm q 0..5, dq 6..11, hand q 12..31, forces 32..36 (index 33), log10 K 37
K_COL = 37
HAND_Q0, N_ARM = 12, 6
INDEX_FLEX = [4, 6, 7]          # hand joints index j1, j3, j4 (finger-major)
PLAN_S = (0.0, 0.5, 1.0, 1.5, 2.0)
BEFORE_S = (4.0, 3.0, 2.0, 1.0)
TOP_S = (0.0, 0.5, 1.0)
TOP_M, CONTACT_N, CLOSE_RAD = 0.145, 0.3, 0.5


class Policy:
    """A LeRobot checkpoint loaded as policy_server.py does; chunk() = the whole predicted chunk, no ensembling."""

    def __init__(self, path: str, device: str) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "il" / "lerobot_plugins"))
        import act_ktoken  # noqa: F401  registers the plugin's policy type

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path, cfg.device = path, device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}})
        self.device = torch.device(device)
        self.chunk_size = int(cfg.chunk_size)
        self.state_dim = int(cfg.input_features[STATE].shape[0])
        self.env_dim = int(cfg.input_features[ENV_STATE].shape[0]) if ENV_STATE in cfg.input_features else 0
        if any(k.startswith("observation.images.") for k in cfg.input_features):
            raise SystemExit("an image policy: the rollouts store no images, use a state-only policy")

    def chunks(self, states: np.ndarray, envs: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            batch = {STATE: torch.from_numpy(states.astype(np.float32)).to(self.device),
                     "task": [TASK] * len(states), "robot_type": "ur5_wuji"}
            if self.env_dim:
                batch[ENV_STATE] = torch.from_numpy(envs.astype(np.float32)).to(self.device)
            ch = self.policy.predict_action_chunk(self.pre(batch))
            b, h, n = ch.shape
            return self.post(ch.reshape(b * h, n)).detach().cpu().numpy().reshape(b, h, n).astype(float)


def moments(folder: Path) -> dict:
    """{K: [ {moment name: (state, env)} per episode ]} for the successful episodes of a rollout folder."""
    res = json.loads((folder / "results.json").read_text())
    out = {}
    for e in res["episodes"]:
        if e.get("outcome") != "success":
            continue
        z = np.load(folder / f"episode_{e['episode']}.npz")
        st, env = np.asarray(z["sample_state"], float), np.asarray(z["sample_env"], float)
        t = np.asarray(z["sample_t"], float) - float(z["sample_t"][0])
        touch = np.flatnonzero(st[:, INDEX_F] > CONTACT_N)
        if len(touch) == 0:
            continue
        c = touch[0]
        tz = env[:, 2]
        low = c + int(np.argmin(tz[c:]))
        reach = np.flatnonzero((np.arange(len(t)) > low) & (tz - tz[low] >= TOP_M))
        m = {}
        for s in BEFORE_S:
            i = np.searchsorted(t, t[c] - s)
            if 0 <= i < c:
                m[f"{s:g} s before contact"] = (st[i], env[i])
        if len(reach):
            for s in TOP_S:
                i = np.searchsorted(t, t[reach[0]] + s)
                if i < len(t):
                    m[f"top + {s:g} s"] = (st[i], env[i])
        out.setdefault(float(e["stiffness"]), []).append(m)
    return out


def plan_values(policy: Policy, items: list, K: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For states [(state, env)], with K input K: (index plan relative to the measured index at PLAN_S (n, 5),
    the plan's time to close by CLOSE_RAD (n,), the arm part of the plans (n, H, 6))."""
    st = np.stack([s for s, _ in items]).copy()
    st[:, K_COL] = np.log10(K)
    env = np.stack([e for _, e in items])[:, :policy.env_dim] if policy.env_dim else None
    ch = policy.chunks(st, env)
    flex = ch[:, :, N_ARM + np.array(INDEX_FLEX)].sum(axis=2)                       # (n, H)
    meas = st[:, HAND_Q0 + np.array(INDEX_FLEX)].sum(axis=1)                       # (n,)
    steps = [min(int(round(s * RATE_HZ)), policy.chunk_size - 1) for s in PLAN_S]
    rel = flex[:, steps] - meas[:, None]
    rise = flex - flex[:, :1]
    t_close = np.array([np.argmax(r > CLOSE_RAD) / RATE_HZ if (r > CLOSE_RAD).any() else np.nan for r in rise])
    return rel, t_close, ch[:, :, :N_ARM]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", required=True, help="checkpoint folder (state-only policy)")
    ap.add_argument("--rollout", required=True, type=Path, help="rollout folder with episodes at both K")
    ap.add_argument("--k", nargs=2, type=float, default=[100.0, 300.0])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    ka, kb = args.k
    policy = Policy(args.policy, args.device)
    if policy.state_dim != 38:
        raise SystemExit(f"state {policy.state_dim}: this check expects the 38-number state with log10 K last")
    eps = moments(args.rollout)
    if ka not in eps or kb not in eps:
        raise SystemExit(f"the folder needs successful episodes at K = {ka:g} and {kb:g} (has {sorted(eps)})")
    names = [f"{s:g} s before contact" for s in BEFORE_S] + [f"top + {s:g} s" for s in TOP_S]
    print(f"[2x2] {args.policy}\n[2x2] states from {args.rollout.name}: {len(eps[ka])} episodes at K = {ka:g}, "
          f"{len(eps[kb])} at K = {kb:g}")
    print(f"[2x2] index flexion (j1+j3+j4) in the plan relative to the measured index [rad], mean over episodes, at "
          f"plan steps {', '.join(f'{s:g}' for s in PLAN_S)} s; 'close' = the plan's time to close by {CLOSE_RAD} rad")
    arm_max = 0.0
    for name in names:
        cells = {}
        for src in (ka, kb):
            items = [m[name] for m in eps[src] if name in m]
            if not items:
                continue
            for kin in (ka, kb):
                rel, tc, arm = plan_values(policy, items, kin)
                cells[(src, kin)] = (rel.mean(axis=0), np.nanmean(tc), np.isfinite(tc).mean(), arm, len(items))
            arm_max = max(arm_max, float(np.abs(cells[(src, ka)][3] - cells[(src, kb)][3]).max()))
        if len(cells) < 4:
            print(f"\n  {name}: not available at both K")
            continue
        print(f"\n  {name}:")
        for src in (ka, kb):
            for kin in (ka, kb):
                rel, tc, share, _, n = cells[(src, kin)]
                close = f"{tc:.2f} s ({share * 100:.0f} % of plans)" if np.isfinite(tc) else "never"
                print(f"    state K = {src:<5g} input K = {kin:<5g} " + " ".join(f"{v:+.3f}" for v in rel)
                      + f"   close {close}   (n {n})")
        k_eff = 0.5 * ((cells[(ka, ka)][0] - cells[(ka, kb)][0]) + (cells[(kb, ka)][0] - cells[(kb, kb)][0]))
        s_eff = 0.5 * ((cells[(ka, ka)][0] - cells[(kb, ka)][0]) + (cells[(ka, kb)][0] - cells[(kb, kb)][0]))
        print(f"    effect of the K input ({ka:g} - {kb:g}):   " + " ".join(f"{v:+.3f}" for v in k_eff))
        print(f"    effect of the state ({ka:g} - {kb:g} episodes): " + " ".join(f"{v:+.3f}" for v in s_eff))
    print(f"\n[2x2] largest arm difference between the K inputs: {arm_max * 1000:.3f} mrad (0 for k_hand_only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())