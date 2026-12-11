#!/usr/bin/env python3
"""Offline checks of tunable_comp_real/law_slope.py (the Sobolev term's target), against the
controller's own code: the steady slope must equal what FingertipAdmittance (static law = the
dynamic law's steady state) does when one fingertip's force rises by a little.

    python scripts/real/test_law_slope.py          # teleop or lerobot env, his package on PYTHONPATH
"""

from __future__ import annotations

import sys

import numpy as np

from tunable_comp_real.admittance import AdmittanceParams, FingertipAdmittance
from tunable_comp_real.hand_model import FINGERS, HandModel
from tunable_comp_real.law_slope import episode_slopes, fingertip_slopes, steady_slopes

results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    results.append((bool(ok), msg))


def main() -> int:
    model = HandModel()
    rng = np.random.default_rng(0)
    lo, hi = model.command_lower, model.upper
    # a grasp-like pose: bend joints of fingers 2-5 at 0.3-0.8 rad, thumb in its grasp pose
    q = np.clip(lo + 0.35 * (hi - lo) + rng.uniform(-0.1, 0.1, 20), lo + 0.05, hi - 0.05)
    q_ref = q + 0.05                                   # reference reaches 0.05 rad into the object
    F = np.array([0.8, 1.5, 0.9, 0.4, 0.0])
    worst_rel, worst_tip = 0.0, 0.0
    for K in (100.0, 175.0, 300.0):
        p = AdmittanceParams(law="static")
        law = FingertipAdmittance(model, p)
        law.set_stiffness(K)
        q_cmd = law.step(q_ref, q, F)
        e = law.offset.copy()
        s = steady_slopes(model, q, q_cmd, e, K, p, lo, hi)
        for i, f in enumerate(FINGERS):
            d = 1e-4
            Fd = F.copy()
            Fd[i] += d
            law.reset()
            num = (law.step(q_ref, q, Fd) - q_cmd) / d     # the controller's own response [rad/N]
            sl = model.finger_slice(f)
            worst_rel = max(worst_rel, float(np.abs(num[sl] - s[sl]).max() / np.abs(s[sl]).max()))
            others = np.delete(num, np.arange(20)[sl])
            check(np.abs(others).max() < 1e-12, f"K={K:g} {f}: other fingers' commands unchanged by its force")
        tip = fingertip_slopes(model, q[None], s[None], p.contact_point)[0] * K   # -1 x the share DLS delivers
        worst_tip = max(worst_tip, float(np.abs(tip + 1.0).max()))
    check(worst_rel < 1e-6, f"slope = the controller's finite-difference response (worst relative error {worst_rel:.1e})")
    check(worst_tip < 0.05, f"fingertip slope n^T J s = -1/K within {worst_tip * 100:.1f} % (DLS delivers 95-100 %)")

    # blocked joints: a command at its lower limit cannot yield further down
    p = AdmittanceParams(law="static")
    s_free = steady_slopes(model, q, q_ref, np.zeros((5, 3)), 100.0, p, lo, hi)
    j = int(np.argmin(s_free))                         # the most negative slope (pushed towards its lower limit)
    q_cmd = q_ref.copy()
    q_cmd[j] = lo[j]
    s_blk = steady_slopes(model, q, q_cmd, np.zeros((5, 3)), 100.0, p, lo, hi)
    check(s_blk[j] == 0.0 and np.allclose(np.delete(s_blk, j), np.delete(s_free, j)),
          f"a command at its limit in the yield direction gets slope 0 (joint {j}), the rest unchanged")
    q_cmd[j] = hi[j]
    s_up = steady_slopes(model, q, q_cmd, np.zeros((5, 3)), 100.0, p, lo, hi)
    check(s_up[j] == s_free[j], "a command at the opposite limit keeps its slope (the yield moves it away)")

    # the clamp and K = inf
    e = np.zeros((5, 3))
    e[1] = [0.0, 0.0, p.max_offset]
    s_cl = steady_slopes(model, q, q_ref, e, 100.0, p, lo, hi)
    check(np.all(s_cl[model.finger_slice("index")] == 0) and np.any(s_cl[model.finger_slice("middle")] != 0),
          "an offset at the 30 mm clamp: that finger's slope 0, the others unchanged")
    check(np.all(steady_slopes(model, q, q_ref, np.zeros((5, 3)), np.inf, p, lo, hi) == 0), "K = inf: all slopes 0")

    # episode helper: shapes and dtype
    T = 7
    ep = episode_slopes(model, np.repeat(q[None], T, 0), np.repeat(q_ref[None], T, 0), np.zeros((T, 5, 3)),
                        300.0, p, lo, hi)
    check(ep.shape == (T, 20) and ep.dtype == np.float32 and np.allclose(ep[0], ep[-1]),
          "episode_slopes: (T, 20) float32, one row per sample")

    print("law_slope.py (the Sobolev term's target) against the controller's code:")
    for ok, msg in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    failures = sum(not ok for ok, _ in results)
    print(f"\n{'all checks passed' if failures == 0 else f'{failures} check(s) FAILED'}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())