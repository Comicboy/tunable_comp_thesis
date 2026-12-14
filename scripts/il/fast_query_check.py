#!/usr/bin/env python3
"""Check of act_ktoken's fast_query on a real image dataset: identical training items, and how much faster.

    PYTHONPATH="$PWD/scripts/il/lerobot_plugins" python scripts/il/fast_query_check.py \
        --root logs/real/datasets/k2_wrist --repo-id local/k2_wrist

lerobot env, no GPU needed. Added 2026-12-13 (notes_real_setup.md 10.17; why: fast_query.py).

The dataset is opened twice with the training's delta timestamps (the 50-step action chunk at the
dataset's fps): once as lerobot-train gets it with the plugin imported (the reader answers the chunk
query with fast_query), once with the fast query removed from its reader (LeRobot's original code).
  1. --items random items from both: every key must be identical (tensors exactly equal, strings equal);
  2. time per item of each (single process, as one DataLoader worker sees it), and the speed-up.
PASS / FAIL on 1; 2 is information (expected: the original ~50 image decodes per item, the fast one 1).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--chunk", type=int, default=50, help="action chunk length (as in training)")
    ap.add_argument("--items", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    import act_ktoken  # noqa: F401  applies fast_query (as lerobot-train's plugin import does)
    from act_ktoken import fast_query
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if not fast_query._APPLIED:
        print("fast_query is not applied (ACT_KTOKEN_NO_FAST_QUERY set, or not LeRobot 0.6.1)")
        return 1
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    delta = {"action": [i / meta.fps for i in range(args.chunk)]}
    fast = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta)
    slow = LeRobotDataset(args.repo_id, root=args.root, delta_timestamps=delta)
    reader = slow._ensure_reader()
    if "_query_hf_dataset" not in reader.__dict__:
        print("the reader has no fast query attribute: the patch did not reach it")
        return 1
    del reader.__dict__["_query_hf_dataset"]               # back to LeRobot's own method
    if not isinstance(fast._ensure_reader().__dict__.get("_query_hf_dataset"), fast_query.FastQuery):
        print("the training dataset's reader does not use the fast query")
        return 1
    cams = [k for k in meta.camera_keys]
    print(f"{args.repo_id}: {fast.num_frames} frames, {fast.num_episodes} episodes, fps {meta.fps}, cameras {cams or 'none'}, "
          f"action chunk {args.chunk}")

    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(fast), args.items).tolist()
    worst, keys_bad = 0.0, []
    t_fast = t_slow = 0.0
    for i in idx:
        t = time.perf_counter()
        a = fast[i]
        t_fast += time.perf_counter() - t
        t = time.perf_counter()
        b = slow[i]
        t_slow += time.perf_counter() - t
        if set(a) != set(b):
            keys_bad.append(f"item {i}: keys differ")
            continue
        for k in a:
            x, y = a[k], b[k]
            if isinstance(x, torch.Tensor):
                if x.shape != y.shape or not torch.equal(x, y):
                    keys_bad.append(f"item {i}: {k}")
                    worst = max(worst, float((x.float() - y.float()).abs().max()) if x.shape == y.shape else float("inf"))
            elif x != y:
                keys_bad.append(f"item {i}: {k}")
    ok = not keys_bad
    print(f"  [{'PASS' if ok else 'FAIL'}] 1. {args.items} random items identical in every key"
          + ("" if ok else f" -- {len(keys_bad)} differences, e.g. {keys_bad[:3]}, largest {worst:.3g}"))
    print(f"  2. time per item: original {1e3 * t_slow / len(idx):.1f} ms, fast {1e3 * t_fast / len(idx):.1f} ms "
          f"({t_slow / max(t_fast, 1e-9):.1f}x faster)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())