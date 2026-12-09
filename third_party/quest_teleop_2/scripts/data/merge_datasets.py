#!/usr/bin/env python
"""Merge per-variant demo files into one dataset for training.

    python scripts/data/merge_datasets.py --out data/demos.hdf5 data/s*g*.hdf5
    python scripts/data/merge_datasets.py --out data/demos.hdf5 data/*.hdf5 --offline-rl
    python scripts/data/merge_datasets.py --only-success --out data/successes.hdf5 data/practice_*.hdf5

Recording one file per variant lets a bad batch be discarded wholesale, but
training opens a single file.

Refuses to merge files whose schema disagrees. Two datasets recorded either side
of an action-width change look identical at the group level and would train
fine, then fail on the robot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quest_teleop2.data.schema import ACTION_DIM  # noqa: E402


def _add_offline_rl(demo: h5py.Group, n: int) -> None:
    """Sparse terminal reward and a done flag on the last frame.

    Every demonstration here succeeded -- the poor ones were pruned during
    collection -- so `success` is uniformly true and the reward is simply 1.0 at
    the end. That makes the file loadable by offline-RL algorithms, but it does
    NOT give them anything to improve on: with no failures there is no advantage
    signal, and IQL will approximate behaviour cloning. Stated here because it is
    easy to mistake "loads fine" for "learns something BC would not".

    `next_obs` is not stored. Within an episode it is obs[t+1], and duplicating
    13k x 38 floats to say so is waste; the spec documents the derivation.
    """
    rewards = np.zeros(n, dtype=np.float32)
    dones = np.zeros(n, dtype=np.uint8)
    if n:
        rewards[-1] = 1.0
        dones[-1] = 1
    demo.create_dataset("rewards", data=rewards)
    demo.create_dataset("dones", data=dones)


def _untie_timestamps(demo: h5py.Group) -> int:
    """Put a repeated timestamp between its neighbours; how many were moved.

    A tick that reads a stale robot state repeats the previous stamp, and training refuses
    an episode whose times do not strictly increase.
    """
    if "extra" not in demo or "timestamp" not in demo["extra"]:
        return 0
    t = np.asarray(demo["extra"]["timestamp"], dtype=np.float64).reshape(-1)
    stuck = np.flatnonzero(np.diff(t) <= 0) + 1
    if not len(stuck):
        return 0
    good = np.setdiff1d(np.arange(len(t)), stuck)
    t[stuck] = np.interp(stuck, good, t[good])
    if np.any(np.diff(t) <= 0):
        t = t[0] + np.cumsum(np.r_[0.0, np.maximum(np.diff(t), 1e-3)])
    demo["extra"]["timestamp"][...] = t.reshape(demo["extra"]["timestamp"].shape)
    return len(stuck)


def _signature(f: h5py.File) -> tuple:
    """What must match across inputs: action width, obs layout, and camera set.

    Cameras belong here as much as the action width does. Merging a two-camera
    file with a one-camera one would produce a dataset whose demos disagree
    about what an observation contains -- and unlike a width mismatch, the
    loader would only discover it on whichever demo came from the odd file.

    So does the hand side. Left and right Wuji Hands are mirror images with
    near-identical joint limits, so a mixed dataset is numerically valid and
    trains without complaint -- it just contains two mirrored versions of the
    task. Nothing downstream would catch that.

    Reads `.shape` rather than materialising each array: these files are ~300 MB
    apiece, and loading every observation to learn its width is minutes of I/O
    for a number the header already holds.
    """
    first = f["data"][sorted(f["data"], key=lambda k: int(k.split("_")[1]))[0]]
    # Datasets recorded before --left existed carry no hand_side; they are all
    # right-handed, so that is the right assumption for a missing key.
    hand = "right"
    raw = f["data"].attrs.get("env_args")
    if raw:
        try:
            hand = json.loads(raw).get("env_kwargs", {}).get("hand_side", "right")
        except (ValueError, TypeError):
            pass
    obs: dict[str, int] = {}
    cameras: tuple[str, ...] = ()
    for key in first["obs"]:
        node = first["obs"][key]
        if isinstance(node, h5py.Group):  # obs/images/<camera>, one vlen set each
            cameras = tuple(sorted(node))
            continue
        obs[key] = int(node.shape[1]) if node.ndim > 1 else 1
    return (int(first["actions"].shape[1]), tuple(sorted(obs.items())), cameras, hand)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="datasets to merge, in order")
    parser.add_argument("--out", type=Path, required=True, help="output dataset")
    parser.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    parser.add_argument("--only-success", action="store_true",
                        help="keep only attempts labelled a success: the file a fine-tuning "
                             "round imitates, from any number of practice files")
    parser.add_argument("--offline-rl", action="store_true",
                        help="add sparse rewards and dones, for IQL and other "
                             "offline-RL algorithms that need a return signal")
    args = parser.parse_args()

    missing = [p for p in args.inputs if not p.exists()]
    if missing:
        print(f"\033[31mNot found:\033[0m {', '.join(str(p) for p in missing)}")
        return 1
    if args.out.exists() and not args.force:
        print(f"\033[31m{args.out} exists.\033[0m Use --force to overwrite.")
        return 1
    if args.out in {p.resolve() for p in args.inputs} or args.out.resolve() in {
        p.resolve() for p in args.inputs
    }:
        print("\033[31mRefusing to write the output over one of the inputs.\033[0m")
        return 1

    signature = None
    total = 0  # demos
    total_frames = 0
    per_variant: dict[str, int] = {}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out, "w") as out:
        group = out.create_group("data")
        for path in args.inputs:
            with h5py.File(path, "r") as f:
                if "data" not in f or not len(f["data"]):
                    print(f"  \033[33mskip\033[0m {path.name}: no demos")
                    continue
                sig = _signature(f)
                if signature is None:
                    signature = sig
                    group.attrs.update(f["data"].attrs)  # env_args from the first file
                elif sig != signature:
                    print(f"\033[31mSchema mismatch in {path.name}.\033[0m")
                    if sig[0] != signature[0]:
                        print(f"  action width: expected {signature[0]}, got {sig[0]}")
                    if sig[2] != signature[2]:
                        print(f"  cameras: expected {list(signature[2]) or 'none'}, "
                              f"got {list(sig[2]) or 'none'}")
                    if sig[3] != signature[3]:
                        print(f"  hand side: expected {signature[3]}, got {sig[3]} -- "
                              "left and right are mirrored tasks, not more data")
                    if sig[1] != signature[1]:
                        print(f"  obs layout: expected {dict(signature[1])}, got {dict(sig[1])}")
                    print("  These were recorded under different schemas and must not be mixed.")
                    return 1

                names = sorted(f["data"], key=lambda k: int(k.split("_")[1]))
                if args.only_success:
                    names = [n for n in names if bool(f["data"][n].attrs.get("success", False))
                             and f["data"][n].attrs.get("outcome", "success") == "success"]
                for name in names:
                    f.copy(f["data"][name], group, name=f"demo_{total}")
                    copied = group[f"demo_{total}"]
                    copied.attrs["source_file"], copied.attrs["source_demo"] = path.name, name
                    moved = _untie_timestamps(copied)
                    if moved:
                        print(f"  {path.name} {name}: {moved} repeated timestamp(s) set "
                              "between their neighbours")
                    demo = f["data"][name]
                    if args.offline_rl:
                        _add_offline_rl(group[f"demo_{total}"],
                                        int(demo.attrs["num_samples"]))
                    label = (f"{demo.attrs.get('start_name', '?')}->"
                             f"{demo.attrs.get('goal_name', '?')}")
                    per_variant[label] = per_variant.get(label, 0) + 1
                    total_frames += int(demo.attrs["num_samples"])
                    total += 1
                print(f"  {path.name:28s} +{len(names):3d} demos")

        # `total` on /data is the FRAME count, not the demo count -- see
        # recorder.py, which accumulates len(actions). dataset_info() reads it
        # directly, so writing a demo count here silently reports 24 frames for
        # a 1000-frame dataset.
        group.attrs["total"] = total_frames

    if signature is not None and signature[0] != ACTION_DIM:
        print(f"\n\033[33mWarning:\033[0m merged action width {signature[0]} does not match "
              f"the current schema ({ACTION_DIM}). Training will reject this.")

    print(f"\n\033[1m{args.out}\033[0m  {total} demos, {total_frames} frames, "
          f"action width {signature[0] if signature else '?'}")
    for label in sorted(per_variant):
        n = per_variant[label]
        flag = "  \033[33m<- thin\033[0m" if n < 3 else ""
        print(f"  {label:12s} {'#' * n} {n}{flag}")
    if args.offline_rl:
        print("  rewards/dones added (sparse, terminal). All demos succeeded, so\n"
              "  offline RL has no failures to contrast against -- expect BC-like results.")
    print(f"\nNext: python scripts/data/inspect_dataset.py --dataset {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
