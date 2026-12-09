#!/usr/bin/env python
"""Drop the first frame of every demo in a dataset.

    python scripts/data/drop_first_frame.py data/s0g0.hdf5 --dry-run
    python scripts/data/drop_first_frame.py data/s0g0.hdf5

Repairs datasets whose first frame paired a pre-home arm configuration with a
post-home action, which reads as a large fictitious jump at the start of the
episode. Applied uniformly rather than conditionally: every demo loses its first
40 ms, which is simpler than a heuristic and costs nothing.

Writes alongside the original and replaces it only on success.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path,
                        help="dataset to edit, in place")
    parser.add_argument("--dry-run", action="store_true", help="report, change nothing")
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"\033[31mNo dataset at {args.dataset}\033[0m")
        return 1

    tmp = args.dataset.with_suffix(".trimmed.hdf5")
    total_frames = 0
    with h5py.File(args.dataset, "r") as src:
        names = sorted(src["data"], key=lambda k: int(k.split("_")[1]))
        print(f"\n\033[1m{args.dataset}\033[0m  {len(names)} demos")

        suspect = 0
        for name in names:
            demo = src["data"][name]
            ts = np.asarray(demo["extra"]["timestamp"]).ravel()
            gap = float(ts[1] - ts[0]) if len(ts) > 1 else 0.0
            if gap > 0.1:
                suspect += 1
                print(f"  {name:9s} first gap {gap:5.2f}s  \033[33m<- affected\033[0m")
        print(f"  {suspect}/{len(names)} demos have a stalled first frame")

        if args.dry_run:
            print("\nDry run; nothing written.")
            return 0

        with h5py.File(tmp, "w") as out:
            group = out.create_group("data")
            group.attrs.update(src["data"].attrs)
            for i, name in enumerate(names):
                demo = src["data"][name]
                new = group.create_group(f"demo_{i}")
                new.attrs.update(demo.attrs)
                new.create_dataset("actions", data=np.asarray(demo["actions"])[1:])
                for sub in ("obs", "extra"):
                    g = new.create_group(sub)
                    for key in demo[sub]:
                        g.create_dataset(key, data=np.asarray(demo[sub][key])[1:])
                n = len(np.asarray(demo["actions"])) - 1
                new.attrs["num_samples"] = n
                total_frames += n
            group.attrs["total"] = total_frames

    shutil.move(str(tmp), str(args.dataset))
    print(f"\nTrimmed. {len(names)} demos, {total_frames} frames.")
    print(f"Next: python scripts/data/inspect_dataset.py --dataset {args.dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
