#!/usr/bin/env python
"""Remove specific demonstrations from a dataset, renumbering what remains.

    python scripts/data/drop_demos.py data/s0g0.hdf5 --demos 5 6 10 --dry-run
    python scripts/data/drop_demos.py data/s0g0.hdf5 --demos 5 6 10

For demonstrations that were fine mechanically but poor as demonstrations.

Renumbering is required, not tidiness: EpisodeRecorder picks the next index with
len(f["data"]), a count rather than max+1, so a file left with holes collides on
the next append. A timestamped backup is written before anything changes.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import h5py


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path,
                        help="dataset to edit, in place")
    parser.add_argument("--demos", type=int, nargs="+", required=True,
                        help="indices to remove, as currently numbered")
    parser.add_argument("--dry-run", action="store_true", help="report, change nothing")
    parser.add_argument("--no-backup", action="store_true",
                        help="skip the timestamped backup")
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"\033[31mNo dataset at {args.dataset}\033[0m")
        return 1

    drop = sorted(set(args.demos))
    with h5py.File(args.dataset, "r") as src:
        names = sorted(src["data"], key=lambda k: int(k.split("_")[1]))
        present = {int(n.split("_")[1]) for n in names}
        missing = [d for d in drop if d not in present]
        if missing:
            print(f"\033[31mNot in the dataset:\033[0m {missing}. "
                  f"Present: {sorted(present)}")
            return 1
        if len(drop) >= len(names):
            print("\033[31mRefusing to remove every demo.\033[0m")
            return 1

        print(f"\n\033[1m{args.dataset}\033[0m  {len(names)} demos")
        keep = []
        for name in names:
            idx = int(name.split("_")[1])
            demo = src["data"][name]
            n = int(demo.attrs["num_samples"])
            label = (f"{demo.attrs.get('start_name', '?')}->"
                     f"{demo.attrs.get('goal_name', '?')}")
            if idx in drop:
                print(f"  \033[31mdrop\033[0m  {name:9s} {label:10s} {n:4d} frames")
            else:
                print(f"  keep  {name:9s} {label:10s} {n:4d} frames  "
                      f"-> demo_{len(keep)}")
                keep.append(name)

        print(f"\n  {len(names)} -> {len(keep)} demos; next recording appends as "
              f"demo_{len(keep)}")
        if args.dry_run:
            print("\nDry run; nothing written.")
            return 0

        if not args.no_backup:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = args.dataset.with_name(f"{args.dataset.stem}.{stamp}.bak.hdf5")
            shutil.copy2(args.dataset, backup)
            print(f"\n  backup: {backup.name}")

        tmp = args.dataset.with_suffix(".pruned.hdf5")
        total_frames = 0
        with h5py.File(tmp, "w") as out:
            group = out.create_group("data")
            group.attrs.update(src["data"].attrs)
            for i, name in enumerate(keep):
                src.copy(src["data"][name], group, name=f"demo_{i}")
                total_frames += int(src["data"][name].attrs["num_samples"])
            # `total` on /data is the FRAME count, which dataset_info reads.
            group.attrs["total"] = total_frames

    shutil.move(str(tmp), str(args.dataset))
    print(f"  {len(keep)} demos, {total_frames} frames.")
    print(f"\nNext: python scripts/data/inspect_dataset.py --dataset {args.dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
