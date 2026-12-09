#!/usr/bin/env python
"""Reorder demonstrations within a dataset.

    python scripts/data/reorder_demos.py data/grasp/cube.hdf5 --swap 2 3 --dry-run
    python scripts/data/reorder_demos.py data/grasp/cube.hdf5 --swap 2 3
    python scripts/data/reorder_demos.py data/grasp/cube.hdf5 --order 0 3 1 2 4

For putting takes in an order that makes replay and troubleshooting easier --
the interesting one first, say, so `--demo 0` reaches it.

--swap exchanges two demos. --order gives the new sequence outright, listing
every current index exactly once: `--order 0 3 1 2 4` makes the current demo 3
into demo 1, and so on.

Nothing inside an episode changes, only which group name it is stored under. A
timestamped backup is written first.

Do this BEFORE splitting a dataset, not after: a split selects by index, so
reordering afterwards silently changes which demos are held out.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import h5py

GREEN, YELLOW, RED, BOLD, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[1m", "\033[0m"


def resolve(order: list[int] | None, swap: list[int] | None,
            present: list[int]) -> tuple[list[int] | None, str]:
    """The new sequence of current indices, or (None, why it is invalid)."""
    if swap is not None:
        a, b = swap
        for i in (a, b):
            if i not in present:
                return None, f"demo_{i} is not in the dataset. Present: {present}"
        if a == b:
            return None, f"--swap {a} {b} is a no-op."
        new = list(present)
        new[present.index(a)], new[present.index(b)] = b, a
        return new, ""

    # An --order that is not a permutation would drop or duplicate episodes,
    # which is data loss wearing the costume of a rename.
    if sorted(order) != sorted(present):
        missing = sorted(set(present) - set(order))
        extra = sorted(set(order) - set(present))
        why = "--order must list every demo exactly once."
        if missing:
            why += f" Missing: {missing}."
        if extra:
            why += f" Not in the dataset: {extra}."
        if len(order) != len(set(order)):
            dupes = sorted({i for i in order if order.count(i) > 1})
            why += f" Repeated: {dupes}."
        return None, why
    return list(order), ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="dataset to edit, in place")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--swap", type=int, nargs=2, metavar=("A", "B"),
                       help="exchange two demos")
    group.add_argument("--order", type=int, nargs="+", metavar="IDX",
                       help="the new sequence, every current index exactly once")
    parser.add_argument("--dry-run", action="store_true", help="report, change nothing")
    parser.add_argument("--no-backup", action="store_true",
                        help="skip the timestamped backup")
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"{RED}No dataset at {args.dataset}{RESET}")
        return 1

    with h5py.File(args.dataset, "r") as src:
        names = sorted(src["data"], key=lambda k: int(k.split("_")[1]))
        present = [int(n.split("_")[1]) for n in names]
        new, why = resolve(args.order, args.swap, present)
        if new is None:
            print(f"{RED}{why}{RESET}")
            return 1

        print(f"\n{BOLD}{args.dataset}{RESET}  {len(names)} demos")
        moved = 0
        for i, old in enumerate(new):
            demo = src["data"][f"demo_{old}"]
            n = int(demo.attrs["num_samples"])
            ok = "success" if bool(demo.attrs.get("success", True)) else "FAILURE"
            obj = str(demo.attrs.get("object_id", demo.attrs.get("start_name", "?")))
            if old == i:
                print(f"  demo_{old:<3} stays        {obj:8s} {ok:8s} {n:4d} frames")
            else:
                moved += 1
                print(f"  demo_{old:<3} {GREEN}-> demo_{i:<4}{RESET} "
                      f"{obj:8s} {ok:8s} {n:4d} frames")
        if not moved:
            print(f"\n{YELLOW}Nothing moves; the dataset is already in this "
                  f"order.{RESET}")
            return 0
        print(f"\n  {moved} of {len(names)} demos change index")
        if args.dry_run:
            print("\nDry run; nothing written.")
            return 0

        if not args.no_backup:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = args.dataset.with_name(f"{args.dataset.stem}.{stamp}.bak.hdf5")
            shutil.copy2(args.dataset, backup)
            print(f"\n  backup: {backup.name}")

        # Written to a new file and moved into place rather than renamed in
        # situ: an interrupted in-place rename can leave two demos under one
        # name, or none, and HDF5 does not reclaim the space either way.
        tmp = args.dataset.with_suffix(".reordered.hdf5")
        with h5py.File(tmp, "w") as out:
            grp = out.create_group("data")
            grp.attrs.update(src["data"].attrs)
            for i, old in enumerate(new):
                src.copy(src["data"][f"demo_{old}"], grp, name=f"demo_{i}")

    shutil.move(str(tmp), str(args.dataset))
    print(f"  {len(new)} demos reordered.")
    print(f"\nNext: python scripts/data/inspect_dataset.py --dataset {args.dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
