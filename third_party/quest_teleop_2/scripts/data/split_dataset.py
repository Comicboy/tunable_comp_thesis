#!/usr/bin/env python
"""Move demonstrations of one variant into their own file.

    python scripts/data/split_dataset.py data/s0g0.hdf5 --goal g1 --out data/s0g1.hdf5 --dry-run
    python scripts/data/split_dataset.py data/s0g0.hdf5 --goal g1 --out data/s0g1.hdf5

For a batch recorded into the wrong file: the demos are correctly labelled and
only misfiled. Selection uses the stored start_name / goal_name attributes, not
the trajectory.

Both files are renumbered contiguously, because EpisodeRecorder picks the next
index with len(f["data"]) and a file left with holes collides on the next
append. The source is modified only after the new file is written, and a
timestamped backup is taken first.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import h5py


def _copy_into(src: h5py.File, names: list[str], out_path: Path) -> int:
    frames = 0
    with h5py.File(out_path, "w") as out:
        group = out.create_group("data")
        group.attrs.update(src["data"].attrs)
        for i, name in enumerate(names):
            src.copy(src["data"][name], group, name=f"demo_{i}")
            frames += int(src["data"][name].attrs["num_samples"])
        group.attrs["total"] = frames  # FRAME count, per recorder.py
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path,
                        help="dataset to split")
    parser.add_argument("--out", type=Path, required=True, help="file for the extracted demos")
    parser.add_argument("--goal", default=None, help="goal_name to extract, e.g. g1")
    parser.add_argument("--start", default=None, help="start_name to extract, e.g. s2")
    parser.add_argument("--keep", action="store_true",
                        help="copy out but leave the source unchanged")
    parser.add_argument("--dry-run", action="store_true", help="report, change nothing")
    args = parser.parse_args()

    if args.goal is None and args.start is None:
        print("\033[31mGive --goal and/or --start to select what to extract.\033[0m")
        return 1
    if not args.dataset.exists():
        print(f"\033[31mNo dataset at {args.dataset}\033[0m")
        return 1
    if args.out.exists():
        print(f"\033[31m{args.out} already exists.\033[0m Remove it or choose another name.")
        return 1

    with h5py.File(args.dataset, "r") as src:
        names = sorted(src["data"], key=lambda k: int(k.split("_")[1]))
        move, keep = [], []
        for name in names:
            a = src["data"][name].attrs
            hit = ((args.goal is None or str(a.get("goal_name")) == args.goal)
                   and (args.start is None or str(a.get("start_name")) == args.start))
            (move if hit else keep).append(name)

        print(f"\n\033[1m{args.dataset}\033[0m  {len(names)} demos")
        if not move:
            labels = sorted({f"{src['data'][n].attrs.get('start_name')}->"
                             f"{src['data'][n].attrs.get('goal_name')}" for n in names})
            print(f"  nothing matches. Present: {', '.join(labels)}")
            return 1
        if not keep and not args.keep:
            print("\033[31mThat would empty the source.\033[0m Use --keep, or just rename the file.")
            return 1

        for i, name in enumerate(move):
            a = src["data"][name].attrs
            print(f"  \033[33mmove\033[0m  {name:9s} {a.get('start_name')}->{a.get('goal_name')}"
                  f"  {int(a['num_samples']):4d} frames  -> {args.out.name} demo_{i}")
        print(f"  {len(move)} moved, {len(keep)} stay"
              + ("" if args.keep else f"; {args.dataset.name} renumbered to demo_0..{len(keep) - 1}"))

        if args.dry_run:
            print("\nDry run; nothing written.")
            return 0

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = args.dataset.with_name(f"{args.dataset.stem}.{stamp}.bak.hdf5")
        shutil.copy2(args.dataset, backup)
        print(f"\n  backup: {backup.name}")

        args.out.parent.mkdir(parents=True, exist_ok=True)
        moved_frames = _copy_into(src, move, args.out)
        print(f"  wrote {args.out}  ({len(move)} demos, {moved_frames} frames)")

        if args.keep:
            return 0
        tmp = args.dataset.with_suffix(".split.hdf5")
        kept_frames = _copy_into(src, keep, tmp)

    shutil.move(str(tmp), str(args.dataset))
    print(f"  rewrote {args.dataset}  ({len(keep)} demos, {kept_frames} frames)")
    print(f"\nNext: python scripts/data/inspect_dataset.py --dataset {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
