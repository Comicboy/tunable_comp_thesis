#!/usr/bin/env python3
"""Per-finger noise-floor margins: scale the fingertip cells of a base floor by one margin per finger.

    python scripts/real/glove_floor_margins.py \
        --base config/real/glove_noise_v3_m100.npz --regions config/real/glove_tip_regions.yaml \
        --margin thumb=1.0 --margin index=0.7 --margin middle=0.85 --margin ring=0.7 \
        --out config/real/glove_noise_v3_pf.npz

Why (2026-12-08, Balazs): the base floor is each cell's largest rise in a free-motion log of the banded
glove (`free_motion_v3`, margin 1.0). One margin for all cells fits the fingers very differently: the
cost of a lower floor (false readings while nothing touches) and its benefit (light contacts seen,
runs agreeing with each other) differ per finger. The margins were chosen from replays of the
contact filter at margins 1.0 ... 0.25 on an unseen free-motion log (`free_motion_v4`), the three
calibration runs and fingertip-grip lifts (`lifts_v5`): per finger the lowest margin with false
readings <= 5 % of the time and max <= 1 N, checked in this configuration (only the fingertip cells
scaled, everything else at 1.0: scaling the palm too changes the thumb's false readings). Result:
thumb 1.0, index 0.7, middle 0.85, ring 0.7; the little finger is not sensed (factor 0).

Only the cells of the five fingertip regions are scaled; every other cell (palm, lower phalanges,
joint rows) keeps the base floor, since it drives nothing. A finger without --margin keeps 1.0.
The output has the format of the supervisor's glove_noise.py (`floor`, read by his load_floor)
plus the base file, the margins and the map it was built for.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

FINGERS = ("thumb", "index", "middle", "ring", "little")


def build_floor(base: np.ndarray, regions: dict, margins: dict[str, float]) -> np.ndarray:
    """base with each finger's region cells multiplied by its margin (others unchanged)."""
    floor = np.array(base, dtype=float, copy=True)
    for f in FINGERS:
        m = margins.get(f, 1.0)
        for r, c in regions.get(f, []):
            floor[r, c] = base[r, c] * m
    return floor


def parse_margin(text: str) -> tuple[str, float]:
    name, _, value = text.partition("=")
    if name not in FINGERS or not value:
        raise argparse.ArgumentTypeError(f"expected finger=value with finger in {FINGERS}, got {text!r}")
    m = float(value)
    if not 0.0 <= m <= 2.0:
        raise argparse.ArgumentTypeError(f"margin {m} outside 0..2")
    return name, m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="floor file at margin 1.0 (his glove_noise.py format)")
    ap.add_argument("--regions", type=Path, required=True, help="the fingertip map the margins apply to")
    ap.add_argument("--margin", type=parse_margin, action="append", default=[], metavar="FINGER=M")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    margins = dict(args.margin)
    b = np.load(args.base, allow_pickle=False)
    base = b["floor"]
    regions = yaml.safe_load(args.regions.read_text())
    floor = build_floor(base, regions, margins)
    margins_all = {f: margins.get(f, 1.0) for f in FINGERS}
    extra = {k: b[k] for k in ("rise", "minimum", "seconds", "serial") if k in b.files}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, floor=floor, base_floor=base, margins=json.dumps(margins_all),
             base_file=str(args.base), regions=str(args.regions),
             source=f"{args.base} with per-finger margins {margins_all} on the cells of {args.regions}", **extra)
    print(f"wrote {args.out}: margins {margins_all}")
    for f in FINGERS:
        cells = regions.get(f, [])
        if cells:
            v = np.array([floor[r, c] for r, c in cells])
            print(f"  {f:6s} {len(cells):2d} cells, floor median {np.nanmedian(v):.3f} (base {np.nanmedian([base[r, c] for r, c in cells]):.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())