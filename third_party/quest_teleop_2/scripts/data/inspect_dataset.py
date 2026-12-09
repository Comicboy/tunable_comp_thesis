#!/usr/bin/env python
"""Inspect a recorded dataset. No robot needed.

    python scripts/data/inspect_dataset.py --dataset data/demos.hdf5
    python scripts/data/inspect_dataset.py --dataset data/demos.hdf5 --contact-sheet plots/sheet.png

Reports coverage across variants, hand-tracking dropouts and pinch thresholds.
The contact sheet writes first/middle/last frame per camera per demo: frame
counts can line up perfectly while a camera was dark or pointing at nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quest_teleop2.data.dataset import dataset_info  # noqa: E402
from quest_teleop2.data.schema import split_action  # noqa: E402
from scripts._common import setup_logging  # noqa: E402


def histogram(values: np.ndarray, bins: int = 30, width: int = 46) -> list[str]:
    counts, edges = np.histogram(values, bins=bins)
    peak = counts.max() or 1
    return [
        f"    {edges[i] * 1000:6.1f} mm |{'#' * int(width * counts[i] / peak):<{width}} {counts[i]}"
        for i in range(bins)
        if counts[i]
    ]


def report_grasps(attrs: list[dict]) -> None:
    """The grasp-recording section: object, outcome, spread, injected error.

    Silent on datasets that predate `record_grasps.py`, which have none of
    these attributes. For the ones that do, this replaces the start/goal
    coverage table above -- that table counts a task variant, and a grasp
    dataset has exactly one, so it reports a single degenerate cell while the
    thing that actually varies is where the object was.
    """
    graspy = [a for a in attrs if "object_id" in a]
    if not graspy:
        return

    print("\n\033[1mGrasps\033[0m")
    objects: dict[str, int] = {}
    for a in graspy:
        key = str(a["object_id"])
        objects[key] = objects.get(key, 0) + 1
    print(f"  objects      {', '.join(f'{k} x{n}' for k, n in sorted(objects.items()))}")

    held = sum(bool(a.get("success", True)) for a in graspy)
    grasp = sum(str(a.get("outcome", "")) == "grasp" for a in graspy)
    missed = len(graspy) - held - grasp
    print(f"  outcome      {held} success, " + (f"{grasp} grasp only, " if grasp else "")
          + f"{missed} failure ({held / len(graspy):.0%} of {len(graspy)})")
    if missed == 0:
        # Expected of a demonstration set -- SERL and HIL-SERL both seed from 20
        # successful demos and get their negatives from online rollouts. Worth
        # saying anyway, because the one way to lose negatives permanently is to
        # discard a genuine miss instead of labelling it.
        print("  no failures. Normal for a demo set; negatives come from rollouts "
              "later --")
        print("  but press f on a genuine miss rather than r, or it is gone.")

    xy = np.array([a["object_xy_m"] for a in graspy if "object_xy_m" in a])
    if len(xy):
        print(f"  object xy    x {xy[:, 0].min():+.3f}..{xy[:, 0].max():+.3f} "
              f"({np.ptp(xy[:, 0]) * 100:.0f} cm), "
              f"y {xy[:, 1].min():+.3f}..{xy[:, 1].max():+.3f} "
              f"({np.ptp(xy[:, 1]) * 100:.0f} cm)")

    noise = np.array([a["approach_noise_m"] for a in graspy if "approach_noise_m" in a])
    if len(noise):
        # The x-axis of the tolerance curve: how far off the approach was, and
        # therefore how much error the demonstrations teach a policy to absorb.
        print(f"  injected     |xy| up to {np.abs(noise[:, :2]).max() * 1000:.0f} mm, "
              f"z {noise[:, 2].min() * 1000:+.0f}..{noise[:, 2].max() * 1000:+.0f} mm")
        if float(noise[:, 2].min()) < -1e-9:
            print("  \033[33mNegative z error present: some approaches began below "
                  "the taught height.\033[0m")

    dets = {str(a["detector"]) for a in graspy if "detector" in a}
    if len(dets) > 1:
        # The two disagree about an object's centre: brightness segments only
        # the pale object, background subtraction sees it and whatever travels
        # under it as one blob. Episodes from each are approached from
        # systematically different places.
        print(f"  \033[33mdetectors mixed: {sorted(dets)}. Approaches from each are "
              f"centred\033[0m")
        print("  \033[33mdifferently; check the offset before treating them as one "
              "set.\033[0m")
    elif dets:
        print(f"  detector     {dets.pop()}")

    stand = {round(float(a["standoff_m"]), 4) for a in graspy if "standoff_m" in a}
    if len(stand) > 1:
        # The standoff sets where the policy is handed control, and therefore
        # what the wrist camera sees on the first frame. Mixing two of them in
        # one file gives the policy two different initial conditions for the
        # same situation, which is a hidden variable rather than more data.
        print(f"  \033[33mstandoff varies: {sorted(stand)} m. Episodes recorded at "
              f"different\033[0m")
        print("  \033[33mheights start from different views -- split them into "
              "separate files.\033[0m")

    scores = np.array([float(a["detector_score"]) for a in graspy
                       if "detector_score" in a])
    if len(scores):
        flag = "  \033[33m<- thin margin\033[0m" if scores.min() < 30 else ""
        print(f"  detector     score {scores.min():.0f}..{scores.max():.0f}, "
              f"median {np.median(scores):.0f}{flag}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/demos.hdf5"),
                        help="HDF5 dataset to inspect")
    parser.add_argument("--plot", type=Path, default=None, help="write per-joint trajectory plots")
    parser.add_argument("--contact-sheet", type=Path, default=None,
                        help="write first/middle/last frame per camera per demo to this "
                             "image. The counts can line up perfectly while the camera "
                             "was pointed at a wall.")
    parser.add_argument("--contact-sheet-demos", type=int, default=8,
                        help="how many demos the contact sheet covers")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)

    if not args.dataset.exists():
        print(f"No dataset at {args.dataset}.")
        return 1

    info = dataset_info(args.dataset)
    from quest_teleop2.config import RobotCfg  # noqa: PLC0415
    robot_dt = RobotCfg.load().control.dt
    lengths = np.asarray(info["episode_lengths"])

    print(f"\n\033[1m{args.dataset}\033[0m")
    print(f"  demos        {info['n_demos']}")
    print(f"  frames       {info['total_frames']}  ({info['total_frames'] / 125.0:.0f}s at 125 Hz)")
    print(f"  length       mean {lengths.mean():.0f}, min {lengths.min()}, max {lengths.max()} frames")
    print(f"  action dim   {info.get('env_kwargs', {}).get('action_dim', '?')}")

    print("\n\033[1mCoverage\033[0m")
    counts = info["per_variant"]
    worst = min(counts.values()) if counts else 0
    for name, n in counts.items():
        flag = "  \033[33m<- thin\033[0m" if n < 3 else ""
        print(f"  {name:12} {'#' * n} {n}{flag}")
    if worst < 3:
        print("  \033[33mSome variants have under 3 demos; expect poor generalisation there.\033[0m")

    pinch_all, clutch_all, actions_all = [], [], []
    measured_all: list[np.ndarray] = []
    grasp_attrs: list[dict] = []
    img_counts: dict[str, list[int]] = {}
    img_sizes: dict[str, list[int]] = {}
    img_sample: dict[str, np.ndarray] = {}
    misaligned: list[str] = []
    ages: list[np.ndarray] = []
    dropouts = total = 0
    with h5py.File(args.dataset, "r") as f:
        for name in sorted(f["data"], key=lambda n: int(n.split("_")[1])):
            demo = f["data"][name]
            actions_all.append(np.asarray(demo["actions"]))
            grasp_attrs.append(dict(demo.attrs))
            if "gripper" in demo["obs"]:
                measured_all.append(np.asarray(demo["obs"]["gripper"]))

            if "images" in demo["obs"]:
                n_actions = len(demo["actions"])
                for cam in demo["obs"]["images"]:
                    ds = demo["obs"]["images"][cam]
                    img_counts.setdefault(cam, []).append(len(ds))
                    if len(ds) != n_actions:
                        misaligned.append(f"{name}/{cam}: {len(ds)} images, {n_actions} actions")
                    if len(ds):
                        # Sample rather than read every blob: exactness matters
                        # for the COUNT, which is the alignment check, but sizes
                        # are only a statistic and reading 50k JPEGs to compute
                        # one is minutes of I/O for no extra information.
                        picks = np.unique(np.linspace(0, len(ds) - 1, min(len(ds), 12)).astype(int))
                        img_sizes.setdefault(cam, []).extend(len(ds[i]) for i in picks)
                        img_sample.setdefault(cam, np.asarray(ds[len(ds) // 2]))

            extra = demo.get("extra")
            if extra is None:
                continue
            if "image_age" in extra:
                ages.append(np.asarray(extra["image_age"]).ravel())
            if "pinch_dist" in extra:
                p = np.asarray(extra["pinch_dist"]).ravel()
                pinch_all.append(p[np.isfinite(p)])
                dropouts += int(np.count_nonzero(~np.isfinite(p)))
                total += p.size
            if "clutch" in extra:
                clutch_all.append(np.asarray(extra["clutch"]).ravel())

    report_grasps(grasp_attrs)

    actions = np.concatenate(actions_all)
    arm, hand = split_action(actions)
    print("\n\033[1mActions\033[0m")
    print(f"  joint targets  min {np.round(arm.min(axis=0), 2).tolist()}")
    print(f"                 max {np.round(arm.max(axis=0), 2).tolist()}")
    # Per episode, never across the concatenation: the gap between one demo's
    # last action and the next demo's first is not a single-tick step.
    step = max(
        float(np.abs(np.diff(split_action(a)[0], axis=0)).max())
        for a in actions_all if len(a) > 1
    )
    # The 0.05 rad reject applies to ONE servo tick. Actions are recorded every
    # control.record_decimation ticks and replay interpolates across them, so
    # comparing a whole action's step against a per-tick limit is a false alarm.
    action_hz = info.get("env_kwargs", {}).get("action_hz")
    ticks = max(1, round((1.0 / action_hz) / robot_dt)) if action_hz else 1
    per_tick = step / ticks
    print(f"  largest joint step {step:.4f} rad per action"
          + (f" -> {per_tick:.4f} rad per servo tick" if ticks > 1 else ""), end="")
    print(
        "  \033[31m<- above the servo program's 0.05 rad reject threshold\033[0m"
        if per_tick > 0.05
        else "  \033[32mok\033[0m"
    )
    # A 20-DoF hand has no single "closed" channel. Per-joint spread is the
    # useful signal: a joint that never moves means the retargeter is not
    # reaching it, which is exactly the failure the old thumb had.
    spread = np.ptp(hand, axis=0)
    print(f"  hand ({hand.shape[1]} DoF)  mean flexion {float(hand.mean()):.2f}, "
          f"range/joint min {float(spread.min()):.2f} max {float(spread.max()):.2f}")
    # Jerk on its own tracks how much the hand MOVED, so it says nothing about
    # signal quality: a task with continuous finger motion scores worse than one
    # that grabs and holds, at identical tracking quality. Dividing by speed
    # gives a number comparable across tasks and sessions -- 0.74 to 0.82 across
    # every dataset recorded so far, so read anything well outside that as a real
    # change rather than a busier task.
    # Per episode, never concatenated: differencing across an episode boundary
    # invents a jump from the last frame of one demo to the first of the next,
    # which inflates the ratio by a third on short episodes.
    ratios = [float(np.abs(np.diff(g, n=2, axis=0)).mean())
              / max(float(np.abs(np.diff(g, axis=0)).mean()), 1e-9)
              for g in measured_all if len(g) > 2]
    if ratios:
        ratio = float(np.mean(ratios))
        flag = "  \033[33m<- jagged\033[0m" if ratio > 1.0 else ""
        print(f"  hand smoothness  jerk/speed {ratio:.2f}  "
              f"(0.74-0.82 normal; higher = more back-and-forth){flag}")

    dead = int((spread < 0.02).sum())
    if dead:
        print(f"  \033[33m{dead} hand joint(s) barely moved across the whole dataset\033[0m"
              " -- check the retargeting before training on this.")

    if img_counts:
        print("\n\033[1mImages\033[0m")
        cams = list(img_counts)
        env_cams = list(info.get("env_kwargs", {}).get("camera_names") or [])
        print(f"  cameras      {', '.join(cams)}"
              + (f"   (env_args order: {', '.join(env_cams)})" if env_cams else ""))
        if env_cams and env_cams != cams:
            # HDF5 groups iterate alphabetically, so this is expected; what
            # matters is that env_args records the RIG order a model must use.
            print("               \033[90mgroup order is alphabetical; env_args is "
                  "authoritative\033[0m")
        for cam in cams:
            sizes = np.asarray(img_sizes.get(cam, [0]))
            blob = img_sample.get(cam)
            shape = "?"
            if blob is not None:
                import cv2  # noqa: PLC0415

                decoded = cv2.imdecode(blob, cv2.IMREAD_COLOR)
                shape = f"{decoded.shape[1]}x{decoded.shape[0]}" if decoded is not None \
                    else "\033[31mUNDECODABLE\033[0m"
            print(f"  {cam:12} {sum(img_counts[cam]):6d} frames   jpeg "
                  f"mean {sizes.mean() / 1024:5.1f} kB  "
                  f"min {sizes.min() / 1024:4.1f}  max {sizes.max() / 1024:5.1f}   "
                  f"decoded {shape}")
            # A frozen feed still writes a JPEG every tick; what gives it away
            # is that every JPEG is the same size, because it is the same image.
            if sizes.mean() and sizes.std() / sizes.mean() < 0.01:
                print(f"               \033[33msizes barely vary -- is {cam} showing a "
                      "frozen frame?\033[0m")
        if ages:
            age = np.concatenate(ages)
            print(f"  frame age    mean {age.mean() * 1000:.1f} ms   "
                  f"p95 {np.percentile(age, 95) * 1000:.1f} ms   "
                  f"max {age.max() * 1000:.1f} ms")
            if np.percentile(age, 95) * 1000 > 40:
                print("               \033[33mp95 above one 25 Hz tick: the policy would "
                      "act on visibly old frames.\033[0m")
        if misaligned:
            print(f"\n  \033[31mMISALIGNED: {len(misaligned)} camera/demo pair(s)\033[0m")
            for line in misaligned[:8]:
                print(f"    {line}")
            if len(misaligned) > 8:
                print(f"    ... and {len(misaligned) - 8} more")
            print("  Image k must be the observation that produced action k. Do not")
            print("  train on this file -- re-record the affected demos.")
        else:
            print("  \033[32mevery camera has exactly one image per action\033[0m")

    if clutch_all:
        clutch = np.concatenate(clutch_all)
        print(f"\n\033[1mClutch\033[0m\n  held for {100 * float(clutch.mean()):.0f}% of recorded frames")
        if clutch.mean() < 0.9:
            print("  \033[33mA lot of recorded time had the clutch released\033[0m -- those frames")
            print("  teach the policy to sit still. Consider recording only while moving.")

    if total:
        print("\n\033[1mHand tracking\033[0m")
        print(f"  dropouts {dropouts}/{total} frames ({100 * dropouts / total:.1f}%)")
        if dropouts / total > 0.05:
            print("  \033[33mFrequent dropouts.\033[0m Keep the hand more centred in the headset FOV.")

    if pinch_all:
        pinch = np.concatenate(pinch_all)
        print("\n\033[1mPinch distance\033[0m  (tune gripper.pinch_close_m / pinch_open_m)")
        for line in histogram(pinch):
            print(line)
        print(f"    range {pinch.min() * 1000:.1f} .. {pinch.max() * 1000:.1f} mm")
        print("    A clean bimodal split means the thresholds sit in the gap between the modes.")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
        with h5py.File(args.dataset, "r") as f:
            for name in sorted(f["data"], key=lambda n: int(n.split("_")[1])):
                a = np.asarray(f["data"][name]["actions"])
                for j, ax in enumerate(axes.ravel()):
                    ax.plot(a[:, j], lw=0.6, alpha=0.6)
        for j, ax in enumerate(axes.ravel()):
            ax.set_title(f"joint {j} target", fontsize=9)
            ax.grid(alpha=0.3)
        fig.suptitle(f"{args.dataset.name}: {info['n_demos']} demos")
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=120)
        print(f"\nPlot written to {args.plot}")

    if args.contact_sheet and img_counts:
        _contact_sheet(args.dataset, args.contact_sheet, args.contact_sheet_demos)

    # Non-zero on misalignment so this can gate a recording session in a script,
    # not merely print a warning someone scrolls past.
    return 1 if misaligned else 0


def _contact_sheet(dataset: Path, out: Path, max_demos: int) -> None:
    """First / middle / last frame per camera per demo, as one image.

    Numbers say the counts line up. Only looking says the camera was pointed at
    the right thing, in focus, and not obstructed by the operator's sleeve.
    """
    import cv2  # noqa: PLC0415

    thumb_w, thumb_h = 213, 160
    rows = []
    with h5py.File(dataset, "r") as f:
        names = sorted(f["data"], key=lambda n: int(n.split("_")[1]))[:max_demos]
        for name in names:
            demo = f["data"][name]
            if "images" not in demo["obs"]:
                continue
            tiles = []
            for cam in sorted(demo["obs"]["images"]):
                ds = demo["obs"]["images"][cam]
                if not len(ds):
                    continue
                for label, i in (("first", 0), ("mid", len(ds) // 2), ("last", len(ds) - 1)):
                    img = cv2.imdecode(np.asarray(ds[i]), cv2.IMREAD_COLOR)
                    if img is None:
                        img = np.zeros((thumb_h, thumb_w, 3), np.uint8)
                    img = cv2.resize(img, (thumb_w, thumb_h))
                    cv2.putText(img, f"{cam[:6]} {label}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                                0.4, (0, 255, 255), 1, cv2.LINE_AA)
                    tiles.append(img)
            if tiles:
                strip = np.hstack(tiles)
                cv2.putText(strip, f"{name}  {demo.attrs.get('start_name', '?')}"
                            f" -> {demo.attrs.get('goal_name', '?')}",
                            (4, thumb_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
                rows.append(strip)
    if not rows:
        print("\nNo images to draw a contact sheet from.")
        return
    width = max(r.shape[1] for r in rows)
    padded = [np.hstack([r, np.zeros((r.shape[0], width - r.shape[1], 3), np.uint8)])
              if r.shape[1] < width else r for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(padded))
    print(f"\nContact sheet ({len(rows)} demos) written to {out}")


if __name__ == "__main__":
    raise SystemExit(main())
