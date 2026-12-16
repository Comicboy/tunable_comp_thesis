#!/usr/bin/env python3
"""Converts real demo files (record_real.py --record) into one local LeRobot dataset.

Run in the "lerobot" conda env (LeRobot 0.6.1), with our package importable there once:

    pip install -e source/tunable_comp_real          # numpy + pyyaml only, no robot code
    python scripts/real/convert_real_to_lerobot.py logs/real/demos/lift_K*.hdf5
    python scripts/real/convert_real_to_lerobot.py logs/real/demos/lift_K*.hdf5 --images wrist \
        --root logs/real/datasets/lift_wrist --repo-id local/ur5wuji_real_lift_wrist
    python scripts/real/convert_real_to_lerobot.py logs/real/demos/lift_K*.hdf5 --state noforce \
        --root logs/real/datasets/lift_noforce --repo-id local/ur5wuji_real_lift_noforce

Check the files with scripts/real/inspect_real.py first. Result: a LeRobot dataset (format v3.0)
in --root, for lerobot-train with --dataset.repo_id=<repo-id> --dataset.root=<root>. Nothing is
uploaded. Validation files (record_real.py --split val) go into a dataset of their own.

What goes where (tunable_comp_real/policy_io.py, shared with rollout_real.py, so training and
robot build the state the same way; decided 2026-12-06):

    observation.state              (38)  arm q (6), arm q_dot (6), hand q measured (20, rad),
                                         fingertip force (5), log10 K (1)   (--state full, default)
                                   (33)  the same without the 5 forces       (--state noforce)
    observation.environment_state  (3)   TCP position (--env-state tcp, default); left out with
                                         --env-state none (then --images is needed: ACT needs one)
    observation.images.<camera>          --images wrist (or wrist,static): the recorded JPEGs,
                                         decoded to RGB; default none (Balázs: the wrist camera is
                                         recorded, whether the policy uses it is open)
    action                         (26)  [arm joint targets (6) | hand command q_cmd (20, rad)]
    observation.law_slope          (20)  with --law-slope only: the admittance law's steady slope
                                         d q_cmd / d F per finger [rad/N] (law_slope.py), the target of
                                         the Sobolev term in the act_ktoken plugin; not a policy input
    observation.precontact_steps   (1)   with --precontact only: samples from this one to the episode's
                                         first contact (any fingertip force > 0), 0 from the contact on;
                                         the mask of the K-invariance term; not a policy input

Differences from the simulation's converter: no cube position (localised policy, one marked
spot); 5 scalar fingertip forces instead of 15 vector components; 25 fps (the real recording
rate) instead of 50. The hand action is the command the drives received: the recorded 0..1
action back in radians with the command range stored in each demo (no URDF needed here).

--state noforce (2026-12-08, Balázs): a control variant whose state has no fingertip force, so the
command depth can only come from K (with the force, the policy can read the command off the drive
relation without K). The forces are still recorded and checked; only the state leaves them out.
The chosen kind is written to conversion.json, where rollout_real.py --dataset checks it.

--law-slope (2026-12-10, notes_real_setup.md 10.12): adds observation.law_slope, the expert's
derivative of each finger's command with respect to that finger's force at every sample,
-J_f^+(q) n_f / K at the measured pose (the controller's damped pseudo-inverse and contact point),
0 where the recorded command sits at its limit in the yield direction or e at the clamp. It needs
the hand model (URDF; his package on PYTHONPATH, as kswap_real.py). The act_ktoken plugin removes
the key from the policy's inputs and uses it only for the Sobolev term (sobolev_weight > 0); the
dataset is otherwise identical to the one without it. Printed: the slopes' size per finger, and as
fingertip motion along the pad normal (should be -1000/K mm/N wherever not blocked).

--precontact (2026-12-15, notes_real_setup.md 10.17): adds observation.precontact_steps, the number
of samples from each sample to the episode's first contact, c - t before the contact and 0 from it on
(c = the first sample with any fingertip force > 0; the glove reads exactly 0 before it). The
act_ktoken plugin uses it to mask the K-invariance term: chunk element i of sample t counts as before
the contact if i < c - t, so a chunk that reaches past the contact is constrained only up to it (after
the contact the law makes the command K-dependent). Removed from the policy's inputs like the law
slope. Printed: the first contact per K and the share of (sample, chunk element) pairs it covers.

Refused (each with its reason): K = inf demos, a demo whose per-sample K differs from its K attribute, files of different splits, demos that differ in
force unit, calibration factors, fingertip map, noise floor, admittance law or e_max (their forces
or K are not comparable; --allow-mixed overrides), a camera not in every demo. --sources auto
drops demos saved with the s key.

At the end the dataset is loaded back and compared with the HDF5 files at the first, middle and
last sample of every episode (state, environment state, action, images exactly).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from tunable_comp_real.hand_model import FINGERS
from tunable_comp_real.policy_io import (ENV_STATES, STATE_KINDS, JointRange, action_arrays, action_names,
                                         env_state_arrays, env_state_names, state_arrays, state_dim,
                                         state_names)

#: Demo attributes that must agree between all converted demos (unless --allow-mixed).
MUST_MATCH = ("force_unit", "glove_calibration_factors", "glove_regions_sha1", "glove_noise_floor",
              "admittance_law", "admittance_max_offset", "admittance_mass", "admittance_damping_ratio",
              "hand_q_lower", "hand_q_upper")
OBS = ("joint_pos", "joint_vel", "hand_q", "fingertip_force", "stiffness")
LAW_KEY = "observation.law_slope"
PRE_KEY = "observation.precontact_steps"


def precontact_steps(force: np.ndarray) -> tuple[np.ndarray, int]:
    """(T, 5) fingertip forces -> (T,) samples to the first contact (any force > 0; 0 from it on), and the
    contact index (T if the episode never touches)."""
    touch = np.flatnonzero((np.asarray(force).reshape(len(force), -1) > 0).any(axis=1))
    c = int(touch[0]) if len(touch) else len(force)
    return np.maximum(c - np.arange(len(force)), 0).astype(np.float32), c


def attr(a, key, default=None):
    v = a[key] if key in a else default
    return v.decode() if isinstance(v, bytes) else v


def same(x, y) -> bool:
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype.kind in "fc" and y.dtype.kind in "fc":
        return x.shape == y.shape and bool(np.allclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True))
    return x.shape == y.shape and bool(np.all(x == y))


def decode(blob) -> np.ndarray:
    """A recorded JPEG (his recorder: RGB frames written as BGR JPEG) -> RGB uint8 HWC."""
    import cv2
    img = cv2.imdecode(np.frombuffer(np.asarray(blob).tobytes(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("an image does not decode")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_demo(d, state_kind: str, env_kind: str, cameras: list[str], model=None) -> dict:
    """Everything one episode needs, from one demo group; with a hand model also the law's slopes."""
    a = d.attrs
    obs = {k: np.asarray(d["obs"][k][()]) for k in OBS}
    extra = {"tcp_pose": np.asarray(d["extra"]["tcp_pose"][()])}
    k_tick = obs["stiffness"].reshape(len(obs["stiffness"]), -1)
    K = float(k_tick.flat[0])
    if not np.all(k_tick == K):
        raise ValueError("K changes within the demo")
    k_attr = float(np.asarray(attr(a, "stiffness", np.nan)).reshape(-1)[0])
    if K != k_attr:
        raise ValueError(f"per-sample K {K:g} differs from the demo's K attribute {k_attr:g}")
    out = {
        "K": K, "attrs": a,
        "state": state_arrays(obs, K, state_kind),
        "env": env_state_arrays(extra, env_kind),
        "action": action_arrays(np.asarray(d["actions"][()]), JointRange.from_attrs(a)),
        "images": {c: d["obs"]["images"][c] for c in cameras},
        "source": str(attr(a, "success_source", "auto")),
    }
    T = len(out["action"])
    out["precontact"], out["contact_index"] = precontact_steps(obs["fingertip_force"].reshape(T, len(FINGERS)))
    if model is not None:
        from tunable_comp_real.law_slope import episode_slopes, params_from_attrs
        rng = JointRange.from_attrs(a)
        out["law_slope"] = episode_slopes(model, obs["hand_q"].reshape(T, 20), out["action"][:, 6:],
                                          np.asarray(d["extra"]["tip_offset"][()]).reshape(T, len(FINGERS), 3), K,
                                          params_from_attrs(a), rng.command_lower, rng.upper)
        out["hand_q"] = obs["hand_q"].reshape(T, 20)
        out["contact_point"] = params_from_attrs(a).contact_point
        out["force"] = obs["fingertip_force"].reshape(T, len(FINGERS))
    for c, ds in out["images"].items():
        if ds.shape[0] != T:
            raise ValueError(f"{ds.shape[0]} {c} images for {T} actions")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="demo files lift_K<K>.hdf5")
    ap.add_argument("--root", type=Path, default=Path("logs/real/datasets/lift_fixed_spot"))
    ap.add_argument("--repo-id", default="local/ur5wuji_real_lift", help="dataset name (a label only)")
    ap.add_argument("--task", default="Lift the object from its marked spot 15 cm and hold it there")
    ap.add_argument("--state", choices=tuple(STATE_KINDS), default="full",
                    help="full (38: with the 5 fingertip forces) or noforce (33: without them)")
    ap.add_argument("--env-state", choices=tuple(ENV_STATES), default="tcp")
    ap.add_argument("--images", default="", help="cameras to include, e.g. wrist or wrist,static (default none)")
    ap.add_argument("--sources", default="auto,manual", help="success sources to keep: auto, manual or both")
    ap.add_argument("--allow-mixed", action="store_true", help="convert demos that differ in " + ", ".join(MUST_MATCH))
    ap.add_argument("--overwrite", action="store_true", help="delete --root first if it exists")
    ap.add_argument("--law-slope", action="store_true",
                    help="add observation.law_slope, the law's steady d q_cmd / d F [rad/N] (Sobolev term target)")
    ap.add_argument("--urdf", type=Path, default=None, help="--law-slope: hand URDF if the demos' path does not exist here")
    ap.add_argument("--precontact", action="store_true",
                    help="add observation.precontact_steps, the samples to the first contact (K-invariance mask)")
    ap.add_argument("--chunk", type=int, default=50, help="--precontact: chunk size, only for the coverage printout")
    args = ap.parse_args()

    cameras = [c for c in args.images.split(",") if c]
    if args.env_state == "none" and not cameras:
        raise SystemExit("ACT needs images or an environment state: pass --images, or --env-state tcp")
    keep = set(args.sources.split(","))

    # --- what to convert, and does it belong together ------------------------------------------------
    plan, first, splits, fps, hand_names = [], None, set(), set(), None
    for path in args.files:
        with h5py.File(path, "r") as f:
            fa = f["data"].attrs
            splits.add(str(attr(fa, "split", "?")))
            env = json.loads(attr(fa, "env_args", "{}") or "{}").get("env_kwargs", {})
            fps.add(float(env.get("action_hz", 25.0)))
            names = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                d = f["data"][name]
                a = d.attrs
                K = float(np.asarray(attr(a, "stiffness", np.nan)).reshape(-1)[0])
                src = str(attr(a, "success_source", "auto"))
                if not np.isfinite(K):
                    raise SystemExit(f"{path}:{name}: K = inf; the policy needs a finite K")
                if src not in keep:
                    print(f"[convert] skip {path}:{name} (saved {src})")
                    continue
                missing = [c for c in cameras if "images" not in d["obs"] or c not in d["obs"]["images"]]
                if missing:
                    raise SystemExit(f"{path}:{name}: no {', '.join(missing)} images "
                                     f"(has {list(d['obs']['images']) if 'images' in d['obs'] else 'none'})")
                if first is None:
                    first = {k: np.asarray(attr(a, k)) for k in MUST_MATCH if k in a}
                    hand_names = [n.decode() if isinstance(n, bytes) else str(n)
                                  for n in np.asarray(attr(a, "hand_joint_names", [f"hand_{i}" for i in range(20)]))]
                diff = [k for k, v in first.items() if k not in a or not same(attr(a, k), v)]
                if diff and not args.allow_mixed:
                    raise SystemExit(f"{path}:{name} differs from the first demo in {', '.join(diff)} "
                                     "(forces or K not comparable; --allow-mixed to convert anyway)")
                plan.append((path, name, K, src))
    if not plan:
        raise SystemExit("nothing to convert")
    if len(splits) > 1:
        raise SystemExit(f"files of different splits {sorted(splits)}: convert train and val separately")
    if len(fps) > 1:
        raise SystemExit(f"files recorded at different rates {sorted(fps)} Hz")
    fps_ = int(round(fps.pop()))
    model = None
    if args.law_slope:
        from tunable_comp_real.hand_model import HandModel
        with h5py.File(plan[0][0], "r") as f:
            stored = Path(str(attr(f["data"][plan[0][1]].attrs, "hand_urdf", "")))
        urdf = stored if stored.is_file() else args.urdf
        if urdf is None or not Path(urdf).is_file():
            raise SystemExit(f"hand URDF not found ({stored}); pass --urdf")
        model = HandModel(urdf)

    # --- the dataset ----------------------------------------------------------------------------------
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with h5py.File(plan[0][0], "r") as f:
        probe = read_demo(f["data"][plan[0][1]], args.state, args.env_state, cameras)  # no slopes needed here
        shapes = {c: decode(probe["images"][c][0]).shape for c in cameras}
    features = {
        "observation.state": {"dtype": "float32", "shape": (state_dim(args.state),),
                              "names": state_names(hand_names, args.state)},
        "action": {"dtype": "float32", "shape": (26,), "names": action_names(hand_names)},
    }
    if model is not None:
        features[LAW_KEY] = {"dtype": "float32", "shape": (20,), "names": [f"{j}.law_slope" for j in hand_names]}
    if args.precontact:
        features[PRE_KEY] = {"dtype": "float32", "shape": (1,), "names": ["precontact_steps"]}
    if args.env_state != "none":
        features["observation.environment_state"] = {"dtype": "float32", "shape": (ENV_STATES[args.env_state],),
                                                     "names": env_state_names(args.env_state)}
    for c in cameras:
        features[f"observation.images.{c}"] = {"dtype": "image", "shape": shapes[c],
                                               "names": ["height", "width", "channels"]}
    print(f"[convert] {len(plan)} demos from {len(args.files)} files, split {splits.pop()}, {fps_} fps")
    forces = f"{len(FINGERS)} forces, " if "fingertip_force" in STATE_KINDS[args.state] else "no forces, "
    print(f"[convert] observation.state {state_dim(args.state)} ({args.state}: arm q, q_dot, hand q, {forces}"
          f"log10 K); environment_state {args.env_state}; images {', '.join(cameras) or 'none'}; action 26")

    root = args.root
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; use --overwrite to replace it")
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=fps_, features=features, root=root,
                               robot_type="ur5e_wuji_hand2", use_videos=False)

    sources, law_stats, pre_stats = [], [], []
    for path, name, K, src in plan:
        with h5py.File(path, "r") as f:
            ep = read_demo(f["data"][name], args.state, args.env_state, cameras, model)
            T = len(ep["action"])
            if model is not None:
                law_stats.append((K, ep["law_slope"], ep["hand_q"], ep["force"], ep["contact_point"]))
            for t in range(T):
                frame = {"observation.state": ep["state"][t], "action": ep["action"][t], "task": args.task}
                if model is not None:
                    frame[LAW_KEY] = ep["law_slope"][t]
                if args.precontact:
                    frame[PRE_KEY] = ep["precontact"][t:t + 1]
                if args.env_state != "none":
                    frame["observation.environment_state"] = ep["env"][t]
                for c in cameras:
                    frame[f"observation.images.{c}"] = decode(ep["images"][c][t])
                ds.add_frame(frame)
        ds.save_episode()
        pre_stats.append((K, ep["contact_index"], T))
        sources.append({"episode": len(sources), "file": str(path), "demo": name, "stiffness": K,
                        "success_source": src, "samples": T, "first_contact": ep["contact_index"]})
        print(f"[convert] episode {len(sources) - 1:3d} <- {path}:{name} (K = {K:g}, {T} samples, {src})")
    ds.finalize()
    (root / "source_episodes.json").write_text(json.dumps(sources, indent=1))
    (root / "conversion.json").write_text(json.dumps({
        "layout": "tunable_comp_real.policy_io", "state": args.state, "state_dim": state_dim(args.state),
        "env_state": args.env_state, "images": cameras,
        "files": [str(p) for p in args.files], "sources": sorted(keep),
        "law_slope": ({"key": LAW_KEY, "kind": "steady", "unit": "rad/N", "formula": "-J_f^+(q) n_f / K",
                       "urdf": str(model.urdf)}
                      if model is not None else None),
        "precontact": ({"key": PRE_KEY, "contact": "any fingertip force > 0", "unit": "samples"}
                       if args.precontact else None),
        "matched_attrs": {k: np.asarray(v).tolist() for k, v in (first or {}).items()}}, indent=1, default=str))

    # --- load it back and compare ---------------------------------------------------------------------
    check = LeRobotDataset(args.repo_id, root=root)
    n_frames = sum(s["samples"] for s in sources)
    print(f"\n[check] loaded back: {check.num_episodes} episodes, {check.num_frames} frames "
          f"(expected {len(sources)}, {n_frames})")
    ok = check.num_episodes == len(sources) and check.num_frames == n_frames
    worst, worst_img, i = 0.0, 0.0, 0
    for s in sources:
        with h5py.File(s["file"], "r") as f:
            ep = read_demo(f["data"][s["demo"]], args.state, args.env_state, cameras, model)
            for t in (0, s["samples"] // 2, s["samples"] - 1):
                item = check[i + t]
                worst = max(worst, float(np.abs(item["observation.state"].numpy() - ep["state"][t]).max()),
                            float(np.abs(item["action"].numpy() - ep["action"][t]).max()))
                if model is not None:
                    worst = max(worst, float(np.abs(item[LAW_KEY].numpy() - ep["law_slope"][t]).max()))
                if args.precontact:
                    worst = max(worst, float(np.abs(item[PRE_KEY].numpy() - ep["precontact"][t:t + 1]).max()))
                if args.env_state != "none":
                    worst = max(worst, float(np.abs(item["observation.environment_state"].numpy() - ep["env"][t]).max()))
                for c in cameras:
                    img = item[f"observation.images.{c}"].numpy()            # (C, H, W) float 0..1
                    ref = decode(ep["images"][c][t]).transpose(2, 0, 1) / 255.0
                    worst_img = max(worst_img, float(np.abs(img - ref).max()))
                ok &= int(item["episode_index"]) == s["episode"] and int(item["frame_index"]) == t
        i += s["samples"]
    ok &= worst == 0.0 and worst_img < 1e-6
    print(f"[check] largest difference to the HDF5 data: {worst:.2e}" + (f", images {worst_img:.2e}" if cameras else ""))
    st = check.meta.stats["observation.state"]
    print(f"[check] log10 K (last state number): mean {float(st['mean'][-1]):.3f}, std {float(st['std'][-1]):.3f}; "
          f"K per episode: {sorted({s['stiffness'] for s in sources})}")
    if model is not None:
        report_slopes(model, law_stats)
    if args.precontact:
        report_precontact(pre_stats, fps_, args.chunk)
    print(f"\n[convert] {'DATASET OK' if ok else 'CHECK FAILED'}: {root.resolve()}")
    return 0 if ok else 1


def report_precontact(pre_stats: list, fps: int, chunk: int) -> None:
    """When the first contact comes per K, and how much of the training the K-invariance mask covers:
    the share of (sample, chunk element) pairs before the contact, of all pairs with a real action."""
    print(f"\n[pre] observation.precontact_steps: first contact (any fingertip force > 0) and the mask's coverage "
          f"(chunk {chunk})")
    by_K: dict[float, list] = {}
    for K, c, T in pre_stats:
        by_K.setdefault(K, []).append((c, T))
    for K in sorted(by_K):
        v = by_K[K]
        c = np.array([x[0] for x in v], float)
        never = int(sum(x[0] >= x[1] for x in v))
        masked = total = 0
        for ci, T in v:
            for t in range(T):
                n = min(chunk, T - t)                              # real (unpadded) chunk elements
                total += n
                masked += min(n, max(ci - t, 0))
        print(f"      K = {K:5g}: first contact after {np.median(c) / fps:.2f} s (median; "
              f"{np.min(c) / fps:.2f}-{np.max(c) / fps:.2f}), never {never}/{len(v)}; "
              f"pairs before the contact {100.0 * masked / max(total, 1):.1f} %")


def report_slopes(model, law_stats: list) -> None:
    """The size of the law's slopes per finger (largest |slope| of its joints, rad/N), in contact
    (force > 0.3 N) and free, and as fingertip motion along the pad normal per K (mm/N): the check
    that the stored targets are what the law says, and whether open-hand samples dominate."""
    from tunable_comp_real.law_slope import fingertip_slopes
    print("\n[law] observation.law_slope: largest |d q_cmd / d F| of each finger's joints [rad/N], median / 99 %")
    print(f"      {'finger':8s} {'in contact':>16s} {'free':>16s}   blocked joints")
    by_K: dict[float, list] = {}
    for i, f in enumerate(FINGERS):
        sl = model.finger_slice(f)
        con, free, blk, tot = [], [], 0, 0
        for K, s, q, F, cp in law_stats:
            m = np.abs(s[:, sl]).max(axis=1)
            con.append(m[F[:, i] > 0.3])
            free.append(m[F[:, i] <= 0.3])
            blk += int((s[:, sl] == 0).sum())
            tot += s[:, sl].size
        con, free = np.concatenate(con), np.concatenate(free)
        fmt = lambda x: f"{np.median(x):6.2f} / {np.percentile(x, 99):5.2f}" if x.size else f"{'-':>16s}"
        print(f"      {f:8s} {fmt(con):>16s} {fmt(free):>16s}   {100.0 * blk / tot:5.1f} %")
    for K, s, q, F, cp in law_stats:
        step = max(1, len(q) // 50)                 # 50 samples per episode are enough for the check
        by_K.setdefault(K, []).append(fingertip_slopes(model, q[::step], s[::step], cp) * 1000.0)
    print("[law] as fingertip motion along the pad normal [mm/N], median over unblocked samples (law: -1000/K):")
    for K in sorted(by_K):
        tip = np.concatenate(by_K[K])
        cells = []
        for i, f in enumerate(FINGERS):
            v = tip[:, i][tip[:, i] != 0]
            cells.append(f"{f} {np.median(v):6.2f}" if v.size else f"{f}   -")
        print(f"      K = {K:5g}: {'  '.join(cells)}   (law {-1000.0 / K:.2f})")


if __name__ == "__main__":
    raise SystemExit(main())