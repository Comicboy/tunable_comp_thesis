#!/usr/bin/env python3
"""Offline checks of scripts/real/replay_real.py (no robot, no hand, no glove).

    python scripts/real/test_replay_real.py --urdf <right.urdf>

Uses test_rollout_real.py's fakes (joint-space arm whose TCP height follows shoulder_lift, the
session test's glove that presses thumb + index while the hand is commanded closed, his real
JointLimiter, our TactileFingertipAdmittance with K = inf). A synthetic "demo" of 6 s: the hand
closes over 2 s, then shoulder_lift rises 0.2 rad (TCP +20 cm) over 2 s, then holds.

  1. at GO the hand command is the demo's own first hand command (not the median start pose);
  2. the i-th policy step gets the i-th recorded action: hand commands sent = recorded, in order;
  3. the arm ends at the last recorded target; after the recording the last action is held;
  4. the closed hand + lift ends the episode by the recorder's rule (automatic success);
  5. results.json: the demo's name, its recorded values and the replayed hold forces;
  6. a rollout episode as the source (2026-12-13): a fake rollout folder (results.json + episode npz)
     is read back: the replies in order, K, the start pose that rollout used, the closure index;
  7. --freeze-hand-after: replaying it with the hand frozen 0.5 s after the closure, every hand
     command from then on is the one of that moment, while the arm still ends at the last target.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from quest_teleop2.config import SafetyCfg
from quest_teleop2.robot.safety import JointLimiter
from quest_teleop2.tactile.contact import FingerRegions
from tunable_comp_real.admittance import AdmittanceParams
from tunable_comp_real.episodes import SuccessDetector, SuccessParams
from tunable_comp_real.hand_model import HandModel
from tunable_comp_real.tactile_admittance import TactileFingertipAdmittance

HERE = Path(__file__).resolve().parent
results: list[tuple[bool, str]] = []


def check(ok: bool, text: str) -> None:
    results.append((bool(ok), text))


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rep = load("replay_real")
tr = load("test_rollout_real")          # its fakes (and, through it, test_session's)


def synthetic_demo(model: HandModel) -> dict:
    T = 150                                                     # 6 s at 25 Hz
    t = np.arange(T) / 25.0
    lo, hi = model.command_lower, model.upper
    u_open, u_closed = np.full(20, 0.08), np.full(20, 0.9)
    s = np.clip(t / 2.0, 0, 1)[:, None]
    u = u_open + (u_closed - u_open) * s                       # closes over 2 s
    arm = np.tile(tr.HOME_Q, (T, 1))
    arm[:, 1] += 0.2 * np.clip((t - 2.0) / 2.0, 0, 1)            # lifts 20 cm from 2 to 4 s
    hand_rad = lo + u * (hi - lo)
    return {"name": "synthetic:0", "K": 100.0, "action": np.c_[arm, hand_rad], "start_u": u[0].copy(),
            "duration_s": T / 25.0, "u": u,
            "recorded": {"grasp_z_mm": 300.0, "grasp_t_s": 1.0, "hold_force_mean": [0.1, 0.8, 0.2, 0.0, 0.0]}}


def fake_rollout(folder: Path, demo: dict, model: HandModel) -> None:
    """A rollout folder as rollout_real.py writes it, holding the synthetic demo as one episode (index 4)."""
    folder.mkdir(parents=True)
    A = demo["action"]
    n = len(A)
    st = np.arange(n) / 25.0
    tick_t = np.arange(5 * n) * tr.DT
    i = np.minimum(np.arange(5 * n) // 5, n - 1)
    hand_q = A[i, 6:]                                            # the measured hand = the command (fake)
    tcp = np.zeros((5 * n, 6))
    tcp[:, 2] = 0.30 + (A[i, 1] - tr.HOME_Q[1])
    np.savez_compressed(folder / "episode_4.npz", stiffness=100.0, outcome="success", sample_t=st,
                        sample_action=A.astype(np.float32), tick_t=tick_t, hand_q=hand_q, tcp_pose=tcp,
                        force=np.zeros((5 * n, 5)), hand_u_sent=np.tile(demo["u"][0], (5 * n, 1)))
    (folder / "results.json").write_text(json.dumps({
        "settings": {"start_pose_u": demo["u"][0].tolist()},
        "episodes": [{"episode": 4, "stiffness": 100.0, "outcome": "success"}]}))


def run_replay(model, args, items, tmp: Path, tag: str):
    """One ReplayRollout over `items` on fresh fake hardware; returns the output folder and the arm's last q."""
    op, clock = tr.ts.Operator(), tr.ts.Clock()
    tips = FingerRegions.load(args.regions)
    gripper = tr.ts.FakeStreamHand((model.lower, model.upper))
    filt = TactileFingertipAdmittance(tr.ts.FakeGlove(tips, op), gripper, model, tips, AdmittanceParams(),
                                      regions_path=args.regions, ticks_per_record=5)
    filt.set_stiffness(np.inf)
    arm = tr.FakeArm(clock, op, gripper)
    out = tmp / tag
    r = rep.ReplayRollout(arm=arm, gripper=gripper, hand_filter=filt, limiter=JointLimiter(SafetyCfg(), tr.DT),
                          policy=rep.ReplayPolicy(), keyboard=tr.FakeKeyboard(op), rig=None, cameras=[],
                          env_kind="none", success=SuccessDetector(SuccessParams()), time_limit_s=60.0,
                          settle_s=0.2, ticks_per_record=5, dt=tr.DT, out_dir=out, late_limit_s=1.0,
                          start_u=np.full(20, 0.1), park_s=0.01, clock=clock, extra_s=3.0)
    seen = {}

    def script():
        def wait(cond, limit=20000):
            for _ in range(limit):
                if cond():
                    return
                yield
            raise TimeoutError("script waited too long")
        for _ in items:
            yield from wait(lambda: r.phase == "waiting")
            op.keys.append(" ")
            yield from wait(lambda: r.phase == "done")
            seen["q_end"] = arm.q.copy()
            for _ in range(5):
                yield
            op.keys.append("h")
            for _ in range(5):
                yield
    arm.script = script()
    with contextlib.redirect_stdout(io.StringIO()):
        r.replay(items, {"replay": [it["name"] for it in items]})
    return out, seen.get("q_end")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", type=Path, required=True)
    ap.add_argument("--regions", type=Path, default=Path("config/real/glove_tip_regions.yaml"))
    args = ap.parse_args()
    model = HandModel(args.urdf)
    demo = synthetic_demo(model)

    op, clock = tr.ts.Operator(), tr.ts.Clock()
    tips = FingerRegions.load(args.regions)
    gripper = tr.ts.FakeStreamHand((model.lower, model.upper))
    filt = TactileFingertipAdmittance(tr.ts.FakeGlove(tips, op), gripper, model, tips, AdmittanceParams(),
                                      regions_path=args.regions, ticks_per_record=5)
    filt.set_stiffness(np.inf)
    arm = tr.FakeArm(clock, op, gripper)
    policy = rep.ReplayPolicy()
    sent_hand: list[np.ndarray] = []
    orig_command = gripper.command

    def spy(u):
        sent_hand.append(np.asarray(u, float).copy())
        return orig_command(u)
    gripper.command = spy

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "replay"
        r = rep.ReplayRollout(arm=arm, gripper=gripper, hand_filter=filt, limiter=JointLimiter(SafetyCfg(), tr.DT),
                              policy=policy, keyboard=tr.FakeKeyboard(op), rig=None, cameras=[], env_kind="none",
                              success=SuccessDetector(SuccessParams()), time_limit_s=60.0, settle_s=0.2,
                              ticks_per_record=5, dt=tr.DT, out_dir=out, late_limit_s=1.0,
                              start_u=np.full(20, 0.1), park_s=0.01, clock=clock, extra_s=3.0)
        seen = {}

        def script():
            def wait(cond, limit=20000):
                for _ in range(limit):
                    if cond():
                        return
                    yield
                raise TimeoutError("script waited too long")
            yield from wait(lambda: r.phase == "waiting")
            op.keys.append(" ")
            yield from wait(lambda: r.phase == "running")
            seen["u_at_go"] = r.u_hand.copy()
            seen["n_sent_at_go"] = len(sent_hand)
            yield from wait(lambda: r.phase == "done")
            seen["q_end"] = arm.q.copy()
            for _ in range(5):
                yield
            op.keys.append("h")
            for _ in range(5):
                yield
        arm.script = script()
        with contextlib.redirect_stdout(io.StringIO()):
            r.replay([demo], {"replay": [demo["name"]]})

        u_go = seen.get("u_at_go")
        check(u_go is not None and np.allclose(u_go, demo["start_u"], atol=1e-9),
              "1. at GO the hand command is the demo's own first command")
        ep = np.load(out / "episode_0.npz")
        A = ep["sample_action"]
        n = len(A)
        T = len(demo["action"])
        k = min(n, T)
        check(n > 10 and np.allclose(A[:k], demo["action"][:k], atol=1e-6)
              and (n <= T or np.allclose(A[T:], demo["action"][-1], atol=1e-6)),
              f"2. policy step i got recorded action i ({n} steps, recording {T}; later steps the last one)")
        u_sent = ep["hand_u_sent"]
        def changes(seq):
            out = [seq[0]]
            for u in seq[1:]:
                if not np.allclose(u, out[-1], atol=1e-9):
                    out.append(u)
            return np.asarray(out)
        sent_seq, rec_seq = changes(u_sent), changes(demo["u"])      # recorded u[0] = the start pose
        m = min(len(sent_seq), len(rec_seq))
        check(m > 10 and len(sent_seq) == len(rec_seq) and np.allclose(sent_seq[:m], rec_seq[:m], atol=1e-6),
              f"2. hand commands sent = the recorded ones, in order ({len(sent_seq)} distinct commands, "
              f"recorded {len(rec_seq)})")
        q_end = seen.get("q_end")
        last = demo["action"][min(n, len(demo["action"])) - 1, :6]
        check(q_end is not None and np.allclose(q_end, last, atol=1e-6), "3. the arm ends at the recorded target")
        res = json.loads((out / "results.json").read_text())
        e = res["episodes"][0]
        check(e["outcome"] == "success" and e["success_source"] == "auto",
              f"4. closed hand + lift: {e['outcome']} ({e['success_source'] or e['reason']})")
        check(e.get("demo") == "synthetic:0" and "recorded" in e and len(e.get("hold_force_mean", [])) == 5,
              "5. results.json holds the demo, its recorded values and the replayed hold forces")
        # 3b. past the recording the last action is held: a policy over-asked returns the last row
        p = rep.ReplayPolicy()
        p.load(demo["action"][:3])
        p.submit({"cmd": "reset"}), p.take()
        got = []
        for _ in range(5):
            p.submit({"cmd": "act"})
            got.append(p.take()["action"])
        check(np.allclose(got[2:], demo["action"][2]), "3. after the recording the last action is held")

        # 6. a rollout episode as the source
        src = Path(tmp) / "fake_rollout"
        fake_rollout(src, demo, model)
        it = rep.read_source(f"{src}:4")
        clo = demo["action"][:, 6:][:, rep.INDEX_FLEX].mean(axis=1)
        check(np.allclose(it["action"], demo["action"], atol=1e-6) and it["K"] == 100.0
              and np.allclose(it["start_u"], demo["u"][0]) and it["close_i"] == int(np.flatnonzero(clo > rep.GRASP_RAD)[0]),
              f"6. rollout episode read back: replies in order, K, start pose, closure at reply {it['close_i']}")
        # 7. frozen hand
        fz = rep.freeze_hand(it, 0.5)
        out7, q_end7 = run_replay(model, args, [fz], Path(tmp), "frozen")
        ep7 = np.load(out7 / "episode_0.npz")
        A7 = ep7["sample_action"]
        k = fz["freeze_i"]
        hand_after = A7[k:, 6:]
        check(len(A7) > k + 10 and np.allclose(hand_after, it["action"][k, 6:], atol=1e-6)
              and np.allclose(A7[:k, 6:], it["action"][:k, 6:], atol=1e-6),
              f"7. hand frozen from reply {k} (closure {it['close_i']} + 0.5 s): every later hand command equal")
        check(q_end7 is not None and np.allclose(q_end7, it["action"][-1, :6], atol=1e-6),
              "7. ... while the arm still ends at the last recorded target")

    for ok, text in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    bad = sum(not ok for ok, _ in results)
    print("\nall checks passed" if not bad else f"\n{bad} CHECK(S) FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())