"""RealTeleopSession: the supervisor's TeleopSession with our episode flow (record_real.py).

Subclassed, not edited (option A', notes section 4). His loop, safety layer, retargeting,
recording alignment and hand_filter slot run unchanged; this class adds the episode flow agreed
with Balázs on 2026-11-26, modelled on the simulation's scripts/teleop/teleop_lift.py:

  home (h)   fingers ramped to the neutral pose with the servo stopped (so a held cube drops from
             low height), then his go_home (arm to home_q, force sensor zeroed, anchor dropped,
             limiter reset); then the glove rest is relearned (touch nothing for 2 s), a new K is
             drawn and set, hidden, and the arm stays disengaged.
  start      left pinch held >= 0.5 s, then release (as the sim's start gate). Needs the glove
             ready and the left hand tracked throughout; a shorter "pinch" (2026-12-01: the Quest
             reported a 0.22 s one from a relaxed hand) does not count. SPACE is ignored while
             waiting, so it cannot skip the gate.
  settle     (rest_at_start, default; Balázs 2026-12-01) the release engages (arm and fingers
             follow; his loop eases the fingers into the operator's pose over 0.8 s), then after
             settle_s more the glove rest is relearned at that pose (2 s): the operator holds the
             hand open, still and touching nothing. Recording starts when the glove is ready again.
             Why: the rest learned at home is taken at the neutral pose; the fingers then move to
             the operator's pose and the glove folds differently (2026-12-01: the ring read 0.23
             from that move alone, for the whole episode). A lost right hand while settling goes
             home (nothing recorded). Without rest_at_start the release starts recording at once.
  success    SuccessDetector (episodes.py): index + middle in contact and the TCP >= 15 cm above
             the episode's lowest point for 3 s -> the demo is saved by itself. Teleop stays live
             and unrecorded: put the cube down, let go, h.
  s          manual success (2026-12-06, Balázs): saves the running episode as a success when the
             glove misses the grasp; each demo stores which way it was saved (success_source
             "auto" / "manual") and the lift and grasp state at that moment.
  r          discard the episode (if one runs) and go home. Also on the time limit and when the
             right hand's tracking is lost (his session then opens the hand: the demo is spoilt).
  d          delete the last demo saved in this session.
  t, f       off: episodes start with the gate; failures are not saved.
  q          quit (his).

Why these methods:
  * _handle_events(snap, state) is his only method called every tick with both the Quest snapshot
    (clutch, gate pinch, hand) and the robot state (TCP pose), at the point where his own episode
    starts happen, before the arm and hand are commanded. Ours runs his, then the episode logic.
  * go_home is his `h`; ours wraps it.
  * key_hook (his extension point) handles the keys; `d` is added to KEYS.
  * _print_status is replaced by a line with our episode state; nothing on it reveals K.
  * force_port (2026-12-10): every tick's fingertip forces go to a local display
    (force_stream.py, scripts/real/force_display.py), for whoever applies the perturbations.
  * his WristRetargeter is replaced by WristPivotRetargeter (wrist_pivot.py): the operator's wrist
    drives the robot hand's wrist, not the TCP (as the sim's --ik_point wrist; 2026-11-26). Its
    offset starts at zero (exactly his behaviour); record_real.py sets it once the arm has read the
    pendant's TCP at connect (retargeter.set_offset).
While waiting at home the hand holds the neutral pose: the frozen branch of his loop repeats the
last reference, which is set to the neutral pose here, and his tracking-lost fallback (the open
pose) is replaced by the neutral pose until the episode starts.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable

import numpy as np

from quest_teleop2.teleop.session import TeleopSession

from .episodes import StiffnessRecorders, SuccessDetector, draw_stiffness, k_name
from .force_stream import ForceSender
from .ticklog import TickLog
from .wrist_pivot import WristPivotRetargeter

_log = logging.getLogger(__name__)

WAITING, SETTLING, RECORDING, DONE, FINISHED = "waiting", "settling", "recording", "done", "finished"
PHASE_CODE = {WAITING: 0, RECORDING: 1, DONE: 2, FINISHED: 3, SETTLING: 4}   # 4: added 2026-12-01
#: Settling gives up (and goes home) if the glove is not ready this long after the rest started.
SETTLE_TIMEOUT_S = 5.0

#: Block letters for the terminal messages the operator must not miss (5 rows each).
_FONT = {
    "H": ["█   █", "█   █", "█████", "█   █", "█   █"],
    "O": [" ███ ", "█   █", "█   █", "█   █", " ███ "],
    "L": ["█    ", "█    ", "█    ", "█    ", "█████"],
    "D": ["████ ", "█   █", "█   █", "█   █", "████ "],
    "S": [" ████", "█    ", " ███ ", "    █", "████ "],
    "T": ["█████", "  █  ", "  █  ", "  █  ", "  █  "],
    "I": ["█████", "  █  ", "  █  ", "  █  ", "█████"],
    "G": [" ████", "█    ", "█  ██", "█   █", " ███ "],
    "U": ["█   █", "█   █", "█   █", "█   █", " ███ "],
    "C": [" ████", "█    ", "█    ", "█    ", " ████"],
    "E": ["█████", "█    ", "████ ", "█    ", "█████"],
    "N": ["█   █", "██  █", "█ █ █", "█  ██", "█   █"],
    " ": ["   "] * 5,
}
YELLOW, GREEN, RESET = "\033[1;33m", "\033[1;32m", "\033[0m"


def big_text(text: str, colour: str = "") -> str:
    """text (letters of _FONT only) as 5 rows of block letters, framed by blank lines."""
    rows = ["  ".join(_FONT[c][r] for c in text.upper()) for r in range(5)]
    return "\n\n" + "\n".join(f"{colour}    {row}{RESET if colour else ''}" for row in rows) + "\n"


class RealTeleopSession(TeleopSession):
    """TeleopSession + home / pinch-release start / automatic success / hidden K per episode."""

    KEYS = {**TeleopSession.KEYS, "d": "delete_last"}

    def __init__(self, *args, k_values: list[float], success: SuccessDetector,
                 rng: np.random.Generator | None = None, time_limit_s: float = 60.0,
                 park_s: float = 1.0, show_k: bool = False,
                 episode_attrs: dict[str, object] | None = None,
                 clock: Callable[[], float] = time.monotonic, tick_log: TickLog | None = None,
                 pinch_hold_s: float = 0.5, rest_at_start: bool = True, settle_s: float = 1.0,
                 force_port: int = 0, **kwargs) -> None:
        """Arguments of TeleopSession, plus:
        k_values: the stiffnesses drawn from [N/m]; success: the success check;
        time_limit_s: an episode running longer is discarded; park_s: finger ramp to neutral;
        show_k: print K (practice only); episode_attrs: stored with every demo (cube spot,
        hand cutoff, ...); clock: monotonic seconds (replaceable for offline tests);
        tick_log: if given, every tick is logged into it (diagnostics, ticklog.py);
        pinch_hold_s: how long the left pinch must be held before its release starts an episode;
        rest_at_start: after the release, relearn the glove rest at the operator's pose before
        recording; settle_s: wait this long after the fingers' 0.8 s ease-in before learning it;
        force_port: if > 0, every tick's forces and phase go to 127.0.0.1:force_port (force_stream.py).
        The recorder, if any, must be a StiffnessRecorders; the hand_filter is required."""
        super().__init__(*args, **kwargs)
        # His loop calls self.retargeter.anchor / target / clear; ours pivots about the hand's wrist.
        self.retargeter = WristPivotRetargeter(self.teleop_cfg.retarget)
        if self.hand_filter is None:
            raise ValueError("RealTeleopSession needs the hand_filter (TactileFingertipAdmittance)")
        if self.recorder is not None and not isinstance(self.recorder, StiffnessRecorders):
            raise TypeError("the recorder must be a StiffnessRecorders (one file per K)")
        self.k_values = [float(k) for k in k_values]
        self.success = success
        self.rng = rng or np.random.default_rng()
        self.time_limit_s = time_limit_s
        self.park_s = park_s
        self.show_k = show_k
        self.episode_attrs = dict(episode_attrs or {})
        self.clock = clock
        self.tick_log = tick_log
        self.key_hook = self._on_key
        self.phase = WAITING
        self.k: float | None = None
        self.episodes_started = 0
        self._open_pose = self._hand_open_pose.copy()   # his tracking-lost fallback, restored at start
        self._seen_pinch = False
        self.pinch_hold_s = pinch_hold_s
        self._pinch_since: float | None = None
        self.rest_at_start = rest_at_start
        self.settle_s = settle_s
        self._t_engage = 0.0
        self._rest_started = False
        self._t_home = self._t_start = 0.0
        self._late0 = 0
        self.force_tx = ForceSender(force_port) if force_port > 0 else None

    @property
    def recording(self) -> bool:
        return self.recorder is not None and self.recorder.is_recording

    # -- home ------------------------------------------------------------------------------------ #

    def prepare(self) -> None:
        """At home, before the next episode: relearn the glove rest, draw K, wait for the gate.
        Call once after the script's own first homing (hand parked, servo started), before run()."""
        neutral = np.asarray(self.gripper.neutral_pose, dtype=np.float64).reshape(-1)
        # His loop repeats the last reference while frozen, and opens the hand when tracking is
        # lost; at home both should hold the neutral pose the hand was parked in.
        self._last_reference = neutral.copy()
        self._last_gripper_cmd = neutral.copy()
        self._hand_open_pose = neutral.copy()
        self.engaged = False
        self._seen_pinch = False
        self._pinch_since = None
        self.success.reset()
        self.hand_filter.learn_rest()
        self._t_home = self.clock()
        if self.recorder is not None and self.recorder.targets_reached:
            self.phase = FINISHED
            print(f"\n  all demos recorded ({self.recorder.summary()}); q quits")
            self.server.banner("all demos recorded", "ok")
            return
        missing = self.recorder.missing if self.recorder is not None else None
        self.k = draw_stiffness(self.k_values, missing, self.rng)
        self.hand_filter.set_stiffness(self.k)
        if self.recorder is not None:
            self.recorder.select(self.k)
        self.phase = WAITING
        shown = f" K = {k_name(self.k)} N/m." if self.show_k else ""
        print(f"\n  at home.{shown} Glove: learning its rest, touch nothing. "
              "Then place the cube; left pinch + release starts the episode.")
        self.server.banner("touch nothing, then pinch + release", "idle")

    def go_home(self) -> None:
        """Fingers to neutral (servo stopped), his go_home, then prepare() the next episode."""
        if self.recording:
            self._discard("homing")
        print("\n  parking the fingers...", end="", flush=True)
        self.arm.stop_servo()     # ramp_to blocks; the RTDE watchdog only counts while servoing
        self.gripper.ramp_to(self.gripper.neutral_pose, seconds=self.park_s)
        super().go_home()         # his: rehome (servo stopped: moves, zeros the force sensor), clear
        self.arm.start_servo()    # anchor, reset limiter + pinch, mark the tick stale
        self.prepare()

    # -- the episode, every tick ----------------------------------------------------------------- #

    def _handle_events(self, snap, state) -> None:
        super()._handle_events(snap, state)
        if self.tick_log is not None:
            self._log_tick(snap, state)
        if self.force_tx is not None:
            self.force_tx.send(self.clock(), self.hand_filter.force, PHASE_CODE[self.phase])
        if self.phase == WAITING:
            self._wait_for_gate(snap)
        elif self.phase == SETTLING:
            self._settle(snap)
        elif self.phase == RECORDING:
            self._check_episode(snap, state)

    def _log_tick(self, snap, state) -> None:
        hf, hand = self.hand_filter, snap.hand
        self.tick_log.add(
            t=self.clock(), phase=PHASE_CODE[self.phase], engaged=self.engaged, clutch=snap.clutch,
            gate_pinch=snap.gate_pinching, hand_tracked=hand is not None, hand_age=snap.hand_age,
            wrist_pos=None if hand is None else hand.wrist_pos,
            wrist_quat=None if hand is None else hand.wrist_quat,
            hand_joints=None if hand is None else hand.joints,   # 25 tracked joints: retargeting replay
            tcp_target=self.limiter.last_command, tcp_pose=state.actual_tcp_pose, arm_q=state.actual_q,
            hand_q_ref=hf.law.q_ref, hand_q_cmd=hf.law.q_cmd, hand_q=hf.q,
            hand_current=self.gripper.currents(),       # as of the filter's state() read this tick
            force=hf.force, glove=hf.pressure, glove_seq=hf._seq, tick_interval=hf.tick_interval)

    def _wait_for_gate(self, snap) -> None:
        """Left pinch held >= pinch_hold_s, then release, glove ready, left hand tracked -> start."""
        if not self.hand_filter.ready:
            self._seen_pinch, self._pinch_since = False, None
            return
        # DualHandInput reports the gate pinch whether engaged or not; its age is controller_age.
        gate_fresh = snap.gate_hand is not None and snap.controller_age < 0.3
        if not gate_fresh:                       # left hand lost: start over
            self._seen_pinch, self._pinch_since = False, None
            return
        if snap.gate_pinching:
            now = self.clock()
            if self._pinch_since is None:
                self._pinch_since = now
            if now - self._pinch_since >= self.pinch_hold_s:
                self._seen_pinch = True          # held long enough: its release starts
        else:
            self._pinch_since = None
            if self._seen_pinch:
                self._engage() if self.rest_at_start else self._start()

    def _engage(self) -> None:
        """Gate passed: engage now, record once the glove rest has been relearned at this pose."""
        self.engaged = True                  # the clutch rises next tick: anchor + 0.8 s finger ease
        self.phase = SETTLING
        self._t_engage = self.clock()
        self._rest_started = False
        print(big_text("HOLD STILL", YELLOW))
        print("  engaged: hold your hand open and still, touch nothing (glove rest at your pose); "
              "recording starts at GO")
        self.server.banner("hold still, touch nothing", "warn")

    def _settle(self, snap) -> None:
        """Ease-in, settle_s, then the rest (2 s); recording starts when the glove is ready."""
        if snap.hand is None:
            print("\n  right hand lost while settling: home")
            self.go_home()
            return
        waited = self.clock() - self._t_engage
        if not self._rest_started:
            if waited >= self.ENGAGE_EASE_S + self.settle_s:
                self.hand_filter.learn_rest()     # not ready (forces 0) until it has its frames
                self._rest_started = True
            return
        if self.hand_filter.ready:
            self._start()
        elif waited > self.ENGAGE_EASE_S + self.settle_s + SETTLE_TIMEOUT_S:
            print("\n  the glove did not become ready after its rest: home")
            self.go_home()

    def _start(self) -> None:
        now = self.clock()
        self._hand_open_pose = self._open_pose.copy()
        self.success.reset()
        if self.recorder is not None:
            self.recorder.pending = {**self.episode_attrs, "idle_s": now - self._t_home,
                                     "k_values": np.asarray(self.k_values, float),
                                     "k_hidden": not self.show_k,
                                     "time_limit_s": float(self.time_limit_s),
                                     "teleop_pivot_offset_m": self.retargeter.offset,
                                     "rest_at_start": bool(self.rest_at_start),
                                     "settle_s": float(self.settle_s) if self.rest_at_start else float("nan")}
            self._start_episode()            # his: checks the glove and cameras, resets the tick
            if not self.recorder.is_recording:
                if self.phase == SETTLING:    # refused (banner says why) after engaging: home
                    self.go_home()
                else:
                    self._seen_pinch = False  # refused; wait for the next gate
                return
        self.engaged = True                  # (without settling) the clutch rises next tick: anchor + ease
        self.phase = RECORDING
        self.episodes_started += 1
        self._t_start = now
        self._late0 = self.hand_filter.late_ticks
        if self.rest_at_start:
            print(big_text("GO", GREEN))
        print("\n  episode started" + ("" if self.recorder is not None else " (practice, not recorded)"))

    def _check_episode(self, snap, state) -> None:
        now = self.clock()
        if snap.hand is None:
            self._discard("tracking lost")
            self.go_home()
            return
        if now - self._t_start > self.time_limit_s:
            self._discard(f"time limit {self.time_limit_s:g} s")
            self.go_home()
            return
        if self.success.update(self.hand_filter.force, float(state.actual_tcp_pose[2]), now):
            self._succeed(now)

    def _succeed(self, now: float, source: str = "auto") -> None:
        self.phase = DONE
        if self.recorder is None:
            print(big_text("SUCCESS", GREEN))
            print(f"  SUCCESS ({source}, practice). Put the cube down, let go, h for the next episode.")
            self.server.banner("SUCCESS", "ok")
            return
        self.recorder.set_episode_attrs(**self.success.attrs(), duration_s=now - self._t_start,
                                        late_ticks=int(self.hand_filter.late_ticks - self._late0),
                                        success_source=source, success_lift_at_save_m=self.success.lift,
                                        success_grasped_at_save=bool(self.success.grasped),
                                        success_hold_at_save_s=self.success.hold)
        n_before = self.recorder.n_saved
        self._save_episode(success=True)     # his: refuses < 10 frames, banners, haptic
        if self.recorder.n_saved > n_before:
            print(big_text("SUCCESS", GREEN))
            print(f"  SUCCESS ({source}): demo saved ({self.recorder.n_saved} in the files). "
                  "Put the cube down, let go, h for the next episode.")
        if self.recorder.targets_reached:
            self.phase = FINISHED
            print(big_text("DONE", GREEN))
            print(f"  every K has its demos ({self.recorder.summary()}): recording finished; "
                  "put the cube down, then q")

    def _discard(self, why: str) -> None:
        if self.recording:
            self._discard_episode()
            print(f"\n  episode discarded ({why})")
        elif self.phase == RECORDING:
            print(f"\n  episode ended ({why})")
        self.phase = WAITING

    # -- keys -------------------------------------------------------------------------------------- #

    def _on_key(self, action: str, state) -> bool:
        """key_hook: True consumes the key."""
        if action == "home":
            self.go_home()
        elif action == "discard":
            self._discard("r")
            self.go_home()
        elif action == "save" and self.phase == RECORDING and self.recording:
            print(f"\n  manual success (lift {100 * self.success.lift:.1f} cm, "
                  f"{'grasped' if self.success.grasped else 'glove: no grasp'})")
            self._succeed(self.clock(), source="manual")
        elif action == "save" and self.phase == RECORDING:
            self._succeed(self.clock(), source="manual")      # practice run
        elif action in ("start", "save", "save_failure"):
            self.server.banner("start: pinch + release; s saves a running episode", "bad")
        elif action == "engage" and self.phase in (WAITING, SETTLING):
            self.server.banner("pinch + release to start", "bad")
        elif action == "delete_last":
            self._delete_last()
        else:
            return False
        return True

    def _delete_last(self) -> None:
        if self.recorder is None:
            return
        if self.recording:
            self.server.banner("stop the episode first", "bad")
            return
        deleted = self.recorder.delete_last()
        if deleted is None:
            print("\n  nothing to delete (no demo saved in this session)")
            return
        where = "" if not self.show_k else f" (K = {k_name(deleted[0])}, demo_{deleted[1]})"
        print(f"\n  deleted the last saved demo{where}; {self.recorder.n_saved} in the files")
        self.server.banner("last demo deleted", "warn")
        if self.phase == FINISHED and not self.recorder.targets_reached:
            self.phase = DONE                # h starts episodes again

    # -- status line ------------------------------------------------------------------------------ #

    def _print_status(self, snap, verdict_reason: str) -> None:
        """His status line, with our episode state instead of the task label; never K."""
        now = time.monotonic()
        if now - self._last_print < 0.5:
            return
        self._last_print = now
        hand = "ok" if snap.hand is not None else "LOST"
        clutch = "MOVE" if snap.clutch else ("FRZN" if snap.gate_pinching else "off ")
        if self.phase == RECORDING:
            episode = (f"REC {self.recorder.n_frames:5d}" if self.recording else "PRACTICE ") + \
                      f" {self.clock() - self._t_start:4.1f} s" + self.success.status()
        elif self.phase == WAITING:
            episode = "home: " + ("pinch+release" if self.hand_filter.ready else "glove rest...")
        elif self.phase == SETTLING:
            episode = "HOLD STILL: " + ("glove rest..." if self._rest_started else "settling")
        elif self.phase == DONE:
            episode = "saved: cube down, h"
        else:
            episode = "finished: q"
        line = (f"[{episode}] hand:{hand:4} clutch:{clutch} {verdict_reason:<28.28}"
                f"{self._amps()}{self.hand_filter.status()}")
        print("\r" + line[:shutil.get_terminal_size((120, 24)).columns - 1], end="", flush=True)