"""TickLog: every servo tick of a teleoperation session, input and output side by side (diagnostics).

The recorder only writes demos that succeed. For tests where nothing is meant to succeed -- holding
still to measure drift, grasp tests, the chatter test -- RealTeleopSession can also log every 8 ms
tick here, from start to quit, saved as one .npz (record_real.py --log PATH):

  input   what the operator does: Quest wrist pose and all 25 tracked hand joints (XR frame),
          tracking age, gate pinch, the finger references after retargeting (rad);
  output  what the robot does: the arm's commanded TCP pose (after the safety limiter), its measured
          TCP pose and joints, the measured finger angles, the finger commands (rad) and the motor
          currents (A);
  glove   the raw 24 x 32 frame the hand filter used this tick and its sequence number (a frame
          repeats on ticks where no new one arrived: the glove streams at ~117 Hz, the loop runs at
          125 Hz), and the fingertip forces the filter made of it. With the raw frames, the contact
          filter can be re-run offline with any fingertip map or noise floor (deduplicate on
          glove_seq); the rest is relearned within the logged ticks, so its frames are in the log too;
  state   time, episode phase, engaged, clutch, tick interval.

Comparing input with output separates where a drift comes from (scripts/real/drift_report.py).
The session logs at the start of a tick, before this tick's commands: the commanded values (TCP
target, finger references and commands, forces, glove frame) are those of the previous tick; the
measurements (TCP pose, joints, finger angles, currents) and the Quest sample are this tick's.

Kept in memory until saved: about 3.5 kB per tick (the glove frame as float16, 1.5 kB), i.e. about
25 MB per minute; the saved file is compressed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Logged per tick: name -> shape (one row per tick).
FIELDS = {
    "t": (),                       # s, monotonic
    "phase": (),                   # 0 waiting at home, 1 episode, 2 done, 3 finished, 4 settling
    "engaged": (),                 # 0/1
    "clutch": (),                  # 0/1, the arm follows the hand this tick
    "gate_pinch": (),              # 0/1, left pinch held
    "hand_tracked": (),            # 0/1
    "hand_age": (),                # s since the newest right-hand sample
    "wrist_pos": (3,),             # m, XR frame (operator)
    "wrist_quat": (4,),            # xyzw, XR frame (operator)
    "hand_joints": (25, 3),        # m, XR frame: all 25 tracked right-hand joints (what the finger
                                   # retargeter gets; scripts/real/retarget_replay.py replays them)
    "tcp_target": (6,),            # commanded TCP pose (limiter output), base frame, rotvec
    "tcp_pose": (6,),              # measured TCP pose
    "arm_q": (6,),                 # measured arm joints, rad
    "hand_q_ref": (20,),           # finger references after retargeting, rad
    "hand_q_cmd": (20,),           # finger commands (admittance output), rad
    "hand_q": (20,),               # measured finger angles, rad
    "hand_current": (20,),         # measured motor currents, A (the driver's effort; limit --hand-current)
    "force": (5,),                 # fingertip forces (glove units or N)
    "glove": (24, 32),             # raw glove frame the filter last used (as recorded in demos: obs tactile)
    "glove_seq": (),               # its sequence number
    "tick_interval": (),           # s
    "selected": (),                # press_session.py: the finger being calibrated (0 thumb .. 4 little), nan = none
    "mark": (),                    # press_session.py: 1 SPACE (pressed right after letting go: "a press ended"),
                                   # 2 g (the glove rest is relearned from this tick on), else 0
}

#: Fields not stored as float64 (memory: the glove frame is 768 values per tick).
DTYPES = {"glove": np.float16}


class TickLog:
    """Rows appended per tick; save() writes one array per field (T, *shape)."""

    def __init__(self) -> None:
        self._rows: dict[str, list[np.ndarray]] = {k: [] for k in FIELDS}
        self.meta: dict[str, object] = {}

    def __len__(self) -> int:
        return len(self._rows["t"])

    def add(self, **values) -> None:
        """One tick. Missing or None fields are stored as nan."""
        for key, shape in FIELDS.items():
            v = values.get(key)
            dtype = DTYPES.get(key, np.float64)
            row = (np.full(shape, np.nan, dtype) if v is None
                   else np.asarray(v, dtype=float).reshape(shape).astype(dtype))
            self._rows[key].append(row)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: (np.stack(v) if v else np.zeros((0, *FIELDS[k]), DTYPES.get(k, np.float64)))
                  for k, v in self._rows.items()}
        meta = {f"meta_{k}": np.asarray(v) for k, v in self.meta.items()}
        np.savez_compressed(path, **arrays, **meta)
        return path