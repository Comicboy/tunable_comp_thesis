"""What the real policy sees and outputs: one definition, used by the converter and the rollout.

    convert_real_to_lerobot.py   recorded demo  -> LeRobot dataset   (state_arrays, action_arrays)
    rollout_real.py              live robot     -> policy -> robot    (state_now, split_action)

Both sides build the policy input with the same functions from the same recorded keys, so the
state the policy is trained on and the state it gets on the robot cannot drift apart.

Layout (2026-12-06, Balázs: a localised policy, object always on one marked spot, so no object
position; the wrist camera recorded, its use in training left open):

    observation.state              (38)  arm q (6), arm q_dot (6), hand q measured (20, rad),
                                         fingertip force (5, glove's force unit), log10 K (1)
    observation.environment_state  (3)   optional: TCP position (base frame, m). ACT needs images
                                         or an environment state; without images this is it
    observation.images.<camera>          optional: the recorded JPEG frames (e.g. wrist)
    action                         (26)  [arm joint targets (6) | hand command q_cmd (20, rad)]

State kinds (2026-12-08, Balázs): "full" is the layout above; "noforce" leaves out the 5 fingertip
forces (33 numbers). Why: with the force in the state the policy can read the command off the
drive relation (q_cmd ~ q + K_q^-1 J^T F n, no K in it; the sim's partial K-swap gain); without it,
at a rigid object of fixed size, the command depth can only come from K. A control variant, not a
replacement: it reproduces the demos' behaviour but cannot react to a force it does not see.
log10 K is the last number in every kind (act_ktoken: stiffness_index = -1).

Units as the simulation (rad, m, N), hand joints in the device's finger-major order
(hand_model.FINGERS, 4 joints each). Differences from the simulation's 48 + 3:
  - fingertip force: 5 scalars (the glove measures a normal force per pad), not 15 vector
    components (the vector would only be the scalar times the pad normal from the measured joints);
    assumption of 2026-12-06, the question was left open;
  - no cube position (localised policy);
  - the hand action is the command the drives actually received (the recorded 0..1 action back in
    radians, i.e. q_cmd clipped to the command range), as the sim's q_cmd action.
"""

from __future__ import annotations

import math

import numpy as np

from .hand_model import FINGERS, HandModel

N_ARM = 6
N_HAND = 20
ACTION_DIM = N_ARM + N_HAND

#: (name, size) of every state term, in order.
STATE_TERMS = (("arm_joint_pos", N_ARM), ("arm_joint_vel", N_ARM), ("hand_joint_pos", N_HAND),
               ("fingertip_force", len(FINGERS)), ("log10_stiffness", 1))
#: Which terms each state kind contains (always in STATE_TERMS order, log10 K always last).
STATE_KINDS = {
    "full": tuple(n for n, _ in STATE_TERMS),
    "noforce": tuple(n for n, _ in STATE_TERMS if n != "fingertip_force"),
}
#: Size of the full state (the default kind).
STATE_DIM = sum(n for _, n in STATE_TERMS)
#: Environment-state choices.
ENV_STATES = {"tcp": 3, "none": 0}
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def _check_kind(kind: str) -> tuple[str, ...]:
    if kind not in STATE_KINDS:
        raise ValueError(f"unknown state kind {kind!r} (choices: {', '.join(STATE_KINDS)})")
    return STATE_KINDS[kind]


def state_dim(kind: str = "full") -> int:
    """Number of state values of a state kind (full 38, noforce 33)."""
    terms = _check_kind(kind)
    return sum(n for name, n in STATE_TERMS if name in terms)


def state_kind_from_dim(n: int) -> str | None:
    """The state kind with n values (what a policy server reports as state_dim), None if none."""
    hits = [k for k in STATE_KINDS if state_dim(k) == int(n)]
    return hits[0] if len(hits) == 1 else None


class JointRange:
    """The hand's 0..1 <-> radians map without the URDF: the command range every demo stores
    (attributes hand_q_lower = HandModel.command_lower, hand_q_upper = HandModel.upper). Same
    formulas as HandModel.to_radians / to_normalised, so either can be passed where a `model`
    is asked for."""

    def __init__(self, lower: np.ndarray, upper: np.ndarray) -> None:
        self.command_lower = np.asarray(lower, dtype=float).reshape(N_HAND)
        self.upper = np.asarray(upper, dtype=float).reshape(N_HAND)

    @classmethod
    def from_attrs(cls, attrs) -> JointRange:
        return cls(np.asarray(attrs["hand_q_lower"], float), np.asarray(attrs["hand_q_upper"], float))

    def to_radians(self, u: np.ndarray) -> np.ndarray:
        q = self.command_lower + np.asarray(u, dtype=float).reshape(N_HAND) * (self.upper - self.command_lower)
        return np.clip(q, self.command_lower, self.upper)

    def to_normalised(self, q: np.ndarray) -> np.ndarray:
        span = self.upper - self.command_lower
        return np.clip((np.asarray(q, dtype=float).reshape(N_HAND) - self.command_lower) / span, 0.0, 1.0)


def state_names(hand_joint_names: list[str], kind: str = "full") -> list[str]:
    """Readable names of the state numbers of a kind (stored in the dataset's metadata)."""
    terms = _check_kind(kind)
    names = {"arm_joint_pos": [f"{j}.pos" for j in ARM_JOINTS],
             "arm_joint_vel": [f"{j}.vel" for j in ARM_JOINTS],
             "hand_joint_pos": [f"{j}.pos" for j in hand_joint_names],
             "fingertip_force": [f"{f}.force" for f in FINGERS],
             "log10_stiffness": ["log10_stiffness"]}
    return [n for term, _ in STATE_TERMS if term in terms for n in names[term]]


def env_state_names(kind: str) -> list[str]:
    return {"tcp": ["tcp.x", "tcp.y", "tcp.z"], "none": []}[kind]


def action_names(hand_joint_names: list[str]) -> list[str]:
    return [f"{j}.target" for j in ARM_JOINTS] + [f"{j}.q_cmd" for j in hand_joint_names]


def log10_stiffness(k: float | np.ndarray) -> np.ndarray:
    """log10 K; K must be finite and positive (K = inf, admittance off, has no place in a policy
    that performs the admittance itself)."""
    k = np.asarray(k, dtype=float)
    if not np.all(np.isfinite(k)) or np.any(k <= 0):
        raise ValueError(f"the policy needs a finite positive K, got {k}")
    return np.log10(k)


def state_arrays(obs: dict[str, np.ndarray], stiffness: float, kind: str = "full") -> np.ndarray:
    """(T, state_dim(kind)) from a recorded demo's obs group (arrays with a leading T): joint_pos,
    joint_vel, hand_q, fingertip_force (only read when the kind has it); stiffness = the demo's K
    [N/m] (its per-tick obs/stiffness must agree, checked by the caller)."""
    terms = _check_kind(kind)
    T = len(obs["joint_pos"])
    parts = {"arm_joint_pos": lambda: np.asarray(obs["joint_pos"], float).reshape(T, N_ARM),
             "arm_joint_vel": lambda: np.asarray(obs["joint_vel"], float).reshape(T, N_ARM),
             "hand_joint_pos": lambda: np.asarray(obs["hand_q"], float).reshape(T, N_HAND),
             "fingertip_force": lambda: np.asarray(obs["fingertip_force"], float).reshape(T, len(FINGERS)),
             "log10_stiffness": lambda: np.full((T, 1), float(log10_stiffness(stiffness)))}
    return np.concatenate([parts[name]() for name, _ in STATE_TERMS if name in terms], axis=1).astype(np.float32)


def state_now(arm_q: np.ndarray, arm_qd: np.ndarray, hand_q: np.ndarray, force: np.ndarray,
              stiffness: float, kind: str = "full") -> np.ndarray:
    """(state_dim(kind),) for one tick on the robot: the same terms as state_arrays."""
    obs = {"joint_pos": np.reshape(arm_q, (1, N_ARM)), "joint_vel": np.reshape(arm_qd, (1, N_ARM)),
           "hand_q": np.reshape(hand_q, (1, N_HAND)), "fingertip_force": np.reshape(force, (1, len(FINGERS)))}
    return state_arrays(obs, stiffness, kind)[0]


def env_state_arrays(extra: dict[str, np.ndarray], kind: str) -> np.ndarray:
    """(T, n) from a recorded demo's extra group: 'tcp' = extra/tcp_pose[:, :3]."""
    if kind == "tcp":
        return np.asarray(extra["tcp_pose"], float)[:, :3].astype(np.float32)
    if kind == "none":
        return np.zeros((len(extra["tcp_pose"]), 0), np.float32)
    raise ValueError(f"unknown environment state {kind!r} (choices: {', '.join(ENV_STATES)})")


def env_state_now(tcp_pose: np.ndarray, kind: str) -> np.ndarray:
    return env_state_arrays({"tcp_pose": np.reshape(tcp_pose, (1, -1))}, kind)[0]


def action_arrays(actions: np.ndarray, model: HandModel | JointRange) -> np.ndarray:
    """(T, 26) policy actions from a recorded demo's actions (T, 26) = [arm target_q | hand 0..1]:
    the hand part back in radians (what the drives received)."""
    a = np.asarray(actions, float)
    hand = np.stack([model.to_radians(u) for u in a[:, N_ARM:]])
    return np.concatenate([a[:, :N_ARM], hand], axis=1).astype(np.float32)


def split_action(action: np.ndarray, model: HandModel | JointRange) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A policy action (26,) -> (arm joint targets (6,) rad, hand command (20,) rad clipped to the
    command range, the same in the driver's 0..1)."""
    a = np.asarray(action, float).reshape(ACTION_DIM)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite action")
    u = model.to_normalised(a[N_ARM:])
    return a[:N_ARM].copy(), model.to_radians(u), u


def k_from_log10(x: float) -> float:
    return float(10.0 ** x) if math.isfinite(x) else math.nan