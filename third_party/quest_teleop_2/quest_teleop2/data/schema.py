"""Dataset schema.

Single source of truth for what an observation contains and in what order. The
recorder, the torch Dataset and the policy rollout all import from here, so
none of them can disagree about the layout of the flattened observation vector
-- a disagreement that would train fine and then fail silently on the robot.
"""

from __future__ import annotations

# Order matters: this is the concatenation order of the flat observation vector.
OBS_KEYS: tuple[str, ...] = (
    "joint_pos",  # 6   measured joint positions, rad
    "joint_vel",  # 6   measured joint velocities, rad/s
    "gripper",  # 20  MEASURED hand joint positions, normalised 0..1 per joint
    "start_onehot",  # n_starts  which start position the object was placed at
    "goal_onehot",  # n_goals   which goal it should reach
)

#: Arm joints -- the first slice of both the observation and the action.
N_JOINTS = 6

#: End-effector width. 20 = the Wuji Hand's 5 fingers x 4 joints. A 1-DoF
#: gripper would set this to 1 and nothing else would change.
#:
#: Normalised 0..1 per joint rather than radians: it keeps every end-effector on
#: one contract, bounds what a policy has to predict, and confines the URDF
#: limits to `WujiHand2Gripper`. Conversion is `to_radians` / `to_normalised`
#: there. Note 0 is the joint's LOWER limit, not the open pose -- the limits are
#: asymmetric, so an open hand is `WujiHand2Gripper.open_pose`, not zeros.
GRIPPER_DIM = 20

# Fixed-width portion of the observation (everything except the two one-hots).
OBS_FIXED_DIM = N_JOINTS + N_JOINTS + GRIPPER_DIM  # joint_pos + joint_vel + gripper

# Action = commanded joint targets + commanded end-effector.
#
# The observation carries the hand's MEASURED state and the action its COMMANDED
# target. They differ on real hardware -- the fingers lag, and stall against an
# object -- and conflating them would teach a policy that its commands are
# always achieved.
ACTION_DIM = N_JOINTS + GRIPPER_DIM

# Recorded but never shown to the policy: diagnostics, replay and retargeting.
EXTRA_KEYS: tuple[str, ...] = (
    "tcp_pose",  # (6,)   measured TCP pose, base frame
    "tcp_speed",  # (6,)   measured TCP velocity
    "target_tcp_pose",  # (6,)   what the safety layer actually commanded
    "timestamp",  # (1,)   controller clock
    "wrist_pose",  # (7,)   tracked wrist position + quaternion (xyzw)
    "pinch_dist",  # (1,)   thumb-index distance, for threshold tuning
    "clutch",  # (1,)   whether the operator had motion enabled
    # (n_cameras,) how old each frame was when it was paired with this tick.
    # Only written when cameras are attached. Recorded so alignment stays
    # MEASURABLE afterwards: a frame that is systematically 60 ms stale is a
    # systematic offset between what the policy saw and what it was asked to do,
    # and there is no way to notice that from the images alone.
    "image_age",
)

# With the tactile glove on the robot hand (--glove, or --stiffness for the admittance):
# observations kept in their own shapes, beside OBS_KEYS.
TACTILE_OBS_KEYS: tuple[str, ...] = (
    "tactile",  # (24, 32) glove pressure, 0..1, NaN outside the sensors
    "finger_force",  # (5,)  contact force per finger, thumb..little: pressure above rest summed
    "stiffness",  # (1,)  the admittance stiffness of this episode; inf without one
)
# And extras. The action's hand part is what was sent to the hand, hand_admittance.
ADMITTANCE_EXTRA_KEYS: tuple[str, ...] = (
    "hand_reference",  # (20,) the operator's retargeted hand, normalised
    "hand_admittance",  # (20,) the admittance's command from that reference, normalised
    "palm_force",  # (1,)  contact force on the palm, recorded only
)

# Optional and large; on by default, off with --no-record-hand. Worth keeping: it is
# what a future Wuji hand retargeting would need to replay these sessions.
HAND_JOINTS_KEY = "hand_joints"  # (25, 3)


def obs_dim(n_starts: int, n_goals: int) -> int:
    return OBS_FIXED_DIM + n_starts + n_goals


def split_action(action):
    """(..., ACTION_DIM) -> (arm joint targets, end-effector command).

    Use this instead of slicing at a literal 6, so the split follows the schema
    if the end-effector ever changes width.
    """
    return action[..., :N_JOINTS], action[..., N_JOINTS:]
