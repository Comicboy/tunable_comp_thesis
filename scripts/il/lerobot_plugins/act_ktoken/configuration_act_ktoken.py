"""Config of ACT with the stiffness as its own encoder token: LeRobot's ACTConfig plus the index of
log10 K in observation.state and whether the cube position joins the state token.

2026-12-10: the optional Sobolev term (sobolev_* fields; notes_real_setup.md 10.12). With
sobolev_weight > 0 the loss also matches the policy's derivative with respect to each fingertip
force input to the admittance law's slope, stored per sample by convert_real_to_lerobot.py
--law-slope as observation.law_slope. That key is a training target, not an input: it is removed
from the policy's input features here, so the network never sees it and the normaliser ignores it
(saved checkpoints do not list it, and load and run without it). sobolev_weight = 0 (default) is
the plugin exactly as before.

2026-12-12: k_hand_only (notes_real_setup.md 10.17, follow-up item 4). With k_hand_only = True the
first k_free_action_dims action entries (the arm) are taken from a second pass in which the K token
carries no K information (normalised log10 K fixed at 0, the dataset mean, K = 176 N/m for the 2-K
sets): the arm cannot depend on K, by construction. The remaining entries (the hand) come from the
pass with the real K. Reason: the admittance law acts on the fingertips only, and the vanilla
policies used K to move the arm (3-5 mm lower at K = 100 near the grasp at the same state), which
the demos do not show (K served as an episode identifier for memorisation). k_hand_only = False
(default) is the plugin exactly as before, so every existing checkpoint loads and runs unchanged.

2026-12-13: hand_input_noise (notes_real_setup.md 10.17, the "copy" tests). In the demos the hand
command is almost the measured hand plus a small lead (the glove commanded, the hand followed), so the
measured hand joints predict the next command 4x better than the height; the state-only networks learned
to steer their hand by its own position (copy test: they follow their own hand 0.8-1.0, the wrist
network 0.48), which in closed loop lets the hand's dynamics, not the height, decide when it closes
(free_loop_check.py: with a hand that reaches every command they close in mid-air). With
hand_input_noise > 0 (rad), Gaussian noise of that standard deviation is added to the measured hand
joints in observation.state during training only (each joint, each sample, each step independently),
so the measured hand becomes a less reliable cue and the network has to lean on the rest of the state.
Inference never adds noise. 0 (default) is the plugin exactly as before.

2026-12-15: the K-invariance term (invariance_* fields; notes_real_setup.md 10.17). Before the first
contact the admittance law's command does not depend on K (no force, nothing to yield to), yet the
networks' hand output does: K acts as a label for chance differences between the K groups of the demos
(overfitting through the K input). With invariance_weight > 0 (lambda_K) the loss also includes the L1
distance, in normalised action units, between the hand output with the real K and the hand output with
normalised log10 K = 0 (the dataset mean, the K token of k_hand_only's K-free pass), over the chunk
elements before the demo's first contact (observation.precontact_steps, convert_real_to_lerobot.py
--precontact: element i of sample t counts if i < its value). Both outputs come from two extra passes on
the training path with identical dropout masks (as the Sobolev term's fd_train; modeling_act_ktoken.py).
Needs k_hand_only (its K-free token defines the reference; the term is meant for networks whose arm is
already K-free). The key is a training input to the loss only, never a policy input: removed here like
the law slope. invariance_weight = 0 (default) is the plugin exactly as before.
"""

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_ktoken")
@dataclass
class ACTKTokenConfig(ACTConfig):
    # Position of log10 K in observation.state (convert_to_lerobot.py puts it last: arm q, arm qdot,
    # hand q, fingertip forces, log10 K). Negative values count from the end.
    stiffness_index: int = -1
    # False (default, decided 2026-11-15 for a clean comparison with plain ACT, where only K moves): the cube
    # position (observation.environment_state) keeps its own token as in ACT, so the encoder gets 4 tokens
    # [latent, state without K, K, cube position]. True: the cube position joins the state token, 3 tokens
    # [latent, state without K + cube position, K]. The dataset is the same either way: LeRobot's ACT requires
    # an environment state (or images) among the inputs, so the cube stays a separate feature and is only
    # merged inside the model.
    env_state_in_state_token: bool = False

    # --- Sobolev term (2026-12-10) ------------------------------------------------------------------
    # lambda: weight of the Sobolev term next to the L1 loss (0 = off, the plugin as before).
    sobolev_weight: float = 0.0
    # Dataset key with the law's slope d q_cmd / d F [rad/N] per hand joint (20, device order, each
    # finger's 4 joints respond to its own force); written by convert_real_to_lerobot.py --law-slope.
    sobolev_slope_key: str = "observation.law_slope"
    # Positions of the 5 fingertip forces (thumb..little) in observation.state; the real layout
    # (policy_io "full": arm q 6, arm q_dot 6, hand q 20, forces 5, log10 K 1) has them at 32-36.
    sobolev_force_indices: list[int] = field(default_factory=lambda: [32, 33, 34, 35, 36])
    # Fingers whose force gets the term (0 thumb, 1 index, 2 middle, 3 ring, 4 little); the little
    # finger is not sensed (its force is always 0), so it is left out (decided 2026-12-10).
    sobolev_fingers: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    # First hand joint in the action (arm 6 first); finger f's joints are action[offset + 4f : offset + 4f + 4].
    sobolev_action_offset: int = 6
    # "fd_train" (default, 2026-12-11): a one-sided finite difference on the training path, i.e. the path
    # the L1 trains: training mode (dropout), the latent the L1 pass drew held fixed, identical dropout
    # masks in both passes. The only one allowed for training. Diagnostics only: "fd" (the deployed path,
    # eval mode, latent 0; training with it decoupled the deployed path from the L1, notes 10.15) and
    # "jvp" (exact values, but wrong weight gradients through torch.func.jvp).
    sobolev_method: str = "fd_train"
    # Step of the finite difference in normalised force units (method "fd" only).
    sobolev_fd_step: float = 1e-2

    # --- K on the hand only (2026-12-12) ---------------------------------------------------------------
    # True: the arm's actions come from a pass whose K token holds no K information (normalised log10 K
    # = 0 in every sample), the hand's from the pass with the real K; both passes run as one batch of 2B.
    # False (default): one pass, K reaches every output (the plugin as before).
    k_hand_only: bool = False
    # How many leading action entries form the arm (taken from the K-free pass); the real layout
    # (policy_io) is [arm 6 | hand 20].
    k_free_action_dims: int = 6

    # --- noise on the measured hand input (2026-12-13) ----------------------------------------------------
    # Standard deviation [rad] of the Gaussian noise added to the measured hand joints in observation.state,
    # training only (0 = off, the plugin as before). Converted to normalised units with the normaliser's
    # standard deviation of each joint (needs MEAN_STD normalisation of the state).
    hand_input_noise: float = 0.0
    # Positions of the 20 measured hand joints in observation.state; the real layouts (policy_io "full" and
    # "noforce": arm q 6, arm q_dot 6, hand q 20, ...) have them at 12-31.
    hand_input_indices: list[int] = field(default_factory=lambda: list(range(12, 32)))

    # --- K invariance before contact (2026-12-15) ---------------------------------------------------------
    # lambda_K: weight of the K-invariance term (0 = off, the plugin as before).
    invariance_weight: float = 0.0
    # Dataset key with the samples to the episode's first contact (1 per sample); written by
    # convert_real_to_lerobot.py --precontact. Chunk element i of sample t is before the contact if i < value.
    invariance_key: str = "observation.precontact_steps"

    def validate_features(self) -> None:
        # the law's slope and the pre-contact mask are used by the loss only, never policy inputs
        for key in (self.sobolev_slope_key, self.invariance_key):
            if self.input_features and key in self.input_features:
                self.input_features.pop(key)
        super().validate_features()
        if self.robot_state_feature is None or self.robot_state_feature.shape[0] < 2:
            raise ValueError("act_ktoken needs observation.state with log10 K and at least one other entry.")
        n = self.robot_state_feature.shape[0]
        if not -n <= self.stiffness_index < n:
            raise ValueError(f"stiffness_index {self.stiffness_index} is outside observation.state ({n} entries).")
        if self.k_hand_only:
            a = self.action_feature.shape[0] if self.action_feature else 0
            if not 0 < self.k_free_action_dims < a:
                raise ValueError(f"k_free_action_dims {self.k_free_action_dims} must leave both an arm part and a "
                                 f"hand part of the action ({a} entries).")
            if self.sobolev_weight > 0 and self.sobolev_action_offset < self.k_free_action_dims:
                raise ValueError(f"sobolev_action_offset {self.sobolev_action_offset} points into the K-free arm "
                                 f"part (first {self.k_free_action_dims} entries): the Sobolev term acts on the hand.")
        if self.invariance_weight < 0:
            raise ValueError(f"invariance_weight must be >= 0, got {self.invariance_weight}.")
        if self.invariance_weight > 0 and not self.k_hand_only:
            raise ValueError("invariance_weight > 0 needs k_hand_only: its K-free token is the term's reference "
                             "and the arm must already be K-free.")
        if self.hand_input_noise < 0:
            raise ValueError(f"hand_input_noise must be >= 0, got {self.hand_input_noise}.")
        if self.hand_input_noise > 0:
            if not self.hand_input_indices or not all(0 <= i < n for i in self.hand_input_indices):
                raise ValueError(f"hand_input_indices {self.hand_input_indices} must be positions in observation.state "
                                 f"({n} entries).")
            if (self.stiffness_index % n) in self.hand_input_indices:
                raise ValueError("hand_input_indices include the position of log10 K.")
            if self.sobolev_weight > 0 and set(self.hand_input_indices) & set(self.sobolev_force_indices):
                raise ValueError("hand_input_indices overlap the fingertip forces (sobolev_force_indices).")
            from lerobot.configs.types import NormalizationMode
            mode = self.normalization_mapping.get("STATE")
            if mode != NormalizationMode.MEAN_STD:
                raise ValueError(f"hand_input_noise needs MEAN_STD normalisation of the state (it is {mode}).")
        if self.sobolev_weight < 0:
            raise ValueError(f"sobolev_weight must be >= 0, got {self.sobolev_weight}.")
        if self.sobolev_weight > 0:
            if self.sobolev_method not in ("fd_train", "fd", "jvp"):
                raise ValueError(f"sobolev_method must be 'fd_train', 'fd' or 'jvp', not {self.sobolev_method!r}.")
            # training itself refuses anything but 'fd_train' (ACTKTokenPolicy.forward); checkpoints trained
            # with 'fd' on 2026-12-10/11 still load for evaluation
            if len(self.sobolev_force_indices) != 5 or not all(0 <= i < n for i in self.sobolev_force_indices):
                raise ValueError(f"sobolev_force_indices {self.sobolev_force_indices} must be 5 positions in "
                                 f"observation.state ({n} entries): the state needs the fingertip forces.")
            if (self.stiffness_index % n) in self.sobolev_force_indices:
                raise ValueError("sobolev_force_indices include the position of log10 K.")
            if not self.sobolev_fingers or not all(0 <= f < 5 for f in self.sobolev_fingers):
                raise ValueError(f"sobolev_fingers {self.sobolev_fingers} must be finger numbers 0..4.")
            a = self.action_feature.shape[0] if self.action_feature else 0
            if self.sobolev_action_offset < 0 or self.sobolev_action_offset + 20 > a:
                raise ValueError(f"sobolev_action_offset {self.sobolev_action_offset} + 20 hand joints exceeds "
                                 f"the action ({a}).")