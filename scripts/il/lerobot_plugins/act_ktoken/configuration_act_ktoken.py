"""Config of ACT with the stiffness as its own encoder token: LeRobot's ACTConfig plus the index of
log10 K in observation.state and whether the cube position joins the state token.

2026-12-10: the optional Sobolev term (sobolev_* fields; notes_real_setup.md 10.12). With
sobolev_weight > 0 the loss also matches the policy's derivative with respect to each fingertip
force input to the admittance law's slope, stored per sample by convert_real_to_lerobot.py
--law-slope as observation.law_slope. That key is a training target, not an input: it is removed
from the policy's input features here, so the network never sees it and the normaliser ignores it
(saved checkpoints do not list it, and load and run without it). sobolev_weight = 0 (default) is
the plugin exactly as before.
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

    def validate_features(self) -> None:
        # the law's slope is a training target, never a policy input
        if self.input_features and self.sobolev_slope_key in self.input_features:
            self.input_features.pop(self.sobolev_slope_key)
        super().validate_features()
        if self.robot_state_feature is None or self.robot_state_feature.shape[0] < 2:
            raise ValueError("act_ktoken needs observation.state with log10 K and at least one other entry.")
        n = self.robot_state_feature.shape[0]
        if not -n <= self.stiffness_index < n:
            raise ValueError(f"stiffness_index {self.stiffness_index} is outside observation.state ({n} entries).")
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