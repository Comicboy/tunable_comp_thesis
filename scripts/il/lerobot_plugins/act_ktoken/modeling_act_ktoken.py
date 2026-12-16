"""ACT with the stiffness as its own encoder token (policy type "act_ktoken").

ACTKToken subclasses LeRobot's ACT model (0.6.1) and changes only the transformer encoder's input:

    ACT:         [latent, state (48, incl. log10 K), environment state (3)]
    act_ktoken:  [latent, state without K (47), log10 K (1), environment state (3)]  (default)
                 [latent, state without K + environment state (47 + 3), log10 K (1)]  (env_state_in_state_token=True)

Each token is a linear projection of its inputs to dim_model plus a learned position embedding, as in ACT.
The forward pass is ACT.forward copied with only that part changed (Apache-2.0, The HuggingFace Inc. team).
The VAE encoder (training only) still gets the whole state, K included, as in ACT. ACTKTokenPolicy is
ACTPolicy with this model; select_action, temporal ensembling and saving are inherited.

The loss (ACTKTokenPolicy.forward, 2026-12-10) is ACTPolicy.forward's (L1 + KL) plus, with
sobolev_weight > 0, the Sobolev term (notes_real_setup.md 10.12):

    L = L1 + kl_weight KL + lambda * mean_{f, k, j in finger f} | d a_hat[k, j] / d F_hat_f - T[j, f] |
    T[j, f] = (sigma_F_f / sigma_a_j) * (d q_cmd_j / d F_f)                (normalised units)

d q_cmd / d F is the admittance law's steady slope per hand joint (dataset key observation.law_slope,
rad/N); only each finger's own 4 joints enter (decided 2026-12-10); k runs over the chunk (padded
elements masked as in the L1).

The derivative is taken on the SAME path the L1 trains (sobolev_method "fd_train", 2026-12-11,
notes_real_setup.md 10.15): training mode with dropout, the latent the L1 pass drew from the VAE
encoder held fixed, and the random state replayed so that both passes of the one-sided finite
difference use identical dropout masks and differ only in the force. The first version took it on
the deployed path (eval mode, latent 0; option B of 2026-12-10, methods "fd" and "jvp"): the L1 then
trained one version of the network and the Sobolev term another, the network told them apart (a
zero latent never occurs in training) and the deployed path's values drifted (its L1 4.8x the
training path's at lambda = 0.454). "fd" and "jvp" remain for diagnostics only (jvp's values are
exact, but backpropagating through torch.func.jvp to the weights gave wrong gradients).

sigma are the normaliser's standard deviations (+ its eps 1e-8), from the dataset statistics LeRobot
passes to the policy's constructor. The log also gets the L1 of the
arm and of the hand separately (l1_arm, l1_hand) and sobolev_loss.

K on the hand only (k_hand_only, 2026-12-12, notes_real_setup.md 10.17): the transformer runs on a
batch of 2B, the inputs as given and a copy whose K token holds no K information (normalised log10 K
= 0); both halves share the latent and the camera features (the backbone runs once). The action is
[arm from the K-free half | hand from the half with K]: the arm's outputs cannot depend on K. Training
(L1, Sobolev term) and inference (select_action, temporal ensembling) go through ACTKToken.forward,
so all of them see the combined action. The VAE encoder (training only) still gets the real state;
on the robot the latent is 0, so it cannot carry K into the arm.

Noise on the measured hand input (hand_input_noise, 2026-12-13, notes_real_setup.md 10.17): in
training, ACTKTokenPolicy.forward adds Gaussian noise of hand_input_noise rad (converted to normalised
units per joint with the normaliser's standard deviation) to the measured hand joints of
observation.state before anything else sees the batch -- the L1 pass, the VAE encoder and the Sobolev
term all get the same noisy state. Eval mode and inference never add noise.

K invariance before contact (invariance_weight > 0, 2026-12-15, notes_real_setup.md 10.17): the hand
output with the real K is compared with the hand output with normalised log10 K = 0 (the dataset mean,
the K token of k_hand_only's K-free pass), in normalised action units, over the chunk elements before
the demo's first contact:

    L += lambda_K * sum_{b, k, j} m[b, k] |a_hat_K[b, k, j] - a_hat_mean[b, k, j]| / (n_hand * sum m)
    m[b, k] = (k < observation.precontact_steps[b]) and not action_is_pad[b, k],   j over the hand joints

Both hand outputs come from two extra passes on the training path, as the Sobolev term's fd_train:
training mode, the latent the L1 pass drew, the random state replayed between them, so both see the
same dropout masks and differ only in K. (First version, the same day: the hand half of k_hand_only's
doubled L1 pass as the reference, no extra pass; but the two halves of that batch get independent
dropout masks, and invariance_check.py found 72 % of the term to be that dropout noise, not K.) The
passes run the transformer on the B rows only (no K-free copy: only the hand is compared). The law's
command does not depend on K before any contact, so this removes only the K dependence the network
learned from chance differences between the K groups. Gradients reach both passes (the hand at the mean
K is trained by nothing else). Logged: invariance_loss, precontact_share (the share of the batch's real
chunk elements the mask covers).
"""

import einops
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACT, ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE  # noqa: F401

from .configuration_act_ktoken import ACTKTokenConfig


class ACTKToken(ACT):
    """LeRobot's ACT with log10 K split off the state token into a token of its own."""

    def __init__(self, config: ACTKTokenConfig):
        super().__init__(config)
        d = config.dim_model
        n_state = config.robot_state_feature.shape[0]
        self.stiffness_index = config.stiffness_index % n_state
        self.merge_env = bool(config.env_state_feature) and config.env_state_in_state_token
        n_rest = n_state - 1 + (config.env_state_feature.shape[0] if self.merge_env else 0)
        # replaces ACT's state projection (48 -> d) by one for the state without K, with the cube position
        # if merged (50 or 47 -> d) ...
        self.encoder_robot_state_input_proj = nn.Linear(n_rest, d)
        # ... and adds one for K alone (1 -> d)
        self.encoder_stiffness_input_proj = nn.Linear(1, d)
        if self.merge_env:
            del self.encoder_env_state_input_proj  # ACT's own environment-state token is not used
        # 1-D tokens: latent, state, K, (environment state if kept separate)
        n_1d_tokens = 3 + (1 if config.env_state_feature and not self.merge_env else 0)
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, d)

    def split_state(self, state: Tensor) -> tuple[Tensor, Tensor]:
        """(B, n) normalised state -> (B, n - 1) without K, (B, 1) log10 K."""
        i = self.stiffness_index
        return torch.cat([state[:, :i], state[:, i + 1:]], dim=1), state[:, i:i + 1]

    def forward(self, batch: dict[str, Tensor], latent: Tensor | None = None
                ) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        """ACT.forward of LeRobot 0.6.1, copied unchanged except for the encoder's state tokens (marked below)
        and, for the Sobolev term (2026-12-11): `latent` given -> the VAE encoder is skipped and this latent is
        used (also in training mode, where ACT would otherwise require the actions); every call keeps the latent
        it used in `self.last_latent` (detached), so the Sobolev term's passes can reuse the latent the L1 pass
        drew (notes_real_setup.md 10.15). With config.k_hand_only (2026-12-12) the action is [arm from a
        K-free copy | hand from the inputs as given] (see transformer()).

        A forward pass through the Action Chunking Transformer (with optional VAE encoder).

        `batch` should have the following structure:
        {
            [robot_state_feature] (optional): (B, state_dim) batch of robot states.

            [image_features]: (B, n_cameras, C, H, W) batch of images.
                AND/OR
            [env_state_feature]: (B, env_dim) batch of environment states.

            [action_feature] (optional, only if training with VAE): (B, chunk_size, action dim) batch of actions.
        }

        Returns:
            (B, chunk_size, action_dim) batch of action sequences
            Tuple containing the latent PDF's parameters (mean, log(σ²)) both as (B, L) tensors where L is the
            latent dimension.
        """
        if latent is None and self.config.use_vae and self.training:
            assert ACTION in batch, (
                "actions must be provided when using the variational objective in training mode."
            )

        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]

        # Prepare the latent for input to the transformer encoder.
        if latent is None and self.config.use_vae and ACTION in batch and self.training:
            # Prepare the input to the VAE encoder: [cls, *joint_space_configuration, *action_sequence].
            cls_embed = einops.repeat(
                self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size
            )  # (B, 1, D)
            if self.config.robot_state_feature:
                robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE])
                robot_state_embed = robot_state_embed.unsqueeze(1)  # (B, 1, D)
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])  # (B, S, D)

            if self.config.robot_state_feature:
                vae_encoder_input = [cls_embed, robot_state_embed, action_embed]  # (B, S+2, D)
            else:
                vae_encoder_input = [cls_embed, action_embed]
            vae_encoder_input = torch.cat(vae_encoder_input, axis=1)

            # Prepare fixed positional embedding.
            # Note: detach() shouldn't be necessary but leaving it the same as the original code just in case.
            pos_embed = self.vae_encoder_pos_enc.clone().detach()  # (1, S+2, D)

            # Prepare key padding mask for the transformer encoder. We have 1 or 2 extra tokens at the start of the
            # sequence depending whether we use the input states or not (cls and robot state)
            # False means not a padding token.
            cls_joint_is_pad = torch.full(
                (batch_size, 2 if self.config.robot_state_feature else 1),
                False,
                device=batch[OBS_STATE].device,
            )
            key_padding_mask = torch.cat(
                [cls_joint_is_pad, batch["action_is_pad"]], axis=1
            )  # (bs, seq+1 or 2)

            # Forward pass through VAE encoder to get the latent PDF parameters.
            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2),
                pos_embed=pos_embed.permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]  # select the class token, with shape (B, D)
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
            mu = latent_pdf_params[:, : self.config.latent_dim]
            # This is 2log(sigma). Done this way to match the original implementation.
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]

            # Sample the latent with the reparameterization trick.
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        elif latent is not None:
            # the latent is given (Sobolev term: the one the L1 pass drew, or 0 for the deployed policy)
            mu = log_sigma_x2 = None
            latent_sample = latent.to(dtype=batch[OBS_STATE].dtype)
        else:
            # When not using the VAE encoder, we set the latent to be all zeros.
            mu = log_sigma_x2 = None
            # TODO(rcadene, alexander-soare): remove call to `.to` to speedup forward ; precompute and use buffer
            # dtype of the state instead of ACT's fixed float32 (2026-12-10: lets sobolev_check.py run a float64
            # copy of the network; identical in float32 training and inference)
            latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=batch[OBS_STATE].dtype).to(
                batch[OBS_STATE].device
            )

        self.last_latent = latent_sample.detach()
        if not self.config.k_hand_only:
            return self.transformer(batch, latent_sample), (mu, log_sigma_x2)
        # K on the hand only (2026-12-12): one pass on [as given; K-free], arm from the K-free half
        both = self.transformer(batch, latent_sample, k_free_copy=True)
        n_arm, b = self.config.k_free_action_dims, latent_sample.shape[0]
        actions = torch.cat([both[b:, :, :n_arm], both[:b, :, n_arm:]], dim=-1)
        return actions, (mu, log_sigma_x2)

    def transformer(self, batch: dict[str, Tensor], latent_sample: Tensor, k_free_copy: bool = False) -> Tensor:
        """The transformer encoder and decoder of ACT.forward (LeRobot 0.6.1, copied; the state tokens changed
        as marked). (B, chunk, action dim). With k_free_copy (2026-12-12) the batch is doubled inside: rows
        [0, B) as given, rows [B, 2B) the same inputs with the K token's input set to 0 (normalised log10 K =
        the dataset mean, i.e. no K information); the latent and the camera features are shared, the backbone
        runs once. Returns (2B, chunk, action dim) then."""
        batch_size = latent_sample.shape[0]
        # Prepare transformer encoder inputs.
        latent_token = self.encoder_latent_input_proj(latent_sample)
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        # State token (state without K, plus the cube position if merged) and the stiffness token.
        # <-- the only change to ACT.forward (down to the environment-state token)
        state_rest, stiffness = self.split_state(batch[OBS_STATE])
        if self.merge_env:
            state_rest = torch.cat([state_rest, batch[OBS_ENV_STATE]], dim=1)
        state_token = self.encoder_robot_state_input_proj(state_rest)
        k_token = self.encoder_stiffness_input_proj(stiffness)
        env_token = None
        # Environment state token (only if kept separate).
        if self.config.env_state_feature and not self.merge_env:
            env_token = self.encoder_env_state_input_proj(batch[OBS_ENV_STATE])

        # Camera observation features and positional embeddings.
        cam_tokens, cam_pos = [], []
        if self.config.image_features:
            # For a list of images, the H and W may vary but H*W is constant.
            # NOTE: If modifying this section, verify on MPS devices that
            # gradients remain stable (no explosions or NaNs).
            for img in batch[OBS_IMAGES]:
                cam_features = self.backbone(img)["feature_map"]
                cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
                cam_features = self.encoder_img_feat_input_proj(cam_features)

                # Rearrange features to (sequence, batch, dim).
                cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
                cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")

                # Extend immediately instead of accumulating and concatenating
                # Convert to list to extend properly
                cam_tokens.extend(list(cam_features))
                cam_pos.extend(list(cam_pos_embed))

        if k_free_copy:
            # rows [B, 2B): K token from normalised log10 K = 0, everything else shared
            k_free = self.encoder_stiffness_input_proj(torch.zeros_like(stiffness))
            pair = lambda x: torch.cat([x, x], dim=0)
            latent_token, state_token = pair(latent_token), pair(state_token)
            k_token = torch.cat([k_token, k_free], dim=0)
            env_token = None if env_token is None else pair(env_token)
            cam_tokens = [pair(t) for t in cam_tokens]
            batch_size = 2 * batch_size
        encoder_in_tokens = [latent_token, state_token, k_token] + ([env_token] if env_token is not None else [])
        encoder_in_tokens.extend(cam_tokens)
        encoder_in_pos_embed.extend(cam_pos)

        # Stack all tokens along the sequence dimension.
        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)

        # Forward pass through the transformer modules.
        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        # TODO(rcadene, alexander-soare): remove call to `device` ; precompute and use buffer
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )

        # Move back to (B, S, C).
        decoder_out = decoder_out.transpose(0, 1)

        return self.action_head(decoder_out)


class ACTKTokenPolicy(ACTPolicy):
    """ACTPolicy with the ACTKToken model; everything else inherited."""

    config_class = ACTKTokenConfig
    name = "act_ktoken"

    def __init__(self, config: ACTKTokenConfig, **kwargs):
        # ACTPolicy.__init__ with ACTKToken instead of ACT (calling it would build an unused ACT first)
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self.model = ACTKToken(config)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()
        # Sobolev term: the normaliser's standard deviations of the fingertip forces and of the actions,
        # from the dataset statistics (passed by LeRobot's make_policy when training; absent when a
        # checkpoint is loaded for inference, where the term is not used). Not saved with the weights.
        self._sobolev_ready = False
        self._noise_ready = False
        stats = kwargs.get("dataset_stats")
        if config.sobolev_weight > 0 and stats is not None:
            self.set_sobolev_stats(stats)
        if config.hand_input_noise > 0 and stats is not None:
            self.set_noise_stats(stats)

    def set_sobolev_stats(self, stats: dict, eps: float = 1e-8) -> None:
        """sigma_F (5,) and sigma_a (action dim,) from LeRobot dataset statistics, as the normaliser uses them."""
        std = lambda key: torch.as_tensor(np.asarray(stats[key]["std"], dtype=np.float32)).reshape(-1)
        idx = torch.as_tensor(self.config.sobolev_force_indices)
        device = next(self.parameters()).device
        self.register_buffer("sobolev_sigma_force", (std("observation.state")[idx] + eps).to(device), persistent=False)
        self.register_buffer("sobolev_sigma_action", (std("action") + eps).to(device), persistent=False)
        self._sobolev_ready = True

    def set_noise_stats(self, stats: dict, eps: float = 1e-8) -> None:
        """The noise's standard deviation per measured hand joint in normalised units: hand_input_noise / sigma_j,
        sigma_j the normaliser's standard deviation of that state entry (+ its eps)."""
        std = torch.as_tensor(np.asarray(stats["observation.state"]["std"], dtype=np.float32)).reshape(-1)
        idx = torch.as_tensor(self.config.hand_input_indices)
        device = next(self.parameters()).device
        self.register_buffer("hand_noise_index", idx.to(device), persistent=False)
        self.register_buffer("hand_noise_std", (self.config.hand_input_noise / (std[idx] + eps)).to(device),
                             persistent=False)
        self._noise_ready = True

    def add_hand_noise(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """A shallow copy of the batch whose measured hand joints carry the training noise."""
        if not self._noise_ready:
            raise RuntimeError("hand_input_noise > 0 but no dataset statistics: the policy must be built with "
                               "dataset_stats (as lerobot-train's make_policy does) to convert the noise to "
                               "normalised units.")
        state = batch[OBS_STATE].clone()
        idx = self.hand_noise_index
        z = torch.randn(state.shape[0], len(idx), dtype=state.dtype, device=state.device)
        state[:, idx] = state[:, idx] + z * self.hand_noise_std.to(state.dtype)
        # the realised noise back in rad (z times hand_input_noise): logged, so the training log shows it is on
        self.last_hand_noise_rad = float(z.std().item() * self.config.hand_input_noise)
        out = dict(batch)
        out[OBS_STATE] = state
        return out

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """ACTPolicy.forward of LeRobot 0.6.1 (L1 + KL, copied), plus the L1 of arm and hand separately
        and, with sobolev_weight > 0, the Sobolev term; with hand_input_noise > 0 and in training, the
        measured hand joints get the noise first."""
        noisy = self.training and self.config.hand_input_noise > 0
        if noisy:
            batch = self.add_hand_noise(batch)
        if self.config.image_features:
            batch = dict(batch)  # shallow copy so that adding a key doesn't modify the original
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)

        abs_err = F.l1_loss(batch[ACTION], actions_hat, reduction="none")
        valid_mask = ~batch["action_is_pad"].unsqueeze(-1)
        num_valid = valid_mask.sum() * abs_err.shape[-1]
        l1_loss = (abs_err * valid_mask).sum() / num_valid.clamp_min(1)

        loss_dict = {"l1_loss": l1_loss.item()}
        if noisy:
            loss_dict["hand_noise_rad"] = self.last_hand_noise_rad
        n_arm = self.config.sobolev_action_offset
        if 0 < n_arm < abs_err.shape[-1]:
            # the fit of the arm and of the hand separately (2026-12-10: where the Sobolev term costs fit)
            for name, part in (("l1_arm", abs_err[..., :n_arm]), ("l1_hand", abs_err[..., n_arm:])):
                n = valid_mask.sum() * part.shape[-1]
                loss_dict[name] = ((part * valid_mask).sum() / n.clamp_min(1)).item()
        if self.config.use_vae and log_sigma_x2_hat is not None:
            # Calculate Dₖₗ(latent_pdf || standard_normal). Note: After computing the KL-divergence for
            # each dimension independently, we sum over the latent dimension to get the total
            # KL-divergence per batch element, then take the mean over the batch.
            # (See App. B of https://huggingface.co/papers/1312.6114 for more details).
            mean_kld = (
                (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - (log_sigma_x2_hat).exp())).sum(-1).mean()
            )
            loss_dict["kld_loss"] = mean_kld.item()
            loss = l1_loss + mean_kld * self.config.kl_weight
        else:
            loss = l1_loss

        if self.config.invariance_weight > 0:
            # on the training path, with the latent this L1 pass drew (2026-12-15)
            inv, share = self.invariance_loss(batch, latent=self.model.last_latent)
            loss_dict["invariance_loss"] = inv.item()
            loss_dict["precontact_share"] = share
            loss = loss + self.config.invariance_weight * inv

        if self.config.sobolev_weight > 0:
            if self.training and self.config.sobolev_method != "fd_train":
                raise ValueError(f"sobolev_method {self.config.sobolev_method!r} cannot be trained with: only "
                                 "'fd_train' (the training path; notes_real_setup.md 10.15: 'fd' decoupled the "
                                 "deployed path from the L1, 'jvp' gives wrong weight gradients).")
            # on the training path, with the latent this L1 pass drew (2026-12-11)
            sobolev = self.sobolev_loss(batch, latent=self.model.last_latent)
            loss_dict["sobolev_loss"] = sobolev.item()
            loss = loss + self.config.sobolev_weight * sobolev

        return loss, loss_dict

    # --- K invariance before contact (2026-12-15) -------------------------------------------------------
    def invariance_mask(self, batch: dict[str, Tensor], chunk: int) -> Tensor:
        """(B, chunk) bool: chunk element k of sample b lies before the demo's first contact and is real."""
        key = self.config.invariance_key
        if key not in batch:
            raise KeyError(f"invariance_weight > 0 needs {key} in the batch (convert_real_to_lerobot.py --precontact)")
        steps = batch[key].reshape(-1, 1).to(torch.float32)
        k = torch.arange(chunk, device=steps.device, dtype=torch.float32).unsqueeze(0)
        return (k < steps) & ~batch["action_is_pad"]

    def hand_with_latent(self, batch: dict[str, Tensor], state: Tensor, latent: Tensor) -> Tensor:
        """The hand part of the action chunk for these inputs with `state` as observation.state and the given
        latent, in the model's current mode: the transformer on the B rows, no K-free copy. (B, S, n_hand)."""
        b = {OBS_STATE: state}
        if OBS_ENV_STATE in batch:
            b[OBS_ENV_STATE] = batch[OBS_ENV_STATE]
        if self.config.image_features:
            b[OBS_IMAGES] = batch[OBS_IMAGES] if OBS_IMAGES in batch else [batch[k] for k in self.config.image_features]
        return self.model.transformer(b, latent.to(state.dtype))[..., self.config.k_free_action_dims:]

    def invariance_hands(self, batch: dict[str, Tensor], latent: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """The hand outputs with the real K and with normalised log10 K = 0 (the dataset mean), on the training
        path: the model's current mode, the given latent (the L1 pass's; None -> a draw from N(0, 1)), the
        random state replayed between the two passes so that both use the same dropout masks."""
        state = batch[OBS_STATE]
        if latent is None:
            latent = torch.randn(state.shape[0], self.config.latent_dim, dtype=state.dtype, device=state.device)
        latent = latent.detach()
        at_mean = state.clone()
        at_mean[:, self.model.stiffness_index] = 0.0
        cuda = state.device.type == "cuda"
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(state.device) if cuda else None
        with_k = self.hand_with_latent(batch, state, latent)
        torch.set_rng_state(cpu_rng)                         # replay: the same dropout masks in the second pass
        if cuda:
            torch.cuda.set_rng_state(cuda_rng, state.device)
        mean_k = self.hand_with_latent(batch, at_mean, latent)
        return with_k, mean_k

    def invariance_loss(self, batch: dict[str, Tensor], latent: Tensor | None = None) -> tuple[Tensor, float]:
        """Mean |hand(K) - hand(mean K)| over the masked chunk elements and the hand joints (normalised units),
        and the share of the batch's real chunk elements the mask covers."""
        with_k, mean_k = self.invariance_hands(batch, latent)
        mask = self.invariance_mask(batch, with_k.shape[1])
        diff = (with_k - mean_k).abs().sum(-1)                                     # (B, S)
        m = mask.to(diff.dtype)
        loss = (diff * m).sum() / (m.sum() * with_k.shape[-1]).clamp_min(1.0)
        real = (~batch["action_is_pad"]).sum().clamp_min(1)
        return loss, float(mask.sum().item() / real.item())

    # --- Sobolev term ---------------------------------------------------------------------------------
    def actions_with_latent(self, batch: dict[str, Tensor], state: Tensor, latent: Tensor) -> Tensor:
        """The action chunk for these inputs with `state` as observation.state and the given latent
        (no VAE encoder), in the model's current mode. (B, S, A)."""
        b = {OBS_STATE: state}
        if OBS_ENV_STATE in batch:
            b[OBS_ENV_STATE] = batch[OBS_ENV_STATE]
        if self.config.image_features:
            b[OBS_IMAGES] = batch[OBS_IMAGES] if OBS_IMAGES in batch else [batch[k] for k in self.config.image_features]
        return self.model(b, latent=latent)[0]

    def deployed_actions(self, batch: dict[str, Tensor], state: Tensor) -> Tensor:
        """The action chunk the robot would get (latent 0, as at inference; run it in eval mode). (B, S, A)."""
        zero = torch.zeros(state.shape[0], self.config.latent_dim, dtype=state.dtype, device=state.device)
        return self.actions_with_latent(batch, state, zero)

    def _repeat_inputs(self, batch: dict[str, Tensor], n: int) -> dict[str, Tensor]:
        """The deployed policy's other inputs (environment state, images) stacked n times along the batch."""
        rep = lambda x: x.repeat(n, *([1] * (x.dim() - 1)))
        b = {}
        if OBS_ENV_STATE in batch:
            b[OBS_ENV_STATE] = rep(batch[OBS_ENV_STATE])
        if self.config.image_features:
            imgs = batch[OBS_IMAGES] if OBS_IMAGES in batch else [batch[k] for k in self.config.image_features]
            b[OBS_IMAGES] = [rep(x) for x in imgs]
        return b

    def force_derivatives(self, batch: dict[str, Tensor], latent: Tensor | None = None,
                          method: str | None = None) -> dict[int, Tensor]:
        """d a_hat / d F_hat_f for each finger f in sobolev_fingers: (B, S, A) each, in normalised units
        (both the force input and the actions as the normaliser leaves them).

        method (default config.sobolev_method):
          "fd_train" - the training path: the model's current mode (training: dropout on), the given
                       latent (the one the L1 pass drew; None -> a draw from the prior N(0, 1), which with
                       KL = 0 is what the encoder gives), the random state replayed between the two passes
                       so that they use identical dropout masks. The one used for training (2026-12-11).
          "fd"       - the deployed path in eval mode (latent 0); diagnostics only.
          "jvp"      - the deployed path, exact forward-mode derivative; diagnostics only.

        All fingers in one pass: the batch is stacked once per finger, and each copy's direction is that
        finger's force (2026-12-10: one pass on a 4x batch instead of four on the batch)."""
        cfg = self.config
        method = method or cfg.sobolev_method
        fingers = list(cfg.sobolev_fingers)
        state = batch[OBS_STATE]
        B, n = state.shape[0], len(fingers)
        stacked = self._repeat_inputs(batch, n)
        s_rep = state.repeat(n, 1)
        direction = torch.zeros_like(s_rep)
        for i, f in enumerate(fingers):
            direction[i * B:(i + 1) * B, cfg.sobolev_force_indices[f]] = 1.0
        if method == "fd_train":
            if latent is None:
                latent = torch.randn(B, cfg.latent_dim, dtype=state.dtype, device=state.device)
            z_rep = latent.detach().to(state.dtype).repeat(n, 1)
            cuda = state.device.type == "cuda"
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(state.device) if cuda else None
            base = self.actions_with_latent(stacked, s_rep, z_rep)
            torch.set_rng_state(cpu_rng)                 # replay: the same dropout masks in the second pass
            if cuda:
                torch.cuda.set_rng_state(cuda_rng, state.device)
            pert = self.actions_with_latent(stacked, s_rep + cfg.sobolev_fd_step * direction, z_rep)
            d = (pert - base) / cfg.sobolev_fd_step
        elif method == "jvp":
            d = torch.func.jvp(lambda s: self.deployed_actions(stacked, s), (s_rep,), (direction,))[1]
        elif method == "fd":
            was_training = self.model.training
            self.model.eval()                     # no dropout: both passes see the same network
            try:
                base = self.deployed_actions(batch, state).repeat(n, 1, 1)
                d = (self.deployed_actions(stacked, s_rep + cfg.sobolev_fd_step * direction) - base) / cfg.sobolev_fd_step
            finally:
                self.model.train(was_training)
        else:
            raise ValueError(f"unknown sobolev method {method!r}")
        return {f: d[i * B:(i + 1) * B] for i, f in enumerate(fingers)}

    def sobolev_targets(self, batch: dict[str, Tensor]) -> dict[int, Tensor]:
        """T[j, f] for each finger f in sobolev_fingers: (B, 4) in normalised units, the law's slope of
        finger f's own 4 joints scaled by sigma_F_f / sigma_a_j."""
        cfg = self.config
        if cfg.sobolev_slope_key not in batch:
            raise ValueError(f"sobolev_weight > 0 needs {cfg.sobolev_slope_key} in the dataset "
                             "(convert_real_to_lerobot.py --law-slope).")
        if not self._sobolev_ready:
            raise RuntimeError("the Sobolev term needs the dataset statistics: build the policy through LeRobot's "
                               "make_policy (training), or call set_sobolev_stats(dataset.meta.stats).")
        slope = batch[cfg.sobolev_slope_key].to(batch[OBS_STATE].dtype)   # (B, 20) rad/N, device order
        out = {}
        for f in cfg.sobolev_fingers:
            cols = slice(cfg.sobolev_action_offset + 4 * f, cfg.sobolev_action_offset + 4 * f + 4)
            out[f] = slope[:, 4 * f:4 * f + 4] * self.sobolev_sigma_force[f] / self.sobolev_sigma_action[cols]
        return out

    def sobolev_loss(self, batch: dict[str, Tensor], derivatives: dict[int, Tensor] | None = None,
                     latent: Tensor | None = None, method: str | None = None) -> Tensor:
        """Mean |d a_hat / d F_hat_f - T| over the sobolev_fingers, the chunk (padding masked) and each
        finger's own 4 joints."""
        cfg = self.config
        targets = self.sobolev_targets(batch)
        if derivatives is None:
            derivatives = self.force_derivatives(batch, latent=latent, method=method)
        valid = (~batch["action_is_pad"]).to(batch[OBS_STATE].dtype).unsqueeze(-1)   # (B, S, 1)
        total, count = 0.0, 0.0
        for f in cfg.sobolev_fingers:
            cols = slice(cfg.sobolev_action_offset + 4 * f, cfg.sobolev_action_offset + 4 * f + 4)
            err = (derivatives[f][:, :, cols] - targets[f][:, None, :]).abs()    # (B, S, 4)
            total = total + (err * valid).sum()
            count = count + valid.sum() * 4
        return total / count.clamp_min(1.0)