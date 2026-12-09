"""HDF5 -> torch Dataset, with action chunking.

The whole dataset is loaded into memory. With no vision these files are a few MB
even at hundreds of demos, so streaming would add complexity for nothing.

Two details that matter for correctness:

* The train/val split is by EPISODE, never by timestep. Splitting by timestep
  puts neighbouring frames of the same demonstration on both sides, which makes
  validation loss look excellent and mean nothing.
* Normalisation statistics come from the training episodes only, and are stored
  in the checkpoint. The rollout must apply exactly the same transform, and the
  one-hot task dimensions are deliberately left alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .schema import ACTION_DIM, OBS_FIXED_DIM, OBS_KEYS


@dataclass
class Normalizer:
    """Per-dimension standardisation for observations and actions."""

    obs_mean: np.ndarray
    obs_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    #: Dimensions at or beyond this index are the task one-hots. They are
    #: already 0/1 and carry the only task information the policy gets, so
    #: standardising them would be pointless at best and, for a start position
    #: that appears in few demos, numerically unstable.
    onehot_from: int = OBS_FIXED_DIM

    @classmethod
    def fit(cls, obs: np.ndarray, actions: np.ndarray, eps: float = 1e-3) -> Normalizer:
        obs_mean = obs.mean(axis=0)
        obs_std = obs.std(axis=0)
        act_mean = actions.mean(axis=0)
        act_std = actions.std(axis=0)
        # A near-zero std means a constant dimension; leave it untouched rather
        # than amplifying its noise by dividing by ~0.
        obs_std = np.where(obs_std < eps, 1.0, obs_std)
        act_std = np.where(act_std < eps, 1.0, act_std)
        obs_mean[cls.onehot_from :] = 0.0
        obs_std[cls.onehot_from :] = 1.0
        return cls(obs_mean, obs_std, act_mean, act_std)

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        return (obs - self.obs_mean) / self.obs_std

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        return (action - self.action_mean) / self.action_std

    def denormalize_action(self, action: np.ndarray) -> np.ndarray:
        return action * self.action_std + self.action_mean

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "obs_mean": self.obs_mean.tolist(),
            "obs_std": self.obs_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
            "onehot_from": self.onehot_from,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Normalizer:
        return cls(
            obs_mean=np.asarray(d["obs_mean"], dtype=np.float32),
            obs_std=np.asarray(d["obs_std"], dtype=np.float32),
            action_mean=np.asarray(d["action_mean"], dtype=np.float32),
            action_std=np.asarray(d["action_std"], dtype=np.float32),
            onehot_from=int(d.get("onehot_from", OBS_FIXED_DIM)),
        )


@dataclass
class Episode:
    index: int
    obs: np.ndarray  # (T, obs_dim)
    actions: np.ndarray  # (T, 7)
    start_idx: int
    goal_idx: int

    def __len__(self) -> int:
        return self.obs.shape[0]


def flatten_obs(group: h5py.Group) -> np.ndarray:
    """Concatenate the named obs group into a flat vector, in schema order."""
    parts = []
    for key in OBS_KEYS:
        if key not in group:
            raise KeyError(f"Dataset is missing obs/{key}.")
        arr = np.asarray(group[key], dtype=np.float32)
        parts.append(arr.reshape(arr.shape[0], -1))
    return np.concatenate(parts, axis=1)


def load_episodes(path: str | Path, indices: list[int] | None = None) -> list[Episode]:
    """Read episodes from an HDF5 file produced by EpisodeRecorder."""
    path = Path(path)
    episodes: list[Episode] = []
    with h5py.File(path, "r") as f:
        if "data" not in f:
            raise ValueError(f"{path} has no /data group -- is it a quest_teleop dataset?")
        data = f["data"]
        # Sort numerically: demo_10 must not sort before demo_2.
        names = sorted(data.keys(), key=lambda n: int(n.split("_")[1]))
        for name in names:
            index = int(name.split("_")[1])
            if indices is not None and index not in indices:
                continue
            demo = data[name]
            episodes.append(
                Episode(
                    index=index,
                    obs=flatten_obs(demo["obs"]),
                    actions=np.asarray(demo["actions"], dtype=np.float32),
                    start_idx=int(demo.attrs.get("start_idx", -1)),
                    goal_idx=int(demo.attrs.get("goal_idx", -1)),
                )
            )
    if not episodes:
        raise ValueError(f"No episodes loaded from {path}.")
    return episodes


def dataset_info(path: str | Path) -> dict:
    """Metadata written by the recorder, plus a per-variant demo count."""
    with h5py.File(path, "r") as f:
        data = f["data"]
        info = json.loads(data.attrs.get("env_args", "{}"))
        counts: dict[str, int] = {}
        lengths = []
        for name in data:
            demo = data[name]
            key = f"{demo.attrs.get('start_name', '?')}->{demo.attrs.get('goal_name', '?')}"
            counts[key] = counts.get(key, 0) + 1
            lengths.append(int(demo.attrs["num_samples"]))
        info["n_demos"] = len(data)
        info["total_frames"] = int(data.attrs.get("total", sum(lengths)))
        info["per_variant"] = dict(sorted(counts.items()))
        info["episode_lengths"] = lengths
    return info


def split_episodes(
    path: str | Path, val_fraction: float = 0.2, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Split demo indices into (train, val), stratified by task variant.

    Stratified because with 8 variants and few demos each, a random split can
    easily leave a whole variant out of training.
    """
    with h5py.File(path, "r") as f:
        data = f["data"]
        by_variant: dict[tuple[int, int], list[int]] = {}
        for name in data:
            demo = data[name]
            key = (int(demo.attrs.get("start_idx", -1)), int(demo.attrs.get("goal_idx", -1)))
            by_variant.setdefault(key, []).append(int(name.split("_")[1]))

    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []
    for key in sorted(by_variant):
        members = sorted(by_variant[key])
        rng.shuffle(members)
        n_val = int(round(len(members) * val_fraction))
        # Never take the only demonstration of a variant away from training.
        n_val = min(n_val, max(0, len(members) - 1))
        val.extend(members[:n_val])
        train.extend(members[n_val:])
    return sorted(train), sorted(val)


class ChunkedDemoDataset(Dataset):
    """Yields (obs_t, action chunk starting at t, validity mask).

    Predicting a chunk rather than a single action is what makes a small policy
    workable here: it removes most of the compounding-error problem, and at
    rollout the overlapping predictions are averaged (temporal ensembling).
    """

    def __init__(
        self,
        episodes: list[Episode],
        chunk_size: int = 16,
        normalizer: Normalizer | None = None,
    ) -> None:
        self.episodes = episodes
        self.chunk_size = chunk_size

        if normalizer is None:
            all_obs = np.concatenate([e.obs for e in episodes], axis=0)
            all_actions = np.concatenate([e.actions for e in episodes], axis=0)
            normalizer = Normalizer.fit(all_obs, all_actions)
        self.normalizer = normalizer

        # Flat (episode, timestep) index so every frame is a training sample.
        self._index: list[tuple[int, int]] = [
            (ep_i, t) for ep_i, ep in enumerate(episodes) for t in range(len(ep))
        ]

        self._obs = [normalizer.normalize_obs(e.obs).astype(np.float32) for e in episodes]
        self._actions = [normalizer.normalize_action(e.actions).astype(np.float32) for e in episodes]

    @property
    def obs_dim(self) -> int:
        return self.episodes[0].obs.shape[1]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ep_i, t = self._index[i]
        obs = self._obs[ep_i][t]
        actions = self._actions[ep_i]
        horizon = len(actions)

        chunk = np.zeros((self.chunk_size, ACTION_DIM), dtype=np.float32)
        mask = np.zeros(self.chunk_size, dtype=np.float32)
        available = min(self.chunk_size, horizon - t)
        chunk[:available] = actions[t : t + available]
        mask[:available] = 1.0
        # Repeat the final action through the padding. The mask zeroes its loss
        # contribution, but leaving zeros here would still be a discontinuity
        # if the mask were ever dropped.
        if available < self.chunk_size:
            chunk[available:] = actions[-1]

        return {
            "obs": torch.from_numpy(obs),
            "actions": torch.from_numpy(chunk),
            "mask": torch.from_numpy(mask),
        }
