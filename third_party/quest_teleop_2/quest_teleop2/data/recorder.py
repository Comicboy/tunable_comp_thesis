"""HDF5 demonstration recorder.

Layout matches the robomimic-style files the Isaac pipeline produces
(`hdf5_dataset_file_handler.py`), so these datasets stay readable by robomimic
and by a LeRobot converter without translation:

    data/                       attrs: total, env_args
      demo_0/                   attrs: num_samples, success, start_idx, goal_idx
        actions                 (T, 7)  6 commanded joint targets + gripper
        obs/joint_pos           (T, 6)
        obs/joint_vel           (T, 6)
        obs/gripper             (T, 1)
        obs/start_onehot        (T, n_starts)
        obs/goal_onehot         (T, n_goals)
        obs/images/<camera>     (T,)    JPEG bytes, vlen uint8 -- one per camera
        extra/...               diagnostics, never shown to the policy

`obs` stays a named group rather than one pre-concatenated array, matching the
Isaac setup's `concatenate_terms=False`. Flattening happens at load time, using
the shared order in schema.py.

Episodes are buffered in memory and written only on save, so a discarded
episode costs nothing and a crash cannot leave a half-written demo behind.

Images, when cameras are attached, are stored as JPEG rather than raw: ~150
demos x ~217 frames x 2 cameras at 640x480 is ~40 GB raw and ~2 GB encoded.
Encoding happens on a background thread, because two 640x480 frames cost a few
milliseconds and the 40 ms control tick already spends ~14 ms on retargeting and
I/O. Exactly ONE encoder thread consumes a FIFO queue -- that is what keeps
image k paired with action k. A second worker would reorder them under load, and
a one-tick offset biases a policy systematically while being invisible in every
plot you would think to draw.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from datetime import datetime, UTC
from pathlib import Path

import h5py
import numpy as np

from ..config import TaskCfg
from .schema import ACTION_DIM, EXTRA_KEYS, GRIPPER_DIM, HAND_JOINTS_KEY, N_JOINTS, OBS_KEYS

_log = logging.getLogger(__name__)


class EpisodeRecorder:
    """Buffers one episode at a time and appends it to an HDF5 file on save."""

    #: Frames the encoder may fall behind by. 64 is ~2.5 s at 25 Hz, against a
    #: measured encode cost of ~5 ms per tick out of 40 -- so reaching this
    #: means something is badly wrong, not merely busy.
    QUEUE_DEPTH = 64

    def __init__(
        self,
        path: str | Path,
        task: TaskCfg,
        record_hand_joints: bool = False,
        hand_side: str = "right",
        action_hz: float | None = None,
        compression: str | None = "gzip",
        camera_names: tuple[str, ...] = (),
        jpeg_quality: int = 90,
        more_obs_keys: tuple[str, ...] = (),
        more_extra_keys: tuple[str, ...] = (),
    ) -> None:
        self.path = Path(path)
        self.task = task
        self.record_hand_joints = record_hand_joints
        self.hand_side = hand_side
        #: Per-episode HDF5 attributes, set through set_episode_attrs. Declared
        #: here so it exists before the first episode starts.
        self._episode_attrs: dict[str, object] = {}
        #: Rate actions were taken at, stored in env_args for replay.
        self.action_hz = action_hz
        self.compression = compression
        #: Rig order. Baked into every episode; see config/cameras.yaml.
        self.camera_names = tuple(camera_names)
        self.jpeg_quality = jpeg_quality
        #: Observations and extras beyond the schema's, required on every tick once declared.
        self.more_obs_keys = tuple(more_obs_keys)
        self.more_extra_keys = tuple(more_extra_keys)
        self._obs_more: dict[str, list[np.ndarray]] = {}

        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._obs: dict[str, list[np.ndarray]] = {}
        self._actions: list[np.ndarray] = []
        self._extra: dict[str, list[np.ndarray]] = {}
        self._images: dict[str, list[bytes]] = {}
        self._image_shape: tuple[int, int, int] | None = None
        self._encode_q: queue.Queue | None = None
        self._encoder: threading.Thread | None = None
        self._lost = 0
        self._recording = False
        self._start_idx = 0
        self._goal_idx = 0
        self._n_saved = self._existing_demo_count()
        if self._n_saved:
            _log.info("Appending to %s, which already holds %d demos.", self.path, self._n_saved)

    # -- state ------------------------------------------------------------ #

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def n_saved(self) -> int:
        return self._n_saved

    @property
    def n_frames(self) -> int:
        return len(self._actions)

    def _existing_demo_count(self) -> int:
        if not self.path.exists():
            return 0
        try:
            with h5py.File(self.path, "r") as f:
                return len(f["data"]) if "data" in f else 0
        except OSError:
            _log.warning("%s exists but is not readable HDF5; it will be replaced.", self.path)
            return 0

    # -- JPEG encoding, off the control loop ------------------------------- #

    def _encode_loop(self) -> None:
        """Drain raw frames, encode, append. One thread, so order is FIFO."""
        import cv2  # noqa: PLC0415

        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        assert self._encode_q is not None
        while True:
            frames = self._encode_q.get()
            if frames is None:  # sentinel from _stop_encoder
                return
            for name, frame in zip(self.camera_names, frames):
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), params)
                if not ok:
                    # Appending nothing would shorten this camera's list and
                    # misalign every later frame, so count it as a loss instead.
                    self._lost += 1
                    _log.error("JPEG encode failed for camera %r.", name)
                    continue
                self._images[name].append(buf.tobytes())

    def _start_encoder(self) -> None:
        if not self.camera_names:
            return
        self._images = {name: [] for name in self.camera_names}
        self._encode_q = queue.Queue(maxsize=self.QUEUE_DEPTH)
        self._lost = 0
        self._encoder = threading.Thread(target=self._encode_loop, name="jpeg-encode",
                                         daemon=True)
        self._encoder.start()

    def _stop_encoder(self) -> None:
        """Drain and join. Must be called before reading `self._images`."""
        if self._encoder is None:
            return
        assert self._encode_q is not None
        self._encode_q.put(None)
        self._encoder.join(timeout=30.0)
        if self._encoder.is_alive():
            _log.error("JPEG encoder did not finish within 30 s.")
            self._lost += 1
        self._encoder = None
        self._encode_q = None

    # -- episode lifecycle ------------------------------------------------ #

    def start_episode(self, start_idx: int, goal_idx: int) -> None:
        if self._recording:
            raise RuntimeError("An episode is already being recorded.")
        # Validate now rather than at write time, so a bad index cannot waste a
        # demonstration the operator has already performed.
        self.task.one_hot("start", start_idx)
        self.task.one_hot("goal", goal_idx)
        self._obs = {k: [] for k in OBS_KEYS}
        self._obs_more = {k: [] for k in self.more_obs_keys}
        self._extra = {k: [] for k in EXTRA_KEYS + self.more_extra_keys}
        if self.record_hand_joints:
            self._extra[HAND_JOINTS_KEY] = []
        self._actions = []
        self._start_idx = start_idx
        self._goal_idx = goal_idx
        self._episode_attrs = {}
        self._start_encoder()
        self._recording = True

    def add(
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
        extra: dict[str, np.ndarray],
        images: list[np.ndarray] | None = None,
    ) -> None:
        if not self._recording:
            return
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != ACTION_DIM:
            raise ValueError(f"Action must have {ACTION_DIM} elements, got {action.shape[0]}.")
        for key in OBS_KEYS:
            if key not in obs:
                raise KeyError(f"Observation is missing required key {key!r}.")
            self._obs[key].append(np.asarray(obs[key], dtype=np.float32).reshape(-1))
        for key in self.more_obs_keys:
            if key not in obs:
                raise KeyError(f"Observation is missing declared key {key!r}.")
            self._obs_more[key].append(np.asarray(obs[key], dtype=np.float32))
        for key in self.more_extra_keys:
            if key not in extra:
                raise KeyError(f"Extra is missing declared key {key!r}.")
        for key in self._extra:
            if key in extra:
                self._extra[key].append(np.asarray(extra[key], dtype=np.float32))
        self._queue_images(images)
        self._actions.append(action)

    def _queue_images(self, images: list[np.ndarray] | None) -> None:
        """Hand this tick's frames to the encoder, or fail the episode trying.

        A missing frame is not recoverable: every later image would pair with
        the wrong action, and the file would train without complaint. So a
        backed-up queue marks the episode lost rather than dropping quietly,
        and `save_episode` refuses it.
        """
        if not self.camera_names:
            return
        if images is None or len(images) != len(self.camera_names):
            raise ValueError(
                f"Expected {len(self.camera_names)} frames for cameras "
                f"{list(self.camera_names)}, got "
                f"{'none' if images is None else len(images)}."
            )
        if self._image_shape is None:
            self._image_shape = tuple(int(v) for v in np.shape(images[0]))  # type: ignore[assignment]
        assert self._encode_q is not None
        try:
            # Copy: the rig hands out its live buffer, which the capture thread
            # is free to overwrite before the encoder gets to it.
            self._encode_q.put([np.array(f, copy=True) for f in images], timeout=0.5)
        except queue.Full:
            self._lost += 1
            _log.error("JPEG encoder fell behind; this episode can no longer be saved.")

    def set_episode_attrs(self, **attrs: object) -> None:
        """Extra HDF5 attributes for the episode being recorded.

        For per-episode facts the recorder cannot know: which object was used,
        how much approach error was injected, where the object was seen. All of
        them are unrecoverable once the episode is written, and all of them are
        needed to report a result per object or per noise magnitude.
        """
        if not self._recording:
            raise RuntimeError("No episode is being recorded.")
        self._episode_attrs.update(attrs)

    def discard_episode(self) -> None:
        self._stop_encoder()
        self._recording = False
        self._obs = {}
        self._obs_more = {}
        self._extra = {}
        self._actions = []
        self._images = {}
        self._episode_attrs = {}
        self._lost = 0

    def save_episode(self, success: bool = True) -> int:
        """Write the buffered episode. Returns its demo index."""
        if not self._recording:
            raise RuntimeError("No episode is being recorded.")
        if not self._actions:
            self.discard_episode()
            raise ValueError("Refusing to save an empty episode.")

        # Wait for the encoder before touching self._images, and only then check
        # the counts -- mid-episode they are legitimately behind the actions.
        self._stop_encoder()
        n = len(self._actions)
        if self._lost:
            # Read the count BEFORE discarding -- discard_episode resets it, and
            # the message would otherwise always report zero losses.
            lost = self._lost
            self.discard_episode()
            raise RuntimeError(
                f"Refusing to save: {lost} frame(s) were lost, so images no "
                "longer line up with actions. Re-record this episode."
            )
        for name in self.camera_names:
            got = len(self._images.get(name, []))
            if got != n:
                self.discard_episode()
                raise RuntimeError(
                    f"Refusing to save: camera {name!r} produced {got} images for "
                    f"{n} actions. Image k must be the observation that produced "
                    "action k."
                )

        index = self._n_saved
        with h5py.File(self.path, "a") as f:
            data = f.require_group("data")
            demo = data.create_group(f"demo_{index}")
            demo.attrs["num_samples"] = len(self._actions)
            demo.attrs["success"] = success
            demo.attrs["start_idx"] = self._start_idx
            demo.attrs["goal_idx"] = self._goal_idx
            demo.attrs["start_name"] = self.task.starts[self._start_idx]
            demo.attrs["goal_name"] = self.task.goals[self._goal_idx]
            demo.attrs["recorded_at"] = datetime.now(UTC).isoformat()
            for key, value in self._episode_attrs.items():
                demo.attrs[key] = value

            self._write(demo, "actions", np.stack(self._actions))
            obs_group = demo.create_group("obs")
            for key, frames in self._obs.items():
                self._write(obs_group, key, np.stack(frames))
            for key, frames in self._obs_more.items():
                self._write(obs_group, key, np.stack(frames))
            self._write_images(obs_group)
            extra_group = demo.create_group("extra")
            for key, frames in self._extra.items():
                if frames:
                    self._write(extra_group, key, np.stack(frames))

            data.attrs["total"] = int(data.attrs.get("total", 0)) + len(self._actions)
            data.attrs["env_args"] = self._env_args()

        self._n_saved += 1
        self.discard_episode()
        return index

    def _write(self, group: h5py.Group, name: str, array: np.ndarray) -> None:
        group.create_dataset(name, data=array, compression=self.compression)

    def _write_images(self, obs_group: h5py.Group) -> None:
        """obs/images/<camera> as vlen uint8: one JPEG blob per action tick.

        No compression filter -- JPEG is already compressed, and gzip on top
        costs time to save nothing.
        """
        if not self.camera_names:
            return
        images = obs_group.create_group("images")
        vlen = h5py.vlen_dtype(np.uint8)
        for name in self.camera_names:
            blobs = self._images[name]
            dataset = images.create_dataset(name, (len(blobs),), dtype=vlen)
            for i, blob in enumerate(blobs):
                dataset[i] = np.frombuffer(blob, dtype=np.uint8)
            dataset.attrs["encoding"] = "jpeg"
            if self._image_shape is not None:
                dataset.attrs["shape"] = self._image_shape

    def _env_args(self) -> str:
        """robomimic-compatible metadata, plus what this project needs to replay."""
        return json.dumps(
            {
                "env_name": self.task.name,
                "type": 2,  # robomimic's marker for a non-gym environment
                "env_kwargs": {
                    "robot": "UR5e",
                    # Which Wuji Hand produced this. Left and right are
                    # mirror images, so a policy trained on one will not
                    # transfer to the other.
                    "hand_side": self.hand_side,
                    # And which generation. Datasets recorded before
                    # 2026-10 predate this field and came off the
                    # first-generation hand, whose joint limits -- and
                    # therefore whose 0..1 normalisation -- differ on all 20
                    # joints. They are not replayable here.
                    "hand_version": 2,
                    "starts": list(self.task.starts),
                    "goals": list(self.task.goals),
                    "obs_keys": list(OBS_KEYS),
                    "more_obs_keys": list(self.more_obs_keys),
                    "more_extra_keys": list(self.more_extra_keys),
                    "action_dim": ACTION_DIM,
                    "action_layout": (
                        f"{N_JOINTS} joint position targets + "
                        f"{GRIPPER_DIM} end-effector joint commands"
                    ),
                    # The rate actions were taken at. Replay and rollout both
                    # need it: playing a 25 Hz trajectory at the 125 Hz servo
                    # rate runs the arm 5x too fast.
                    "action_hz": self.action_hz,
                    # Rig order, and what the images in obs/images look like.
                    # A checkpoint records the same order; if they disagree the
                    # model silently receives wrist where it expects static.
                    "camera_names": list(self.camera_names),
                    "image_shape": list(self._image_shape) if self._image_shape else None,
                },
            }
        )

    # -- misc ------------------------------------------------------------- #

    def summary(self) -> str:
        return f"{self._n_saved} demos in {self.path}"
