"""Serves a trained LeRobot policy over a TCP socket, for rollouts in Isaac Lab and on the real robot.

Runs in the "lerobot" conda env (LeRobot 0.6.1, Python 3.12). The rollout script
(scripts/il/rollout_policy.py) runs in the Isaac Lab env and asks this server for one action per env
step. Two processes because the two envs cannot share one Python (see
claude/notes_imitation_learning.md, "Training setup").

    python scripts/il/policy_server.py --policy logs/il_train/act_v1/checkpoints/last/pretrained_model
    python scripts/il/policy_server.py --policy ... --n_action_steps 20        # re-plan every 20 steps
    python scripts/il/policy_server.py --policy ... --temporal_ensemble 0.01   # ACT paper's ensembling
    python scripts/il/policy_server.py --policy ... --temporal_ensemble 0.01 --temporal_ensemble_hand=-0.1

The policy is run exactly as LeRobot runs it (as in lerobot-eval / lerobot-rollout): weights and
config with the policy class's from_pretrained, the pre-processor (adds the batch dimension, moves to
the GPU, normalises with the dataset statistics saved in the checkpoint) and the post-processor
(un-normalises the action, back to the CPU) loaded from the same checkpoint, then
policy.select_action. For ACT, select_action keeps a queue: it predicts a chunk of chunk_size actions,
returns the first n_action_steps of them one per call, and predicts again when the queue is empty.
With temporal ensembling it predicts a chunk at every call and returns a weighted average of all
chunks' predictions for this step (weights exp(-coeff * i), i = 0 for the oldest prediction).
n_action_steps and the ensembling only change inference, so they can be chosen here without retraining.

Separate ensembling for arm and hand (2026-12-14, notes_real_setup.md 10.17): with --temporal_ensemble_hand
the first --arm_dims action dimensions (the arm's joint targets) are ensembled with --temporal_ensemble and
the rest (the hand) with --temporal_ensemble_hand, from the same predicted chunks: the policy's ensembler is
replaced by two of LeRobot's own ACTTemporalEnsembler, one per part. Why: the arm's start from rest is
time-driven (the old chunks' later steps move the plan on; at -0.1 the arm stalled in 13/20 episodes), the
hand's reaction to the force is feedback-driven (old chunks carry old forces, the delay drives the K = 100
swing). The ensembler treats every action dimension separately, so with equal coefficients the split gives
exactly LeRobot's result; checked at start-up against LeRobot's class (equal, and each part equal to a full
ensembler with its own coefficient).

Protocol: one JSON object per line, request -> reply.
    {"cmd": "info"}                                       -> policy type, sizes, image keys, inference settings
    {"cmd": "reset"}                                      -> clears the action queue (call at every episode start)
    {"cmd": "act", "state": [48], "env_state": [3]}       -> {"action": [26], "infer_ms": ..., "replanned": ...}
    {"cmd": "act", "state": [38], "images": {"wrist": "<base64 JPEG>"}}     (real robot, 2026-12-06)
"env_state" only when the policy was trained with an environment state; "images" (camera name ->
base64 JPEG, as the recorder stores them, so the policy sees the same compression as in training)
only when it was trained with images. Images are decoded to RGB and must have the trained size.
One client at a time; when it disconnects the server waits for the next one (Ctrl+C to stop).
--host 0.0.0.0 serves other machines (e.g. the GPU PC serving the robot PC); default local only.
"""

import argparse
import base64
import json
import socket
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

# project policy types (LeRobot plugins in scripts/il/lerobot_plugins): importing registers them, so
# their checkpoints load like ACT ones (e.g. act_ktoken: ACT with the stiffness as its own token)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "lerobot_plugins"))
import act_ktoken  # noqa: F401,E402

parser = argparse.ArgumentParser(description="Serve a LeRobot policy to the Isaac Lab rollout script.")
parser.add_argument("--policy", required=True, help="checkpoint folder with config.json + model.safetensors "
                    "(…/checkpoints/<step>/pretrained_model)")
parser.add_argument("--port", type=int, default=9880, help="TCP port")
parser.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: every interface)")
parser.add_argument("--device", default="cuda")
parser.add_argument("--n_action_steps", type=int, default=None,
                    help="actions executed per predicted chunk (default: the checkpoint's, ACT: 100)")
parser.add_argument("--temporal_ensemble", type=float, default=None,
                    help="ACT temporal ensembling coefficient (e.g. 0.01); predicts every step (n_action_steps = 1)")
parser.add_argument("--temporal_ensemble_hand", type=float, default=None,
                    help="separate ensembling coefficient for the hand (the dimensions after --arm_dims); "
                         "needs --temporal_ensemble, which then applies to the arm")
parser.add_argument("--arm_dims", type=int, default=6, help="leading action dimensions that belong to the arm")
parser.add_argument("--task", default="Lift the cube 15 cm above the table and hold it there",
                    help="task string (as in the dataset; ACT does not use it)")
args = parser.parse_args()
if args.temporal_ensemble_hand is not None and args.temporal_ensemble is None:
    parser.error("--temporal_ensemble_hand needs --temporal_ensemble (the arm's coefficient)")

STATE, ENV_STATE, ACTION = "observation.state", "observation.environment_state", "action"
IMAGES = "observation.images."


def decode_jpeg(text: str):
    """base64 JPEG (his recorder: RGB frames written as BGR JPEG) -> RGB uint8 (H, W, 3)."""
    import cv2
    img = cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("an image does not decode")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class SplitEnsembler:
    """Two temporal ensemblers on the same chunks: dimensions [0, n_arm) with coeff_arm, the rest with
    coeff_hand. `make` is LeRobot's ACTTemporalEnsembler class (make(coeff, chunk_size)); update/reset as it."""

    def __init__(self, make, coeff_arm: float, coeff_hand: float, chunk_size: int, n_arm: int) -> None:
        self.arm, self.hand, self.n_arm = make(coeff_arm, chunk_size), make(coeff_hand, chunk_size), n_arm

    def reset(self) -> None:
        self.arm.reset()
        self.hand.reset()

    def update(self, actions: torch.Tensor) -> torch.Tensor:
        a = self.arm.update(actions[..., :self.n_arm].contiguous().clone())
        h = self.hand.update(actions[..., self.n_arm:].contiguous().clone())
        return torch.cat([a, h], dim=-1)


def check_split(make, coeff_arm: float, coeff_hand: float, chunk_size: int, n_arm: int, action_dim: int) -> None:
    """The split against LeRobot's own ensembler on random chunks: each part must equal a full ensembler with
    that part's coefficient (so equal coefficients give exactly LeRobot's single ensembler)."""
    g = torch.Generator().manual_seed(0)
    split = SplitEnsembler(make, coeff_arm, coeff_hand, chunk_size, n_arm)
    full_arm, full_hand = make(coeff_arm, chunk_size), make(coeff_hand, chunk_size)
    for _ in range(2):                                     # twice: reset must clear the state
        split.reset(); full_arm.reset(); full_hand.reset()
        for _ in range(chunk_size + 10):
            x = torch.randn(1, chunk_size, action_dim, generator=g)
            s = split.update(x)
            a, h = full_arm.update(x.clone()), full_hand.update(x.clone())
            if not (torch.allclose(s[..., :n_arm], a[..., :n_arm], atol=1e-6, rtol=0)
                    and torch.allclose(s[..., n_arm:], h[..., n_arm:], atol=1e-6, rtol=0)):
                raise SystemExit("separate ensembling differs from LeRobot's ensembler: not starting")


def mean_age(coeff: float, chunk_size: int) -> float:
    """Mean age [steps] of the predictions averaged into an executed action, once chunk_size chunks overlap
    (weights exp(-coeff i), i = 0 for the oldest prediction, which is chunk_size - 1 steps old)."""
    i = np.arange(chunk_size)
    w = np.exp(-coeff * i)
    return float(np.sum(w * (chunk_size - 1 - i)) / np.sum(w))


def load_policy():
    path = str(Path(args.policy))
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = path
    cfg.device = args.device
    # inference settings (do not change the trained weights)
    if args.temporal_ensemble is not None:
        cfg.temporal_ensemble_coeff = args.temporal_ensemble
        cfg.n_action_steps = 1
    elif args.n_action_steps is not None:
        if not 1 <= args.n_action_steps <= cfg.chunk_size:
            raise SystemExit(f"--n_action_steps must be in [1, {cfg.chunk_size}] (the chunk size)")
        cfg.n_action_steps = args.n_action_steps
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    policy.eval()
    if args.temporal_ensemble_hand is not None:
        make = type(policy.temporal_ensembler)                  # LeRobot's ACTTemporalEnsembler
        n_act = int(cfg.output_features["action"].shape[0])
        if not 0 < args.arm_dims < n_act:
            raise SystemExit(f"--arm_dims must be in [1, {n_act - 1}]")
        check_split(make, args.temporal_ensemble, args.temporal_ensemble_hand, cfg.chunk_size, args.arm_dims, n_act)
        policy.temporal_ensembler = SplitEnsembler(make, args.temporal_ensemble, args.temporal_ensemble_hand,
                                                   cfg.chunk_size, args.arm_dims)
        policy.reset()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    return cfg, policy, pre, post


def main():
    cfg, policy, pre, post = load_policy()
    dims = {k: int(cfg.input_features[k].shape[0]) for k in (STATE, ENV_STATE) if k in cfg.input_features}
    dims[ACTION] = int(cfg.output_features[ACTION].shape[0])
    images = {k[len(IMAGES):]: tuple(int(v) for v in ft.shape) for k, ft in cfg.input_features.items()
              if k.startswith(IMAGES)}                                   # camera -> (C, H, W)
    info = {
        "policy": cfg.type,
        "checkpoint": str(Path(args.policy).resolve()),
        "state_dim": dims[STATE],
        "env_state_dim": dims.get(ENV_STATE, 0),
        "images": {c: list(s) for c, s in images.items()},
        "action_dim": dims[ACTION],
        "chunk_size": getattr(cfg, "chunk_size", None),
        "n_action_steps": getattr(cfg, "n_action_steps", None),
        "temporal_ensemble_coeff": getattr(cfg, "temporal_ensemble_coeff", None),
        "temporal_ensemble_coeff_hand": args.temporal_ensemble_hand,
        "arm_dims": args.arm_dims if args.temporal_ensemble_hand is not None else None,
        "device": args.device,
    }
    print(f"[server] {json.dumps(info)}")
    if args.temporal_ensemble is not None:
        ages = {"arm" if args.temporal_ensemble_hand is not None else "all": args.temporal_ensemble}
        if args.temporal_ensemble_hand is not None:
            ages["hand"] = args.temporal_ensemble_hand
        print("[server] temporal ensembling, mean age of the averaged predictions: " + ", ".join(
            f"{k} (coeff {c:g}) {mean_age(c, cfg.chunk_size):.1f} steps" for k, c in ages.items())
            + ("; separate arm/hand ensembling checked against LeRobot's ensembler" if args.temporal_ensemble_hand is not None else ""))
    device = torch.device(args.device)

    def reset():
        policy.reset()
        pre.reset()
        post.reset()

    def act(state, env_state=None, imgs=None, raw=None):
        obs = {STATE: np.asarray(state, dtype=np.float32)}
        if ENV_STATE in dims:
            obs[ENV_STATE] = np.asarray(env_state if env_state is not None else [], dtype=np.float32)
        for k in (STATE, ENV_STATE):
            if k in obs and obs[k].shape != (dims[k],):
                raise ValueError(f"expected {dims[k]} numbers for {k}, got {obs[k].shape}")
        for cam, (c, h, w) in images.items():
            if raw is None and cam not in (imgs or {}):
                raise ValueError(f"the policy needs a {cam} image; the request has {sorted(imgs or {}) or 'none'}")
            img = raw[cam] if raw is not None else decode_jpeg(imgs[cam])
            if img.shape != (h, w, c):
                raise ValueError(f"{cam} image {img.shape}, trained on {(h, w, c)}")
            obs[IMAGES + cam] = img
        queue = getattr(policy, "_action_queue", None)
        replanned = queue is None or len(queue) == 0  # ACT predicts a new chunk on this call
        t0 = time.perf_counter()
        with torch.inference_mode():
            batch = prepare_observation_for_inference(obs, device, args.task, "ur5_wuji")
            batch = pre(batch)
            action = policy.select_action(batch)
            action = post(action)
        a = action.squeeze(0).detach().cpu().numpy().astype(float)
        return {"action": a.tolist(), "infer_ms": 1000 * (time.perf_counter() - t0), "replanned": bool(replanned)}

    # warm-up: the first call on the GPU is slow (~100 ms: kernels are loaded/compiled), so do it now
    warm = act([0.0] * dims[STATE], [0.0] * dims.get(ENV_STATE, 0),
               raw={cam: np.zeros((h, w, c), np.uint8) for cam, (c, h, w) in images.items()})
    reset()
    print(f"[server] warm-up call {warm['infer_ms']:.1f} ms")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"[server] listening on {args.host}:{args.port} (Ctrl+C to stop)")
    try:
        while True:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # no batching delay for small messages
            print("[server] client connected")
            reset()
            with conn, conn.makefile("rw", encoding="utf-8") as f:
                for line in f:
                    try:
                        req = json.loads(line)
                        cmd = req.get("cmd")
                        if cmd == "act":
                            rep = act(req["state"], req.get("env_state"), req.get("images"))
                        elif cmd == "reset":
                            reset()
                            rep = {"ok": True}
                        elif cmd == "info":
                            rep = info
                        else:
                            rep = {"error": f"unknown cmd {cmd!r}"}
                    except Exception as exc:  # report to the client instead of dying
                        rep = {"error": f"{type(exc).__name__}: {exc}"}
                    f.write(json.dumps(rep) + "\n")
                    f.flush()
            print("[server] client disconnected")
    except KeyboardInterrupt:
        print("\n[server] stopped")
    finally:
        srv.close()


if __name__ == "__main__":
    main()