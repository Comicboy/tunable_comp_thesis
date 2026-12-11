"""The admittance law's slope with respect to the fingertip forces: the target of the Sobolev term.

Added 2026-12-10 (Balázs + Claude; notes_real_setup.md 10.12). The policy is trained with an extra
loss term that matches its derivative with respect to each fingertip's force input to the expert's
derivative. The expert is the operator plus the controller; the operator felt no force, so the
expert's only dependence on a fingertip force is that finger's controller:

    q_cmd = clip(q_ref + J_f^+(q) e_f),   e_f = -F_f n_f / K  (steady state of M e'' + D e' + K e = f)

    d q_cmd[finger f] / d F_f = -J_f^+(q) n_f / K            [rad/N], 4 values per finger

with J_f^+ = J_f^T (J_f J_f^T + lambda^2 I)^-1 the controller's damped pseudo-inverse of finger f's
fingertip Jacobian at the measured pose, at the law's contact point (the distal link's COM), and n_f
the pad normal. "Steady" (decided for v1): the extra force is taken to have been there long enough
for the law to settle, so every chunk element gets the same slope (10.12, section 8). The operator's
q_ref and the law's internal state drop out (the law is linear), so the slope needs neither.

Where the law cannot move, the slope is 0: a joint whose recorded command sits at its command limit
in the direction the yield would push it (mainly the thumb's outer joints at their 0 deg floor), and
a finger whose offset e is at the max_offset clamp. Only each finger's own joints are filled; the
loss uses only those (decided 2026-12-10: no zero targets for the arm and the other fingers).

numpy only (no torch): used by convert_real_to_lerobot.py --law-slope.
"""

from __future__ import annotations

import numpy as np

from .admittance import AdmittanceParams, dls
from .hand_model import FINGERS, HandModel

#: A recorded command within this of a limit counts as at the limit [rad] (0..1 commands stored as float32).
LIMIT_TOL = 1e-5


def params_from_attrs(a) -> AdmittanceParams:
    """The demo's law parameters (attributes written by tactile_admittance.py; as inspect_real.py's re-run)."""
    def get(key, default):
        v = a[key] if key in a else default
        return v.decode() if isinstance(v, bytes) else v
    return AdmittanceParams(law=str(get("admittance_law", "dynamic")),
                            mass=float(get("admittance_mass", AdmittanceParams.mass)),
                            damping_ratio=float(get("admittance_damping_ratio", 1.0)),
                            max_offset=float(get("admittance_max_offset", AdmittanceParams.max_offset)),
                            force_filter_alpha=float(get("admittance_force_filter_alpha", 1.0)),
                            ik_damping=float(get("admittance_ik_damping", AdmittanceParams.ik_damping)),
                            contact_point=str(get("admittance_contact_point", "com")))


def steady_slopes(model: HandModel, q: np.ndarray, q_cmd: np.ndarray, e: np.ndarray, K: float,
                  params: AdmittanceParams, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """d q_cmd / d F per finger at one sample, (20,) [rad/N] in device order (finger f's 4 joints
    respond to F_f; the 20 values hold the five fingers' own blocks).

    q: measured hand angles (20,) [rad]; q_cmd: the recorded command (20,) [rad]; e: the law's offset
    per fingertip (5, 3) [m]; K: the stiffness [N/m]; lower/upper: the command range (20,) [rad].
    """
    q = np.asarray(q, float).reshape(20)
    q_cmd = np.asarray(q_cmd, float).reshape(20)
    e = np.asarray(e, float).reshape(len(FINGERS), 3)
    out = np.zeros(20)
    if not np.isfinite(K):
        return out                                    # K = inf: the law is off
    for i, f in enumerate(FINGERS):
        if np.linalg.norm(e[i]) >= params.max_offset - 1e-9:
            continue                                  # at the clamp: more force, no more yield
        point = model.distal_com[f] if params.contact_point == "com" else None
        J = model.jacobian(q, f, point)
        n = model.finger(q, f).pad_normal
        s = -dls(J, n, params.ik_damping) / K         # e = -F n / K, linear in F
        sl = model.finger_slice(f)
        blocked = ((q_cmd[sl] <= lower[sl] + LIMIT_TOL) & (s < 0)) | ((q_cmd[sl] >= upper[sl] - LIMIT_TOL) & (s > 0))
        out[sl] = np.where(blocked, 0.0, s)
    return out


def episode_slopes(model: HandModel, hand_q: np.ndarray, hand_cmd: np.ndarray, tip_offset: np.ndarray, K: float,
                   params: AdmittanceParams, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """steady_slopes for every sample of an episode: (T, 20) [rad/N]."""
    T = len(hand_q)
    return np.stack([steady_slopes(model, hand_q[t], hand_cmd[t], tip_offset[t], K, params, lower, upper)
                     for t in range(T)]).astype(np.float32)


def fingertip_slopes(model: HandModel, hand_q: np.ndarray, slopes: np.ndarray, contact_point: str = "com") -> np.ndarray:
    """The slopes as fingertip motion along the pad normal, n^T J (d q_cmd / d F) per finger [m/N], (T, 5):
    -1/K times the share of the offset the damped pseudo-inverse delivers (0.98-1 except near-straight
    fingers), 0 where blocked. A check of the converter's output."""
    out = np.zeros((len(hand_q), len(FINGERS)))
    for t in range(len(hand_q)):
        for i, f in enumerate(FINGERS):
            point = model.distal_com[f] if contact_point == "com" else None
            row = model.finger(hand_q[t], f).pad_normal @ model.jacobian(hand_q[t], f, point)
            out[t, i] = row @ slopes[t, model.finger_slice(f)]
    return out