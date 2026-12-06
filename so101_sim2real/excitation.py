"""Command trajectories that excite the servo dynamics for identification."""

from __future__ import annotations

import numpy as np

from .params import ARM_JOINTS
from .trajectory import Trajectory

# A pose with the arm roughly upright and the elbow bent, away from joint limits.
HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -0.6,
    "elbow_flex": 0.6,
    "wrist_flex": 0.4,
    "wrist_roll": 0.0,
}


def multisine(
    duration: float = 20.0,
    rate: float = 50.0,
    joints=ARM_JOINTS,
    center: dict | None = None,
    amplitude: float | dict = 0.35,
    f_min: float = 0.1,
    f_max: float = 2.0,
    n_freqs: int = 6,
    hold: float = 1.5,
    ramp: float = 1.0,
    seed: int = 0,
) -> Trajectory:
    """A sum of sines per joint around ``center``, with a still start and end.

    Each joint gets its own interleaved set of frequencies so the joints move in an
    uncorrelated way. Phases follow Schroeder's formula to keep the peak low, and the
    signal is scaled so each joint's peak deviation equals its amplitude (radians).
    The returned trajectory has no measurements (``q`` is NaN).
    """
    rng = np.random.default_rng(seed)
    center = {**HOME, **(center or {})}
    amp = amplitude if isinstance(amplitude, dict) else {j: amplitude for j in joints}

    total = duration + 2 * hold
    t = np.arange(0.0, total + 1e-9, 1.0 / rate)
    s = np.clip(t - hold, 0.0, duration)
    env = np.ones_like(t)
    if ramp > 0:
        r_in = np.clip(s / ramp, 0, 1)
        r_out = np.clip((duration - s) / ramp, 0, 1)
        env = 0.5 - 0.5 * np.cos(np.pi * np.minimum(r_in, r_out))
    env[(t < hold) | (t > hold + duration)] = 0.0

    freqs = np.geomspace(f_min, f_max, n_freqs * len(joints))
    cmd = np.empty((len(t), len(joints)))
    for i, j in enumerate(joints):
        f = freqs[i :: len(joints)]
        k = np.arange(1, len(f) + 1)
        phase = -np.pi * k * (k - 1) / len(f) + rng.uniform(0, 2 * np.pi)
        x = np.sum(np.sin(2 * np.pi * np.outer(s, f) + phase) / np.sqrt(f / f[0]), axis=1)
        x *= env
        peak = np.max(np.abs(x))
        cmd[:, i] = center[j] + (amp[j] * x / peak if peak > 0 else 0.0)
    return Trajectory(t, cmd, np.full_like(cmd, np.nan), tuple(joints))


def steps(
    levels: dict,
    dwell: float = 1.5,
    rate: float = 50.0,
    joints=ARM_JOINTS,
    center: dict | None = None,
) -> Trajectory:
    """Step commands, one joint at a time, returning to ``center`` after each step.

    ``levels`` maps a joint to a list of offsets (radians) from its center position.
    Large steps saturate the actuator and help identify ``max_torque``.
    """
    center = {**HOME, **(center or {})}
    base = np.array([center[j] for j in joints])
    rows = [base]
    for j, offs in levels.items():
        i = joints.index(j)
        for o in offs:
            target = base.copy()
            target[i] += o
            rows += [target, base]
    n = int(round(dwell * rate))
    cmd = np.repeat(np.array(rows), n, axis=0)
    t = np.arange(len(cmd)) / rate
    return Trajectory(t, cmd, np.full_like(cmd, np.nan), tuple(joints))


def concatenate(*trajs: Trajectory, gap: float | None = None) -> Trajectory:
    """Join trajectories in time. They must share joints and sample rate."""
    joints = trajs[0].joints
    dt = float(np.median(np.diff(trajs[0].t)))
    out_t, out_c, out_q, t_next = [], [], [], 0.0
    for tr in trajs:
        if tr.joints != joints:
            raise ValueError("all trajectories must have the same joints")
        out_t.append(tr.t - tr.t[0] + t_next)
        out_c.append(tr.cmd)
        out_q.append(tr.q)
        t_next = out_t[-1][-1] + (gap if gap is not None else dt)
    return Trajectory(np.concatenate(out_t), np.vstack(out_c), np.vstack(out_q), joints)


def clip_to_limits(traj: Trajectory, ctrl_range: np.ndarray, margin: float = 0.1) -> Trajectory:
    """Clip commands to ``ctrl_range`` (J x 2) shrunk by ``margin`` radians."""
    lo, hi = ctrl_range[:, 0] + margin, ctrl_range[:, 1] - margin
    return Trajectory(traj.t, np.clip(traj.cmd, lo, hi), traj.q, traj.joints)


def default_plan(seed: int = 0, rate: float = 50.0, amplitude: float = 0.35) -> Trajectory:
    """The recommended recording: a 20 s multisine followed by moderate steps."""
    ms = multisine(duration=20.0, rate=rate, amplitude=amplitude, seed=seed)
    st = steps({j: [0.4, -0.4] for j in ARM_JOINTS}, dwell=1.2, rate=rate)
    return concatenate(ms, st)
