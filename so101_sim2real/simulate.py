"""Open-loop simulation of a recorded command sequence."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .model import ArmModel
from .params import ServoParams
from .trajectory import Trajectory

try:  # MuJoCo >= 3.1.2 ships a C rollout that is much faster than a Python loop.
    from mujoco import rollout as _rollout
except ImportError:  # pragma: no cover
    _rollout = None


def command_at(t: np.ndarray, cmd: np.ndarray, times: np.ndarray, hold: str = "linear") -> np.ndarray:
    """Commanded positions at arbitrary times.

    hold="linear" interpolates between samples, which keeps the simulated trajectory a
    smooth function of the latency. hold="zoh" holds each sample until the next one,
    as a servo receiving discrete goal positions does; the identified latency then
    absorbs roughly half a sample period less.
    """
    if hold == "linear":
        return np.column_stack([np.interp(times, t, cmd[:, j]) for j in range(cmd.shape[1])])
    if hold == "zoh":
        idx = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 1)
        return cmd[idx]
    raise ValueError("hold must be 'linear' or 'zoh'")


def simulate(
    arm: ArmModel,
    params: ServoParams,
    traj: Trajectory,
    hold: str = "linear",
    use_rollout: bool = True,
) -> np.ndarray:
    """Simulate ``traj.cmd`` and return predicted joint positions at ``traj.t``.

    The arm starts at rest at the first measured position (or the first command when
    nothing was measured). Joints with an actuator that are not part of ``traj`` hold
    their initial model position.
    """
    m, d = arm.model, arm.data
    arm.apply(params)
    joints = traj.joints
    qidx = arm.qpos_index(joints)
    aidx = arm.act_index(joints)

    dt = m.opt.timestep
    t0 = float(traj.t[0])
    nstep = max(1, math.ceil((traj.t[-1] - t0) / dt - 1e-9))
    step_start = t0 + dt * np.arange(nstep)

    mujoco.mj_resetData(m, d)
    q0 = np.where(np.isfinite(traj.q[0]), traj.q[0], traj.cmd[0])
    d.qpos[qidx] = q0
    mujoco.mj_forward(m, d)

    hold_all = np.zeros(m.nu)  # every other actuator holds where it starts
    for name in arm.joint_names:
        hold_all[arm.act_index([name])] = d.qpos[arm.qpos_index([name])]
    ctrl = np.tile(hold_all, (nstep, 1))
    ctrl[:, aidx] = command_at(traj.t, traj.cmd, step_start - params.latency, hold)

    if use_rollout and _rollout is not None:
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        state0 = np.empty(mujoco.mj_stateSize(m, spec))
        mujoco.mj_getState(m, d, state0, spec)
        states, _ = _rollout.rollout(m, d, state0[None], ctrl[None])
        qpos = states[0, :, 1 : 1 + m.nq][:, qidx]  # state layout: time, qpos, qvel, ...
    else:
        qpos = np.empty((nstep, len(joints)))
        for k in range(nstep):
            d.ctrl[:] = ctrl[k]
            mujoco.mj_step(m, d)
            qpos[k] = d.qpos[qidx]

    sim_t = np.concatenate([[t0], step_start + dt])
    sim_q = np.vstack([q0, qpos])
    return np.column_stack([np.interp(traj.t, sim_t, sim_q[:, j]) for j in range(len(joints))])


def rmse(arm: ArmModel, params: ServoParams, traj: Trajectory, warmup: float = 0.0, **kw) -> np.ndarray:
    """Per-joint RMS error (rad) between simulation and measurement after ``warmup`` seconds."""
    q_sim = simulate(arm, params, traj, **kw)
    keep = traj.t >= traj.t[0] + warmup
    err = q_sim[keep] - traj.q[keep]
    return np.sqrt(np.nanmean(err**2, axis=0))
