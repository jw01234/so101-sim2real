"""Fitting servo parameters so that simulation matches recorded data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import ArmModel
from .params import BOUNDS, JOINT_PARAM_NAMES, JointParams, ServoParams
from .simulate import simulate
from .trajectory import Trajectory

# Scales used when a starting value is zero (e.g. no Coulomb friction).
_REF = {"kp": 1000.0, "damping": 3.0, "frictionloss": 0.05, "armature": 0.03, "max_torque": 3.0, "latency": 0.02}


@dataclass
class FitResult:
    params: ServoParams
    initial: ServoParams
    joints: tuple[str, ...]
    rmse_before: np.ndarray
    rmse_after: np.ndarray
    nfev: int
    success: bool
    message: str

    def summary(self) -> str:
        lines = [f"{'joint':<14}{'RMSE before':>14}{'RMSE after':>14}   (degrees)"]
        for j, b, a in zip(self.joints, np.rad2deg(self.rmse_before), np.rad2deg(self.rmse_after)):
            lines.append(f"{j:<14}{b:>14.3f}{a:>14.3f}")
        lines.append(f"latency: {self.initial.latency * 1e3:.1f} ms -> {self.params.latency * 1e3:.1f} ms")
        lines.append(f"{self.nfev} evaluations, {self.message}")
        return "\n".join(lines)


def evaluate(
    arm: ArmModel, params: ServoParams, trajs, joints=None, warmup: float = 0.5, hold: str = "linear"
) -> np.ndarray:
    """Per-joint RMS error (rad) pooled over all trajectories."""
    trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
    joints = tuple(joints or trajs[0].joints)
    sq, n = np.zeros(len(joints)), np.zeros(len(joints))
    for tr in trajs:
        tr = tr.select(joints)
        keep = tr.t >= tr.t[0] + warmup
        err = (simulate(arm, params, tr, hold=hold) - tr.q)[keep]
        ok = np.isfinite(err)
        sq += (np.where(ok, err, 0.0) ** 2).sum(axis=0)
        n += ok.sum(axis=0)
    return np.sqrt(sq / np.maximum(n, 1))


def identify(
    arm: ArmModel,
    trajs,
    init: ServoParams | None = None,
    joints=None,
    fit=JOINT_PARAM_NAMES,
    fit_latency: bool = True,
    warmup: float = 0.5,
    hold: str = "linear",
    regularization: float = 1e-4,
    max_nfev: int = 60,
    verbose: int = 0,
) -> FitResult:
    """Fit servo parameters by nonlinear least squares on joint position error.

    trajs:          one or more recordings with measured positions
    init:           starting parameters (Menagerie STS3215 values by default)
    joints:         joints to fit (all joints in the recordings by default)
    fit:            which per-joint parameters to fit; the rest stay at ``init``
    regularization: weak pull towards ``init`` so that parameters the data cannot
                    see (e.g. max_torque when nothing saturates) stay put
    """
    trajs = [trajs] if isinstance(trajs, Trajectory) else list(trajs)
    joints = tuple(joints or trajs[0].joints)
    trajs = [tr.select(joints) for tr in trajs]
    for tr in trajs:
        if not np.isfinite(tr.q).any():
            raise ValueError("trajectories passed to identify() need measured positions")
    init = (init or ServoParams.default(joints)).copy()
    for j in joints:
        init.joints.setdefault(j, JointParams())
    fit = tuple(fit)
    unknown = set(fit) - set(JOINT_PARAM_NAMES)
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")

    # Layout of the optimisation vector: each value divided by a reference scale.
    slots = [(j, name) for j in joints for name in fit]
    if fit_latency:
        slots.append((None, "latency"))

    def current(j, name, p):
        return p.latency if j is None else getattr(p.joints[j], name)

    ref = np.array([abs(current(j, n, init)) or _REF[n] for j, n in slots])
    x0 = np.array([current(j, n, init) for j, n in slots]) / ref
    lo = np.array([BOUNDS[n][0] for _, n in slots]) / ref
    hi = np.array([BOUNDS[n][1] for _, n in slots]) / ref
    x0 = np.clip(x0, lo, hi)

    def unpack(x) -> ServoParams:
        p = init.copy()
        for (j, name), v in zip(slots, x * ref):
            if j is None:
                p.latency = float(v)
            else:
                setattr(p.joints[j], name, float(v))
        return p

    masks = [(tr.t >= tr.t[0] + warmup)[:, None] & np.isfinite(tr.q) for tr in trajs]
    n_total = sum(int(mk.sum()) for mk in masks)

    def residuals(x):
        p = unpack(x)
        parts = []
        for tr, mk in zip(trajs, masks):
            err = simulate(arm, p, tr, hold=hold) - tr.q
            parts.append(err[mk])
        r = np.concatenate(parts) / np.sqrt(n_total)
        if regularization > 0:
            r = np.concatenate([r, regularization * (x - x0)])
        return r

    rmse_before = evaluate(arm, init, trajs, joints, warmup, hold)
    sol = least_squares(
        residuals,
        x0,
        bounds=(lo, hi),
        method="trf",
        diff_step=1e-3,
        x_scale=1.0,
        max_nfev=max_nfev,
        verbose=verbose,
    )
    params = unpack(sol.x)
    rmse_after = evaluate(arm, params, trajs, joints, warmup, hold)
    return FitResult(params, init, joints, rmse_before, rmse_after, int(sol.nfev), bool(sol.success), sol.message)
