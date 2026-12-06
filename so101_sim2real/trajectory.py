"""Recorded trajectories: commanded and measured joint positions over time."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .params import ARM_JOINTS


@dataclass
class Trajectory:
    """Commands sent to the servos and positions read back, in radians.

    t:      (N,) seconds, increasing
    cmd:    (N, J) commanded joint positions
    q:      (N, J) measured joint positions (may be all-NaN for a command-only plan)
    joints: names of the J columns
    """

    t: np.ndarray
    cmd: np.ndarray
    q: np.ndarray
    joints: tuple[str, ...]

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float)
        self.cmd = np.atleast_2d(np.asarray(self.cmd, dtype=float))
        self.q = np.atleast_2d(np.asarray(self.q, dtype=float))
        self.joints = tuple(self.joints)
        n, j = len(self.t), len(self.joints)
        if self.cmd.shape != (n, j) or self.q.shape != (n, j):
            raise ValueError(f"expected cmd and q of shape {(n, j)}, got {self.cmd.shape} and {self.q.shape}")
        if n > 1 and np.any(np.diff(self.t) <= 0):
            raise ValueError("timestamps must be strictly increasing")

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def select(self, joints) -> "Trajectory":
        idx = [self.joints.index(j) for j in joints]
        return Trajectory(self.t, self.cmd[:, idx], self.q[:, idx], tuple(joints))

    def window(self, t0: float, t1: float) -> "Trajectory":
        keep = (self.t >= t0) & (self.t <= t1)
        return Trajectory(self.t[keep], self.cmd[keep], self.q[keep], self.joints)

    def save_csv(self, path: str | Path) -> None:
        header = ["t"] + [f"cmd_{j}" for j in self.joints] + [f"q_{j}" for j in self.joints]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in np.column_stack([self.t, self.cmd, self.q]):
                w.writerow([f"{v:.6g}" for v in row])

    @classmethod
    def load_csv(cls, path: str | Path) -> "Trajectory":
        with open(path, newline="") as f:
            header = next(csv.reader(f))
        data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
        if header[0] != "t":
            raise ValueError(f"{path}: first column must be 't'")
        joints = tuple(h[4:] for h in header if h.startswith("cmd_"))
        col = {h: i for i, h in enumerate(header)}
        cmd = data[:, [col[f"cmd_{j}"] for j in joints]]
        if all(f"q_{j}" in col for j in joints):
            q = data[:, [col[f"q_{j}"] for j in joints]]
        else:
            q = np.full_like(cmd, np.nan)
        return cls(data[:, 0], cmd, q, joints)


def from_lerobot_dataset(
    root: str | Path,
    episode: int = 0,
    joints=ARM_JOINTS,
    units: str = "degrees",
    sign=None,
    offset=None,
) -> Trajectory:
    """Read one episode of a local LeRobot dataset (v3.0 parquet layout).

    ``action`` is taken as the command and ``observation.state`` as the measurement.
    Only datasets recorded with ``use_degrees=True`` (the LeRobot default since 0.7)
    can be converted to radians; the older -100..100 range mode depends on each
    robot's calibration and is rejected.

    ``sign`` and ``offset`` (per joint, radians) map LeRobot's joint convention onto
    the model's: ``q_model = sign * q_lerobot + offset``.
    """
    import pandas as pd

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df["episode_index"] == episode].sort_values("frame_index")
    if df.empty:
        raise ValueError(f"episode {episode} not found in {root}")

    def column(key: str) -> np.ndarray:
        names = [n.removesuffix(".pos") for n in info["features"][key]["names"]]
        idx = [names.index(j) for j in joints]
        return np.stack(df[key].to_numpy())[:, idx].astype(float)

    cmd, q = column("action"), column("observation.state")
    if units == "degrees":
        cmd, q = np.deg2rad(cmd), np.deg2rad(q)
    elif units != "radians":
        raise ValueError("units must be 'degrees' or 'radians'; range-mode datasets are not supported")
    s = np.ones(len(joints)) if sign is None else np.asarray(sign, dtype=float)
    o = np.zeros(len(joints)) if offset is None else np.asarray(offset, dtype=float)
    t = df["timestamp"].to_numpy(dtype=float)
    return Trajectory(t - t[0], s * cmd + o, s * q + o, tuple(joints))
