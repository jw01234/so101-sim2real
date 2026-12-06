"""Servo parameters that are identified from data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_JOINTS = ARM_JOINTS + ("gripper",)

# Per-joint parameters, in the order used by the optimizer.
JOINT_PARAM_NAMES = ("kp", "damping", "frictionloss", "armature", "max_torque")

# Physically plausible search ranges for an STS3215-class hobby servo.
BOUNDS = {
    "kp": (20.0, 5000.0),  # N*m/rad
    "damping": (0.01, 30.0),  # N*m*s/rad, servo D-term and gear viscous friction combined
    "frictionloss": (0.0, 1.0),  # N*m, Coulomb friction
    "armature": (1e-4, 0.2),  # kg*m^2, reflected rotor inertia
    "max_torque": (0.2, 6.0),  # N*m, actuator force limit
    "latency": (0.0, 0.2),  # s, command-to-motion delay shared by all joints
}


@dataclass
class JointParams:
    """Parameters of one position-controlled servo.

    Defaults are the STS3215 values from the MuJoCo Menagerie SO-101 model, with its
    actuator kv (2.731) and joint damping (0.60) merged into one damping term.
    """

    kp: float = 998.22
    damping: float = 3.331
    frictionloss: float = 0.052
    armature: float = 0.028
    max_torque: float = 2.94

    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in JOINT_PARAM_NAMES], dtype=float)


@dataclass
class ServoParams:
    """Parameters for every modelled joint plus a shared command latency."""

    joints: dict[str, JointParams] = field(default_factory=dict)
    latency: float = 0.0

    @classmethod
    def default(cls, joints=ALL_JOINTS, latency: float = 0.0) -> "ServoParams":
        return cls({name: JointParams() for name in joints}, latency)

    def copy(self) -> "ServoParams":
        return ServoParams({k: JointParams(**asdict(v)) for k, v in self.joints.items()}, self.latency)

    def __getitem__(self, joint: str) -> JointParams:
        return self.joints[joint]

    def to_dict(self) -> dict:
        return {"latency": self.latency, "joints": {k: asdict(v) for k, v in self.joints.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "ServoParams":
        known = {f.name for f in fields(JointParams)}
        joints = {
            name: JointParams(**{k: float(v) for k, v in vals.items() if k in known})
            for name, vals in d["joints"].items()
        }
        return cls(joints, float(d.get("latency", 0.0)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "ServoParams":
        return cls.from_dict(json.loads(Path(path).read_text()))
