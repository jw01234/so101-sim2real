"""Loading the MuJoCo model and writing servo parameters into it."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import mujoco
import numpy as np

from .params import ServoParams


def default_model_path() -> Path:
    """Path of the bundled mesh-free SO-101 model."""
    return Path(str(resources.files("so101_sim2real") / "assets" / "so101.xml"))


def load_model(path: str | Path | None = None, timestep: float | None = None) -> mujoco.MjModel:
    """Load an MJCF file (the bundled SO-101 model by default)."""
    model = mujoco.MjModel.from_xml_path(str(path or default_model_path()))
    if timestep is not None:
        model.opt.timestep = timestep
    return model


class ArmModel:
    """A MuJoCo model plus the index bookkeeping needed to simulate servo commands.

    Every joint must be a hinge driven by a ``<position>`` actuator. The joint and the
    actuator are matched through the actuator's ``joint`` attribute, so names do not
    need to agree.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.joint_names: list[str] = []
        self._qpos: dict[str, int] = {}
        self._dof: dict[str, int] = {}
        self._act: dict[str, int] = {}
        for a in range(model.nu):
            if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            j = int(model.actuator_trnid[a, 0])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            self.joint_names.append(name)
            self._qpos[name] = int(model.jnt_qposadr[j])
            self._dof[name] = int(model.jnt_dofadr[j])
            self._act[name] = a

    @classmethod
    def load(cls, path: str | Path | None = None, timestep: float | None = None) -> "ArmModel":
        return cls(load_model(path, timestep))

    def qpos_index(self, joints) -> np.ndarray:
        return np.array([self._qpos[j] for j in joints], dtype=int)

    def act_index(self, joints) -> np.ndarray:
        return np.array([self._act[j] for j in joints], dtype=int)

    def ctrl_range(self, joints) -> np.ndarray:
        return self.model.actuator_ctrlrange[self.act_index(joints)].copy()

    def apply(self, params: ServoParams) -> None:
        """Write servo parameters into the model, in place.

        Damping is applied as joint damping and the actuator's own kv is set to zero,
        because the two are indistinguishable from position data.
        """
        m = self.model
        for name, p in params.joints.items():
            if name not in self._act:
                raise KeyError(f"joint {name!r} has no position actuator in this model")
            a, d = self._act[name], self._dof[name]
            m.actuator_gainprm[a, 0] = p.kp
            m.actuator_biasprm[a, 0] = 0.0
            m.actuator_biasprm[a, 1] = -p.kp
            m.actuator_biasprm[a, 2] = 0.0
            m.actuator_forcelimited[a] = 1
            m.actuator_forcerange[a] = (-p.max_torque, p.max_torque)
            m.dof_damping[d] = p.damping
            m.dof_frictionloss[d] = p.frictionloss
            m.dof_armature[d] = p.armature
