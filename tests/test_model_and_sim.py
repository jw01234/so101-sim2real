import mujoco
import numpy as np
import pytest

from so101_sim2real import ALL_JOINTS, ARM_JOINTS, ArmModel, ServoParams, Trajectory, simulate


@pytest.fixture(scope="module")
def arm():
    return ArmModel.load()


def step_plan(joint="shoulder_lift", size=0.4, at=0.5, duration=2.0, rate=50.0):
    t = np.arange(0.0, duration, 1.0 / rate)
    cmd = np.zeros((len(t), len(ARM_JOINTS)))
    cmd[t >= at, ARM_JOINTS.index(joint)] = size
    return Trajectory(t, cmd, np.full_like(cmd, np.nan), ARM_JOINTS)


def test_bundled_model_has_all_joints(arm):
    assert tuple(arm.joint_names) == ALL_JOINTS


def test_apply_writes_parameters(arm):
    p = ServoParams.default()
    p["elbow_flex"].kp = 321.0
    p["elbow_flex"].damping = 1.5
    p["elbow_flex"].max_torque = 1.2
    arm.apply(p)
    a = arm.act_index(["elbow_flex"])[0]
    m = arm.model
    assert m.actuator_gainprm[a, 0] == pytest.approx(321.0)
    assert m.actuator_biasprm[a, 1] == pytest.approx(-321.0)
    assert m.actuator_biasprm[a, 2] == 0.0
    assert tuple(m.actuator_forcerange[a]) == pytest.approx((-1.2, 1.2))
    dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex")]
    assert m.dof_damping[dof] == pytest.approx(1.5)


def test_step_response_reaches_command(arm):
    tr = step_plan()
    q = simulate(arm, ServoParams.default(), tr)
    i = ARM_JOINTS.index("shoulder_lift")
    assert abs(q[-1, i] - 0.4) < np.deg2rad(1.0)
    assert np.all(np.abs(q[:, [0, 4]]) < np.deg2rad(0.5))  # pan and roll stay put


def test_latency_delays_motion(arm):
    tr = step_plan(at=0.5)
    i = ARM_JOINTS.index("shoulder_lift")
    fast = simulate(arm, ServoParams.default(latency=0.0), tr)
    slow = simulate(arm, ServoParams.default(latency=0.06), tr)
    k = np.searchsorted(tr.t, 0.56)
    assert fast[k, i] > 0.05
    assert abs(slow[k, i]) < 0.015


def test_rollout_matches_python_loop(arm):
    tr = step_plan(duration=1.0)
    p = ServoParams.default(latency=0.013)
    a = simulate(arm, p, tr, use_rollout=True)
    b = simulate(arm, p, tr, use_rollout=False)
    assert np.allclose(a, b, atol=1e-9)
