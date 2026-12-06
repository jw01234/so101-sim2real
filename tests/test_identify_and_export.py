import mujoco
import numpy as np
import pytest

from so101_sim2real import (
    ARM_JOINTS,
    ArmModel,
    JointParams,
    ServoParams,
    Trajectory,
    export_mjcf,
    identify,
    multisine,
    simulate,
)
from so101_sim2real.cli import main


@pytest.fixture(scope="module")
def arm():
    return ArmModel.load()


def test_identify_recovers_stiffness_and_latency(arm):
    truth = ServoParams.default(ARM_JOINTS, latency=0.03)
    for j in ("shoulder_lift", "elbow_flex"):
        truth[j].kp *= 0.4
    plan = multisine(duration=8.0, amplitude=0.15, f_max=2.0, seed=2)  # small enough to stay unsaturated
    q = simulate(arm, truth, plan) + np.random.default_rng(0).normal(0, 5e-4, plan.cmd.shape)
    run = Trajectory(plan.t, plan.cmd, q, plan.joints)

    res = identify(arm, run, joints=("shoulder_lift", "elbow_flex"), fit=("kp",), max_nfev=30)
    for j in ("shoulder_lift", "elbow_flex"):
        assert res.params[j].kp == pytest.approx(truth[j].kp, rel=0.15)
    assert res.params.latency == pytest.approx(0.03, abs=0.006)
    assert np.all(res.rmse_after < 0.3 * res.rmse_before)


def test_identify_needs_measurements(arm):
    plan = multisine(duration=2.0)
    with pytest.raises(ValueError):
        identify(arm, plan)


def test_export_round_trip(tmp_path):
    p = ServoParams.default(latency=0.04)
    p["wrist_flex"].kp = 444.0
    p["wrist_flex"].damping = 2.2
    p["wrist_flex"].frictionloss = 0.08
    p["wrist_flex"].max_torque = 1.7
    out = export_mjcf(p, tmp_path / "calibrated.xml")
    m = mujoco.MjModel.from_xml_path(str(out))
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "wrist_flex")
    dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex")]
    assert m.actuator_gainprm[a, 0] == pytest.approx(444.0)
    assert m.actuator_biasprm[a, 2] == 0.0
    assert m.dof_damping[dof] == pytest.approx(2.2)
    assert m.dof_frictionloss[dof] == pytest.approx(0.08)
    assert m.actuator_forcerange[a, 1] == pytest.approx(1.7)
    text = out.read_text()
    assert "40.0 ms" in text and "Apache License 2.0" in text


def test_cli_plan_and_export(tmp_path):
    plan = tmp_path / "plan.csv"
    assert main(["plan", "--out", str(plan), "--rate", "25"]) == 0
    tr = Trajectory.load_csv(plan)
    assert tr.joints == ARM_JOINTS and np.isnan(tr.q).all()

    params = tmp_path / "params.json"
    ServoParams.default().save(params)
    out = tmp_path / "so101_calibrated.xml"
    assert main(["export", "--params", str(params), "--out", str(out)]) == 0
    mujoco.MjModel.from_xml_path(str(out))


def test_export_keeps_mesh_paths_working(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "assets").mkdir()
    (src_dir / "assets" / "cube.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    )
    (src_dir / "arm.xml").write_text("""
<mujoco>
  <compiler meshdir="assets"/>
  <asset><mesh name="cube" file="cube.obj"/></asset>
  <worldbody>
    <body><joint name="j" type="hinge"/><geom type="mesh" mesh="cube" mass="0.1"/></body>
  </worldbody>
  <actuator><position joint="j" kp="10"/></actuator>
</mujoco>""")
    (tmp_path / "elsewhere").mkdir()
    out = export_mjcf(ServoParams({"j": JointParams()}), tmp_path / "elsewhere" / "arm_cal.xml", src_dir / "arm.xml")
    mujoco.MjModel.from_xml_path(str(out))  # finds the mesh from the new folder


def test_export_of_bundled_model_has_no_absolute_paths(tmp_path):
    out = export_mjcf(ServoParams.default(), tmp_path / "so101_calibrated.xml")
    assert "meshdir" not in out.read_text()
