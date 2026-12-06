import json

import numpy as np
import pytest

from so101_sim2real import ARM_JOINTS, Trajectory, from_lerobot_dataset
from so101_sim2real.excitation import HOME, clip_to_limits, default_plan, multisine, steps
from so101_sim2real.model import ArmModel


def test_csv_round_trip(tmp_path):
    t = np.linspace(0, 1, 11)
    cmd = np.random.default_rng(0).normal(size=(11, 2))
    q = cmd + 0.01
    tr = Trajectory(t, cmd, q, ("elbow_flex", "wrist_flex"))
    tr.save_csv(tmp_path / "run.csv")
    back = Trajectory.load_csv(tmp_path / "run.csv")
    assert back.joints == tr.joints
    assert np.allclose(back.cmd, cmd, atol=1e-5) and np.allclose(back.q, q, atol=1e-5)


def test_command_only_csv_has_nan_measurements(tmp_path):
    path = tmp_path / "plan.csv"
    path.write_text("t,cmd_elbow_flex\n0,0.1\n0.02,0.2\n")
    tr = Trajectory.load_csv(path)
    assert tr.cmd.shape == (2, 1) and np.isnan(tr.q).all()


def test_rejects_non_increasing_time():
    with pytest.raises(ValueError):
        Trajectory([0, 0], np.zeros((2, 1)), np.zeros((2, 1)), ("x",))


def test_multisine_peak_and_still_ends():
    tr = multisine(duration=8.0, amplitude=0.3, seed=1)
    dev = tr.cmd - np.array([HOME[j] for j in ARM_JOINTS])
    assert np.allclose(np.abs(dev).max(axis=0), 0.3)
    assert np.allclose(dev[0], 0) and np.allclose(dev[-1], 0)


def test_default_plan_respects_joint_limits():
    arm = ArmModel.load()
    plan = clip_to_limits(default_plan(), arm.ctrl_range(ARM_JOINTS))
    rng = arm.ctrl_range(ARM_JOINTS)
    assert np.all(plan.cmd >= rng[:, 0]) and np.all(plan.cmd <= rng[:, 1])


def test_steps_returns_to_center():
    tr = steps({"elbow_flex": [0.2]}, dwell=0.5)
    assert np.allclose(tr.cmd[0], tr.cmd[-1])
    assert tr.cmd[:, ARM_JOINTS.index("elbow_flex")].max() == pytest.approx(HOME["elbow_flex"] + 0.2)


def test_lerobot_dataset_import(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    names = [f"{j}.pos" for j in ARM_JOINTS] + ["gripper.pos"]
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(
        json.dumps(
            {
                "fps": 30,
                "features": {"action": {"names": names}, "observation.state": {"names": names}},
            }
        )
    )
    rows = []
    for ep in (0, 1):
        for k in range(5):
            rows.append(
                {
                    "episode_index": ep,
                    "frame_index": k,
                    "timestamp": k / 30,
                    "action": [10.0 * k, 0, 0, 0, 0, 50.0],
                    "observation.state": [10.0 * k - 1, 0, 0, 0, 0, 50.0],
                }
            )
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet")

    tr = from_lerobot_dataset(tmp_path, episode=1)
    assert tr.joints == ARM_JOINTS and len(tr.t) == 5
    assert tr.cmd[2, 0] == pytest.approx(np.deg2rad(20.0))
    assert tr.q[2, 0] == pytest.approx(np.deg2rad(19.0))

    flipped = from_lerobot_dataset(tmp_path, episode=1, sign=[-1, 1, 1, 1, 1])
    assert flipped.cmd[2, 0] == pytest.approx(-np.deg2rad(20.0))
