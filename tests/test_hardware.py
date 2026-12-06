"""The hardware recorder, run against a stand-in for LeRobot's SO101Follower."""

import sys
import types

import numpy as np

from so101_sim2real import ARM_JOINTS
from so101_sim2real.excitation import multisine


class FakeFollower:
    instances = []

    def __init__(self, config):
        self.config = config
        self.pos = {f"{j}.pos": 5.0 for j in ARM_JOINTS} | {"gripper.pos": 30.0}
        self.sent = []
        self.connected = False
        FakeFollower.instances.append(self)

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def get_observation(self):
        return dict(self.pos)

    def send_action(self, action):
        self.sent.append(dict(action))
        self.pos.update(action)  # an ideal servo
        return dict(action)


class FakeConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_record_with_fake_robot(monkeypatch):
    mod = types.ModuleType("lerobot.robots.so_follower")
    mod.SO101Follower, mod.SO101FollowerConfig = FakeFollower, FakeConfig
    for name in ("lerobot", "lerobot.robots"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.robots.so_follower", mod)

    from so101_sim2real.hardware import record

    plan = multisine(duration=0.4, rate=50.0, hold=0.1, ramp=0.1, amplitude=0.1)
    run = record(plan, port="/dev/null", move_time=0.1, settle_time=0.05)
    robot = FakeFollower.instances[-1]

    assert robot.config.use_degrees is True and not robot.connected
    assert run.joints == ARM_JOINTS and len(run.t) == len(plan.t)
    assert np.allclose(run.cmd, plan.cmd, atol=1e-9)
    assert np.allclose(run.q, plan.cmd, atol=1e-9)  # the fake servo is perfect
    assert all(a["gripper.pos"] == 30.0 for a in robot.sent)  # gripper held
    assert np.isclose(robot.sent[-1]["elbow_flex.pos"], 5.0)  # returned to the start pose
