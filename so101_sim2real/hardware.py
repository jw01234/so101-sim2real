"""Playing an excitation plan on a real SO-101 and recording the response.

EXPERIMENTAL: written against LeRobot 0.7 (``lerobot.robots.so_follower``) but not yet
tested on a physical arm. Clamp the base to the table, keep the workspace clear, keep a
hand near the power switch, and try a small amplitude first.
"""

from __future__ import annotations

import time

import numpy as np

from .trajectory import Trajectory


def _wait_until(t_target: float) -> None:
    while True:
        remaining = t_target - time.perf_counter()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.002))


def record(
    plan: Trajectory,
    port: str,
    robot_id: str | None = None,
    sign=None,
    offset=None,
    move_time: float = 3.0,
    settle_time: float = 1.0,
    max_step_deg: float = 8.0,
) -> Trajectory:
    """Send ``plan.cmd`` to the arm at the plan's timestamps and read positions back.

    The arm first moves slowly from wherever it is to the plan's first command, then
    plays the plan, then returns slowly to where it started. Commands go through
    LeRobot in degrees mode (``use_degrees=True``). ``sign`` and ``offset`` map model
    radians to LeRobot's convention: ``q_model = sign * q_lerobot + offset``.

    Timestamps are the moments each command was sent. Positions are read right after
    sending, a few milliseconds later; the identified latency absorbs that offset.
    """
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    joints = plan.joints
    s = np.ones(len(joints)) if sign is None else np.asarray(sign, dtype=float)
    o = np.zeros(len(joints)) if offset is None else np.asarray(offset, dtype=float)

    def to_deg(q_rad):
        return np.rad2deg((np.asarray(q_rad) - o) / s)

    def to_rad(q_deg):
        return s * np.deg2rad(np.asarray(q_deg)) + o

    robot = SO101Follower(
        SO101FollowerConfig(port=port, id=robot_id, use_degrees=True, max_relative_target=max_step_deg)
    )
    robot.connect()
    rate = 1.0 / float(np.median(np.diff(plan.t)))

    def read() -> dict:
        return robot.get_observation()

    def send(goal_deg, extra) -> dict:
        action = {f"{j}.pos": float(v) for j, v in zip(joints, goal_deg)}
        return robot.send_action({**action, **extra})

    def glide(start_deg, end_deg, duration, extra):
        n = max(1, int(duration * rate))
        t_next = time.perf_counter()
        for k in range(1, n + 1):
            a = 0.5 - 0.5 * np.cos(np.pi * k / n)  # smooth start and stop
            send(start_deg + a * (end_deg - start_deg), extra)
            t_next += 1.0 / rate
            _wait_until(t_next)

    try:
        obs = read()
        other = {k: v for k, v in obs.items() if k.endswith(".pos") and k[:-4] not in joints}
        home_deg = np.array([obs[f"{j}.pos"] for j in joints], dtype=float)
        first_deg = to_deg(plan.cmd[0])

        glide(home_deg, first_deg, move_time, other)
        glide(first_deg, first_deg, settle_time, other)

        ts, sent_deg, meas_deg = [], [], []
        t0 = time.perf_counter()
        for tk, goal in zip(plan.t - plan.t[0], to_deg(plan.cmd)):
            _wait_until(t0 + tk)
            t_send = time.perf_counter() - t0
            sent = send(goal, other)
            obs = read()
            ts.append(t_send)
            sent_deg.append([sent[f"{j}.pos"] for j in joints])
            meas_deg.append([obs[f"{j}.pos"] for j in joints])

        last_deg = np.array(sent_deg[-1])
        glide(last_deg, home_deg, move_time, other)
    finally:
        robot.disconnect()

    return Trajectory(np.array(ts), to_rad(np.array(sent_deg)), to_rad(np.array(meas_deg)), joints)
