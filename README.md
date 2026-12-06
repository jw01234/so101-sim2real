# so101-sim2real

[![tests](https://github.com/jw01234/so101-sim2real/actions/workflows/tests.yml/badge.svg)](https://github.com/jw01234/so101-sim2real/actions/workflows/tests.yml)

Calibrate a MuJoCo model of the SO-101 arm against the real thing. You record how
the servos actually respond to a set of commands, and this toolkit fits the servo
parameters (stiffness, damping, friction, rotor inertia, torque limit and command
latency) so that the simulation reproduces that response. It runs on a laptop CPU;
no Isaac Sim or NVIDIA GPU is needed.

> **Status: early (v0.1).** The fitting pipeline works and is tested on synthetic
> data where the true parameters are known. It has **not yet been validated on a
> physical arm**, and the hardware recorder is untested on hardware. Reports from
> anyone with an SO-101 are very welcome.

## Why

The SO-101 is cheap and popular, and a lot of people train policies for it in
simulation. The default servo parameters in public models are estimates, so a
policy can learn to rely on a response the real arm does not have. Fitting a
handful of parameters per joint from a minute of recorded motion closes much of
that gap, and the fit is cheap enough to redo for each arm.

## Result on synthetic data

A "real" arm was simulated with hidden servo parameters (stiffness 25–60 % of the
default, other values changed by up to 4×, 35 ms latency), plus 0.002 rad
position noise and the STS3215's 4096-step encoder resolution. The toolkit fitted
parameters from one 48 s recording, starting from the MuJoCo Menagerie defaults,
and was then scored on a different 18 s recording it had not seen.

![Held-out tracking and per-joint error](docs/images/synthetic_demo.svg)

*(a) Shoulder lift over 4 s of the held-out run. (b) RMS position error per joint
over the whole held-out run (50 Hz, first 0.5 s excluded). Simulated data; see
`examples/synthetic_demo.py`.*

| joint | default params | calibrated | true params |
|---|---|---|---|
| shoulder pan | 3.08° | 0.12° | 0.12° |
| shoulder lift | 4.18° | 0.12° | 0.12° |
| elbow flex | 4.10° | 0.12° | 0.12° |
| wrist flex | 2.29° | 0.12° | 0.12° |
| wrist roll | 1.49° | 0.12° | 0.12° |

The calibrated model predicts unseen motion as well as the true parameters do; the
remaining 0.12° is the injected sensor noise. Latency was recovered as 36.7 ms
(true 35 ms). The individual parameters are less certain than the predictions:
stiffness came within 1–40 % of the truth, and Coulomb friction was not recovered
at all, because its effect on position here (around 0.02°) is far below the noise.
Treat fitted values as a model that reproduces the arm, not as measurements of the
servo.

Reproduce it (about a minute):

```bash
python examples/synthetic_demo.py --figure docs/images/synthetic_demo.svg
```

## Install

```bash
pip install "so101-sim2real[plot] @ git+https://github.com/jw01234/so101-sim2real"
```

Extras: `plot` (matplotlib), `lerobot` (read LeRobot datasets), `hardware`
(LeRobot, for recording on a real arm), `dev` (tests).

## Workflow

```bash
# 1. Make an excitation plan: 20 s of multisine motion plus step moves
so101-sim2real plan --out plan.csv

# 2a. Play it on the arm and record (EXPERIMENTAL, untested on hardware)
so101-sim2real record --plan plan.csv --port /dev/ttyACM0 --id my_arm --out run.csv

# 2b. ...or convert an episode you already recorded with LeRobot
so101-sim2real import-lerobot path/to/dataset --episode 0 --out run.csv

# 3. Fit, and check the result on a second recording
so101-sim2real fit run.csv --out params.json --plot fit.svg
so101-sim2real evaluate run2.csv --params params.json

# 4. Write a calibrated MJCF for your own simulation
so101-sim2real export --params params.json --out so101_calibrated.xml
```

The same from Python:

```python
from so101_sim2real import ArmModel, Trajectory, identify, export_mjcf

arm = ArmModel.load()  # bundled mesh-free SO-101 model
run = Trajectory.load_csv("run.csv")
result = identify(arm, run)
print(result.summary())
export_mjcf(result.params, "so101_calibrated.xml")
```

Recordings are CSV files with a `t` column (seconds) and `cmd_<joint>` / `q_<joint>`
columns (radians) for the commanded and measured position of each joint.

## Model

Each joint is a position servo with a torque limit:

```
torque = clip(kp * (q_cmd(t - latency) - q), -max_torque, max_torque)
         - damping * dq/dt - Coulomb friction (frictionloss)
```

plus reflected rotor inertia (`armature`) on the joint. One latency is shared by
all joints. Parameters are fitted by bounded nonlinear least squares on the
position error of an open-loop simulation of the recorded commands, with a weak
pull towards the starting values for anything the data does not constrain.

The bundled model is the [MuJoCo Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
with meshes and contacts removed; masses, inertias, joint axes and limits are
unchanged. Any MJCF whose joints are driven by `<position>` actuators can be used
with `--model`.

## Known limitations

- No backlash and no separate velocity limit; the torque limit and damping
  together stand in for the servo's speed limit.
- The gripper is not fitted, and contacts are not simulated.
- LeRobot's degrees mode puts zero at the middle of each joint's calibrated
  range, which should match this model, but the sign of each joint has not been
  checked on hardware. `--sign` and `--offset` exist for that.
- LeRobot datasets recorded in the older -100..100 range mode cannot be converted
  to radians and are rejected.

## Roadmap

- [x] SO-101 model running in MuJoCo
- [x] Parameter estimation with latency
- [x] Validation on synthetic data
- [ ] Validation on a real SO-101
- [ ] Backlash and velocity limit
- [ ] Release on PyPI

## Contributing

Issues and pull requests are welcome, especially recordings from a real SO-101
and reports on whether the fitted model transfers. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. The bundled robot model is derived from MuJoCo Menagerie and keeps its
Apache 2.0 license; see `so101_sim2real/assets/NOTICE`.

Built on [MuJoCo](https://github.com/google-deepmind/mujoco),
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
[SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and
[LeRobot](https://github.com/huggingface/lerobot).
