# so101-sim2real

A lightweight, MuJoCo-based toolkit for closing the sim-to-real gap on the
SO-101 low-cost robot arm. No high-end NVIDIA GPU required.

> Status: early development. Nothing here is ready to use yet.

## Why

The SO-101 is popular with students and hobbyists, and existing simulation
pipelines for it mostly assume a GPU-heavy stack. Most of these users work on
laptops. This project aims to make sim-to-real calibration possible with
MuJoCo alone.

## Goals

- Load an SO-101 model in MuJoCo
- Record matched trajectories from the real arm and from simulation
- Estimate actuator parameters (friction, damping, backlash, latency) from that data
- Report how much the sim-to-real error drops after calibration

## Roadmap

- [ ] SO-101 model running in MuJoCo
- [ ] Trajectory logging from real hardware
- [ ] Parameter estimation
- [ ] Before/after error plots and examples
- [ ] v0.1 release

## Contributing

Issues and pull requests are welcome, especially from anyone who owns an
SO-101 and can share real-arm measurements.

## License

MIT
