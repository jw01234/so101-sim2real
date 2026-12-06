"""End-to-end check on synthetic data, where the true parameters are known.

A "real" arm is simulated with hidden servo parameters, sensor noise and encoder
quantisation. The toolkit then fits parameters from one recording, starting from the
MuJoCo Menagerie defaults, and is scored on a second recording it has not seen.

    python examples/synthetic_demo.py            # about a minute
    python examples/synthetic_demo.py --figure docs/images/synthetic_demo.svg
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from so101_sim2real import ARM_JOINTS, ArmModel, ServoParams, Trajectory, default_plan, identify, multisine, simulate
from so101_sim2real.identify import evaluate

NOISE_RAD = 0.002  # standard deviation of position noise
ENCODER_STEP = 2 * np.pi / 4096  # STS3215 resolution


def hidden_truth(seed: int = 1) -> ServoParams:
    """Servo parameters that differ from the defaults, standing in for a real arm."""
    rng = np.random.default_rng(seed)
    truth = ServoParams.default(ARM_JOINTS, latency=0.035)
    for j in ARM_JOINTS:
        p = truth[j]
        p.kp *= rng.uniform(0.25, 0.6)
        p.damping *= rng.uniform(0.6, 1.8)
        p.frictionloss *= rng.uniform(1.5, 4.0)
        p.armature *= rng.uniform(0.6, 1.5)
        p.max_torque *= rng.uniform(0.5, 0.9)
    return truth


def fake_recording(arm: ArmModel, truth: ServoParams, plan: Trajectory, seed: int) -> Trajectory:
    q = simulate(arm, truth, plan)
    q = q + np.random.default_rng(seed).normal(0.0, NOISE_RAD, q.shape)
    q = np.round(q / ENCODER_STEP) * ENCODER_STEP
    return Trajectory(plan.t, plan.cmd, q, plan.joints)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", help="save the summary figure here (SVG or PNG)")
    ap.add_argument("--params-out", help="save the fitted parameters as JSON")
    ap.add_argument("--max-nfev", type=int, default=60)
    args = ap.parse_args()

    arm = ArmModel.load()
    truth = hidden_truth()
    train = fake_recording(arm, truth, default_plan(seed=0), seed=0)
    held_out = fake_recording(arm, truth, multisine(duration=15.0, amplitude=0.4, seed=7), seed=3)

    start = time.perf_counter()
    res = identify(arm, train, max_nfev=args.max_nfev)
    elapsed = time.perf_counter() - start
    print(res.summary())
    print(f"fit took {elapsed:.0f} s on {train.duration:.0f} s of data\n")

    default = ServoParams.default(ARM_JOINTS)
    rows = {
        "default": np.rad2deg(evaluate(arm, default, held_out)),
        "calibrated": np.rad2deg(evaluate(arm, res.params, held_out)),
        "true parameters": np.rad2deg(evaluate(arm, truth, held_out)),
    }
    print("Held-out RMS error (deg)")
    print(f"{'joint':<14}" + "".join(f"{k:>17}" for k in rows))
    for i, j in enumerate(ARM_JOINTS):
        print(f"{j:<14}" + "".join(f"{v[i]:>17.3f}" for v in rows.values()))

    print("\nParameters: true / fitted")
    for j in ARM_JOINTS:
        t, f = truth[j], res.params[j]
        print(
            f"{j:<14} kp {t.kp:7.1f} / {f.kp:7.1f}   damping {t.damping:5.2f} / {f.damping:5.2f}   "
            f"friction {t.frictionloss:5.3f} / {f.frictionloss:5.3f}   "
            f"armature {t.armature:6.4f} / {f.armature:6.4f}   "
            f"max torque {t.max_torque:4.2f} / {f.max_torque:4.2f}"
        )
    print(f"latency (ms)   {truth.latency * 1e3:.1f} / {res.params.latency * 1e3:.1f}")

    if args.params_out:
        res.params.save(args.params_out)
        print(f"\nwrote {args.params_out}")
    if args.figure:
        from so101_sim2real.plotting import plot_summary

        gain = rows["default"] / rows["calibrated"]
        lo, hi = np.floor(gain.min()), np.floor(gain.max())

        plot_summary(
            arm,
            held_out,
            {"default": default, "calibrated": res.params},
            args.figure,
            joint="shoulder_lift",
            window=(6.0, 10.0),
            reference=truth,
            titles=(
                "Calibrated model tracks the measured joint",
                f"Error falls {lo:.0f}–{hi:.0f}× on every joint",
            ),
        )
        print(f"wrote {args.figure}")
    return res, truth, rows


if __name__ == "__main__":
    main()
