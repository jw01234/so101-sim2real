"""Command-line interface: so101-sim2real <command> ..."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .params import ARM_JOINTS, JOINT_PARAM_NAMES, ServoParams


def _floats(text: str | None, n: int, name: str):
    if text is None:
        return None
    vals = [float(v) for v in text.split(",")]
    if len(vals) != n:
        raise SystemExit(f"--{name} needs {n} comma-separated values, got {len(vals)}")
    return vals


def cmd_plan(a):
    from .excitation import clip_to_limits, default_plan
    from .model import ArmModel

    plan = default_plan(seed=a.seed, rate=a.rate, amplitude=a.amplitude)
    plan = clip_to_limits(plan, ArmModel.load(a.model).ctrl_range(plan.joints))
    plan.save_csv(a.out)
    print(f"wrote {a.out}: {plan.duration:.1f} s at {a.rate:g} Hz, peak offset {a.amplitude:g} rad")


def cmd_record(a):
    from .hardware import record
    from .trajectory import Trajectory

    plan = Trajectory.load_csv(a.plan)
    if not a.yes:
        print(f"The arm on {a.port} is about to move for {plan.duration:.0f} s.")
        print("Clamp the base, clear the workspace and keep a hand near the power switch.")
        if input("Type 'yes' to start: ").strip().lower() != "yes":
            raise SystemExit("aborted")
    n = len(plan.joints)
    run = record(plan, a.port, a.id, _floats(a.sign, n, "sign"), _floats(a.offset, n, "offset"))
    run.save_csv(a.out)
    print(f"wrote {a.out}: {len(run.t)} samples")


def cmd_import(a):
    from .trajectory import from_lerobot_dataset

    n = len(ARM_JOINTS)
    run = from_lerobot_dataset(
        a.dataset, a.episode, units=a.units, sign=_floats(a.sign, n, "sign"), offset=_floats(a.offset, n, "offset")
    )
    run.save_csv(a.out)
    print(f"wrote {a.out}: episode {a.episode}, {run.duration:.1f} s, {len(run.t)} samples")


def cmd_fit(a):
    from .identify import identify
    from .model import ArmModel
    from .trajectory import Trajectory

    arm = ArmModel.load(a.model)
    runs = [Trajectory.load_csv(p) for p in a.runs]
    joints = a.joints.split(",") if a.joints else None
    fixed = set(a.fix.split(",")) if a.fix else set()
    init = ServoParams.load(a.init) if a.init else None
    res = identify(
        arm,
        runs,
        init=init,
        joints=joints,
        fit=[p for p in JOINT_PARAM_NAMES if p not in fixed],
        fit_latency=not a.no_latency,
        warmup=a.warmup,
        hold=a.hold,
        max_nfev=a.max_nfev,
        verbose=2 if a.verbose else 0,
    )
    res.params.save(a.out)
    print(res.summary())
    print(f"wrote {a.out}")
    if a.plot:
        from .plotting import plot_tracking

        plot_tracking(arm, runs[0], {"default": res.initial, "calibrated": res.params}, a.plot, hold=a.hold)
        print(f"wrote {a.plot}")


def cmd_evaluate(a):
    from .identify import evaluate
    from .model import ArmModel
    from .trajectory import Trajectory

    arm = ArmModel.load(a.model)
    runs = [Trajectory.load_csv(p) for p in a.runs]
    params = ServoParams.load(a.params) if a.params else ServoParams.default(runs[0].joints)
    err = np.rad2deg(evaluate(arm, params, runs, warmup=a.warmup, hold=a.hold))
    for j, e in zip(runs[0].joints, err):
        print(f"{j:<14}{e:8.3f} deg")


def cmd_export(a):
    from .export import export_mjcf

    out = export_mjcf(ServoParams.load(a.params), a.out, a.model)
    print(f"wrote {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="so101-sim2real", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("plan", help="write an excitation plan (commands only) to CSV")
    s.add_argument("--out", default="plan.csv")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rate", type=float, default=50.0, help="command rate in Hz")
    s.add_argument("--amplitude", type=float, default=0.35, help="peak offset from the home pose, rad")
    s.add_argument("--model", help="MJCF used for joint limits (bundled SO-101 by default)")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("record", help="play a plan on a real arm via LeRobot (experimental)")
    s.add_argument("--plan", required=True)
    s.add_argument("--port", required=True, help="serial port, e.g. /dev/ttyACM0 or COM3")
    s.add_argument("--id", help="LeRobot robot id used for its calibration file")
    s.add_argument("--out", default="run.csv")
    s.add_argument("--sign", help="per-joint sign, e.g. 1,1,1,1,1")
    s.add_argument("--offset", help="per-joint offset in rad")
    s.add_argument("--yes", action="store_true", help="skip the safety prompt")
    s.set_defaults(func=cmd_record)

    s = sub.add_parser("import-lerobot", help="convert one episode of a local LeRobot dataset to CSV")
    s.add_argument("dataset", help="dataset folder containing meta/ and data/")
    s.add_argument("--episode", type=int, default=0)
    s.add_argument("--units", default="degrees", choices=["degrees", "radians"])
    s.add_argument("--sign")
    s.add_argument("--offset")
    s.add_argument("--out", default="run.csv")
    s.set_defaults(func=cmd_import)

    for name, func, helptext in (
        ("fit", cmd_fit, "identify servo parameters from recorded runs"),
        ("evaluate", cmd_evaluate, "simulation error of a parameter set on recorded runs"),
    ):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("runs", nargs="+", help="CSV files with t, cmd_* and q_* columns")
        s.add_argument("--model")
        s.add_argument("--warmup", type=float, default=0.5, help="seconds ignored at the start of each run")
        s.add_argument("--hold", default="linear", choices=["linear", "zoh"])
        s.set_defaults(func=func)
        if name == "fit":
            s.add_argument("--out", default="params.json")
            s.add_argument("--init", help="starting parameters JSON")
            s.add_argument("--joints", help="comma-separated subset of joints to fit")
            s.add_argument("--fix", help=f"parameters to keep fixed, from {','.join(JOINT_PARAM_NAMES)}")
            s.add_argument("--no-latency", action="store_true")
            s.add_argument("--max-nfev", type=int, default=60)
            s.add_argument("--plot", help="save a tracking plot of the first run (SVG or PNG)")
            s.add_argument("-v", "--verbose", action="store_true")
        else:
            s.add_argument("--params", help="parameters JSON (Menagerie defaults if omitted)")

    s = sub.add_parser("export", help="write a calibrated MJCF")
    s.add_argument("--params", required=True)
    s.add_argument("--out", default="so101_calibrated.xml")
    s.add_argument("--model", help="MJCF to start from (bundled SO-101 by default)")
    s.set_defaults(func=cmd_export)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
