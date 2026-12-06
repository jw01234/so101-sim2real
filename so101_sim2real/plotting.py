"""Figures comparing simulated and measured motion (needs matplotlib)."""

from __future__ import annotations

import numpy as np

from .identify import evaluate
from .model import ArmModel
from .params import ServoParams
from .simulate import simulate
from .trajectory import Trajectory

MEASURED = "#222222"
CALIBRATED = "#0072B2"  # the focal series
OTHERS = ("#E69F00", "#999999", "#CC79A7")

STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
}


def _save(fig, path) -> None:
    """Save a figure; SVGs are written compactly (rounded coordinates, no metadata)."""
    if not str(path).lower().endswith(".svg"):
        fig.savefig(path)
        return
    import io
    import re

    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": None})
    svg = re.sub(r"<metadata>.*?</metadata>\s*", "", buf.getvalue(), flags=re.S)
    svg = re.sub(r"(\d+\.\d{2})\d+", r"\1", svg)
    svg = re.sub(r"\n\s+", "\n", svg)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def _colors(labels):
    others = iter(OTHERS)
    return {lab: CALIBRATED if lab == "calibrated" else next(others) for lab in labels}


def _label(name: str) -> str:
    return name.replace("_", " ")


def plot_tracking(
    arm: ArmModel,
    traj: Trajectory,
    param_sets: dict[str, ServoParams],
    path: str,
    window: tuple[float, float] | None = None,
    hold: str = "linear",
):
    """One row per joint: measured position and the simulation of each parameter set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sims = {lab: simulate(arm, p, traj, hold=hold) for lab, p in param_sets.items()}
    colors = _colors(param_sets)
    keep = np.ones(len(traj.t), bool) if window is None else (traj.t >= window[0]) & (traj.t <= window[1])
    t = traj.t[keep]

    with plt.rc_context(STYLE):
        n = len(traj.joints)
        fig, axes = plt.subplots(n, 1, figsize=(7.2, 1.25 * n + 0.6), sharex=True)
        axes = np.atleast_1d(axes)
        for i, (ax, j) in enumerate(zip(axes, traj.joints)):
            for lab, q in sims.items():
                ax.plot(
                    t,
                    np.rad2deg(q[keep, i]),
                    color=colors[lab],
                    lw=2.4 if lab == "calibrated" else 1.1,
                    ls="-" if lab == "calibrated" else "--",
                    label=f"simulated, {lab}",
                    zorder=2,
                )
            ax.plot(t, np.rad2deg(traj.q[keep, i]), color=MEASURED, lw=0.8, label="measured", zorder=3)
            ax.set_ylabel(f"{_label(j)}\n(deg)")
            ax.margins(x=0, y=0.08)
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1 + len(sims), borderaxespad=0)
        axes[-1].set_xlabel("time (s)")
        fig.align_ylabels(axes)
        _save(fig, path)
        plt.close(fig)
    return path


def plot_summary(
    arm: ArmModel,
    traj: Trajectory,
    param_sets: dict[str, ServoParams],
    path: str,
    joint: str,
    window: tuple[float, float],
    reference: ServoParams | None = None,
    titles: tuple[str, str] | None = None,
    warmup: float = 0.5,
    hold: str = "linear",
):
    """Two panels: (a) one joint over a time window, (b) per-joint RMS error.

    ``reference`` (optional) gives the error floor noted in panel b, e.g. the true
    parameters in a synthetic test. ``titles`` replaces the two panel titles.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = _colors(param_sets)
    i = traj.joints.index(joint)
    keep = (traj.t >= window[0]) & (traj.t <= window[1])
    t = traj.t[keep] - window[0]
    errs = {lab: np.rad2deg(evaluate(arm, p, traj, warmup=warmup, hold=hold)) for lab, p in param_sets.items()}

    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})

        def style(lab):
            focal = lab == "calibrated"
            return dict(color=colors[lab], lw=2.4 if focal else 1.1, ls="-" if focal else "--")

        for lab, p in param_sets.items():
            ax_a.plot(t, np.rad2deg(simulate(arm, p, traj, hold=hold)[keep, i]), **style(lab), zorder=2)
        ax_a.plot(t, np.rad2deg(traj.q[keep, i]), color=MEASURED, lw=0.8, zorder=3)
        ax_a.set_xlabel("time in window (s)")
        ax_a.set_ylabel(f"{_label(joint)} angle (deg)")
        ax_a.set_title(titles[0] if titles else f"{_label(joint).capitalize()}, {window[1] - window[0]:g} s window")
        ax_a.margins(x=0, y=0.06)

        y = np.arange(len(traj.joints))[::-1]
        labs = list(param_sets)
        for k in range(len(y)):
            vals = [errs[lab][k] for lab in labs]
            ax_b.plot([min(vals), max(vals)], [y[k], y[k]], color="#cccccc", lw=1.0, zorder=1)
        markers = {lab: "o" if lab == "calibrated" else "D" for lab in labs}
        for lab in labs:
            ax_b.scatter(errs[lab], y, s=26, color=colors[lab], marker=markers[lab], zorder=3)
        if reference is not None and "calibrated" in errs:
            floor = np.rad2deg(evaluate(arm, reference, traj, warmup=warmup, hold=hold))
            ax_b.text(
                0.0,
                y.min() - 1.0,
                f"calibrated mean {errs['calibrated'].mean():.2f}° (true parameters {floor.mean():.2f}°)",
                ha="left",
                va="center",
                fontsize=8,
                color=CALIBRATED,
            )
        ax_b.set_yticks(y, [_label(j) for j in traj.joints])
        ax_b.set_xlim(0, max(max(v) for v in errs.values()) * 1.1)
        ax_b.set_ylim(y.min() - (1.4 if reference is not None else 0.6), y.max() + 0.6)
        ax_b.set_xlabel("RMS error vs measured (deg)")
        ax_b.set_title(titles[1] if titles else "Error per joint, whole run")
        ax_b.spines["left"].set_visible(False)
        ax_b.tick_params(axis="y", length=0)

        handles = [plt.Line2D([], [], color=MEASURED, lw=1.0)]
        names = ["measured"]
        for lab in labs:
            handles.append(plt.Line2D([], [], marker=markers[lab], ms=5, **style(lab)))
            names.append(f"simulated, {lab}")
        fig.legend(
            handles,
            names,
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            ncol=len(names),
            borderaxespad=0.2,
            handlelength=2.4,
            columnspacing=1.4,
        )

        for ax, letter in ((ax_a, "a"), (ax_b, "b")):
            ax.text(
                -0.02, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom"
            )
        fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.9))
        _save(fig, path)
        return fig
