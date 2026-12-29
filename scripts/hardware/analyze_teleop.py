"""Analyse a CSV written by ``record_teleop.py``: loop timing, bus timing and per-joint lag.

Lag is estimated per joint by cross-correlating the velocities of leader and follower
(resampled onto a 1 ms grid using the real read timestamps), so it resolves well below
one 33 ms tick. Two lags are reported:

- ``lag leader->follower``: what you feel as operator (whole chain)
- ``lag goal->follower``:   servo response only, from the goal actually written

Usage:
    uv run python scripts/hardware/analyze_teleop.py outputs/teleop_recordings/teleop_XXXX.csv
    uv run --with matplotlib python scripts/hardware/analyze_teleop.py <csv> --plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MAX_LAG_S = 1.0
GRID_DT = 0.001
MIN_RANGE_DEG = 5.0
STATUS_BITS = {0: "voltage", 1: "sensor", 2: "temperature", 3: "current", 4: "angle", 5: "overload"}


def load(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, deletechars="")
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def motors_of(d: dict[str, np.ndarray]) -> list[str]:
    return [k.split(".", 1)[1] for k in d if k.startswith("leader.")]


def stats_ms(x: np.ndarray) -> str:
    x = x * 1e3
    return (
        f"mean {x.mean():6.2f}  p50 {np.percentile(x, 50):6.2f}  "
        f"p95 {np.percentile(x, 95):6.2f}  max {x.max():6.2f} ms"
    )


def estimate_lag(t_a: np.ndarray, a: np.ndarray, t_b: np.ndarray, b: np.ndarray) -> float:
    """Delay (s) of signal b relative to a, via cross-correlation of velocities."""
    t0, t1 = max(t_a[0], t_b[0]), min(t_a[-1], t_b[-1])
    grid = np.arange(t0, t1, GRID_DT)
    va = np.gradient(np.interp(grid, t_a, a), GRID_DT)
    vb = np.gradient(np.interp(grid, t_b, b), GRID_DT)
    va -= va.mean()
    vb -= vb.mean()
    n_lag = int(MAX_LAG_S / GRID_DT)
    n = len(grid)
    if n <= 2 * n_lag:
        return float("nan")
    # correlation for lags 0..n_lag (b delayed vs a); normalised by overlap length
    corr = np.array([np.dot(va[: n - k], vb[k:]) / (n - k) for k in range(n_lag + 1)])
    return float(np.argmax(corr) * GRID_DT)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--plot", action="store_true", help="write <csv>.png (needs matplotlib)")
    args = p.parse_args()

    d = load(args.csv)
    motors = motors_of(d)
    n = len(d["tick"])
    duration = d["t_end"][-1] - d["t_tick"][0]

    print(f"File: {args.csv}")
    print(f"Ticks: {n}   duration: {duration:.1f} s   effective rate: {n / duration:.2f} Hz\n")

    print("Loop / bus timing")
    print(f"  tick period      {stats_ms(np.diff(d['t_tick']))}")
    print(f"  work per tick    {stats_ms(d['t_end'] - d['t_tick'])}")
    print(f"  follower read    {stats_ms(d['t_obs1'] - d['t_obs0'])}")
    print(f"  leader read      {stats_ms(d['t_lead1'] - d['t_lead0'])}")
    pre = d["t_pre1"] - d["t_pre0"]
    if pre.max() > 1e-4:
        print(f"  clamp re-read    {stats_ms(pre)}")
    print(f"  goal write       {stats_ms(d['t_send1'] - d['t_send0'])}")
    print(f"  slept            {stats_ms(d['slept'])}")
    print(
        f"  leader-read -> goal-written: "
        f"{stats_ms(d['t_send1'] - 0.5 * (d['t_lead0'] + d['t_lead1']))}\n"
    )

    t_lead = 0.5 * (d["t_lead0"] + d["t_lead1"])
    t_obs = 0.5 * (d["t_obs0"] + d["t_obs1"])
    t_goal = d["t_send1"]

    print(
        f"{'joint':<14}{'range':>8}{'lag L->F':>10}{'lag G->F':>10}"
        f"{'RMS err':>9}{'max err':>9}{'offset':>8}{'clamped':>9}"
    )
    for m in motors:
        lead, fol, goal = d[f"leader.{m}"], d[f"follower_obs.{m}"], d[f"goal.{m}"]
        rng = np.ptp(lead)
        # compare leader at tick k with follower at tick k+1 (next observation)
        err = lead[:-1] - fol[1:]
        still = np.abs(np.gradient(lead, t_lead)) < 2.0  # deg/s
        offset = np.median((lead - fol)[still]) if still.any() else float("nan")
        clamp_pct = 100 * d[f"clamped.{m}"].mean()
        if rng < MIN_RANGE_DEG:
            lag_lf = lag_gf = float("nan")
        else:
            lag_lf = estimate_lag(t_lead, lead, t_obs, fol)
            lag_gf = estimate_lag(t_goal, goal, t_obs, fol)
        print(
            f"{m:<14}{rng:7.1f}°{lag_lf * 1e3:8.0f}ms{lag_gf * 1e3:8.0f}ms"
            f"{np.sqrt(np.mean(err**2)):8.2f}°{np.abs(err).max():8.2f}°{offset:7.2f}°"
            f"{clamp_pct:8.1f}%"
        )
    print(
        "\nrange < 5° -> no lag estimate. offset = median leader-follower while the leader is"
        " still\n(steady-state error, e.g. gravity sag or calibration mismatch)."
    )

    if f"load.{motors[0]}" in d:
        report_load(args.csv, d, motors)

    if args.plot:
        plot(args.csv, d, motors, t_lead, t_obs, t_goal)


def report_load(path: Path, d: dict[str, np.ndarray], motors: list[str]) -> None:
    settings = {}
    meta = Path(path).with_suffix(".json")
    if meta.exists():
        import json

        settings = json.loads(meta.read_text()).get("follower_settings", {})
    overload = settings.get("overload_torque", {})
    print("\nFollower load (% of max torque, sign = direction)")
    print(
        f"{'joint':<14}{'|load| p50':>11}{'p95':>8}{'max':>8}{'>overload':>11}"
        f"{'longest':>9}{'temp max':>10}  status bits"
    )
    for m in motors:
        load = np.abs(d[f"load.{m}"])
        thr = overload.get(m, 80)
        over = load >= thr
        # longest continuous run above the overload threshold
        longest, run = 0, 0
        for o in over:
            run = run + 1 if o else 0
            longest = max(longest, run)
        dt = np.median(np.diff(d["t_tick"]))
        status = d[f"status.{m}"].astype(int)
        bits = [
            f"{name}:{int(((status >> b) & 1).sum())}"
            for b, name in STATUS_BITS.items()
            if ((status >> b) & 1).any()
        ]
        print(
            f"{m:<14}{np.percentile(load, 50):10.1f}%{np.percentile(load, 95):7.1f}%"
            f"{load.max():7.1f}%{100 * over.mean():9.1f}% {longest * dt:7.2f}s"
            f"{d[f'temp.{m}'].max():8.0f}°C  {' '.join(bits) or '-'}"
        )
    volt = np.vstack([d[f"voltage.{m}"] for m in motors])
    print(
        f"\nSupply voltage: mean {volt.mean():.2f} V, min {volt.min():.2f} V, "
        f"max {volt.max():.2f} V"
    )
    if settings:
        pt = settings.get("protection_time", {}).get("shoulder_lift")
        ptq = settings.get("protective_torque", {}).get("shoulder_lift")
        ot = overload.get("shoulder_lift")
        if pt is not None:
            print(
                f"Overload protection (shoulder_lift): load >= {ot}% for {pt * 10} ms "
                f"-> torque limited to {ptq}%"
            )
    if f"current.{motors[0]}" in d:
        print(
            "Current (mA): " + "  ".join(f"{m} max {d[f'current.{m}'].max():.0f}" for m in motors)
        )


def plot(path, d, motors, t_lead, t_obs, t_goal) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: uv run --with matplotlib python <this script> ...")
        return

    has_load = f"load.{motors[0]}" in d
    n_rows = len(motors) + 1 + int(has_load)
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 2.4 * n_rows), sharex=True)
    for ax, m in zip(axes, motors, strict=False):
        ax.plot(t_lead, d[f"leader.{m}"], label="leader", lw=1.2)
        ax.plot(t_goal, d[f"goal.{m}"], label="goal sent", lw=0.8, ls="--")
        ax.plot(t_obs, d[f"follower_obs.{m}"], label="follower", lw=1.2)
        c = d[f"clamped.{m}"] > 0
        if c.any():
            ax.scatter(t_goal[c], d[f"goal.{m}"][c], s=4, c="red", label="clamped", zorder=3)
        ax.set_ylabel(f"{m} [°]")
        ax.grid(alpha=0.3)
        if has_load:
            ax2 = ax.twinx()
            ax2.fill_between(t_obs, d[f"load.{m}"], color="gray", alpha=0.25, lw=0)
            ax2.set_ylim(-100, 100)
            ax2.set_ylabel("load %", color="gray")
            bad = d[f"status.{m}"] > 0
            if bad.any():
                ax2.scatter(t_obs[bad], d[f"load.{m}"][bad], s=6, c="black", marker="x")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8)

    if has_load:
        ax = axes[len(motors)]
        for m in motors:
            ax.plot(t_obs, d[f"voltage.{m}"], lw=0.8, label=m)
        ax.set_ylabel("supply [V]")
        ax.legend(loc="upper right", ncol=6, fontsize=7)
        ax.grid(alpha=0.3)

    ax = axes[-1]
    ax.plot(d["t_tick"][1:], np.diff(d["t_tick"]) * 1e3, label="tick period", lw=0.8)
    ax.plot(d["t_tick"], (d["t_obs1"] - d["t_obs0"]) * 1e3, label="follower read", lw=0.8)
    ax.plot(d["t_tick"], (d["t_lead1"] - d["t_lead0"]) * 1e3, label="leader read", lw=0.8)
    ax.plot(d["t_tick"], (d["t_send1"] - d["t_send0"]) * 1e3, label="goal write", lw=0.8)
    ax.set_ylabel("ms")
    ax.set_xlabel("time [s]")
    ax.legend(loc="upper right", ncol=4, fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(path).with_suffix(".png")
    fig.savefig(out, dpi=110)
    print(f"Plot: {out}")


if __name__ == "__main__":
    main()
