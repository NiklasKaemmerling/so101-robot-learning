"""Record a leader/follower teleoperation session to CSV for lag analysis.

Runs the same loop as ``lerobot-teleoperate`` (observe -> read leader -> clamp -> write goal),
but timestamps every bus access and writes one row per tick:

- ``follower_obs``: follower Present_Position at the start of the tick (``get_observation``)
- ``leader``:       leader Present_Position (``get_action``)
- ``follower_pre``: follower Present_Position read again for the clamp (as ``send_action`` does)
- ``goal``:         goal actually written, after the ``max_relative_target`` clamp
- ``clamped``:      1 if the goal of that joint was clamped
- ``load``:         follower Present_Load in % of max torque (signed)
- ``speed``:        follower Present_Speed (raw steps/s, signed)
- ``voltage``:      follower supply voltage in V
- ``temp``:         follower temperature in °C
- ``status``:       follower status/error bits (bit0 voltage, bit1 sensor, bit2 temperature,
                    bit3 current, bit5 overload)

The extra follower values come from the same bus packet as the position (one block read of
registers 56..66), so they cost no extra bus time. The servos' protection settings are read once
and written to ``<csv>.json``.

Analyse the result with ``scripts/hardware/analyze_teleop.py``.

Usage:
    uv run python scripts/hardware/record_teleop.py --duration 30
    uv run python scripts/hardware/record_teleop.py --max-relative-target none --reuse-obs
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E115807-if00"
LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79016595-if00"
OUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "teleop_recordings"

# STS3215 registers 56..66, contiguous, read as one block per tick
BLOCK = [
    "present_position",
    "present_speed",
    "present_load",
    "present_voltage",
    "present_temperature",
    "async_write_flag",
    "status",
    "moving",
]
# protection / limit settings, read once at start
SETTINGS = [
    "max_torque_limit",  # 0..1000 = 0..100 % (EEPROM)
    "torque_limit",  # 0..1000, active limit (RAM)
    "protection_current",  # x 6.5 mA
    "overload_torque",  # % load that counts as overload
    "protection_time",  # x 10 ms of overload before protection kicks in
    "protective_torque",  # % torque left after overload protection
    "over_current_protection_time",  # x 10 ms
    "p_coefficient",
    "d_coefficient",
    "i_coefficient",
]
CURRENT_MA_PER_STEP = 6.5


def sign_magnitude(value: int, sign_bit: int) -> int:
    """Decode a Feetech sign-magnitude value (no-op if already decoded to a negative int)."""
    if value >= 1 << sign_bit:
        return -(value & ((1 << sign_bit) - 1))
    return value


def read_follower_block(bus, motors: list[str], retries: int):
    """One bus packet: normalised position + raw load/speed/voltage/temp/status per motor."""
    ids = [bus.motors[m].id for m in motors]
    rows = bus._connected_bus.sync_read_block_with_error(ids, BLOCK, retries=retries)
    raw_pos = {i: vals[0] for i, (vals, _) in zip(ids, rows, strict=True)}
    pos_by_id = bus._normalize(raw_pos)
    pos, extra = {}, {}
    for m, i, (vals, err) in zip(motors, ids, rows, strict=True):
        pos[m] = pos_by_id[i]
        extra[m] = {
            "load": sign_magnitude(vals[2], 10) / 10.0,  # % of max torque
            "speed": sign_magnitude(vals[1], 15),
            "voltage": vals[3] / 10.0,
            "temp": vals[4],
            "status": vals[6] | err,
        }
    return pos, extra


def read_settings(bus, motors: list[str]) -> dict[str, dict[str, int]]:
    ids = [bus.motors[m].id for m in motors]
    out = {}
    for name in SETTINGS:
        try:
            vals = bus._connected_bus.sync_read_register(ids, name)
        except Exception as e:  # register name unknown to this servo/firmware
            logging.warning("could not read %s: %s", name, e)
            continue
        out[name] = dict(zip(motors, vals, strict=True))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--follower-port", default=FOLLOWER_PORT)
    p.add_argument("--leader-port", default=LEADER_PORT)
    p.add_argument("--follower-id", default="follower")
    p.add_argument("--leader-id", default="leader")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--duration", type=float, default=None, help="seconds; default: until Ctrl+C")
    p.add_argument(
        "--max-relative-target",
        default="30",
        help="clamp in degrees like --robot.max_relative_target, or 'none' to disable",
    )
    p.add_argument(
        "--reuse-obs",
        action="store_true",
        help="clamp against the tick's observation instead of a second follower read "
        "(saves one bus read per tick; lerobot itself reads twice)",
    )
    p.add_argument("--p-coef", type=int, default=32, help="follower position P coefficient")
    p.add_argument("--d-coef", type=int, default=16, help="follower position D coefficient")
    p.add_argument(
        "--log-current",
        action="store_true",
        help="also read follower Present_Current (mA) each tick; costs one extra bus read",
    )
    p.add_argument("--out", type=Path, default=None, help="CSV path")
    return p.parse_args()


def precise_sleep_until(deadline: float) -> None:
    """Sleep until deadline (perf_counter), finishing with a short spin for accuracy."""
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > 0.002:
            time.sleep(remaining - 0.0015)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    mrt = None if args.max_relative_target.lower() == "none" else float(args.max_relative_target)

    robot = SOFollower(
        SOFollowerRobotConfig(
            port=args.follower_port,
            id=args.follower_id,
            max_relative_target=mrt,
            position_p_coefficient=args.p_coef,
            position_d_coefficient=args.d_coef,
        )
    )
    teleop = SOLeader(SOLeaderTeleopConfig(port=args.leader_port, id=args.leader_id))

    out = args.out or OUT_DIR / f"teleop_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    teleop.connect()
    robot.connect()
    bus = robot.bus
    motors = list(bus.motors)
    retries = robot.config.num_read_retries

    settings = read_settings(bus, motors)
    out.with_suffix(".json").write_text(
        json.dumps(
            {"args": vars(args) | {"out": str(out)}, "follower_settings": settings}, indent=2
        )
    )
    logging.info("Follower protection settings:")
    for name, vals in settings.items():
        logging.info("  %-30s %s", name, list(vals.values()))

    header = ["tick", "t_tick", "t_obs0", "t_obs1", "t_lead0", "t_lead1", "t_pre0", "t_pre1"]
    header += ["t_send0", "t_send1", "t_end", "slept"]
    for group in ("follower_obs", "leader", "follower_pre", "goal", "clamped"):
        header += [f"{group}.{m}" for m in motors]
    for group in ("load", "speed", "voltage", "temp", "status"):
        header += [f"{group}.{m}" for m in motors]
    if args.log_current:
        header += [f"current.{m}" for m in motors]

    period = 1.0 / args.fps
    n_clamped_ticks = 0
    tick = 0
    logging.info(
        "Recording to %s  (max_relative_target=%s, reuse_obs=%s)", out, mrt, args.reuse_obs
    )
    logging.info("Move the leader. Stop with Ctrl+C.")

    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        t0 = time.perf_counter()
        deadline = t0
        try:
            while args.duration is None or time.perf_counter() - t0 < args.duration:
                t_tick = time.perf_counter()

                t_obs0 = time.perf_counter()
                f_obs, f_extra = read_follower_block(bus, motors, retries)
                t_obs1 = time.perf_counter()

                lead = teleop.bus.sync_read(
                    "Present_Position", num_retry=teleop.config.num_read_retries
                )
                t_lead1 = time.perf_counter()

                t_pre0 = time.perf_counter()
                if mrt is None:
                    f_pre = {m: float("nan") for m in motors}
                    goal = dict(lead)
                else:
                    f_pre = (
                        f_obs
                        if args.reuse_obs
                        else bus.sync_read("Present_Position", num_retry=retries)
                    )
                    goal = {m: f_pre[m] + max(-mrt, min(mrt, lead[m] - f_pre[m])) for m in motors}
                t_pre1 = time.perf_counter()

                bus.sync_write("Goal_Position", goal)
                t_send1 = time.perf_counter()

                current = {}
                if args.log_current:
                    raw = bus.sync_read("Present_Current", normalize=False, num_retry=retries)
                    current = {m: v * CURRENT_MA_PER_STEP for m, v in raw.items()}

                clamped = {m: int(abs(goal[m] - lead[m]) > 1e-4) for m in motors}
                n_clamped_ticks += any(clamped.values())

                deadline += period
                t_end = time.perf_counter()
                if deadline < t_end:  # overrun: don't try to catch up with a burst of ticks
                    deadline = t_end
                precise_sleep_until(deadline)
                slept = time.perf_counter() - t_end

                row = [tick, t_tick - t0, t_obs0 - t0, t_obs1 - t0, t_obs1 - t0, t_lead1 - t0]
                row += [t_pre0 - t0, t_pre1 - t0, t_pre1 - t0, t_send1 - t0, t_end - t0, slept]
                for d in (f_obs, lead, f_pre, goal, clamped):
                    row += [d[m] for m in motors]
                for key in ("load", "speed", "voltage", "temp", "status"):
                    row += [f_extra[m][key] for m in motors]
                if args.log_current:
                    row += [current[m] for m in motors]
                writer.writerow(row)

                tick += 1
                if tick % int(args.fps) == 0:
                    hz = tick / (time.perf_counter() - t0)
                    sl = f_extra.get("shoulder_lift", {})
                    print(
                        f"\r{tick} ticks, {hz:5.1f} Hz, clamped ticks: {n_clamped_ticks}, "
                        f"shoulder_lift load {sl.get('load', 0):6.1f} %, "
                        f"V {sl.get('voltage', 0):4.1f}",
                        end="",
                    )
        except KeyboardInterrupt:
            pass
        finally:
            print()
            teleop.disconnect()
            robot.disconnect()

    logging.info("Wrote %d ticks to %s", tick, out)
    logging.info(
        "Analyse: uv run --with matplotlib python scripts/hardware/analyze_teleop.py %s", out
    )


if __name__ == "__main__":
    main()
