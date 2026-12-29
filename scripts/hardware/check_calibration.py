"""Evaluate the leader/follower calibration files (and the values written into the servos).

What matters for teleoperation, per joint (lerobot, use_degrees=True):

- angle = (raw - mid) * 360 / 4095 with mid = centre of the recorded range. Both arms therefore
  span a symmetric range of +-half_range degrees around their own centre.
- unreachable: leader half-range beyond the follower's. Leader angles there are clipped by the
  follower's position limits (the elbow sticking at 98.6° while the leader reads 103°).
- zero mismatch: angle each arm reads in the homing pose (raw 2047, the middle pose you set during
  calibration). If the two differ, the follower sits that many degrees off the leader for the same
  leader pose, even inside the reachable range. Assumes both arms were placed in the same middle
  pose.

With --previous, changes against the files before the calibration are listed. If the arms are
connected, the position limits and homing offsets stored in the servos are read (read-only,
torque untouched) and compared with the files.

Usage:
    uv run python scripts/hardware/check_calibration.py \
        [--previous outputs/calibration_backups/<ts>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CAL_DIR = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
MAX_RES = 4095
HOMING_RAW = 2047
DEG = 360 / MAX_RES
WARN_UNREACHABLE_DEG = 2.0
WARN_MISMATCH_DEG = 3.0
WARN_MIN_RANGE_DEG = 120.0
WARN_MIN_GRIPPER_STEPS = 500  # a gripper moved from closed to open spans ~1200-1500 steps
FULL_TURN = {"wrist_roll"}  # recorded as 0..4095
PERCENT = {"gripper"}  # RANGE_0_100: scaled, no unreachable part


def cal_paths(robot: dict) -> dict[str, Path]:
    return {
        "follower": CAL_DIR / "robots" / "so_follower" / f"{robot['follower']['id']}.json",
        "leader": CAL_DIR / "teleoperators" / "so_leader" / f"{robot['leader']['id']}.json",
    }


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def half_range_deg(c: dict) -> float:
    return (c["range_max"] - c["range_min"]) / 2 * DEG


def zero_deg(c: dict) -> float:
    """Angle this arm reports in the homing pose."""
    return (HOMING_RAW - (c["range_min"] + c["range_max"]) / 2) * DEG


def report_pair(fol: dict, lead: dict) -> list[str]:
    warnings = []
    print(
        f"\n{'joint':<14}{'follower':>18}{'leader':>18}{'unreachable':>13}"
        f"{'zero F':>9}{'zero L':>9}{'mismatch':>10}  status"
    )
    for m in fol:
        f, ld = fol[m], lead.get(m)
        if ld is None:
            print(f"{m:<14} missing in leader file")
            continue
        hf, hl = half_range_deg(f), half_range_deg(ld)
        status = []
        if m in PERCENT:
            steps_f = f["range_max"] - f["range_min"]
            steps_l = ld["range_max"] - ld["range_min"]
            for arm, steps in (("follower", steps_f), ("leader", steps_l)):
                if steps < WARN_MIN_GRIPPER_STEPS:
                    status.append(f"{arm} range only {steps} steps: gripper not opened/closed?")
            warnings += [f"{m}: {s}" for s in status]
            print(
                f"{m:<14}{steps_f:>12} steps{steps_l:>12} steps"
                f"{'-':>13}{'-':>9}{'-':>9}{'-':>10}  {'; '.join(status) or 'ok (0-100 %, scaled)'}"
            )
            continue
        if m in FULL_TURN:
            unreach = 0.0
            mismatch = 0.0
            zf = zl = 0.0
        else:
            unreach = max(0.0, hl - hf)
            zf, zl = zero_deg(f), zero_deg(ld)
            mismatch = zl - zf
        if unreach > WARN_UNREACHABLE_DEG:
            status.append(f"leader exceeds follower by {unreach:.1f}° per side")
        if abs(mismatch) > WARN_MISMATCH_DEG:
            status.append(f"same pose -> {mismatch:+.1f}° offset")
        if m not in FULL_TURN and 2 * hf < WARN_MIN_RANGE_DEG:
            status.append(f"follower range only {2 * hf:.0f}°: moved to both stops?")
        if m not in FULL_TURN and 2 * hl < WARN_MIN_RANGE_DEG:
            status.append(f"leader range only {2 * hl:.0f}°: moved to both stops?")
        warnings += [f"{m}: {s}" for s in status]
        print(
            f"{m:<14}{f'±{hf:6.1f}°':>18}{f'±{hl:6.1f}°':>18}{unreach:11.1f}° "
            f"{zf:8.1f}°{zl:8.1f}°{mismatch:+9.1f}°  {'; '.join(status) or 'ok'}"
        )
    return warnings


def report_changes(name: str, new: dict, old: dict | None) -> None:
    if old is None:
        print(f"  {name}: no previous file")
        return
    changes = []
    for m, c in new.items():
        o = old.get(m)
        if o is None:
            continue
        d = {k: c[k] - o[k] for k in ("homing_offset", "range_min", "range_max") if c[k] != o[k]}
        if d:
            changes.append(f"{m} " + " ".join(f"{k} {v:+d}" for k, v in d.items()))
    print(f"  {name}: " + ("; ".join(changes) if changes else "unchanged"))


def live_check(name: str, port: str, cal: dict) -> list[str]:
    """Compare servo registers with the file. Read-only; skipped if the port is absent or busy."""
    if not Path(port).exists():
        print(f"  {name}: port not present, skipped")
        return []
    try:
        import rustypot

        ids = [c["id"] for c in cal.values()]
        defn = rustypot.Sts3215PyController.definition()
        with rustypot.Bus(port, 1_000_000, 0.1, {i: defn for i in ids}) as bus:
            regs = {
                r: bus.sync_read_register(ids, r)
                for r in ("min_position_limit", "max_position_limit", "homing_offset")
            }
    except Exception as e:  # busy port, power off, ...
        print(f"  {name}: could not read servos ({e}), skipped")
        return []
    problems = []
    for i, (m, c) in enumerate(cal.items()):
        servo = (
            regs["min_position_limit"][i],
            regs["max_position_limit"][i],
            regs["homing_offset"][i],
        )
        expect = (c["range_min"], c["range_max"], c["homing_offset"])
        if m in FULL_TURN:
            servo, expect = servo[2:], expect[2:]
        if tuple(servo) != tuple(expect):
            problems.append(f"{name} {m}: servo {servo} != file {expect}")
    print(f"  {name}: " + ("servo registers match the file" if not problems else "MISMATCH"))
    for p in problems:
        print(f"    {p}")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--previous", type=Path, help="folder with the files before calibrating")
    p.add_argument("--no-live", action="store_true", help="do not read the servos")
    args = p.parse_args()

    robot = yaml.safe_load((REPO / "config" / "robot.yaml").read_text())
    paths = cal_paths(robot)
    cal = {k: load(v) for k, v in paths.items()}
    for k, v in paths.items():
        print(f"{k:<9} {v}{'' if cal[k] else '  (missing)'}")
    if not cal["follower"] or not cal["leader"]:
        raise SystemExit("Both calibration files are needed.")

    warnings = report_pair(cal["follower"], cal["leader"])

    if args.previous:
        print(f"\nChanges against {args.previous}:")
        for k in ("follower", "leader"):
            report_changes(k, cal[k], load(args.previous / f"{k}.json"))

    if not args.no_live:
        print("\nServo registers:")
        for k in ("follower", "leader"):
            warnings += live_check(k, robot[k]["port"], cal[k])

    print("\nResult: " + ("OK" if not warnings else f"{len(warnings)} warning(s)"))
    for w in warnings:
        print(f"  - {w}")
    if any("exceeds" in w for w in warnings):
        print(
            "\nLeader range wider than follower: recalibrate the follower and push each joint "
            "firmly to both mechanical stops, or move the leader less far during its calibration."
        )
    if any("offset" in w for w in warnings):
        print(
            "\nZero mismatch: place both arms in exactly the same middle pose when calibrating "
            "(compare side by side), and move every joint over its full range."
        )


if __name__ == "__main__":
    main()
