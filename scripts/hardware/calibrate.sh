#!/usr/bin/env bash
# Calibrate the SO-101 arms with lerobot-calibrate, then evaluate the result right away.
#
#   scripts/hardware/calibrate.sh            # follower, then leader
#   scripts/hardware/calibrate.sh follower   # only the follower
#   scripts/hardware/calibrate.sh leader     # only the leader
#   scripts/hardware/calibrate.sh check      # only evaluate the current files
#
# Ports and ids come from config/robot.yaml. The previous calibration files are backed up to
# outputs/calibration_backups/<timestamp>/ first; the new ones are copied to config/calibration/.
# The evaluation report is printed and saved next to the backup.
#
# During calibration (lerobot asks for each arm):
#   0. If a calibration file exists, lerobot offers to keep it: type c and Enter to recalibrate.
#   1. Put the arm in the middle pose and press Enter. Use the SAME pose on both arms.
#   2. Move every joint (except wrist_roll) slowly to BOTH mechanical stops, then press Enter.
#      Push the follower firmly into its stops: a follower range narrower than the leader's
#      makes the follower stop short (seen on the elbow).
set -euo pipefail

cd "$(dirname "$0")/../.."
which="${1:-both}"
case "$which" in both | follower | leader | check) ;; *)
    echo "usage: $0 [both|follower|leader|check]" >&2
    exit 2
    ;;
esac

cfg() { # cfg follower port  -> value from config/robot.yaml
    uv run --quiet python -c "import yaml; print(yaml.safe_load(open('config/robot.yaml'))['$1']['$2'])"
}

cal_root="$HOME/.cache/huggingface/lerobot/calibration"
follower_id="$(cfg follower id)"
leader_id="$(cfg leader id)"
follower_file="$cal_root/robots/so_follower/$follower_id.json"
leader_file="$cal_root/teleoperators/so_leader/$leader_id.json"

if [[ "$which" == check ]]; then
    echo "=== Evaluation ==="
    exec uv run python scripts/hardware/check_calibration.py
fi

backup="outputs/calibration_backups/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
[[ -f "$follower_file" ]] && cp "$follower_file" "$backup/follower.json"
[[ -f "$leader_file" ]] && cp "$leader_file" "$backup/leader.json"
echo "Previous calibration backed up to $backup"

calibrate_follower() {
    echo -e "\n=== Follower ($(cfg follower port)) ==="
    uv run lerobot-calibrate \
        --robot.type="$(cfg follower type)" \
        --robot.port="$(cfg follower port)" \
        --robot.id="$follower_id"
}

calibrate_leader() {
    echo -e "\n=== Leader ($(cfg leader port)) ==="
    uv run lerobot-calibrate \
        --teleop.type="$(cfg leader type)" \
        --teleop.port="$(cfg leader port)" \
        --teleop.id="$leader_id"
}

case "$which" in
both) calibrate_follower && calibrate_leader ;;
follower) calibrate_follower ;;
leader) calibrate_leader ;;
esac

mkdir -p config/calibration
cp "$follower_file" config/calibration/follower.json
cp "$leader_file" config/calibration/leader.json
echo -e "\nCalibration files copied to config/calibration/"

echo -e "\n=== Evaluation ==="
uv run python scripts/hardware/check_calibration.py --previous "$backup" | tee "$backup/report.txt"
echo -e "\nReport saved to $backup/report.txt"
