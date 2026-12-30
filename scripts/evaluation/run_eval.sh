#!/usr/bin/env bash
# Run a policy on the robot without a break, record it, then label every subtask with scripts/evaluation/label_eval.py.
# Usage: scripts/evaluation/run_eval.sh <checkpoint>/pretrained_model <seconds> [extra lerobot-rollout options]
#
# Set these once per machine, for example in .env:
#   ROBOT_PORT   USB port of the follower arm (lerobot-find-port)
#   ROBOT_ID     name of its calibration file, without .json
#   CAM_OVERHEAD, CAM_WRIST   camera numbers (lerobot-find-cameras opencv)
#   P_GAIN, D_GAIN            controller gains. Use the values from the recordings: the policy learned with them
#   REPLAN       optional, for example 0.4: look at the cameras and plan again after this many seconds. The policy then
#                runs as its own process while the arm keeps moving. Without it, the arm follows each plan to its end
#                (ACT 3.3 s, SmolVLA 1.7 s) and waits for the next one.
#   SHADOW=1     you drive the arm with the leader, the policy's commands are only checked and never reach the arm.
#                Needs LEADER_PORT and LEADER_ID (calibration file of the leader arm, without .json)
#   MAX_STEP     max_relative_target (default 30, the value in all recordings)
#   OUT          optional, folder for the recording (default data/rollout_<policy>_<time>)
# The settings of each run are saved in eval/settings.json.
#
# Watch it live at http://localhost:8765 (scripts/evaluation/rollout_live.py; docs/evaluation.md: how to watch from elsewhere).
# Ctrl+C stops early. What was recorded until then is saved and labeled. Everything stays on this machine.
set -euo pipefail
cd "$(dirname "$0")/../.."
# load what is still missing from .env and the Python environment, also when direnv is on but failed (values set in the command win)
if [ -f .env ]; then while IFS='=' read -r k v; do [[ $k =~ ^[A-Z_]+$ ]] && [ -z "${!k:-}" ] && { v=${v%%#*}; export "$k=$(echo "$v" | xargs)"; }; done < .env || true; fi
[ -n "${VIRTUAL_ENV:-}" ] || command -v lerobot-rollout >/dev/null || source .venv/bin/activate
policy=${1%/}; seconds=$2; shift 2
: "${ROBOT_PORT:?}" "${ROBOT_ID:?}" "${CAM_OVERHEAD:?}" "${CAM_WRIST:?}" "${P_GAIN:?use the value from the recordings}" "${D_GAIN:?use the value from the recordings}"
[ -f "$policy/config.json" ] || { echo "No policy in $policy"; exit 1; }
run=$(basename "$(dirname "$(dirname "$(dirname "$policy")")")")_$(basename "$(dirname "$policy")")
out=${OUT:-data/rollout_${SHADOW:+shadow_}${run}_$(date +%m%d_%H%M%S)}
name=$(basename "$out"); name=rollout_${name#rollout_}  # LeRobot only accepts dataset names that start with rollout_
opts=(); model=act
if grep -q '"type": "smolvla"' "$policy/config.json"; then
  model=smolvla
  opts=(--rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}')
fi
cam() { echo "{type: opencv, index_or_path: $1, width: 640, height: 480, fps: 30}"; }

export MAX_STEP=${MAX_STEP:-30}
if [ -n "${SHADOW:-}" ]; then
  export SHADOW; : "${LEADER_PORT:?}" "${LEADER_ID:?}"; REPLAN=${REPLAN:-0.4}
  opts+=(--teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" --return_to_initial_position=false)
  echo "SHADOW MODE: hold the leader arm in the same pose as the follower. The follower moves to it within 3 seconds."
fi

trap : INT  # Ctrl+C ends the rollout, not this script
if [ -z "${REPLAN:-}" ]; then
  opts+=(--policy.path="$policy")
else
  server=(--model.repo_or_path="$PWD/$policy")
  if [ $model = smolvla ]; then  # RTC: the new plan continues the movement under way
    seconds_per_plan=1.667 config=$(sed 's/images.overhead/images.camera1/; s/images.wrist/images.camera2/' scripts/evaluation/policy_server.yaml)
    server+=(--execution.supported_modes='[rtc_guided]' --execution.rtc.enabled=true --execution.rtc.mode=guided --execution.rtc.execution_horizon=15)
    opts+=(--inference.mode=rtc_guided)
  else  # ACT cannot do RTC: skip the steps that are already over and blend into the new plan
    seconds_per_plan=3.333 config=$(cat scripts/evaluation/policy_server.yaml)
    opts+=(--inference.mode=chunk --inference.chunk_merge=aligned --inference.blend_steps=5
      --inference.blend_components='[shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos]')
  fi
  tmp=$(mktemp -d); echo "$config" > "$tmp/server.yaml"
  (trap '' INT; exec lerobot-policy-server --config_path="$tmp/server.yaml" "${server[@]}" > "$tmp/server.log" 2>&1) & server_pid=$!
  trap 'kill $server_pid 2>/dev/null || true; rm -rf "$tmp"' EXIT
  echo "Starting the policy server"
  until grep -q "Policy server ready" "$tmp/server.log"; do
    kill -0 $server_pid 2>/dev/null || { cat "$tmp/server.log"; echo "The policy server did not start"; exit 1; }
    sleep 0.5
  done
  opts+=(--inference.type=remote --inference.deployment=so101 --inference.semantics=so101-degrees-gripper-percent-v1
    --inference.refill_seconds="$(awk "BEGIN {print $seconds_per_plan - $REPLAN}")")
fi
POLICY="$policy" python scripts/evaluation/rollout_live.py --strategy.type=sentry --duration="$seconds" \
  --robot.type=so101_follower --robot.port="$ROBOT_PORT" --robot.id="$ROBOT_ID" \
  --robot.cameras="{overhead: $(cam "$CAM_OVERHEAD"), wrist: $(cam "$CAM_WRIST")}" \
  --robot.max_relative_target="$MAX_STEP" \
  --robot.position_p_coefficient="$P_GAIN" --robot.position_d_coefficient="$D_GAIN" \
  --task="Stack the red cube, then the yellow cube on it, then the green cube on top, then knock the tower over." \
  --dataset.repo_id="local/$name" --dataset.root="$out" --dataset.no_stamp=true \
  --dataset.push_to_hub=false --dataset.rgb_encoder.vcodec=auto --play_sounds=false \
  ${opts[@]+"${opts[@]}"} "$@" || echo "The rollout ended with an error. Labeling what was recorded."
trap - INT
[ -n "$(find "$out/data" -name "*.parquet" 2>/dev/null)" ] || { echo "Nothing was recorded"; exit 1; }
mkdir -p "$out/eval"
printf '{"policy": "%s", "seconds": %s, "replan": %s, "p_gain": %s, "d_gain": %s, "max_step": %s}\n' \
  "$policy" "$seconds" "${REPLAN:-null}" "$P_GAIN" "$D_GAIN" "$MAX_STEP" > "$out/eval/settings.json"
if [ -n "${SHADOW:-}" ]; then echo "Report: $out/eval/shadow.json"; exit; fi  # subtask labels would only rate the driver
python scripts/evaluation/label_eval.py "$out" --video
echo "Labels: $out/eval/subtasks.csv   Video with labels: $out/eval/labels.mp4"
