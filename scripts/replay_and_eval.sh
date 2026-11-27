#!/usr/bin/env bash
# 一键回放 S0 录制的 ros2 bag 并启动自瞄节点输出指标 JSON（不会覆盖合成基准 metrics_report.json）
set -e
BAG_PATH="${1:?Usage: $0 <path_to_ros2_bag_dir> [metrics_json_path] [extra_launch_args...]}"
METRICS_OUT="${2:-results/replay_metrics.json}"
shift 2 2>/dev/null || shift 1

source /opt/ros/humble/setup.bash
source "$HOME/daedalus_ws/install/setup.bash"
source "$HOME/rm_vision_ws/install/setup.bash"

ros2 launch rm_vision_autoaim autoaim.launch.py metrics_json_path:="$METRICS_OUT" "$@" &
NODE_PID=$!
stop_node() {
  pkill -INT -x autoaim_node 2>/dev/null || true
  kill -INT "$NODE_PID" 2>/dev/null || true
  sleep 2
  kill -TERM "$NODE_PID" 2>/dev/null || true
  pkill -TERM -x autoaim_node 2>/dev/null || true
  sleep 1
  kill -KILL "$NODE_PID" 2>/dev/null || true
}
trap stop_node EXIT

sleep 2
ros2 bag play "$BAG_PATH"
sleep 1
stop_node
trap - EXIT
echo "[Replay] Finished playing $BAG_PATH -> metrics saved to $METRICS_OUT"
