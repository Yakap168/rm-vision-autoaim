#!/usr/bin/env bash
# 一键回放 S0 录制的 ros2 bag 并启动自瞄节点输出指标 JSON
set -e
BAG_PATH="${1:?Usage: $0 <path_to_ros2_bag_dir> [metrics_json_path]}"
METRICS_OUT="${2:-results/replay_metrics.json}"

source /opt/ros/humble/setup.bash
source "$HOME/daedalus_ws/install/setup.bash"
source "$HOME/rm_vision_ws/install/setup.bash"

ros2 launch rm_vision_autoaim autoaim.launch.py &
NODE_PID=$!
trap 'kill -INT $NODE_PID 2>/dev/null || true; wait $NODE_PID 2>/dev/null || true' EXIT

sleep 2
ros2 bag play "$BAG_PATH"
sleep 1
echo "[Replay] Finished playing $BAG_PATH"
