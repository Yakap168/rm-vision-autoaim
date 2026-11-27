#!/usr/bin/env bash
# 一键启动 Daedalus 仿真器 + rm_vision_autoaim 全链路自瞄节点
set -e
source /opt/ros/humble/setup.bash
source "$HOME/daedalus_ws/install/setup.bash"
source "$HOME/rm_vision_ws/install/setup.bash"

export DISPLAY="${DISPLAY:-:0}"
export BEVY_ASSET_ROOT="$HOME/daedalus_ws/src/bevy_robomaster_simulator"

echo "[1/2] Launching Daedalus simulator (DISPLAY=$DISPLAY, BEVY_ASSET_ROOT=$BEVY_ASSET_ROOT)..."
"$HOME/daedalus_ws/run-daedalus.sh" &
DAEDALUS_PID=$!
trap 'kill $DAEDALUS_PID 2>/dev/null || true' EXIT

sleep 4
echo "[2/2] Launching rm_vision_autoaim (press F5 in Daedalus window to enable AutoAim)..."
ros2 launch rm_vision_autoaim autoaim.launch.py metrics_json_path:=results/daedalus_live_metrics.json "$@"
