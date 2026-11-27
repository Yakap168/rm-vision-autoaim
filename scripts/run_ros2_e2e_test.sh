#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
source "$HOME/daedalus_ws/install/setup.bash"
source "$HOME/rm_vision_ws/install/setup.bash"

PKG="$HOME/rm_vision_ws/src/rm_vision_autoaim"
OUT_METRICS="$PKG/results/ros2_node_live_metrics.json"
DBG_DIR="$PKG/results/debug"
BAG_DIR="$HOME/rm_vision_ws/bags/s0_verified_demo"
rm -rf "$BAG_DIR"
mkdir -p "$HOME/rm_vision_ws/bags"

ros2 run rm_vision_autoaim autoaim_node --ros-args \
  --params-file "$PKG/config/autoaim.yaml" \
  -p "metrics_json_path:=$OUT_METRICS" \
  -p "debug_output_dir:=$DBG_DIR" > /tmp/autoaim_live.log 2>&1 &
NPID=$!

ros2 run rm_vision_autoaim fps_monitor > /tmp/fps_live.log 2>&1 &
FPID=$!

ros2 bag record -o "$BAG_DIR" /image_raw /camera_info /tf > /tmp/bag_live.log 2>&1 &
BPID=$!

sleep 2
python3 "$PKG/scripts/ros2_e2e_verify.py"

kill -INT "$BPID" "$FPID" "$NPID" 2>/dev/null || true
sleep 1.5
kill -9 "$BPID" "$FPID" "$NPID" 2>/dev/null || true

echo "=== AUTOAIM LIVE METRICS ==="
cat "$OUT_METRICS"
echo ""
echo "=== AUTOAIM LOG ==="
tail -n 15 /tmp/autoaim_live.log
echo "=== FPS MONITOR TAIL ==="
tail -n 5 /tmp/fps_live.log
echo "=== ROS2 BAG INFO ==="
ros2 bag info "$BAG_DIR"
