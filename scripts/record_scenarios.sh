#!/usr/bin/env bash
# S0 数据集录制脚本: 同步录制 /image_raw + /camera_info + /tf，按场景归档 (≥20s)
set -e
SCENE="${1:-scene_A_static}"
DURATION="${2:-25}"
OUT_DIR="${3:-$HOME/rm_vision_ws/bags/${SCENE}_$(date +%Y%m%d_%H%M%S)}"

source /opt/ros/humble/setup.bash
mkdir -p "$(dirname "$OUT_DIR")"

echo "[S0 Record] Scene=$SCENE | Duration=${DURATION}s | Output=$OUT_DIR"
timeout "${DURATION}" ros2 bag record -o "$OUT_DIR" /image_raw /camera_info /tf || true
echo "[S0 Record] Done: $OUT_DIR"
ros2 bag info "$OUT_DIR" || true
