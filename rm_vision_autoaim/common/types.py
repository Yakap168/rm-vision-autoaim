from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class ArmorObs:
    """S1 统一识别输出契约。

    corners: shape (4, 2) float32，严格顺序: 左上(TL) -> 右上(TR) -> 右下(BR) -> 左下(BL)
    label: 'Sentry'|'1'|'2'|'3'|'4'|'5'|'Outpost'|'Base'
    color: 'red' | 'blue'
    score: 综合置信度 [0, 1]
    is_large: 是否大装甲板
    """
    corners: np.ndarray
    label: str
    color: str
    score: float
    is_large: bool = False
    light_ratio: float = 0.0


@dataclass
class ArmorPose3D:
    """S2 观测器输出: odom 坐标系下的装甲板三维位姿。"""
    obs: ArmorObs
    timestamp_s: float
    position_cam: np.ndarray       # shape (3,) camera_optical_frame 下位置 (m)
    position_odom: np.ndarray      # shape (3,) odom 系下位置 (m)
    rot_odom: np.ndarray           # shape (3, 3) 装甲板姿态矩阵 (odom 系)
    yaw_odom: float                # 装甲板法线在 odom XY 平面朝向 (rad)
    distance: float                # 相机到装甲板距离 (m)
    reproj_error_px: float         # 重投影均方根误差 (px)
    pnp_method: str = "IPPE_SQUARE"


@dataclass
class TargetState:
    """S3 估计器输出: 8 维状态向量 x = [px, py, pz, vx, vy, vz, yaw, vyaw]."""
    valid: bool
    target_id: int
    timestamp_s: float
    x: np.ndarray                  # shape (8,)
    P: np.ndarray                  # shape (8, 8)
    label: str = "3"
    is_large: bool = False
    confidence: float = 0.0
    frames_tracked: int = 0
    lost_duration_s: float = 0.0
    armor_switched: bool = False
    innovation_norm: float = 0.0


@dataclass
class AimCommand:
    """S4 规划器输出: 对齐 Daedalus /rm_gimbal/cmd (rm_interfaces/msg/GimbalCmd)."""
    yaw_deg: float                 # 世界系绝对 yaw (deg, ROS +Z 逆时针为正)
    pitch_deg: float               # 世界系绝对 pitch (deg, 水平=0, 向上为正)
    yaw_diff_deg: float
    pitch_diff_deg: float
    distance: float                # 目标丢失时必须为 -1.0
    fire_advice: bool
    tof_s: float = 0.0
    predicted_pos_odom: Optional[np.ndarray] = None


@dataclass
class LightBar:
    """传统灯条几何法中间表示，用于配对与可视化调试。"""
    center: np.ndarray             # (x, y) in full-res image
    top: np.ndarray                # (x, y)
    bottom: np.ndarray             # (x, y)
    length: float
    width: float
    tilt_rad: float                # 相对竖直方向倾角 (rad), 0=纯竖直
    color: str
    score: float
    contour: Optional[np.ndarray] = None


@dataclass
class DetectorDebugData:
    binary_mask: Optional[np.ndarray] = None
    lightbars: List[LightBar] = field(default_factory=list)
    armors: List[ArmorObs] = field(default_factory=list)
    infer_ms: float = 0.0
