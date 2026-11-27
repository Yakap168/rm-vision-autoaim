import math
from typing import Tuple
import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap angle in degrees to (-180, 180]."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert ROS quaternion (x, y, z, w) to 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def make_transform_matrix(t: Tuple[float, float, float],
                          q: Tuple[float, float, float, float]) -> np.ndarray:
    """Build 4x4 homogeneous transform matrix from translation and quaternion (x,y,z,w)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rotmat(*q)
    T[:3, 3] = np.array(t, dtype=np.float64)
    return T


def slerp_quat(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two (x,y,z,w) quaternions."""
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        res = q0 + alpha * (q1 - q0)
        return res / max(np.linalg.norm(res), 1e-12)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


def vector_to_yaw_pitch_deg(vec_odom: np.ndarray) -> Tuple[float, float]:
    """Convert ROS odom direction vector (dx, dy, dz) to Daedalus solver (yaw_deg, pitch_deg).

    Verified directly against Daedalus `src/systems/gimbal_pid.rs` and `src/ros2/prelude.rs`:
      x_ros = cos(pitch) * cos(yaw)
      y_ros = cos(pitch) * sin(yaw)
      z_ros = sin(pitch)
    where pitch_deg = 0 is horizontal and positive pitch aims UP.
    """
    dx, dy, dz = float(vec_odom[0]), float(vec_odom[1]), float(vec_odom[2])
    horiz = math.hypot(dx, dy)
    yaw_deg = math.degrees(math.atan2(dy, dx))
    pitch_deg = math.degrees(math.atan2(dz, max(horiz, 1e-9)))
    return yaw_deg, pitch_deg


def gimbal_rot_to_yaw_pitch_deg(rot_gimbal_in_odom: np.ndarray) -> Tuple[float, float]:
    """Extract current muzzle forward direction (ROS +X of gimbal_link) as (yaw_deg, pitch_deg)."""
    fwd = rot_gimbal_in_odom[:, 0]
    return vector_to_yaw_pitch_deg(fwd)
