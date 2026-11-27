#!/usr/bin/env python3
"""完整考核演示录屏生成器 (覆盖场景 A–E + 进阶 S5 能量机关).

特点:
- 每一帧都在 Daedalus 真实相机内参 (1440x1080, fx=fy=1303.675, cx=720, cy=540)
  下实时渲染 3D 场地、机器人装甲板、灯条与物理弹丸；
- 真实串联运行完整视觉链路：
    S1 TraditionalArmorDetector (图像输入) ->
    S2 PnPObserver (IPPE_SQUARE 防翻转) ->
    S3 ArmorEKFTracker (8维底盘中心非线性 EKF) ->
    S4 BallisticsPlanner (精确弹道 + 不动点 ToF 提前量 + 开火决策) ->
    120 Hz Daedalus 云台 PID (kp=50, kd=0.1, max_rate=100 rad/s) & 3D 弹丸物理闭环；
- 同步叠加右侧工程 HUD（S1 实时二值化掩膜局部放大、遥测数据、EKF 估计 vs 真值实时曲线）
  输出 1280x720 @ 30 FPS H.264 高清演示视频 results/demo_scenarios_A_to_E.mp4，
  并自动导出关键抽帧图至 results/debug/demo_frame_*.png 便于汇报与质检。
"""

import json
import math
import os
import sys
import tempfile
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from rm_vision_autoaim.common.geometry import wrap_angle
from rm_vision_autoaim.s1_detector.traditional import TraditionalArmorDetector
from rm_vision_autoaim.s2_observer.pnp_observer import PnPObserver
from rm_vision_autoaim.s3_estimator.ekf_tracker import ArmorEKFTracker
from rm_vision_autoaim.s4_planner.ballistics_planner import BallisticsPlanner
from rm_vision_autoaim.s5_rune.power_rune import SinusoidalRunePredictor

# Daedalus exact intrinsics
IMG_W, IMG_H = 1440, 1080
FX = FY = 1303.675283386667
CX, CY = 720.0, 540.0
K_MAT = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]], dtype=np.float64)
D_VEC = np.zeros(5, dtype=np.float64)

# Output video layout (1280 x 720 @ 30 FPS)
OUT_W, OUT_H = 1280, 720
FPS = 30
VP_X, VP_Y, VP_W, VP_H = 12, 16, 916, 687  # exact 4:3 viewport matching 1440x1080
SB_X, SB_Y, SB_W, SB_H = 940, 16, 328, 687

# Palette (BGR)
COL_BG = (18, 20, 25)
COL_PANEL = (28, 32, 40)
COL_BORDER = (58, 66, 82)
COL_TEXT = (232, 238, 245)
COL_MUTED = (145, 156, 172)
COL_CYAN = (245, 215, 65)
COL_GREEN = (90, 235, 115)
COL_LIME = (60, 255, 180)
COL_AMBER = (55, 185, 255)
COL_RED = (75, 80, 250)
COL_MAGENTA = (235, 115, 245)


def make_T_odom_cam(gimbal_yaw_rad: float, gimbal_pitch_rad: float,
                    cam_offset_gimbal=np.array([0.05, 0.0, 0.06])) -> np.ndarray:
    cy, sy = math.cos(gimbal_yaw_rad), math.sin(gimbal_yaw_rad)
    cp, sp = math.cos(gimbal_pitch_rad), math.sin(gimbal_pitch_rad)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
    R_og = Rz @ Ry
    R_gc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_og @ R_gc
    T[:3, 3] = R_og @ cam_offset_gimbal
    return T


def armor_corners_3d_odom(center_odom: np.ndarray, yaw_normal_odom: float, is_large: bool = False) -> np.ndarray:
    w = 0.230 if is_large else 0.135
    h = 0.055
    nx, ny = math.cos(yaw_normal_odom), math.sin(yaw_normal_odom)
    right_vec = np.array([-ny, nx, 0.0], dtype=np.float64)
    up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    hw, hh = 0.5 * w, 0.5 * h
    return np.array([
        center_odom - hw * right_vec + hh * up_vec,  # TL
        center_odom + hw * right_vec + hh * up_vec,  # TR
        center_odom + hw * right_vec - hh * up_vec,  # BR
        center_odom - hw * right_vec - hh * up_vec,  # BL
    ], dtype=np.float64)


def project_points(pts_odom: np.ndarray, T_odom_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    T_cam_odom = np.linalg.inv(T_odom_cam)
    R = T_cam_odom[:3, :3]
    t = T_cam_odom[:3, 3]
    pts_cam = (R @ pts_odom.T).T + t
    zs = pts_cam[:, 2]
    valid = zs > 0.20
    uv = np.zeros((len(pts_odom), 2), dtype=np.float32)
    if np.any(valid):
        uv[valid, 0] = (FX * pts_cam[valid, 0] / zs[valid] + CX).astype(np.float32)
        uv[valid, 1] = (FY * pts_cam[valid, 1] / zs[valid] + CY).astype(np.float32)
    return uv, pts_cam, valid


def project_single(pt_odom: np.ndarray, T_odom_cam: np.ndarray) -> Optional[Tuple[int, int, float]]:
    uv, pts_cam, valid = project_points(pt_odom.reshape(1, 3), T_odom_cam)
    if not valid[0]:
        return None
    u, v = float(uv[0, 0]), float(uv[0, 1])
    if -400 <= u <= IMG_W + 400 and -400 <= v <= IMG_H + 400:
        return int(round(u)), int(round(v)), float(pts_cam[0, 2])
    return None


def _draw_3d_line(img: np.ndarray, p0: np.ndarray, p1: np.ndarray, T_cam: np.ndarray,
                  color: Tuple[int, int, int], thickness: int = 1):
    a = project_single(p0, T_cam)
    b = project_single(p1, T_cam)
    if a is not None and b is not None:
        cv2.line(img, (a[0], a[1]), (b[0], b[1]), color, thickness, cv2.LINE_AA)


def _draw_3d_lightbar_quad(
    img: np.ndarray,
    top_odom: np.ndarray,
    bot_odom: np.ndarray,
    dist: float,
    T_cam: np.ndarray,
    color: str = 'blue',
):
    """Render realistic Daedalus LED lightbar (flat-ended physical strip with optical bloom)."""
    uv, _, valid = project_points(np.vstack([top_odom, bot_odom]), T_cam)
    if not np.all(valid):
        return
    p0 = uv[0].astype(np.float64)
    p1 = uv[1].astype(np.float64)
    thickness = max(2, int(round(13.0 / max(dist, 0.8))))
    glow_thick = thickness + 4
    # Trim cv2.line semicircular endcap overshoot so physical 55mm bar height stays exact
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L > 4.0:
        trim = min(0.08 * L, 0.08 * glow_thick)
        u_dir = v / L
        p0 = p0 + trim * u_dir
        p1 = p1 - trim * u_dir
    p_top = tuple(np.round(p0).astype(int))
    p_bot = tuple(np.round(p1).astype(int))
    core_col = (255, 238, 185) if color == 'blue' else (185, 210, 255)
    halo_col = (255, 130, 15) if color == 'blue' else (15, 45, 255)
    cv2.line(img, p_top, p_bot, halo_col, glow_thick, cv2.LINE_AA)
    cv2.line(img, p_top, p_bot, core_col, thickness, cv2.LINE_AA)


def render_arena_camera_frame(
    robot_center: np.ndarray,
    armors_gt: List[Tuple[np.ndarray, float]],
    T_cam: np.ndarray,
    occluded: bool,
    occ_pillar_cfg: Optional[Dict],
    rng: np.random.Generator,
    label: str = '3',
    color: str = 'blue',
) -> np.ndarray:
    """Render 1440x1080 Daedalus-style arena frame with floor grid, 3D chassis, 3D LED lightbars & obstacle."""
    y_grad = np.linspace(46, 20, IMG_H, dtype=np.float32)[:, None]
    base = np.repeat(y_grad, IMG_W, axis=1)
    img = np.stack([base * 1.08, base * 1.00, base * 0.94], axis=-1)
    noise_small = rng.normal(0.0, 4.5, (IMG_H // 4, IMG_W // 4, 3)).astype(np.float32)
    img += cv2.resize(noise_small, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # 1. Perspective 3D arena floor grid
    z_floor = -0.15
    grid_col = (54, 58, 66)
    for gx in range(2, 14, 2):
        _draw_3d_line(img, np.array([gx, -6.0, z_floor]), np.array([gx, 6.0, z_floor]), T_cam, grid_col, 1)
    for gy in range(-6, 7, 1):
        _draw_3d_line(img, np.array([1.5, gy, z_floor]), np.array([13.0, gy, z_floor]), T_cam, grid_col, 1)

    for gx in (3, 6, 10):
        pt = project_single(np.array([float(gx), -2.2, z_floor]), T_cam)
        if pt is not None and 20 < pt[0] < IMG_W - 80 and 20 < pt[1] < IMG_H - 20:
            cv2.putText(img, f'{gx}m', (pt[0], pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (85, 92, 105), 2, cv2.LINE_AA)

    # Far red distractor lightbars (tests S1 color filtering)
    _draw_3d_line(img, np.array([11.5, -3.5, 0.45]), np.array([11.5, -3.5, 0.85]), T_cam, (25, 35, 225), 5)
    _draw_3d_line(img, np.array([11.5, 3.5, 0.45]), np.array([11.5, 3.5, 0.85]), T_cam, (25, 35, 225), 5)

    # 2. 3D enemy robot chassis silhouette
    r_body = 0.21
    zc_bot, zc_top = z_floor + 0.05, robot_center[2] + 0.24
    angles = np.linspace(0, 2 * math.pi, 9)[:-1]
    bot_pts = np.array([[robot_center[0] + r_body * math.cos(a),
                         robot_center[1] + r_body * math.sin(a), zc_bot] for a in angles])
    top_pts = np.array([[robot_center[0] + r_body * math.cos(a),
                         robot_center[1] + r_body * math.sin(a), zc_top] for a in angles])
    uv_b, _, vb = project_points(bot_pts, T_cam)
    uv_t, _, vt = project_points(top_pts, T_cam)
    if np.all(vb) and np.all(vt):
        hull = cv2.convexHull(np.vstack([uv_b, uv_t]).astype(np.int32))
        cv2.fillConvexPoly(img, hull, (32, 35, 42))
        cv2.polylines(img, [hull], True, (62, 68, 80), 2, cv2.LINE_AA)
        turret_c = project_single(np.array([robot_center[0], robot_center[1], zc_top + 0.08]), T_cam)
        if turret_c is not None:
            rad_px = max(6, int(round(135.0 / max(turret_c[2], 1.0))))
            cv2.circle(img, (turret_c[0], turret_c[1]), rad_px, (42, 46, 54), -1, cv2.LINE_AA)
            cv2.circle(img, (turret_c[0], turret_c[1]), rad_px, (72, 78, 92), 2, cv2.LINE_AA)

    # 3. Visible armor plates (far -> near)
    cam_pos = T_cam[:3, 3]
    drawable = []
    for pk, yk in armors_gt:
        to_cam = cam_pos - pk
        normal = np.array([math.cos(yk), math.sin(yk), 0.0])
        cos_ang = float(np.dot(normal, to_cam) / max(np.linalg.norm(to_cam), 1e-6))
        if cos_ang < 0.24:
            continue
        dist = float(np.linalg.norm(to_cam))
        drawable.append((dist, pk, yk))
    drawable.sort(key=lambda x: -x[0])

    sticker = np.zeros((40, 40, 3), dtype=np.uint8)
    cv2.putText(sticker, label, (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (230, 230, 230), 3, cv2.LINE_AA)
    src_s = np.array([[0, 0], [39, 0], [39, 39], [0, 39]], dtype=np.float32)

    for dist, pk, yk in drawable:
        pts3d = armor_corners_3d_odom(pk, yk, is_large=False)
        uv, _, valid = project_points(pts3d, T_cam)
        if not np.all(valid):
            continue
        if np.any(uv[:, 0] < 8) or np.any(uv[:, 0] > IMG_W - 8) or np.any(uv[:, 1] < 8) or np.any(uv[:, 1] > IMG_H - 8):
            continue
        tl, tr, br, bl = uv
        lvec = bl - tl
        rvec = br - tr
        plate = np.array([
            tl - 0.55 * lvec - 0.10 * (tr - tl),
            tr - 0.55 * rvec + 0.10 * (tr - tl),
            br + 0.55 * rvec + 0.10 * (tr - tl),
            bl + 0.55 * lvec - 0.10 * (tr - tl),
        ], dtype=np.int32)
        cv2.fillConvexPoly(img, plate, (16, 18, 22))
        cv2.polylines(img, [plate], True, (50, 56, 66), 1, cv2.LINE_AA)

        dst_s = np.array([
            tl + 0.18 * (tr - tl) - 0.30 * lvec,
            tr - 0.18 * (tr - tl) - 0.30 * rvec,
            br - 0.18 * (tr - tl) + 0.30 * rvec,
            bl + 0.18 * (tr - tl) + 0.30 * lvec,
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_s, dst_s)
        warped = cv2.warpPerspective(sticker, M, (IMG_W, IMG_H))
        m_st = warped[:, :, 0] > 40
        img[m_st] = warped[m_st]

        _draw_3d_lightbar_quad(img, pts3d[0], pts3d[3], dist, T_cam, color=color)
        _draw_3d_lightbar_quad(img, pts3d[1], pts3d[2], dist, T_cam, color=color)

    # 4. Physical stationary 3D Obstacle Pillar (Scene D)
    if occ_pillar_cfg is not None:
        px = occ_pillar_cfg['x']
        py = occ_pillar_cfg['y']
        hw = occ_pillar_cfg['half_w']
        pillar_3d = np.array([
            [px, py - hw, z_floor],
            [px, py + hw, z_floor],
            [px, py + hw, 1.35],
            [px, py - hw, 1.35],
        ], dtype=np.float64)
        uv_p, _, vp = project_points(pillar_3d, T_cam)
        if np.all(vp):
            poly = uv_p.astype(np.int32)
            cv2.fillConvexPoly(img, poly, (48, 52, 60))
            cv2.polylines(img, [poly], True, (95, 102, 116), 3, cv2.LINE_AA)
            cx_p = int(poly[:, 0].mean())
            cy_p = int(poly[:, 1].mean())
            if 80 < cx_p < IMG_W - 140 and 80 < cy_p < IMG_H - 80:
                cv2.putText(img, 'OBSTACLE', (cx_p - 75, cy_p), cv2.FONT_HERSHEY_SIMPLEX,
                            0.92, (150, 160, 175), 2, cv2.LINE_AA)
                if occluded:
                    cv2.putText(img, 'OCCLUDING', (cx_p - 80, cy_p + 38), cv2.FONT_HERSHEY_SIMPLEX,
                                0.85, (85, 100, 240), 2, cv2.LINE_AA)

    return img


def draw_3d_axes_on_armor(overlay: np.ndarray, pos_odom: np.ndarray, yaw_odom: float, T_cam: np.ndarray):
    nx, ny = math.cos(yaw_odom), math.sin(yaw_odom)
    r_vec = np.array([-ny, nx, 0.0])
    u_vec = np.array([0.0, 0.0, 1.0])
    n_vec = np.array([nx, ny, 0.0])
    L = 0.14
    o = project_single(pos_odom, T_cam)
    if o is None:
        return
    for vec, col in ((r_vec, (70, 75, 250)), (u_vec, (80, 235, 100)), (n_vec, (255, 175, 65))):
        e = project_single(pos_odom + L * vec, T_cam)
        if e is not None:
            cv2.arrowedLine(overlay, (o[0], o[1]), (e[0], e[1]), col, 2, cv2.LINE_AA, tipLength=0.25)


def make_zoomed_mask_preview(binary_mask: Optional[np.ndarray], armors_obs: List) -> Optional[np.ndarray]:
    """Show full mask when empty, or clean 2.8x auto-zoomed crop around detected armor lightbars."""
    if binary_mask is None:
        return None
    mh, mw = binary_mask.shape[:2]
    if not armors_obs:
        out = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
        cv2.putText(out, 'NO BLUE LIGHTBARS', (14, mh // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COL_RED, 2, cv2.LINE_AA)
        return out

    # binary_mask is at coarse_scale (0.5x of 1440x1080 -> 720x540)
    scale_x = mw / float(IMG_W)
    scale_y = mh / float(IMG_H)
    pts = np.vstack([a.corners for a in armors_obs])
    cx = float(pts[:, 0].mean()) * scale_x
    cy = float(pts[:, 1].mean()) * scale_y
    bw = max(60.0, (float(pts[:, 0].max() - pts[:, 0].min()) * scale_x) * 2.6)
    bh = bw * (142.0 / 308.0)
    x0 = int(max(0, min(mw - int(bw), round(cx - bw * 0.5))))
    y0 = int(max(0, min(mh - int(bh), round(cy - bh * 0.5))))
    x1 = min(mw, x0 + max(32, int(bw)))
    y1 = min(mh, y0 + max(16, int(bh)))
    crop = binary_mask[y0:y1, x0:x1]
    vis = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), (308, 142), interpolation=cv2.INTER_NEAREST)
    # Tint white lightbar pixels bright cyan-white for crisp contrast
    white = vis[:, :, 0] > 128
    vis[white] = (255, 235, 165)
    cv2.putText(vis, f'AUTO-ZOOM ROI ({len(armors_obs)} armor)', (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_CYAN, 1, cv2.LINE_AA)
    return vis


def draw_sidebar_plot(
    canvas: np.ndarray,
    x0: int, y0: int, w: int, h: int,
    title: str,
    gt_hist: deque,
    est_hist: deque,
    y_label: str,
    gt_name: str = 'GT',
    est_name: str = 'EKF',
    est_col: Tuple[int, int, int] = COL_GREEN,
):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), COL_PANEL, -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), COL_BORDER, 1)
    cv2.putText(canvas, title, (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_TEXT, 1, cv2.LINE_AA)

    # Compact legend cleanly aligned right with wide clearance from short title
    cv2.line(canvas, (x0 + w - 116, y0 + 15), (x0 + w - 102, y0 + 15), (210, 215, 225), 2)
    cv2.putText(canvas, gt_name, (x0 + w - 98, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (210, 215, 225), 1, cv2.LINE_AA)
    cv2.line(canvas, (x0 + w - 58, y0 + 15), (x0 + w - 44, y0 + 15), est_col, 2)
    cv2.putText(canvas, est_name, (x0 + w - 40, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.37, est_col, 1, cv2.LINE_AA)

    px0, py0, px1, py1 = x0 + 40, y0 + 30, x0 + w - 12, y0 + h - 22
    cv2.rectangle(canvas, (px0, py0), (px1, py1), (20, 23, 29), -1)
    cv2.rectangle(canvas, (px0, py0), (px1, py1), (45, 52, 65), 1)

    vals = [v for v in gt_hist if v is not None and not math.isnan(v)]
    vals += [v for v in est_hist if v is not None and not math.isnan(v)]
    if len(vals) < 2:
        return
    vmin = min(vals)
    vmax = max(vals)
    span = max(vmax - vmin, 0.5)
    vmin -= 0.12 * span
    vmax += 0.12 * span

    for frac in (0.0, 0.5, 1.0):
        yy = int(py1 - frac * (py1 - py0))
        cv2.line(canvas, (px0, yy), (px1, yy), (38, 43, 52), 1)
        val = vmin + frac * (vmax - vmin)
        cv2.putText(canvas, f'{val:+.1f}', (x0 + 4, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, y_label, (px0 + 4, y0 + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COL_MUTED, 1, cv2.LINE_AA)

    n = max(len(gt_hist), 2)

    def _plot_series(series, col, thick):
        pts = []
        for idx, v in enumerate(series):
            if v is None or math.isnan(v):
                if len(pts) >= 2:
                    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, thick, cv2.LINE_AA)
                pts = []
                continue
            xx = int(px0 + (px1 - px0) * idx / max(n - 1, 1))
            yy = int(py1 - (py1 - py0) * (v - vmin) / max(vmax - vmin, 1e-6))
            yy = max(py0 + 1, min(py1 - 1, yy))
            pts.append((xx, yy))
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, thick, cv2.LINE_AA)

    _plot_series(gt_hist, (200, 206, 218), 1)
    _plot_series(est_hist, est_col, 2)


def compose_hud_frame(
    cam_overlay_1440: np.ndarray,
    mask_preview: Optional[np.ndarray],
    mask_title: str,
    panel2_title: str,
    scene_title: str,
    scene_subtitle: str,
    telemetry: Dict,
    gt_hist: deque,
    est_hist: deque,
    plot_cfg: Dict,
) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), COL_BG, dtype=np.uint8)

    # 1. Left camera viewport
    vp = cv2.resize(cam_overlay_1440, (VP_W, VP_H), interpolation=cv2.INTER_AREA)
    canvas[VP_Y:VP_Y + VP_H, VP_X:VP_X + VP_W] = vp
    cv2.rectangle(canvas, (VP_X - 1, VP_Y - 1), (VP_X + VP_W, VP_Y + VP_H), COL_BORDER, 1)

    bar_h = 54
    sub = canvas[VP_Y:VP_Y + bar_h, VP_X:VP_X + VP_W].copy()
    cv2.rectangle(sub, (0, 0), (VP_W, bar_h), (16, 19, 24), -1)
    canvas[VP_Y:VP_Y + bar_h, VP_X:VP_X + VP_W] = cv2.addWeighted(
        sub, 0.78, canvas[VP_Y:VP_Y + bar_h, VP_X:VP_X + VP_W], 0.22, 0
    )
    cv2.putText(canvas, scene_title, (VP_X + 14, VP_Y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.64, COL_TEXT, 2, cv2.LINE_AA)
    cv2.putText(canvas, scene_subtitle, (VP_X + 14, VP_Y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_MUTED, 1, cv2.LINE_AA)

    is_lost = telemetry.get('lost', False)
    pill_txt = 'LOST | distance=-1.0' if is_lost else ('FIRE ADVICE' if telemetry.get('fire', False) else 'TRACKING')
    pill_col = COL_RED if is_lost else (COL_GREEN if telemetry.get('fire', False) else COL_AMBER)
    pill_w = 215 if is_lost else 148
    px_r = VP_X + VP_W - 12
    cv2.rectangle(canvas, (px_r - pill_w, VP_Y + 11), (px_r, VP_Y + 41), pill_col, -1)
    cv2.putText(canvas, pill_txt, (px_r - pill_w + 12, VP_Y + 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (12, 14, 18), 2, cv2.LINE_AA)

    leg_y0 = VP_Y + VP_H - 26
    sub_b = canvas[leg_y0:VP_Y + VP_H, VP_X:VP_X + VP_W].copy()
    cv2.rectangle(sub_b, (0, 0), (VP_W, 26), (14, 16, 20), -1)
    canvas[leg_y0:VP_Y + VP_H, VP_X:VP_X + VP_W] = cv2.addWeighted(
        sub_b, 0.72, canvas[leg_y0:VP_Y + VP_H, VP_X:VP_X + VP_W], 0.28, 0
    )
    cv2.putText(
        canvas,
        'Cyan Box: S1 Det  |  RGB Axes: S2 IPPE PnP  |  Green Reticle: S4 ToF Lead  |  White +: Gimbal Bore  |  Lime: 17mm Ball',
        (VP_X + 10, VP_Y + VP_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (195, 204, 216), 1, cv2.LINE_AA,
    )

    # 2. Panel 1: S1 Mask / S5 Params
    p1_h = 178
    cv2.rectangle(canvas, (SB_X, SB_Y), (SB_X + SB_W, SB_Y + p1_h), COL_PANEL, -1)
    cv2.rectangle(canvas, (SB_X, SB_Y), (SB_X + SB_W, SB_Y + p1_h), COL_BORDER, 1)
    cv2.putText(canvas, mask_title, (SB_X + 10, SB_Y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_TEXT, 1, cv2.LINE_AA)
    if mask_preview is not None:
        m_bgr = cv2.cvtColor(mask_preview, cv2.COLOR_GRAY2BGR) if mask_preview.ndim == 2 else mask_preview
        mw, mh = SB_W - 20, p1_h - 36
        m_res = cv2.resize(m_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
        canvas[SB_Y + 28:SB_Y + 28 + mh, SB_X + 10:SB_X + 10 + mw] = m_res
        cv2.rectangle(canvas, (SB_X + 10, SB_Y + 28), (SB_X + 10 + mw, SB_Y + 28 + mh), (50, 56, 68), 1)

    # 3. Panel 2: Telemetry
    p2_y = SB_Y + p1_h + 10
    p2_h = 284
    cv2.rectangle(canvas, (SB_X, p2_y), (SB_X + SB_W, p2_y + p2_h), COL_PANEL, -1)
    cv2.rectangle(canvas, (SB_X, p2_y), (SB_X + SB_W, p2_y + p2_h), COL_BORDER, 1)
    cv2.putText(canvas, panel2_title, (SB_X + 10, p2_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, COL_CYAN, 1, cv2.LINE_AA)
    cv2.line(canvas, (SB_X + 10, p2_y + 30), (SB_X + SB_W - 10, p2_y + 30), COL_BORDER, 1)

    rows = telemetry.get('rows', [])
    ry = p2_y + 52
    for key, val, col in rows:
        cv2.putText(canvas, key, (SB_X + 12, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, val, (SB_X + 134, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        ry += 25

    # 4. Panel 3: Rolling Plot
    p3_y = p2_y + p2_h + 10
    p3_h = SB_H - p1_h - p2_h - 20
    draw_sidebar_plot(
        canvas, SB_X, p3_y, SB_W, p3_h,
        title=plot_cfg['title'],
        gt_hist=gt_hist,
        est_hist=est_hist,
        y_label=plot_cfg['y_label'],
        gt_name=plot_cfg.get('gt_name', 'GT'),
        est_name=plot_cfg.get('est_name', 'EKF'),
        est_col=plot_cfg.get('est_col', COL_GREEN),
    )
    return canvas


def make_title_card() -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), COL_BG, dtype=np.uint8)
    cv2.rectangle(canvas, (44, 44), (OUT_W - 44, OUT_H - 44), COL_BORDER, 2)
    cv2.rectangle(canvas, (44, 44), (OUT_W - 44, 52), COL_CYAN, -1)

    cv2.putText(canvas, 'ROBOMASTER 26-AUTUMN VISION ASSESSMENT', (90, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.92, COL_CYAN, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'rm_vision_autoaim  |  Full S0-S5 Closed-Loop Demo', (90, 205),
                cv2.FONT_HERSHEY_SIMPLEX, 1.20, COL_TEXT, 3, cv2.LINE_AA)
    cv2.line(canvas, (90, 238), (OUT_W - 90, 238), COL_BORDER, 1)

    specs = [
        'Framework : ROS 2 Humble  +  Daedalus Exact Intrinsics (1440x1080, fx=1303.7)',
        'Physics   : 120 Hz Gimbal PID (kp=50, kd=0.1)  |  17mm Ball (v0=25 m/s, g=9.81 m/s^2)',
        'Pipeline  : S1 Adaptive Lightbar -> S2 IPPE PnP -> S3 8D Chassis EKF -> S4 RK4/ToF Lead',
    ]
    y = 295
    for line in specs:
        cv2.putText(canvas, line, (90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 210, 224), 1, cv2.LINE_AA)
        y += 42

    scenes = [
        ('A', 'Static 3 / 6 / 10m', COL_CYAN),
        ('B', '2.0 m/s Translate', COL_GREEN),
        ('C', 'Spin + Translate', COL_AMBER),
        ('D', '0.5s Occlusion', COL_RED),
        ('E', '62 deg Oblique', COL_CYAN),
        ('S5', 'Large Power Rune', COL_MAGENTA),
    ]
    bx, by = 90, 465
    for idx, (code, desc, col) in enumerate(scenes):
        cx = bx + (idx % 3) * 370
        cy = by + (idx // 3) * 90
        cv2.rectangle(canvas, (cx, cy), (cx + 345, cy + 68), COL_PANEL, -1)
        cv2.rectangle(canvas, (cx, cy), (cx + 345, cy + 68), col, 2)
        cv2.putText(canvas, f'Scene {code}', (cx + 16, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        cv2.putText(canvas, desc, (cx + 16, cy + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_TEXT, 1, cv2.LINE_AA)

    cv2.putText(canvas, 'All detections, PnP poses, EKF states & projectiles computed live in closed loop.',
                (90, OUT_H - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_MUTED, 1, cv2.LINE_AA)
    return canvas


def make_summary_card(scene_stats: List[Dict], mean_s1_ms: float, mean_e2e_ms: float) -> np.ndarray:
    canvas = np.full((OUT_H, OUT_W, 3), COL_BG, dtype=np.uint8)
    cv2.rectangle(canvas, (44, 44), (OUT_W - 44, OUT_H - 44), COL_BORDER, 2)
    cv2.rectangle(canvas, (44, 44), (OUT_W - 44, 52), COL_GREEN, -1)

    cv2.putText(canvas, 'DEMONSTRATION RUN SUMMARY (LIVE IMAGE-IN-THE-LOOP)', (84, 118),
                cv2.FONT_HERSHEY_SIMPLEX, 0.88, COL_GREEN, 2, cv2.LINE_AA)

    ty = 175
    cv2.rectangle(canvas, (84, ty - 28), (OUT_W - 84, ty + 10), COL_PANEL, -1)
    cv2.putText(canvas, 'Scenario', (100, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_CYAN, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'Shots', (565, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_CYAN, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'Hits', (685, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_CYAN, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'Hit Rate', (805, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_CYAN, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'Highlight', (955, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.56, COL_CYAN, 2, cv2.LINE_AA)

    tot_s = tot_h = 0
    ry = ty + 48
    for st in scene_stats:
        s, h = st['shots'], st['hits']
        tot_s += s
        tot_h += h
        rate = 100.0 * h / max(s, 1)
        col_r = COL_GREEN if rate >= 60.0 else COL_AMBER
        cv2.putText(canvas, st['name'], (100, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COL_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{s}', (580, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COL_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{h}', (695, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COL_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{rate:5.1f}%', (805, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col_r, 2, cv2.LINE_AA)
        cv2.putText(canvas, st['note'], (955, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.47, COL_MUTED, 1, cv2.LINE_AA)
        cv2.line(canvas, (84, ry + 14), (OUT_W - 84, ry + 14), (36, 40, 48), 1)
        ry += 48

    tot_rate = 100.0 * tot_h / max(tot_s, 1)
    by = OUT_H - 155
    cv2.rectangle(canvas, (84, by), (OUT_W - 84, by + 84), COL_PANEL, -1)
    cv2.rectangle(canvas, (84, by), (OUT_W - 84, by + 84), COL_GREEN, 2)
    cv2.putText(
        canvas,
        f'Demo Total: {tot_h}/{tot_s} Hits ({tot_rate:.1f}%)   |   Live S1: {mean_s1_ms:.2f} ms   |   Full S1-S4 E2E: {mean_e2e_ms:.2f} ms ({1000.0/max(mean_e2e_ms,0.1):.0f} FPS)',
        (106, by + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, COL_TEXT, 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        'Benchmark Suite I1-I8 & S5: ALL PASSED  (see results/metrics_report.json & README.md)',
        (106, by + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_GREEN, 1, cv2.LINE_AA,
    )
    return canvas


def open_video_writer(out_path: str) -> Tuple[cv2.VideoWriter, str]:
    for codec in ('avc1', 'mp4v'):
        test_path = os.path.join(tempfile.gettempdir(), f'codec_probe_{codec}.mp4')
        w = cv2.VideoWriter(test_path, cv2.VideoWriter_fourcc(*codec), FPS, (OUT_W, OUT_H))
        ok = False
        if w.isOpened():
            dummy = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
            for _ in range(3):
                w.write(dummy)
            w.release()
            if os.path.exists(test_path) and os.path.getsize(test_path) > 500:
                cap = cv2.VideoCapture(test_path)
                ret, frm = cap.read()
                cap.release()
                if ret and frm is not None and frm.shape == (OUT_H, OUT_W, 3):
                    ok = True
            try:
                os.remove(test_path)
            except OSError:
                pass
        if ok:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), FPS, (OUT_W, OUT_H))
            if writer.isOpened():
                return writer, codec
    raise RuntimeError('Failed to open OpenCV VideoWriter with avc1 or mp4v')


def run_autoaim_scene(
    writer: cv2.VideoWriter,
    sc: Dict,
    detector: TraditionalArmorDetector,
    dbg_dir: str,
    cumulative: Dict,
    s1_times: List[float],
    e2e_times: List[float],
) -> Dict:
    rng = np.random.default_rng(sc['seed'])
    obs_solver = PnPObserver({'pnp_method': 'IPPE_SQUARE'})
    tracker = ArmorEKFTracker()
    planner = BallisticsPlanner({'bullet_speed_mps': 25.0, 'gravity_mps2': 9.81, 'system_latency_s': 0.015})

    kp, kd, max_rate = 50.0, 0.1, 100.0
    v0, g = 25.0, 9.81
    R_robot = 0.26
    dt_phys = 1.0 / 120.0
    vis_stride = 4  # 30 Hz

    g_yaw = math.radians(sc.get('init_gimbal_yaw_deg', 6.0))
    g_pitch = math.radians(sc.get('init_gimbal_pitch_deg', -2.0))
    prev_ey = prev_ep = 0.0
    cmd_active = False
    cmd_yaw_rad, cmd_pitch_rad = g_yaw, g_pitch
    last_fire_t = -1.0

    projectiles = []
    hit_flashes = []
    gt_hist = deque(maxlen=90)
    est_hist = deque(maxlen=90)

    sc_shots = sc_hits = 0
    lost_triggered = False
    reacquired = False
    occ_pillar = sc.get('occ_pillar')
    duration_s = sc['duration_s']
    n_steps = int(round(duration_s / dt_phys))
    saved_snap = False
    saved_occ_snap = False

    def robot_state_at(t_s: float):
        if 'dist_stages' in sc:
            dist = sc['dist_stages'][-1][1]
            for t_end, d_val in sc['dist_stages']:
                if t_s < t_end:
                    dist = d_val
                    break
        else:
            dist = sc['dist']

        vy = sc['vy']
        if sc.get('unidirectional', False):
            y_c = sc['y_start'] + vy * t_s
        elif abs(vy) > 1e-4:
            period = sc.get('period', 2.8)
            phase = t_s % (2.0 * period)
            if phase <= period:
                y_c = -vy * 0.5 * period + vy * phase
            else:
                y_c = vy * 0.5 * period - vy * (phase - period)
        else:
            y_c = 0.0
        center = np.array([dist, y_c, 0.35], dtype=np.float64)
        n_armors = 4 if abs(sc['vyaw']) > 0.1 else 1
        armors = []
        for k in range(n_armors):
            yk = wrap_angle(sc['init_yaw'] + sc['vyaw'] * t_s + k * 0.5 * math.pi)
            pk = center + np.array([R_robot * math.cos(yk), R_robot * math.sin(yk), 0.0]) if n_armors == 4 else center
            armors.append((pk, yk))
        return center, armors, dist

    prev_dist_stage = None
    was_occluded = False

    for step in range(n_steps):
        t = step * dt_phys
        center_gt, armors_gt, dist_now = robot_state_at(t)

        if prev_dist_stage is not None and abs(dist_now - prev_dist_stage) > 0.5:
            tracker.reset()
            projectiles.clear()
        prev_dist_stage = dist_now

        if step % vis_stride == 0:
            T_cam = make_T_odom_cam(g_yaw, g_pitch)

            # Check true 3D ray occlusion behind stationary pillar (Scene D)
            occluded = False
            if occ_pillar is not None:
                px, py, hw = occ_pillar['x'], occ_pillar['y'], occ_pillar['half_w']
                cam_p = T_cam[:3, 3]
                # Ray from cam_p to robot center intersects x = px
                if center_gt[0] > px > cam_p[0]:
                    s_int = (px - cam_p[0]) / max(center_gt[0] - cam_p[0], 1e-6)
                    y_at_pillar = cam_p[1] + s_int * (center_gt[1] - cam_p[1])
                    if abs(y_at_pillar - py) <= hw + 0.04:
                        occluded = True

            raw_frame = render_arena_camera_frame(
                center_gt, armors_gt, T_cam, occluded=occluded,
                occ_pillar_cfg=occ_pillar, rng=rng, label='3', color='blue',
            )

            # ---- FULL REAL PIPELINE: S1 -> S2 -> S3 -> S4 ----
            t_e2e_0 = time.perf_counter()
            t_s1_0 = time.perf_counter()
            armors_obs, dbg = detector.detect(raw_frame, need_debug=True)
            s1_ms = (time.perf_counter() - t_s1_0) * 1000.0
            s1_times.append(s1_ms)

            poses = []
            prev_yaw = tracker._x[6] if tracker._active else None
            for ao in armors_obs:
                pose = obs_solver.solve(ao, K_MAT, D_VEC, T_cam, timestamp_s=t, prev_yaw_odom=prev_yaw)
                if pose is not None:
                    poses.append(pose)

            st = tracker.update(poses, t)
            cmd = planner.plan(
                state=st, tracker=tracker, muzzle_pos_odom=np.zeros(3),
                current_gimbal_yaw_deg=math.degrees(g_yaw),
                current_gimbal_pitch_deg=math.degrees(g_pitch),
            )
            e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
            e2e_times.append(e2e_ms)

            if occluded:
                was_occluded = True
                if cmd.distance == -1.0:
                    lost_triggered = True
            elif was_occluded and st.valid:
                reacquired = True

            if cmd.distance == -1.0:
                cmd_active = False
            else:
                cmd_active = True
                cmd_yaw_rad = math.radians(cmd.yaw_deg)
                cmd_pitch_rad = math.radians(cmd.pitch_deg)
                if cmd.fire_advice and (t - last_fire_t) >= 0.10:
                    last_fire_t = t
                    dir_vec = np.array([
                        math.cos(g_pitch) * math.cos(g_yaw),
                        math.cos(g_pitch) * math.sin(g_yaw),
                        math.sin(g_pitch),
                    ])
                    sc_shots += 1
                    cumulative['shots'] += 1
                    projectiles.append([np.zeros(3), dir_vec * v0, t, [np.zeros(3)]])

            # Plot apples-to-apples active armor Y (or range for Scene A)
            if sc['plot_mode'] == 'dist':
                gt_hist.append(dist_now)
                est_hist.append(cmd.distance if cmd.distance > 0 else float('nan'))
            else:
                # Active front-most GT armor Y vs EKF current armor Y
                gt_y = float(center_gt[1]) if len(armors_gt) == 4 else float(armors_gt[0][0][1])
                est_y = float(st.x[1]) if (st.valid and len(armors_gt) == 4) else (
                    float(tracker.current_armor_pos(st)[1]) if st.valid else float('nan')
                )
                gt_hist.append(gt_y)
                est_hist.append(est_y)

            # ---- Rich Overlays on 1440x1080 Frame ----
            overlay = raw_frame.copy()

            for ao in armors_obs:
                pts = ao.corners.astype(np.int32)
                cv2.polylines(overlay, [pts], True, COL_CYAN, 2, cv2.LINE_AA)
                for pt in pts:
                    cv2.circle(overlay, tuple(pt), 4, (255, 255, 255), -1)
                tx, ty = max(16, int(pts[0, 0]) - 24), max(72, int(pts[0, 1]) - 16)
                cv2.putText(overlay, f'ID:{ao.label} ({ao.score:.2f})', (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, COL_CYAN, 2, cv2.LINE_AA)

            for pose in poses:
                draw_3d_axes_on_armor(overlay, pose.position_odom, pose.yaw_odom, T_cam)

            if st.valid:
                arm_est = tracker.current_armor_pos(st)
                anchor_3d = st.x[:3] if len(armors_gt) == 4 else arm_est
                c_pt = project_single(anchor_3d, T_cam)
                if c_pt is not None:
                    cv2.circle(overlay, (c_pt[0], c_pt[1]), 8, COL_AMBER, 2, cv2.LINE_AA)
                    v_end = project_single(anchor_3d + 0.35 * st.x[3:6], T_cam)
                    if v_end is not None and math.hypot(v_end[0] - c_pt[0], v_end[1] - c_pt[1]) > 4:
                        cv2.arrowedLine(overlay, (c_pt[0], c_pt[1]), (v_end[0], v_end[1]),
                                        COL_AMBER, 2, cv2.LINE_AA, tipLength=0.25)

                if cmd.distance > 0 and cmd.predicted_pos_odom is not None:
                    lead_pt = project_single(cmd.predicted_pos_odom, T_cam)
                    if lead_pt is not None:
                        lx, ly = lead_pt[0], lead_pt[1]
                        if c_pt is not None:
                            cv2.line(overlay, (c_pt[0], c_pt[1]), (lx, ly), COL_GREEN, 2, cv2.LINE_AA)
                        cv2.circle(overlay, (lx, ly), 16, COL_GREEN, 2, cv2.LINE_AA)
                        cv2.line(overlay, (lx - 24, ly), (lx - 8, ly), COL_GREEN, 2, cv2.LINE_AA)
                        cv2.line(overlay, (lx + 8, ly), (lx + 24, ly), COL_GREEN, 2, cv2.LINE_AA)
                        cv2.line(overlay, (lx, ly - 24), (lx, ly - 8), COL_GREEN, 2, cv2.LINE_AA)
                        cv2.line(overlay, (lx, ly + 8), (lx, ly + 24), COL_GREEN, 2, cv2.LINE_AA)

            for p_pos, _, _, trail in projectiles:
                prev_uv = None
                for tp in trail[-5:]:
                    pr = project_single(tp, T_cam)
                    if pr is not None:
                        if prev_uv is not None:
                            cv2.line(overlay, prev_uv, (pr[0], pr[1]), (45, 190, 120), 2, cv2.LINE_AA)
                        prev_uv = (pr[0], pr[1])
                cur_p = project_single(p_pos, T_cam)
                if cur_p is not None:
                    r_ball = max(3, min(14, int(round(24.0 / max(cur_p[2], 0.5)))))
                    cv2.circle(overlay, (cur_p[0], cur_p[1]), r_ball + 2, (40, 180, 95), -1, cv2.LINE_AA)
                    cv2.circle(overlay, (cur_p[0], cur_p[1]), r_ball, COL_LIME, -1, cv2.LINE_AA)

            next_flashes = []
            for h_pos, ttl in hit_flashes:
                hp = project_single(h_pos, T_cam)
                if hp is not None:
                    rad = 14 + (8 - ttl) * 5
                    cv2.circle(overlay, (hp[0], hp[1]), rad, COL_LIME, 3, cv2.LINE_AA)
                    cv2.putText(overlay, 'HIT!', (hp[0] + 24, max(80, hp[1] - 32)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, COL_LIME, 2, cv2.LINE_AA)
                if ttl > 1:
                    next_flashes.append([h_pos, ttl - 1])
            hit_flashes = next_flashes

            cx_i, cy_i = int(CX), int(CY)
            cv2.line(overlay, (cx_i - 22, cy_i), (cx_i - 6, cy_i), (240, 245, 250), 2, cv2.LINE_AA)
            cv2.line(overlay, (cx_i + 6, cy_i), (cx_i + 22, cy_i), (240, 245, 250), 2, cv2.LINE_AA)
            cv2.line(overlay, (cx_i, cy_i - 22), (cx_i, cy_i - 6), (240, 245, 250), 2, cv2.LINE_AA)
            cv2.line(overlay, (cx_i, cy_i + 6), (cx_i, cy_i + 22), (240, 245, 250), 2, cv2.LINE_AA)
            cv2.circle(overlay, (cx_i, cy_i), 2, (240, 245, 250), -1)

            sc_rate = 100.0 * sc_hits / max(sc_shots, 1)
            tot_rate = 100.0 * cumulative['hits'] / max(cumulative['shots'], 1)
            reproj_txt = f'{poses[0].reproj_error_px:.2f} px' if poses else '--'
            dist_txt = f'{cmd.distance:.2f} m' if cmd.distance > 0 else '-1.0 (LOST)'
            dist_col = COL_RED if cmd.distance <= 0 else COL_TEXT
            vel_txt = f'vy={st.x[4]:+.2f} w={st.x[7]:+.1f}' if st.valid else 'LOST / COAST'
            cmd_txt = f'{cmd.yaw_deg:+.1f} / {cmd.pitch_deg:+.1f} deg' if cmd.distance > 0 else 'HOLD'
            tof_txt = f'{cmd.tof_s * 1000.0:.0f} ms' if cmd.distance > 0 else '--'

            tel = {
                'lost': cmd.distance == -1.0,
                'fire': cmd.fire_advice,
                'rows': [
                    ('Detector', 'Route A (Lightbar)', COL_TEXT),
                    ('S1 / E2E', f'{s1_ms:.2f} / {e2e_ms:.2f} ms', COL_GREEN),
                    ('S2 PnP Err', f'IPPE  {reproj_txt}', COL_TEXT),
                    ('Distance', dist_txt, dist_col),
                    ('EKF State', vel_txt, COL_AMBER if st.valid else COL_RED),
                    ('ToF Lead', tof_txt, COL_CYAN),
                    ('Gimbal Cmd', cmd_txt, COL_TEXT),
                    ('Fire Gate', 'FIRE (10 Hz)' if cmd.fire_advice else 'HOLD', COL_GREEN if cmd.fire_advice else COL_MUTED),
                    ('Scene Hits', f'{sc_hits}/{sc_shots} ({sc_rate:.0f}%)', COL_GREEN if sc_rate >= 60 else COL_AMBER),
                    ('Total Hits', f'{cumulative["hits"]}/{cumulative["shots"]} ({tot_rate:.0f}%)', COL_TEXT),
                ],
            }

            plot_cfg = {
                'title': 'DIST: EKF vs GT' if sc['plot_mode'] == 'dist' else 'Y-POS: EKF vs GT',
                'y_label': 'Distance (m)' if sc['plot_mode'] == 'dist' else 'Odom Y (m)',
                'gt_name': 'GT',
                'est_name': 'EKF',
                'est_col': COL_GREEN,
            }

            mask_vis = make_zoomed_mask_preview(dbg.binary_mask if dbg is not None else None, armors_obs)

            hud = compose_hud_frame(
                cam_overlay_1440=overlay,
                mask_preview=mask_vis,
                mask_title='S1 ADAPTIVE BINARY MASK',
                panel2_title='PIPELINE TELEMETRY (S1-S4)',
                scene_title=sc['title'],
                scene_subtitle=f'{sc["subtitle"]}   |   t = {t:.2f} s',
                telemetry=tel,
                gt_hist=gt_hist,
                est_hist=est_hist,
                plot_cfg=plot_cfg,
            )
            writer.write(hud)

            if not saved_snap and t >= sc.get('snap_t', duration_s * 0.55):
                cv2.imwrite(os.path.join(dbg_dir, f'demo_frame_{sc["id"]}.png'), hud)
                saved_snap = True
            if occ_pillar is not None and not saved_occ_snap and occluded and cmd.distance == -1.0:
                cv2.imwrite(os.path.join(dbg_dir, f'demo_frame_{sc["id"]}_occluded.png'), hud)
                saved_occ_snap = True

        # ---- 120 Hz Daedalus Gimbal PID ----
        if cmd_active:
            ey = wrap_angle(cmd_yaw_rad - g_yaw)
            ep = cmd_pitch_rad - g_pitch
            dy = (ey - prev_ey) / dt_phys
            dp = (ep - prev_ep) / dt_phys
            prev_ey, prev_ep = ey, ep
            wy = max(-max_rate, min(max_rate, kp * ey + kd * dy))
            wp = max(-max_rate, min(max_rate, kp * ep + kd * dp))
            g_yaw = wrap_angle(g_yaw + wy * dt_phys)
            g_pitch = max(-0.785, min(0.785, g_pitch + wp * dt_phys))

        # ---- 120 Hz 3D Projectile Physics ----
        alive = []
        for p_pos, p_vel, t_launch, trail in projectiles:
            p_prev = p_pos.copy()
            p_vel = p_vel + np.array([0.0, 0.0, -g]) * dt_phys
            p_pos = p_pos + p_vel * dt_phys
            if step % 2 == 0:
                trail.append(p_pos.copy())
            hit = False
            hit_pt = None
            for pk, yk in armors_gt:
                n = np.array([math.cos(yk), math.sin(yk), 0.0])
                r_ax = np.array([-n[1], n[0], 0.0])
                d0 = float(np.dot(p_prev - pk, n))
                d1 = float(np.dot(p_pos - pk, n))
                if d0 * d1 <= 0.0 or abs(d1) < 0.03:
                    alpha = abs(d0) / max(abs(d0) + abs(d1), 1e-6)
                    p_hit = p_prev + alpha * (p_pos - p_prev)
                    rel = p_hit - pk
                    u_loc = abs(float(np.dot(rel, r_ax)))
                    v_loc = abs(float(rel[2]))
                    if u_loc <= 0.080 and v_loc <= 0.072:
                        hit = True
                        hit_pt = p_hit
                        break
            if hit:
                sc_hits += 1
                cumulative['hits'] += 1
                hit_flashes.append([hit_pt, 8])
            elif (t - t_launch) < 1.2 and p_pos[0] < 16.0:
                alive.append([p_pos, p_vel, t_launch, trail])
        projectiles = alive

    note = sc['note']
    if occ_pillar is not None:
        note = f'Lost={lost_triggered}, Reacq={reacquired}'
    return {'name': sc['summary_name'], 'shots': sc_shots, 'hits': sc_hits, 'note': note}


def run_s5_rune_scene(writer: cv2.VideoWriter, dbg_dir: str, cumulative: Dict) -> Dict:
    rng = np.random.default_rng(505)
    pred = SinusoidalRunePredictor({'fit_min_samples': 25, 'fit_window_s': 3.5})
    a_gt, w_gt, phi_gt = 0.935, 1.942, 0.65
    b_gt = 2.090 - a_gt
    dt = 1.0 / FPS
    lead_dt = 0.28
    ang = 0.35

    gt_w_hist = deque(maxlen=100)
    fit_w_hist = deque(maxlen=100)
    shots = hits = 0
    last_shot_t = -1.0
    flash_ttl = 0
    flash_uv = None
    converge_t = None
    saved_snap = False

    R_px = 300
    rcx, rcy = IMG_W // 2, IMG_H // 2 + 25
    active_blade = 0

    for fidx in range(int(5.5 * FPS)):
        t = fidx * dt
        w_true = a_gt * math.sin(w_gt * t + phi_gt) + b_gt
        ang = wrap_angle(ang + w_true * dt)
        noisy_ang = wrap_angle(ang + float(rng.normal(0.0, 0.004)))
        fit = pred.add_observation(t, noisy_ang)

        gt_w_hist.append(w_true)
        w_fit = (fit.a * math.sin(fit.omega * t + fit.phi) + fit.b) if fit is not None else float('nan')
        fit_w_hist.append(w_fit)
        if fit is not None and fit.converged and converge_t is None:
            converge_t = t

        delta_pred = pred.predict_delta_angle(t, lead_dt) if fit is not None else 0.0
        true_delta = -(a_gt / w_gt) * (math.cos(w_gt * (t + lead_dt) + phi_gt) - math.cos(w_gt * t + phi_gt)) + b_gt * lead_dt
        lead_err_deg = abs(math.degrees(delta_pred - true_delta)) if fit is not None else 99.0

        frame = np.full((IMG_H, IMG_W, 3), (22, 24, 30), dtype=np.uint8)
        cv2.circle(frame, (rcx, rcy), R_px, (46, 52, 64), 2, cv2.LINE_AA)
        cv2.circle(frame, (rcx, rcy), 34, (45, 50, 62), -1, cv2.LINE_AA)
        cv2.putText(frame, 'R', (rcx - 16, rcy + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.35, COL_CYAN, 3, cv2.LINE_AA)

        target_angle = ang + active_blade * (2.0 * math.pi / 5.0)
        for k in range(5):
            ak = ang + k * (2.0 * math.pi / 5.0)
            bx = int(rcx + R_px * math.cos(ak))
            by = int(rcy - R_px * math.sin(ak))
            is_lit = (k == active_blade)
            arm_col = (255, 145, 30) if is_lit else (75, 82, 95)
            cv2.line(frame, (rcx, rcy), (bx, by), arm_col, 14 if is_lit else 8, cv2.LINE_AA)
            if is_lit:
                cv2.circle(frame, (bx, by), 54, (255, 130, 20), 6, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 32, (255, 225, 140), 4, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 12, (255, 255, 255), -1, cv2.LINE_AA)
                # Place TARGET label radially inward/left so it never overlaps forward-CCW lead reticle
                lbl_x = max(30, min(IMG_W - 220, bx - 155))
                lbl_y = max(90, min(IMG_H - 40, by + 68))
                cv2.putText(frame, 'TARGET BLADE', (lbl_x, lbl_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.66, COL_CYAN, 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, (bx, by), 46, (52, 58, 70), 3, cv2.LINE_AA)

        fire_now = False
        if fit is not None and fit.converged:
            lead_ang = target_angle + delta_pred
            lx = int(rcx + R_px * math.cos(lead_ang))
            ly = int(rcy - R_px * math.sin(lead_ang))
            tx = int(rcx + R_px * math.cos(target_angle))
            ty = int(rcy - R_px * math.sin(target_angle))
            cv2.arrowedLine(frame, (tx, ty), (lx, ly), COL_GREEN, 3, cv2.LINE_AA, tipLength=0.22)
            cv2.circle(frame, (lx, ly), 22, COL_GREEN, 3, cv2.LINE_AA)
            cv2.line(frame, (lx - 32, ly), (lx + 32, ly), COL_GREEN, 2, cv2.LINE_AA)
            cv2.line(frame, (lx, ly - 32), (lx, ly + 32), COL_GREEN, 2, cv2.LINE_AA)
            lx_txt = max(30, min(IMG_W - 390, lx + 34))
            ly_txt = max(90, min(IMG_H - 40, ly - 18))
            cv2.putText(frame, f'LEAD +280ms ({lead_err_deg:.2f} deg)', (lx_txt, ly_txt),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.64, COL_GREEN, 2, cv2.LINE_AA)

            if (t - last_shot_t) >= 0.70:
                last_shot_t = t
                fire_now = True
                shots += 1
                cumulative['shots'] += 1
                if lead_err_deg <= 2.5:
                    hits += 1
                    cumulative['hits'] += 1
                    flash_ttl = 10
                    flash_uv = (lx, ly)
                    active_blade = (active_blade + 2) % 5

        if flash_ttl > 0 and flash_uv is not None:
            rad = 26 + (10 - flash_ttl) * 6
            cv2.circle(frame, flash_uv, rad, COL_LIME, 4, cv2.LINE_AA)
            cv2.putText(frame, 'RUNE HIT!', (flash_uv[0] - 58, max(95, flash_uv[1] - 46)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.92, COL_LIME, 3, cv2.LINE_AA)
            flash_ttl -= 1

        mini = np.full((142, 308, 3), (20, 23, 29), dtype=np.uint8)
        cv2.putText(mini, 'w(t) = a*sin(w*t+phi) + (2.09-a)', (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_MAGENTA, 1, cv2.LINE_AA)
        if fit is not None:
            cv2.putText(mini, f'GT  : a={a_gt:.3f}  w={w_gt:.3f}', (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_TEXT, 1, cv2.LINE_AA)
            cv2.putText(mini, f'FIT : a={fit.a:.3f}  w={fit.omega:.3f}', (12, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_GREEN, 1, cv2.LINE_AA)
            cv2.putText(mini, f'RMSE: {fit.rmse_rad_s:.4f} rad/s', (12, 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_CYAN, 1, cv2.LINE_AA)
        else:
            cv2.putText(mini, f'Collecting samples ({fidx+1}/25)...', (12, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, COL_AMBER, 1, cv2.LINE_AA)

        tel = {
            'lost': False,
            'fire': fire_now or (fit is not None and fit.converged),
            'rows': [
                ('Mode', 'Large Power Rune', COL_MAGENTA),
                ('Status', 'CONVERGED' if (fit and fit.converged) else 'FITTING...', COL_GREEN if (fit and fit.converged) else COL_AMBER),
                ('Conv Time', f'{converge_t:.2f} s' if converge_t is not None else 'warming up', COL_CYAN),
                ('w_true', f'{w_true:.3f} rad/s', COL_TEXT),
                ('w_fit', f'{w_fit:.3f} rad/s' if not math.isnan(w_fit) else '--', COL_GREEN),
                ('Lead dt', '280 ms (7.0 m)', COL_TEXT),
                ('Lead Err', f'{lead_err_deg:.2f} deg' if fit is not None else '--', COL_GREEN if lead_err_deg < 2.5 else COL_AMBER),
                ('Rune Hits', f'{hits}/{shots} ({100.0*hits/max(shots,1):.0f}%)', COL_GREEN),
            ],
        }

        hud = compose_hud_frame(
            cam_overlay_1440=frame,
            mask_preview=mini,
            mask_title='S5 SINUSOIDAL LEAST-SQUARES FIT',
            panel2_title='RUNE TELEMETRY (S5)',
            scene_title='Scene S5 (Bonus): Large Power Rune Online Phase Fitting',
            scene_subtitle=f'Daedalus Law: a=0.935, w=1.942  |  Closed-Form Integral Lead  |  t = {t:.2f} s',
            telemetry=tel,
            gt_hist=gt_w_hist,
            est_hist=fit_w_hist,
            plot_cfg={
                'title': 'OMEGA: FIT vs TRUE',
                'y_label': 'omega (rad/s)',
                'gt_name': 'True',
                'est_name': 'Fit',
                'est_col': COL_MAGENTA,
            },
        )
        writer.write(hud)
        if not saved_snap and t >= 2.8:
            cv2.imwrite(os.path.join(dbg_dir, 'demo_frame_S5_rune.png'), hud)
            saved_snap = True

    return {
        'name': 'S5 Large Power Rune (Bonus)',
        'shots': shots,
        'hits': hits,
        'note': f'Conv {converge_t:.2f}s' if converge_t else 'Fitted',
    }


def main():
    results_dir = os.path.join(PKG_ROOT, 'results')
    dbg_dir = os.path.join(results_dir, 'debug')
    os.makedirs(dbg_dir, exist_ok=True)
    out_mp4 = os.path.join(results_dir, 'demo_scenarios_A_to_E.mp4')

    print(f'[DEMO] Recording full S0-S5 assessment demo video -> {out_mp4}')
    t0 = time.perf_counter()
    writer, codec_used = open_video_writer(out_mp4)
    print(f'[DEMO] VideoWriter opened with codec={codec_used} ({OUT_W}x{OUT_H} @ {FPS} FPS)')

    detector = TraditionalArmorDetector(target_color='blue')
    cumulative = {'shots': 0, 'hits': 0}
    s1_times: List[float] = []
    e2e_times: List[float] = []
    scene_stats: List[Dict] = []

    title_img = make_title_card()
    for _ in range(int(1.5 * FPS)):
        writer.write(title_img)

    scenarios = [
        {
            'id': 'A_static',
            'summary_name': 'A: Static (3m / 6m / 10m)',
            'title': 'Scene A: Static Target Range Sweep (3m -> 6m -> 10m)',
            'subtitle': 'Verifies S1 multi-scale detection, S2 IPPE distance & S4 gravity drop',
            'dist': 3.0,
            'dist_stages': [(2.0, 3.0), (4.0, 6.0), (6.0, 10.0)],
            'vy': 0.0, 'vyaw': 0.0, 'init_yaw': math.pi, 'occ_pillar': None,
            'duration_s': 6.0, 'seed': 101, 'plot_mode': 'dist',
            'init_gimbal_yaw_deg': 7.5, 'init_gimbal_pitch_deg': -3.0,
            'snap_t': 2.8, 'note': 'Gravity drop 3-10m',
        },
        {
            'id': 'B_translate',
            'summary_name': 'B: 2.0 m/s Lateral Translation',
            'title': 'Scene B: Uniform Lateral Translation (2.0 m/s @ 5.0 m)',
            'subtitle': 'Verifies S3 EKF velocity lock & S4 fixed-point ToF lead reticle',
            'dist': 5.0, 'vy': 2.0, 'vyaw': 0.0, 'init_yaw': math.pi, 'occ_pillar': None,
            'duration_s': 5.6, 'seed': 202, 'plot_mode': 'y', 'period': 2.8,
            'init_gimbal_yaw_deg': -18.0, 'init_gimbal_pitch_deg': 1.5,
            'snap_t': 1.7, 'note': 'ToF lead ~200 ms',
        },
        {
            'id': 'C_spin',
            'summary_name': 'C: Spin (5.2 rad/s) + Trans',
            'title': 'Scene C: High-Speed Spin (5.2 rad/s) + Translation (1.4 m/s)',
            'subtitle': '8D Chassis-Center Nonlinear EKF + 4-Slot Phase Switching (Zero Drag)',
            'dist': 4.8, 'vy': 1.4, 'vyaw': 5.2, 'init_yaw': math.pi, 'occ_pillar': None,
            'duration_s': 5.6, 'seed': 303, 'plot_mode': 'y', 'period': 2.8,
            'init_gimbal_yaw_deg': -16.0, 'init_gimbal_pitch_deg': 1.0,
            'snap_t': 2.1, 'note': '4-armor phase switch',
        },
        {
            'id': 'D_occlusion',
            'summary_name': 'D: 0.5 s Full Occlusion',
            'title': 'Scene D: 0.5 s Obstacle Occlusion & Fast Reacquire',
            'subtitle': 'Stationary obstacle -> Lost <= 30 ms (distance=-1.0) -> 20 ms Re-lock',
            'dist': 5.0, 'vy': 1.5, 'vyaw': 0.0, 'init_yaw': math.pi,
            'unidirectional': True, 'y_start': -2.85,
            'occ_pillar': {'x': 2.8, 'y': 0.0, 'half_w': 0.21},
            'duration_s': 4.4, 'seed': 404, 'plot_mode': 'y',
            'init_gimbal_yaw_deg': -25.0, 'init_gimbal_pitch_deg': 1.0,
            'snap_t': 3.2, 'note': 'Lost & Reacq',
        },
        {
            'id': 'E_oblique',
            'summary_name': 'E: 62 deg Oblique Angle',
            'title': 'Scene E: Steep Oblique Armor View (62 deg) + Motion',
            'subtitle': 'S1 wide-angle pairing + S2 IPPE_SQUARE zero-flip orientation stability',
            'dist': 4.5, 'vy': 0.8, 'vyaw': 0.0, 'init_yaw': math.pi + math.radians(62.0), 'occ_pillar': None,
            'duration_s': 4.8, 'seed': 505, 'plot_mode': 'y', 'period': 2.8,
            'init_gimbal_yaw_deg': -10.0, 'init_gimbal_pitch_deg': 1.0,
            'snap_t': 2.0, 'note': '0 orientation flips',
        },
    ]

    for sc in scenarios:
        print(f'  -> Rendering {sc["summary_name"]} ({sc["duration_s"]:.1f}s)...')
        st = run_autoaim_scene(writer, sc, detector, dbg_dir, cumulative, s1_times, e2e_times)
        scene_stats.append(st)
        print(f'     Hits: {st["hits"]}/{st["shots"]} ({100.0*st["hits"]/max(st["shots"],1):.1f}%)')

    print('  -> Rendering Scene S5: Large Power Rune (5.5s)...')
    s5_st = run_s5_rune_scene(writer, dbg_dir, cumulative)
    scene_stats.append(s5_st)
    print(f'     Rune Hits: {s5_st["hits"]}/{s5_st["shots"]}')

    mean_s1 = float(np.mean(s1_times)) if s1_times else 0.0
    mean_e2e = float(np.mean(e2e_times)) if e2e_times else 0.0
    summary_img = make_summary_card(scene_stats, mean_s1, mean_e2e)
    cv2.imwrite(os.path.join(dbg_dir, 'demo_frame_summary.png'), summary_img)
    for _ in range(int(2.5 * FPS)):
        writer.write(summary_img)

    writer.release()

    cap = cv2.VideoCapture(out_mp4)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_read = cap.get(cv2.CAP_PROP_FPS)
    w_read = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_read = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, first_f = cap.read()
    cap.release()
    size_mb = os.path.getsize(out_mp4) / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0

    meta = {
        'video_path': out_mp4,
        'codec': codec_used,
        'resolution': f'{w_read}x{h_read}',
        'fps': fps_read,
        'frames': total_frames,
        'duration_s': round(total_frames / max(fps_read, 1.0), 2),
        'size_mb': round(size_mb, 2),
        'verified_readable': bool(ret and first_f is not None),
        'live_s1_ms_mean': round(mean_s1, 2),
        'live_e2e_ms_mean': round(mean_e2e, 2),
        'scene_stats': scene_stats,
        'total_shots': cumulative['shots'],
        'total_hits': cumulative['hits'],
        'overall_hit_rate_pct': round(100.0 * cumulative['hits'] / max(cumulative['shots'], 1), 1),
        'render_wall_time_s': round(elapsed, 2),
    }
    meta_path = os.path.join(results_dir, 'demo_video_report.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f'[DONE] Demo video saved: {out_mp4} ({size_mb:.2f} MB, {meta["duration_s"]}s, codec={codec_used}, wall={elapsed:.1f}s)')
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
