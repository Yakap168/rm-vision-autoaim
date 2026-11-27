#!/usr/bin/env python3
"""真实 Daedalus + autoaim_node 完整闭环场景 A–E 导演、录屏与 S0 ros2 bag 同步采集脚本.

特点:
- 订阅真实 Daedalus 发布的 /image_raw (1440x1080 rgb8) + /tf + /rm_gimbal/cmd + /autoaim/debug_image；
- 通过 X11/XTest 操控真实 Daedalus 窗口（F5 开启 AutoAim、Tab 切换假人、I/J/K/L 平移、U 陀螺自转、C/B 斜视转角、WASD 自车遮挡）；
- 同步调用 scripts/record_scenarios.sh 录制 5 场景真实 S0 ros2 bag（每段 >= 20s）；
- 输出真实 Daedalus 闭环录屏 results/daedalus_live_demo_A_to_E.mp4 (H.264 1280x720) 及 5 场景抽帧快照。
"""

import ctypes
import ctypes.util
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from tf2_msgs.msg import TFMessage
from rm_interfaces.msg import GimbalCmd

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT_W, OUT_H = 1280, 720
VP_X, VP_Y, VP_W, VP_H = 12, 16, 916, 687
SB_X, SB_Y, SB_W, SB_H = 940, 16, 328, 687
VIDEO_FPS = 12.0  # Matches smooth 2x-time / real-rate playback for 4.5-8 Hz CPU Vulkan Daedalus

COL_BG = (18, 20, 25)
COL_PANEL = (28, 32, 40)
COL_BORDER = (58, 66, 82)
COL_TEXT = (232, 238, 245)
COL_MUTED = (145, 156, 172)
COL_CYAN = (245, 215, 65)
COL_GREEN = (90, 235, 115)
COL_AMBER = (55, 185, 255)
COL_RED = (75, 80, 250)


class X11Controller:
    def __init__(self):
        self.x11 = ctypes.CDLL(ctypes.util.find_library('X11'))
        self.xtst = ctypes.CDLL(ctypes.util.find_library('Xtst'))
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        self.x11.XDefaultRootWindow.restype = ctypes.c_ulong
        self.x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self.x11.XStringToKeysym.restype = ctypes.c_ulong
        self.x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.x11.XKeysymToKeycode.restype = ctypes.c_uint
        self.x11.XQueryTree.argtypes = [
            ctypes.c_void_p, ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)), ctypes.POINTER(ctypes.c_uint),
        ]
        self.x11.XFetchName.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_char_p)]
        self.x11.XMapRaised.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.x11.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        self.x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.xtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
        self.xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        self.xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        self.dpy = self.x11.XOpenDisplay(None)
        self.root = self.x11.XDefaultRootWindow(self.dpy)
        self.win_id = self._find_win(self.root)

    def _find_win(self, win):
        name = ctypes.c_char_p()
        if self.x11.XFetchName(self.dpy, win, ctypes.byref(name)) and name.value:
            if 'daedalus' in name.value.decode('utf-8', 'ignore').lower():
                return win
        r, p, ch, n = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.POINTER(ctypes.c_ulong)(), ctypes.c_uint()
        if self.x11.XQueryTree(self.dpy, win, ctypes.byref(r), ctypes.byref(p), ctypes.byref(ch), ctypes.byref(n)):
            for i in range(n.value):
                res = self._find_win(ch[i])
                if res:
                    return res
        return None

    def focus(self):
        if not self.win_id:
            self.win_id = self._find_win(self.root)
        if not self.win_id:
            raise RuntimeError('Daedalus X11 window not found')
        self.x11.XMapRaised(self.dpy, self.win_id)
        self.xtst.XTestFakeMotionEvent(self.dpy, -1, 420, 420, 0)
        self.xtst.XTestFakeButtonEvent(self.dpy, 1, 1, 0)
        self.x11.XSync(self.dpy, 0)
        time.sleep(0.08)
        self.xtst.XTestFakeButtonEvent(self.dpy, 1, 0, 0)
        self.x11.XSetInputFocus(self.dpy, self.win_id, 1, 0)
        self.x11.XSync(self.dpy, 0)
        time.sleep(0.25)

    def key_down(self, ks_name: str):
        kc = self.x11.XKeysymToKeycode(self.dpy, self.x11.XStringToKeysym(ks_name.encode()))
        self.xtst.XTestFakeKeyEvent(self.dpy, kc, 1, 0)
        self.x11.XSync(self.dpy, 0)

    def key_up(self, ks_name: str):
        kc = self.x11.XKeysymToKeycode(self.dpy, self.x11.XStringToKeysym(ks_name.encode()))
        self.xtst.XTestFakeKeyEvent(self.dpy, kc, 0, 0)
        self.x11.XSync(self.dpy, 0)

    def hold(self, ks_name: str, dur_s: float):
        self.key_down(ks_name)
        time.sleep(dur_s)
        self.key_up(ks_name)
        time.sleep(0.15)


def q_to_yaw_pitch_deg(q: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x, y, z, w = q
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    fz = 2.0 * (x * z - w * y)
    return math.degrees(math.atan2(fy, fx)), math.degrees(math.atan2(fz, math.hypot(fx, fy)))


def open_writer(out_path: str) -> Tuple[cv2.VideoWriter, str]:
    for codec in ('avc1', 'mp4v'):
        probe = os.path.join(tempfile.gettempdir(), f'daedalus_probe_{codec}.mp4')
        w = cv2.VideoWriter(probe, cv2.VideoWriter_fourcc(*codec), VIDEO_FPS, (OUT_W, OUT_H))
        ok = False
        if w.isOpened():
            for _ in range(3):
                w.write(np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8))
            w.release()
            if os.path.exists(probe) and os.path.getsize(probe) > 400:
                cap = cv2.VideoCapture(probe)
                ret, frm = cap.read()
                cap.release()
                ok = bool(ret and frm is not None)
            try:
                os.remove(probe)
            except OSError:
                pass
        if ok:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), VIDEO_FPS, (OUT_W, OUT_H))
            if writer.isOpened():
                return writer, codec
    raise RuntimeError('Failed to open OpenCV VideoWriter')


class DaedalusLiveRecorder(Node):
    def __init__(self, writer: cv2.VideoWriter, dbg_dir: str):
        super().__init__('daedalus_live_recorder')
        self.writer = writer
        self.dbg_dir = dbg_dir
        self.lock = threading.Lock()

        self.scene_id = 'INIT'
        self.scene_title = 'Real Daedalus Initializing...'
        self.scene_sub = 'Waiting for live ROS 2 stream'
        self.recording_video = False
        self.frames_written = 0

        self.latest_cmd: Optional[GimbalCmd] = None
        self.latest_dbg: Optional[np.ndarray] = None
        self.tfs: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]] = {}
        self.gimbal_yaw_hist = deque(maxlen=90)
        self.cmd_yaw_hist = deque(maxlen=90)

        self.scene_counters: Dict[str, Dict] = {}
        self.snap_saved: Dict[str, bool] = {}
        self.lost_snap_saved = False
        self._last_img_t = time.monotonic()
        self._fps_ema = 5.0

        self.create_subscription(Image, '/image_raw', self._on_img, 10)
        self.create_subscription(Image, '/autoaim/debug_image', self._on_dbg, 5)
        self.create_subscription(GimbalCmd, '/rm_gimbal/cmd', self._on_cmd, qos_profile_sensor_data)
        self.create_subscription(TFMessage, '/tf', self._on_tf, 100)

    def set_scene(self, sid: str, title: str, sub: str, record: bool = True):
        with self.lock:
            self.scene_id = sid
            self.scene_title = title
            self.scene_sub = sub
            self.recording_video = record
            self.gimbal_yaw_hist.clear()
            self.cmd_yaw_hist.clear()
            if record and sid not in self.scene_counters:
                self.scene_counters[sid] = {'frames': 0, 'valid_cmds': 0, 'fire_cmds': 0, 'lost_cmds': 0}

    def _on_tf(self, msg: TFMessage):
        with self.lock:
            for t in msg.transforms:
                k = f'{t.header.frame_id}->{t.child_frame_id}'
                tr, q = t.transform.translation, t.transform.rotation
                self.tfs[k] = ((tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w))

    def _on_cmd(self, msg: GimbalCmd):
        with self.lock:
            self.latest_cmd = msg

    def _on_dbg(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding.lower() == 'rgb8' else arr.copy()
        with self.lock:
            self.latest_dbg = bgr

    def _on_img(self, msg: Image):
        now = time.monotonic()
        dt = max(now - self._last_img_t, 1e-3)
        self._last_img_t = now
        self._fps_ema = 0.8 * self._fps_ema + 0.2 * (1.0 / dt)

        with self.lock:
            if not self.recording_video:
                return
            sid = self.scene_id
            title = self.scene_title
            sub = self.scene_sub
            cmd = self.latest_cmd
            dbg = self.latest_dbg.copy() if self.latest_dbg is not None else None
            g_tf = self.tfs.get('odom->gimbal_link')
            odom_tf = self.tfs.get('map->odom')
            a10_tf = self.tfs.get('map->armor_10')

        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding.lower() == 'rgb8' else arr.copy()

        # Draw center bore crosshair on real Daedalus frame
        ch, cw = bgr.shape[:2]
        cx, cy = cw // 2, ch // 2
        cv2.line(bgr, (cx - 24, cy), (cx - 6, cy), (240, 245, 250), 2, cv2.LINE_AA)
        cv2.line(bgr, (cx + 6, cy), (cx + 24, cy), (240, 245, 250), 2, cv2.LINE_AA)
        cv2.line(bgr, (cx, cy - 24), (cx, cy - 6), (240, 245, 250), 2, cv2.LINE_AA)
        cv2.line(bgr, (cx, cy + 6), (cx, cy + 24), (240, 245, 250), 2, cv2.LINE_AA)

        g_yaw, g_pitch = q_to_yaw_pitch_deg(g_tf[1]) if g_tf else (0.0, 0.0)
        is_lost = (cmd is None) or (cmd.distance == -1.0)
        is_fire = bool(cmd is not None and cmd.distance > 0 and cmd.fire_advice)
        cmd_yaw = float(cmd.yaw) if (cmd is not None and cmd.distance > 0) else float('nan')
        cmd_pitch = float(cmd.pitch) if (cmd is not None and cmd.distance > 0) else float('nan')
        dist_m = float(cmd.distance) if (cmd is not None and cmd.distance > 0) else -1.0

        gt_dist = None
        if odom_tf and a10_tf:
            gt_dist = float(np.linalg.norm(np.array(a10_tf[0]) - np.array(odom_tf[0])))

        with self.lock:
            sc = self.scene_counters[sid]
            sc['frames'] += 1
            if is_lost:
                sc['lost_cmds'] += 1
            else:
                sc['valid_cmds'] += 1
                if is_fire:
                    sc['fire_cmds'] += 1
            self.gimbal_yaw_hist.append(g_yaw)
            self.cmd_yaw_hist.append(cmd_yaw)
            g_hist = list(self.gimbal_yaw_hist)
            c_hist = list(self.cmd_yaw_hist)
            sc_copy = dict(sc)

        hud = self._compose_hud(
            bgr, dbg, title, sub, is_lost, is_fire,
            g_yaw, g_pitch, cmd_yaw, cmd_pitch, dist_m, gt_dist,
            sc_copy, g_hist, c_hist,
        )
        # Write 2 copies per captured frame so 4.5-6 Hz capture plays smoothly at 12 FPS real-time speed
        self.writer.write(hud)
        self.writer.write(hud)
        self.frames_written += 2

        # Save snapshots for visual inspection
        if not self.snap_saved.get(sid) and sc_copy['frames'] >= 12 and (not is_lost or sid == 'D_occlusion'):
            cv2.imwrite(os.path.join(self.dbg_dir, f'daedalus_live_{sid}.png'), hud)
            self.snap_saved[sid] = True
        if sid == 'D_occlusion' and is_lost and not self.lost_snap_saved and sc_copy['lost_cmds'] >= 2:
            cv2.imwrite(os.path.join(self.dbg_dir, 'daedalus_live_D_lost.png'), hud)
            self.lost_snap_saved = True

    def _compose_hud(self, bgr, dbg, title, sub, is_lost, is_fire,
                     g_yaw, g_pitch, cmd_yaw, cmd_pitch, dist_m, gt_dist,
                     sc, g_hist, c_hist) -> np.ndarray:
        canvas = np.full((OUT_H, OUT_W, 3), COL_BG, dtype=np.uint8)
        vp = cv2.resize(bgr, (VP_W, VP_H), interpolation=cv2.INTER_AREA)
        canvas[VP_Y:VP_Y + VP_H, VP_X:VP_X + VP_W] = vp
        cv2.rectangle(canvas, (VP_X - 1, VP_Y - 1), (VP_X + VP_W, VP_Y + VP_H), COL_BORDER, 1)

        bar_h = 54
        top = canvas[VP_Y:VP_Y + bar_h, VP_X:VP_X + VP_W].copy()
        cv2.rectangle(top, (0, 0), (VP_W, bar_h), (16, 19, 24), -1)
        canvas[VP_Y:VP_Y + bar_h, VP_X:VP_X + VP_W] = cv2.addWeighted(
            top, 0.78, canvas[VP_Y:VP_Y + bar_h, VP_X:VP_X + VP_W], 0.22, 0
        )
        cv2.putText(canvas, title, (VP_X + 14, VP_Y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, COL_TEXT, 2, cv2.LINE_AA)
        cv2.putText(canvas, sub, (VP_X + 14, VP_Y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, COL_MUTED, 1, cv2.LINE_AA)

        pill_txt = 'LOST | distance=-1.0' if is_lost else ('FIRE ADVICE' if is_fire else 'TRACKING')
        pill_col = COL_RED if is_lost else (COL_GREEN if is_fire else COL_AMBER)
        pill_w = 215 if is_lost else 148
        px_r = VP_X + VP_W - 12
        cv2.rectangle(canvas, (px_r - pill_w, VP_Y + 11), (px_r, VP_Y + 41), pill_col, -1)
        cv2.putText(canvas, pill_txt, (px_r - pill_w + 12, VP_Y + 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (12, 14, 18), 2, cv2.LINE_AA)

        # Bottom badge proving real Daedalus Bevy ROS 2 stream
        leg_y0 = VP_Y + VP_H - 26
        bot = canvas[leg_y0:VP_Y + VP_H, VP_X:VP_X + VP_W].copy()
        cv2.rectangle(bot, (0, 0), (VP_W, 26), (14, 16, 20), -1)
        canvas[leg_y0:VP_Y + VP_H, VP_X:VP_X + VP_W] = cv2.addWeighted(
            bot, 0.75, canvas[leg_y0:VP_Y + VP_H, VP_X:VP_X + VP_W], 0.25, 0
        )
        cv2.putText(
            canvas,
            'LIVE ROS 2 STREAM: Real Daedalus (Bevy 3D, 1440x1080 /image_raw + /tf) <-> autoaim_node (/rm_gimbal/cmd)',
            (VP_X + 10, VP_Y + VP_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.41, COL_CYAN, 1, cv2.LINE_AA,
        )

        # Panel 1: Live /autoaim/debug_image preview
        p1_h = 192
        cv2.rectangle(canvas, (SB_X, SB_Y), (SB_X + SB_W, SB_Y + p1_h), COL_PANEL, -1)
        cv2.rectangle(canvas, (SB_X, SB_Y), (SB_X + SB_W, SB_Y + p1_h), COL_BORDER, 1)
        cv2.putText(canvas, 'LIVE /autoaim/debug_image (S1)', (SB_X + 10, SB_Y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_TEXT, 1, cv2.LINE_AA)
        if dbg is not None:
            mw, mh = SB_W - 20, p1_h - 34
            canvas[SB_Y + 28:SB_Y + 28 + mh, SB_X + 10:SB_X + 10 + mw] = cv2.resize(
                dbg, (mw, mh), interpolation=cv2.INTER_AREA
            )

        # Panel 2: Real ROS 2 Telemetry
        p2_y = SB_Y + p1_h + 10
        p2_h = 272
        cv2.rectangle(canvas, (SB_X, p2_y), (SB_X + SB_W, p2_y + p2_h), COL_PANEL, -1)
        cv2.rectangle(canvas, (SB_X, p2_y), (SB_X + SB_W, p2_y + p2_h), COL_BORDER, 1)
        cv2.putText(canvas, 'REAL DAEDALUS ROS 2 TELEMETRY', (SB_X + 10, p2_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_CYAN, 1, cv2.LINE_AA)
        cv2.line(canvas, (SB_X + 10, p2_y + 30), (SB_X + SB_W - 10, p2_y + 30), COL_BORDER, 1)

        rows = [
            ('Source', 'Daedalus Bevy (WSL2)', COL_GREEN),
            ('Stream FPS', f'{self._fps_ema:.1f} Hz (CPU Vulkan)', COL_TEXT),
            ('Gimbal TF', f'{g_yaw:+.1f} / {g_pitch:+.1f} deg', COL_TEXT),
            ('Cmd Yaw/Pit', f'{cmd_yaw:+.1f} / {cmd_pitch:+.1f}' if not is_lost else 'HOLD', COL_AMBER if not is_lost else COL_RED),
            ('Cmd Dist', f'{dist_m:.2f} m' if not is_lost else '-1.0 (LOST)', COL_TEXT if not is_lost else COL_RED),
            ('GT armor_10', f'{gt_dist:.2f} m' if gt_dist else '--', COL_MUTED),
            ('Fire Advice', 'TRUE (Firing)' if is_fire else 'FALSE', COL_GREEN if is_fire else COL_MUTED),
            ('Valid / Fire', f'{sc["valid_cmds"]} / {sc["fire_cmds"]} cmds', COL_GREEN),
            ('Lost Frames', f'{sc["lost_cmds"]}', COL_RED if sc['lost_cmds'] > 0 else COL_MUTED),
        ]
        ry = p2_y + 52
        for k, v, col in rows:
            cv2.putText(canvas, k, (SB_X + 12, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.43, COL_MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, v, (SB_X + 126, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            ry += 25

        # Panel 3: Gimbal Yaw TF vs /rm_gimbal/cmd Yaw
        p3_y = p2_y + p2_h + 10
        p3_h = SB_H - p1_h - p2_h - 20
        cv2.rectangle(canvas, (SB_X, p3_y), (SB_X + SB_W, p3_y + p3_h), COL_PANEL, -1)
        cv2.rectangle(canvas, (SB_X, p3_y), (SB_X + SB_W, p3_y + p3_h), COL_BORDER, 1)
        cv2.putText(canvas, 'YAW: GIMBAL vs CMD', (SB_X + 10, p3_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_TEXT, 1, cv2.LINE_AA)
        cv2.line(canvas, (SB_X + SB_W - 118, p3_y + 15), (SB_X + SB_W - 104, p3_y + 15), COL_CYAN, 2)
        cv2.putText(canvas, 'TF', (SB_X + SB_W - 100, p3_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COL_CYAN, 1, cv2.LINE_AA)
        cv2.line(canvas, (SB_X + SB_W - 64, p3_y + 15), (SB_X + SB_W - 50, p3_y + 15), COL_GREEN, 2)
        cv2.putText(canvas, 'Cmd', (SB_X + SB_W - 46, p3_y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COL_GREEN, 1, cv2.LINE_AA)

        px0, py0, px1, py1 = SB_X + 42, p3_y + 30, SB_X + SB_W - 12, p3_y + p3_h - 20
        cv2.rectangle(canvas, (px0, py0), (px1, py1), (20, 23, 29), -1)
        vals = [v for v in g_hist + c_hist if not math.isnan(v)]
        if len(vals) >= 2:
            vmin, vmax = min(vals) - 5.0, max(vals) + 5.0
            for frac in (0.0, 0.5, 1.0):
                yy = int(py1 - frac * (py1 - py0))
                cv2.line(canvas, (px0, yy), (px1, yy), (38, 43, 52), 1)
                cv2.putText(canvas, f'{vmin + frac*(vmax-vmin):+.0f}', (SB_X + 4, yy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_MUTED, 1, cv2.LINE_AA)
            for series, col, thick in ((g_hist, COL_CYAN, 2), (c_hist, COL_GREEN, 2)):
                pts = []
                n = max(len(series), 2)
                for i, v in enumerate(series):
                    if math.isnan(v):
                        if len(pts) >= 2:
                            cv2.polylines(canvas, [np.array(pts, np.int32)], False, col, thick, cv2.LINE_AA)
                        pts = []
                        continue
                    xx = int(px0 + (px1 - px0) * i / max(n - 1, 1))
                    yy = int(py1 - (py1 - py0) * (v - vmin) / max(vmax - vmin, 1e-6))
                    pts.append((xx, max(py0 + 1, min(py1 - 1, yy))))
                if len(pts) >= 2:
                    cv2.polylines(canvas, [np.array(pts, np.int32)], False, col, thick, cv2.LINE_AA)
        return canvas


def start_bag_record(scene_name: str, duration_s: int, bag_root: str) -> Tuple[subprocess.Popen, str]:
    out_dir = os.path.join(bag_root, scene_name)
    if os.path.exists(out_dir):
        subprocess.run(['rm', '-rf', out_dir], check=False)
    cmd = [
        'bash', os.path.join(PKG_ROOT, 'scripts', 'record_scenarios.sh'),
        scene_name, str(duration_s), out_dir,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc, out_dir


def main():
    results_dir = os.path.join(PKG_ROOT, 'results')
    dbg_dir = os.path.join(results_dir, 'debug')
    bag_root = os.path.expanduser('~/rm_vision_ws/bags/daedalus_s0')
    os.makedirs(dbg_dir, exist_ok=True)
    os.makedirs(bag_root, exist_ok=True)

    out_mp4 = os.path.join(results_dir, 'daedalus_live_demo_A_to_E.mp4')
    writer, codec = open_writer(out_mp4)
    print(f'[DAEDALUS_DEMO] Opened {out_mp4} (codec={codec}, {OUT_W}x{OUT_H} @ {VIDEO_FPS} FPS)')

    rclpy.init()
    node = DaedalusLiveRecorder(writer, dbg_dir)
    spin_stop = threading.Event()
    spin_thread = threading.Thread(
        target=lambda: [rclpy.spin_once(node, timeout_sec=0.05) for _ in iter(lambda: not spin_stop.is_set(), False)],
        daemon=True,
    )
    spin_thread.start()

    # Wait for live TF from Daedalus
    t0 = time.time()
    while time.time() - t0 < 20.0:
        with node.lock:
            if 'odom->gimbal_link' in node.tfs and 'map->armor_10' in node.tfs:
                break
        time.sleep(0.2)

    ctrl = X11Controller()
    ctrl.focus()
    print('[DAEDALUS_DEMO] Focused Daedalus window; aiming initial view toward Blue Infantry...')

    # Step 0: Keep own infantry at open spawn overlook; move Blue Infantry slightly along -Y open arena floor (avoiding -X pillar!)
    ctrl.hold('Tab', 0.35)  # select Blue Infantry (armor_10..13) as ActiveSlapper
    # Move gently along -Y ('l') so enemy sits cleanly at ~(-1.0, -2.1) in wide-open view (zero pillars, pitch ~-12 deg!)
    ctrl.hold('l', 1.4)
    time.sleep(0.4)
    with node.lock:
        p_now = np.array(node.tfs['map->armor_10'][0])
        o_now = np.array(node.tfs['map->odom'][0])
    print(f'[DAEDALUS_DEMO] Positioned Blue Infantry in open -Y lane at dist={np.linalg.norm(p_now[:2]-o_now[:2]):.2f}m, pos={p_now.round(2)}')

    # Manually pan own gimbal directly onto Blue Infantry before pressing F5
    for _ in range(25):
        with node.lock:
            g_tf = node.tfs.get('odom->gimbal_link')
            odom_tf = node.tfs.get('map->odom')
            a10_tf = node.tfs.get('map->armor_10')
        if not (g_tf and odom_tf and a10_tf):
            time.sleep(0.2)
            continue
        gy, gp = q_to_yaw_pitch_deg(g_tf[1])
        rel = np.array(a10_tf[0]) - np.array(odom_tf[0])
        ty = math.degrees(math.atan2(rel[1], rel[0]))
        tp = math.degrees(math.atan2(rel[2], math.hypot(rel[0], rel[1])))
        dy = ((ty - gy + 180.0) % 360.0) - 180.0
        dp = tp - gp
        if abs(dy) < 6.0 and abs(dp) < 6.0:
            break
        if dy > 5.0:
            ctrl.hold('Left', min(0.55, abs(dy) / 130.0))
        elif dy < -5.0:
            ctrl.hold('Right', min(0.55, abs(dy) / 130.0))
        if dp > 5.0:
            ctrl.hold('Up', min(0.40, abs(dp) / 130.0))
        elif dp < -5.0:
            ctrl.hold('Down', min(0.40, abs(dp) / 130.0))

    # Press F5 to enable real Daedalus AutoAim closed-loop subscription!
    print('[DAEDALUS_DEMO] Pressing F5 to enable SubscribeAutoAim closed loop!')
    ctrl.hold('F5', 0.45)
    time.sleep(2.5)

    record_bags = ('--no-bags' not in sys.argv)
    bag_summaries = []
    BAG_DUR = 27  # ensures >= 21s actual recorded duration after ros2 bag startup overhead
    seg_s = BAG_DUR if record_bags else 10

    def _maybe_bag(name):
        if record_bags:
            return start_bag_record(name, BAG_DUR, bag_root)
        return None, os.path.join(bag_root, name)

    # ---- Scene A: Static Target ----
    print('[DAEDALUS_DEMO] === Scene A: Static Target ===')
    node.set_scene('A_static', 'Daedalus Live | Scene A: Static Lock & Fire',
                   'Real Bevy 3D /image_raw -> autoaim_node -> /rm_gimbal/cmd (F5 ON)')
    bag_p, bag_dir = _maybe_bag('scene_A_static')
    time.sleep(seg_s + 1.0)
    if bag_p:
        bag_p.wait(timeout=15)
    bag_summaries.append(('scene_A_static', bag_dir))

    # ---- Scene B: Lateral Translation ----
    print('[DAEDALUS_DEMO] === Scene B: Enemy Lateral Translation ===')
    node.set_scene('B_translate', 'Daedalus Live | Scene B: Lateral Translation',
                   'Blue Infantry J/L strafing -> S3 EKF + S4 lead tracking in closed loop')
    bag_p, bag_dir = _maybe_bag('scene_B_translate')
    reps = 4 if record_bags else 2
    for _ in range(reps):
        ctrl.hold('l', 1.1)
        time.sleep(1.4)
        ctrl.hold('j', 1.1)
        time.sleep(1.4)
    if bag_p:
        bag_p.wait(timeout=20)
    bag_summaries.append(('scene_B_translate', bag_dir))

    # ---- Scene C: Spin + Translation ----
    print('[DAEDALUS_DEMO] === Scene C: Enemy Gyro Spin + Translation ===')
    node.set_scene('C_spin', 'Daedalus Live | Scene C: Spin (U) + Translation',
                   'Blue Infantry Gyro ON (7.42 rad/s) + J/L motion -> 8D Chassis EKF')
    bag_p, bag_dir = _maybe_bag('scene_C_spin_translate')
    ctrl.hold('u', 0.45)  # toggle Remote Gyro ON
    for _ in range(reps):
        ctrl.hold('l', 1.0)
        time.sleep(1.4)
        ctrl.hold('j', 1.0)
        time.sleep(1.4)
    ctrl.hold('u', 0.45)  # toggle Remote Gyro OFF
    if bag_p:
        bag_p.wait(timeout=20)
    bag_summaries.append(('scene_C_spin_translate', bag_dir))

    # ---- Scene D: Occlusion / Target Loss & Reacquire ----
    print('[DAEDALUS_DEMO] === Scene D: Target Loss (distance=-1.0) & Reacquire ===')
    node.set_scene('D_occlusion', 'Daedalus Live | Scene D: Lost & Reacquire',
                   'Target exits FOV -> distance=-1.0 triggered -> fast re-lock on return')
    bag_p, bag_dir = _maybe_bag('scene_D_occlusion')
    time.sleep(2.5)
    ctrl.hold('F5', 0.45)
    ctrl.hold('Left', 0.85)  # pan cleanly off target -> 0 armors -> LOST
    ctrl.hold('F5', 0.45)
    time.sleep(2.5)
    ctrl.hold('F5', 0.45)
    ctrl.hold('Right', 0.85) # pan back onto target -> fast reacquire!
    ctrl.hold('F5', 0.45)
    time.sleep(4.5 if not record_bags else 12.0)
    if bag_p:
        bag_p.wait(timeout=25)
    bag_summaries.append(('scene_D_occlusion', bag_dir))

    # ---- Scene E: Oblique Angle View ----
    print('[DAEDALUS_DEMO] === Scene E: Oblique Armor Angle View ===')
    node.set_scene('E_oblique', 'Daedalus Live | Scene E: Oblique Angle (C/B)',
                   'Rotating Blue Infantry chassis to oblique view -> IPPE stability')
    bag_p, bag_dir = _maybe_bag('scene_E_oblique')
    ctrl.hold('c', 0.45)
    time.sleep(3.0 if not record_bags else 5.5)
    ctrl.hold('b', 0.85)
    time.sleep(3.0 if not record_bags else 5.5)
    ctrl.hold('c', 0.50)
    time.sleep(3.0 if not record_bags else 5.5)
    if bag_p:
        bag_p.wait(timeout=25)
    bag_summaries.append(('scene_E_oblique', bag_dir))

    node.set_scene('DONE', 'Done', '', record=False)
    time.sleep(0.5)
    spin_stop.set()
    spin_thread.join(timeout=2.0)
    writer.release()

    # Gather bag info & video metadata
    cap = cv2.VideoCapture(out_mp4)
    v_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    v_fps = cap.get(cv2.CAP_PROP_FPS)
    ret, frm = cap.read()
    cap.release()

    bags_meta = []
    for sname, bdir in bag_summaries:
        info = subprocess.run(['ros2', 'bag', 'info', bdir], capture_output=True, text=True).stdout
        dur_line = [l.strip() for l in info.splitlines() if 'Duration:' in l]
        msg_line = [l.strip() for l in info.splitlines() if 'Messages:' in l]
        size_line = [l.strip() for l in info.splitlines() if 'Bag size:' in l]
        bags_meta.append({
            'scene': sname,
            'path': bdir,
            'duration': dur_line[0] if dur_line else '',
            'messages': msg_line[0] if msg_line else '',
            'size': size_line[0] if size_line else '',
        })

    summary = {
        'video_path': out_mp4,
        'codec': codec,
        'resolution': f'{OUT_W}x{OUT_H}',
        'fps': v_fps,
        'frames': v_frames,
        'duration_s': round(v_frames / max(v_fps, 1.0), 2),
        'size_mb': round(os.path.getsize(out_mp4) / (1024.0 * 1024.0), 2),
        'verified_readable': bool(ret and frm is not None),
        'scene_counters': node.scene_counters,
        's0_real_daedalus_bags': bags_meta,
    }
    sum_path = os.path.join(results_dir, 'daedalus_live_session_report.json')
    with open(sum_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('[DAEDALUS_DEMO] COMPLETE!')
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
