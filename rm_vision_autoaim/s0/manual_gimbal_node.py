#!/usr/bin/env python3
"""S0 手动云台节点: 发布 /rm_gimbal/cmd，支持固定角度模式与扫掠测试模式。"""

import math
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rm_interfaces.msg import GimbalCmd


class ManualGimbalNode(Node):
    def __init__(self):
        super().__init__('s0_manual_gimbal')
        self.declare_parameter('mode', 'sweep')  # 'fixed' | 'sweep'
        self.declare_parameter('yaw_deg', 0.0)
        self.declare_parameter('pitch_deg', 0.0)
        self.declare_parameter('sweep_yaw_amp_deg', 25.0)
        self.declare_parameter('sweep_pitch_amp_deg', 8.0)
        self.declare_parameter('sweep_freq_hz', 0.25)
        self.declare_parameter('fire_advice', False)
        self.declare_parameter('rate_hz', 50.0)

        self._mode = self.get_parameter('mode').get_parameter_value().string_value
        self._yaw_deg = self.get_parameter('yaw_deg').get_parameter_value().double_value
        self._pitch_deg = self.get_parameter('pitch_deg').get_parameter_value().double_value
        self._amp_yaw = self.get_parameter('sweep_yaw_amp_deg').get_parameter_value().double_value
        self._amp_pitch = self.get_parameter('sweep_pitch_amp_deg').get_parameter_value().double_value
        self._freq = self.get_parameter('sweep_freq_hz').get_parameter_value().double_value
        self._fire = self.get_parameter('fire_advice').get_parameter_value().bool_value
        rate = max(self.get_parameter('rate_hz').get_parameter_value().double_value, 1.0)

        self._pub = self.create_publisher(GimbalCmd, '/rm_gimbal/cmd', qos_profile_sensor_data)
        self._t0 = time.monotonic()
        self.create_timer(1.0 / rate, self._on_timer)
        self.get_logger().info(
            f'S0 Manual Gimbal started (mode={self._mode}, rate={rate:.1f}Hz). '
            'Remember to press F5 in Daedalus to enable AutoAim subscription.'
        )

    def _on_timer(self):
        t = time.monotonic() - self._t0
        if self._mode == 'sweep':
            yaw = self._yaw_deg + self._amp_yaw * math.sin(2.0 * math.pi * self._freq * t)
            pitch = self._pitch_deg + self._amp_pitch * math.sin(2.0 * math.pi * self._freq * 0.5 * t)
        else:
            yaw = self._yaw_deg
            pitch = self._pitch_deg

        msg = GimbalCmd()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.yaw = float(yaw)
        msg.pitch = float(pitch)
        msg.yaw_diff = 0.0
        msg.pitch_diff = 0.0
        msg.distance = 3.0
        msg.fire_advice = bool(self._fire)
        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ManualGimbalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # 退出时发送 distance=-1.0 释放云台跟踪
        release = GimbalCmd()
        release.distance = -1.0
        release.fire_advice = False
        node._pub.publish(release)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
