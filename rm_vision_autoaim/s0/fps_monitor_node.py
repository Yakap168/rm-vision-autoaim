#!/usr/bin/env python3
"""S0 最小节点: 订阅 /image_raw 并周期打印分辨率、编码格式、帧率与时间戳延迟。"""

import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class FpsMonitorNode(Node):
    def __init__(self):
        super().__init__('s0_fps_monitor')
        self.declare_parameter('image_topic', '/image_raw')
        self.declare_parameter('report_period_s', 1.0)
        topic = self.get_parameter('image_topic').get_parameter_value().string_value
        period = self.get_parameter('report_period_s').get_parameter_value().double_value

        self._frames = 0
        self._total_frames = 0
        self._last_w = 0
        self._last_h = 0
        self._last_enc = ''
        self._last_report = time.monotonic()

        self.create_subscription(Image, topic, self._on_image, 10)
        self.create_timer(period, self._on_timer)
        self.get_logger().info(f'S0 FPS Monitor started, subscribing to {topic}')

    def _on_image(self, msg: Image):
        self._frames += 1
        self._total_frames += 1
        self._last_w = msg.width
        self._last_h = msg.height
        self._last_enc = msg.encoding

    def _on_timer(self):
        now = time.monotonic()
        dt = max(now - self._last_report, 1e-6)
        fps = self._frames / dt
        self.get_logger().info(
            f'Resolution: {self._last_w}x{self._last_h} ({self._last_enc}) | '
            f'FPS: {fps:.1f} | Total frames: {self._total_frames}'
        )
        self._frames = 0
        self._last_report = now


def main(args=None):
    rclpy.init(args=args)
    node = FpsMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
