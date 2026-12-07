#!/usr/bin/env python3
"""Show a ROS camera or debug image topic in a standalone OpenCV window."""

import argparse

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topic', nargs='?', default='/yolo/debug/compressed')
    args = parser.parse_args()

    compressed = args.topic.endswith('/compressed')
    bridge = CvBridge()
    decode = bridge.compressed_imgmsg_to_cv2 if compressed else bridge.imgmsg_to_cv2
    window = args.topic
    rclpy.init()
    node = Node('autorace_image_view')

    def show_image(message):
        try:
            frame = decode(message, desired_encoding='bgr8')
        except (CvBridgeError, cv2.error) as error:
            node.get_logger().warning(f'이미지 변환 실패: {error}', throttle_duration_sec=2)
            return
        cv2.imshow(window, frame)

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        waiting = np.zeros((240, 480, 3), dtype=np.uint8)
        cv2.putText(waiting, 'Waiting for video...', (24, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(window, waiting)
        node.create_subscription(
            CompressedImage if compressed else Image,
            args.topic,
            show_image,
            qos_profile_sensor_data,
        )
        node.get_logger().info(f'{args.topic} 영상 대기 중 (q 또는 Esc로 종료)')
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
            # Some OpenCV backends return -1 even when the window is visible.
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) == 0:
                break
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
