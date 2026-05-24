#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import requests
import yaml
import json_numpy
json_numpy.patch()

from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf_transformations import euler_from_quaternion


class VLAClient(Node):
    def __init__(self):
        super().__init__('vla_client')

        self.declare_parameter('config_path', '')
        cfg_path = self.get_parameter('config_path').value
        if not cfg_path:
            raise RuntimeError('config_path parameter is required')
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)

        self.bridge      = CvBridge()
        self.image       = None
        self.pos         = [0.0, 0.0]
        self.yaw         = 0.0
        self.instruction = 'go to the counter'
        self.active      = False

        t       = self.cfg['topics']
        limits  = self.cfg['action_limits']
        self.vx_lim = limits['linear_x']
        self.wz_lim = limits['angular_z']
        self.server  = self.cfg['server_url']
        self.unnorm  = self.cfg['unnorm_key']
        self.img_sz  = tuple(self.cfg['image_size'])
        hz           = self.cfg['control_hz']

        self.create_subscription(Image,    t['camera'],        self.image_cb,  10)
        self.create_subscription(Odometry, t['odom'],          self.odom_cb,   10)
        self.create_subscription(String,   '/vla/instruction', self.instr_cb,  10)
        self.create_subscription(String,   '/vla/active',      self.active_cb, 10)

        self.cmd_pub = self.create_publisher(
            TwistStamped, t['cmd_vel'],      10)
        self.fb_pub  = self.create_publisher(
            String,       '/vla/feedback',   10)

        self.create_timer(1.0 / hz, self.inference_step)
        self.get_logger().info(f'VLA client ready — {self.server}')
        self.get_logger().info('Publish "go" to /vla/active to start.')

    def image_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        self.image = cv2.resize(img, self.img_sz)

    def odom_cb(self, msg):
        self.pos = [msg.pose.pose.position.x,
                    msg.pose.pose.position.y]
        q = msg.pose.pose.orientation
        _, _, self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

    def instr_cb(self, msg):
        self.instruction = msg.data
        self.get_logger().info(f'Instruction: "{self.instruction}"')

    def active_cb(self, msg):
        if msg.data.strip().lower() == 'go':
            self.active = True
            self.get_logger().info('Inference ACTIVE')
        else:
            self.active = False
            self._publish_cmd(0.0, 0.0)
            self.get_logger().info('Inference PAUSED')

    def _publish_cmd(self, vx: float, wz: float):
        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x  = vx
        msg.twist.angular.z = wz
        self.cmd_pub.publish(msg)

    def inference_step(self):
        if not self.active or self.image is None:
            return
        try:
            resp = requests.post(
                self.server,
                json={
                    'image':       self.image,
                    'instruction': self.instruction,
                    'unnorm_key':  self.unnorm,
                },
                timeout=1.5,
            )
            resp.raise_for_status()
            action = resp.json()
        except requests.Timeout:
            self.get_logger().warn('Server timeout — skipping')
            return
        except Exception as e:
            self.get_logger().warn(f'Server error: {e}')
            return

        vx = float(np.clip(action[0], self.vx_lim[0], self.vx_lim[1]))
        wz = float(np.clip(action[1], self.wz_lim[0], self.wz_lim[1]))
        self._publish_cmd(vx, wz)

        fb = (f'pos=[{self.pos[0]:.2f},{self.pos[1]:.2f}] '
              f'yaw={np.degrees(self.yaw):.1f}deg '
              f'vx={vx:.3f} wz={wz:.3f} | "{self.instruction}"')
        self.fb_pub.publish(String(data=fb))
        self.get_logger().debug(fb)


def main():
    rclpy.init()
    rclpy.spin(VLAClient())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
