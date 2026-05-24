#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import h5py
import os
import yaml
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry


class DataCollector(Node):
    def __init__(self, cfg_path=None):
        super().__init__('vla_data_collector')

        # Accept config path either as constructor arg or ROS parameter
        if cfg_path is None:
            self.declare_parameter('config_path', '')
            cfg_path = self.get_parameter('config_path').value
        if not cfg_path:
            raise RuntimeError('config_path is required')

        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)

        self.bridge        = CvBridge()
        self.image         = None
        self.image_stamp   = None
        self.action        = [0.0, 0.0]
        self.pos           = [0.0, 0.0]
        self.instruction   = 'go to the goal'
        self.collecting    = False
        self.episode_data  = []
        self.episode_count = 0

        save_dir = self.cfg['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        self.save_dir      = save_dir
        self.img_size      = tuple(self.cfg['image_size'])
        self.min_steps     = self.cfg.get('min_episode_steps', 5)
        self.last_recorded = None

        self.create_subscription(
            Image, '/cam_1/color/image_raw', self.image_cb, 10)
        self.create_subscription(
            TwistStamped, '/mecanum_drive_controller/cmd_vel',
            self.action_cb, 10)
        self.create_subscription(
            Odometry, '/mecanum_drive_controller/odom',
            self.odom_cb, 10)

        self.create_timer(1.0, self.record_timer_cb)
        self.get_logger().info(f'DataCollector ready — saving to {save_dir}')

    def image_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        self.image       = cv2.resize(img, self.img_size)
        self.image_stamp = (msg.header.stamp.sec,
                            msg.header.stamp.nanosec)

    def action_cb(self, msg):
        self.action = [msg.twist.linear.x, msg.twist.angular.z]

    def odom_cb(self, msg):
        self.pos = [
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        ]

    def record_timer_cb(self):
        if not self.collecting:
            return
        if self.image is None:
            return
        if self.image_stamp == self.last_recorded:
            return
        self.last_recorded = self.image_stamp
        self.episode_data.append({
            'image':  self.image.copy(),
            'action': np.array(self.action, np.float32),
            'pos':    list(self.pos),
        })
        self.get_logger().debug(
            f'Step {len(self.episode_data)} — '
            f'action={self.action} pos={self.pos}')

    def start_episode(self, instruction: str):
        self.instruction   = instruction
        self.episode_data  = []
        self.last_recorded = None
        self.collecting    = True
        self.get_logger().info(f"Episode started: '{instruction}'")

    def end_episode(self, success: bool = True) -> bool:
        self.collecting = False
        if len(self.episode_data) < self.min_steps:
            self.get_logger().warn(
                f'Episode too short ({len(self.episode_data)} steps) — discarding.')
            return False

        path = os.path.join(
            self.save_dir, f'ep_{self.episode_count:04d}.hdf5')
        images  = np.stack([s['image']  for s in self.episode_data])
        actions = np.stack([s['action'] for s in self.episode_data])

        with h5py.File(path, 'w') as f:
            f.create_dataset('images',  data=images,  compression='gzip')
            f.create_dataset('actions', data=actions)
            f.attrs['instruction'] = self.instruction
            f.attrs['success']     = success
            f.attrs['num_steps']   = len(self.episode_data)

        self.episode_count += 1
        self.get_logger().info(
            f'Saved episode {self.episode_count} '
            f'({len(self.episode_data)} steps, success={success}) → {path}')
        return True


def main():
    rclpy.init()
    rclpy.spin(DataCollector())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
