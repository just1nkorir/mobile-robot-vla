#!/usr/bin/env python3
"""
Manual data collection for OpenVLA finetuning.

Controls:
  W/S      - forward / reverse
  A/D      - rotate left / right
  Q/E      - diagonal forward-left / forward-right
  SPACE    - stop
  ENTER    - save episode as success
  X        - discard episode
  N        - new episode (prompts for instruction)
  Ctrl+C   - quit
"""
import sys
import os
import threading
import time
import select
import termios
import tty
import yaml
import cv2
import numpy as np
import h5py

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge


KEY_BINDINGS = {
    'w': [ 0.25,  0.0 ],
    's': [-0.25,  0.0 ],
    'a': [ 0.0,   0.5 ],
    'd': [ 0.0,  -0.5 ],
    'q': [ 0.15,  0.5 ],
    'e': [ 0.15, -0.5 ],
    ' ': [ 0.0,   0.0 ],
}


class ManualCollector(Node):
    def __init__(self, cfg: dict):
        super().__init__('manual_collector')
        self.cfg       = cfg
        self.bridge    = CvBridge()
        self.image     = None
        self.image_stamp   = None
        self.last_recorded = None
        self.pos       = [0.0, 0.0]
        self.action    = [0.0, 0.0]

        self.collecting    = False
        self.episode_data  = []
        self.episode_count = 0
        self.instruction   = ''

        save_dir = cfg['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        self.save_dir = save_dir
        self.img_size = tuple(cfg['image_size'])

        self.create_subscription(
            Image, '/cam_1/color/image_raw', self.image_cb, 10)
        self.create_subscription(
            Odometry, '/mecanum_drive_controller/odom', self.odom_cb, 10)

        self.cmd_pub = self.create_publisher(
            TwistStamped, '/mecanum_drive_controller/cmd_vel', 10)

        self.create_timer(1.0, self.record_cb)

    def image_cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        self.image       = cv2.resize(img, self.img_size)
        self.image_stamp = (msg.header.stamp.sec,
                            msg.header.stamp.nanosec)

    def odom_cb(self, msg):
        self.pos = [msg.pose.pose.position.x,
                    msg.pose.pose.position.y]

    def record_cb(self):
        if not self.collecting or self.image is None:
            return
        if self.image_stamp == self.last_recorded:
            return
        self.last_recorded = self.image_stamp
        self.episode_data.append({
            'image':  self.image.copy(),
            'action': np.array(self.action, np.float32),
        })

    def publish_cmd(self, vx, wz):
        self.action = [vx, wz]
        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        lim = self.cfg['action_limits']
        msg.twist.linear.x  = float(np.clip(vx,
            lim['linear_x'][0],  lim['linear_x'][1]))
        msg.twist.angular.z = float(np.clip(wz,
            lim['angular_z'][0], lim['angular_z'][1]))
        self.cmd_pub.publish(msg)

    def stop(self):
        self.publish_cmd(0.0, 0.0)

    def start_episode(self, instruction: str):
        self.instruction   = instruction
        self.episode_data  = []
        self.last_recorded = None
        self.collecting    = True
        print(f"\n▶ Recording: '{instruction}'")
        print("  Drive to goal → ENTER to save, X to discard\n")

    def save_episode(self) -> bool:
        self.collecting = False
        self.stop()
        n = len(self.episode_data)
        if n < 5:
            print(f"\n  ✗ Too short ({n} steps) — discarded.")
            return False

        path = os.path.join(
            self.save_dir, f'ep_{self.episode_count:04d}.hdf5')
        images  = np.stack([s['image']  for s in self.episode_data])
        actions = np.stack([s['action'] for s in self.episode_data])

        with h5py.File(path, 'w') as f:
            f.create_dataset('images',  data=images,
                             compression='gzip')
            f.create_dataset('actions', data=actions)
            f.attrs['instruction'] = self.instruction
            f.attrs['success']     = True
            f.attrs['num_steps']   = n

        self.episode_count += 1
        print(f"\n  ✓ Saved episode {self.episode_count} "
              f"({n} steps) → {path}")
        return True

    def discard_episode(self):
        self.collecting = False
        self.stop()
        n = len(self.episode_data)
        self.episode_data = []
        print(f"\n  ✗ Discarded ({n} steps recorded).")


def get_key(timeout=0.05):
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            return sys.stdin.read(1)
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def prompt_instruction(ep_num):
    # Temporarily restore normal terminal for input
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
    result = input(f"\nInstruction for episode {ep_num}: ").strip()
    return result


def print_status(node):
    status = "● REC" if node.collecting else "○ STOP"
    n   = len(node.episode_data)
    pos = node.pos
    print(f"\r[{status}] steps={n:3d}  "
          f"pos=[{pos[0]:6.2f},{pos[1]:6.2f}]  "
          f"saved={node.episode_count:3d}  "
          f"ENTER=save  X=discard  N=new     ",
          end='', flush=True)


def main():
    if len(sys.argv) < 2:
        print('Usage: manual_collector.py <config_path>')
        sys.exit(1)

    with open(sys.argv[1]) as f:
        cfg = yaml.safe_load(f)

    rclpy.init()
    node = ManualCollector(cfg)

    spin_thread = threading.Thread(
        target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print("\n=== Manual VLA Data Collector ===")
    print("W/S=fwd/rev  A/D=rotate  Q/E=diagonal  SPACE=stop")
    print("ENTER=save   X=discard   N=new episode  Ctrl+C=quit\n")

    print("Waiting for camera...", end='', flush=True)
    while node.image is None:
        time.sleep(0.1)
    print(" ready!\n")

    instruction = input(
        "Instruction for episode 1 (e.g. 'go to the sofa'): ").strip()
    node.start_episode(instruction)

    try:
        while True:
            key = get_key()
            print_status(node)

            if key is None:
                continue

            if key in KEY_BINDINGS:
                vx, wz = KEY_BINDINGS[key]
                node.publish_cmd(vx, wz)

            elif key == '\r' or key == '\n':   # ENTER — save
                node.save_episode()
                instr = prompt_instruction(node.episode_count + 1)
                if instr:
                    node.start_episode(instr)

            elif key in ('x', 'X'):            # discard
                node.discard_episode()
                instr = prompt_instruction(node.episode_count + 1)
                if instr:
                    node.start_episode(instr)

            elif key in ('n', 'N'):            # new without saving
                if node.collecting:
                    node.discard_episode()
                instr = prompt_instruction(node.episode_count + 1)
                if instr:
                    node.start_episode(instr)

            elif key == '\x03':                # Ctrl+C
                break

    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        print(f"\n\nDone — {node.episode_count} episodes saved "
              f"to {node.save_dir}")
        rclpy.shutdown()


if __name__ == '__main__':
    main()
