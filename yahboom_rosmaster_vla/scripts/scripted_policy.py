#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion


class ScriptedGoToGoal(Node):
    def __init__(self):
        super().__init__('vla_scripted_policy')
        self.pos = [0.0, 0.0]
        self.yaw = 0.0

        self.cmd_pub = self.create_publisher(
            TwistStamped, '/mecanum_drive_controller/cmd_vel', 10)
        self.create_subscription(
            Odometry, '/mecanum_drive_controller/odom', self.odom_cb, 10)

    def odom_cb(self, msg):
        self.pos = [
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
        ]
        q = msg.pose.pose.orientation
        _, _, self.yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])

    def _publish_cmd(self, vx: float, wz: float):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x  = vx
        msg.twist.angular.z = wz
        self.cmd_pub.publish(msg)

    def drive_to(self, gx: float, gy: float,
                 lin_speed: float = 0.25,
                 ang_speed: float = 0.7,
                 tol: float = 0.45,
                 max_steps: int = 300) -> bool:
        rate = self.create_rate(10)
        for _ in range(max_steps):
            rclpy.spin_once(self, timeout_sec=0.05)
            dx   = gx - self.pos[0]
            dy   = gy - self.pos[1]
            dist = np.hypot(dx, dy)

            if dist < tol:
                self.stop()
                return True

            desired_yaw = np.arctan2(dy, dx)
            yaw_err = np.arctan2(
                np.sin(desired_yaw - self.yaw),
                np.cos(desired_yaw - self.yaw))

            if abs(yaw_err) > 0.25:
                self._publish_cmd(0.0, ang_speed * np.sign(yaw_err))
            else:
                self._publish_cmd(
                    min(lin_speed, dist * 0.6),
                    ang_speed * yaw_err)

            rate.sleep()

        self.stop()
        return False

    def stop(self):
        self._publish_cmd(0.0, 0.0)


def main():
    rclpy.init()
    rclpy.spin(ScriptedGoToGoal())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
