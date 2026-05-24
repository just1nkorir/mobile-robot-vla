#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
import random
import subprocess
import sys
import yaml

from data_collector import DataCollector
from scripted_policy import ScriptedGoToGoal


TEMPLATES = [
    'go to the {goal}',
    'navigate to the {goal}',
    'move to the {goal}',
    'drive to the {goal}',
    'find the {goal} and stop there',
]


class EpisodeManager(Node):
    def __init__(self, collector: DataCollector,
                 policy: ScriptedGoToGoal, cfg: dict):
        super().__init__('vla_episode_manager')
        self.collector    = collector
        self.policy       = policy
        self.cfg          = cfg
        self.goals        = cfg['goals']
        self.threshold    = cfg['goal_reached_threshold']
        self.max_steps    = cfg['max_episode_steps']
        self.n_episodes   = cfg['n_episodes']
        self.gz_model     = cfg['gz_model_name']
        self.gz_world     = cfg['gz_world_name']
        self.current_goal = None

    def reset_robot(self, x=0.0, y=0.0, yaw=0.0):
        req = (
            f'name: "{self.gz_model}" '
            f'position: {{ x: {x:.3f} y: {y:.3f} z: 0.05 }} '
            f'orientation: {{'
            f'  x: 0.0 y: 0.0 '
            f'  z: {np.sin(yaw / 2):.4f} '
            f'  w: {np.cos(yaw / 2):.4f} '
            f'}}'
        )
        result = subprocess.run([
            'gz', 'service',
            '-s', f'/world/{self.gz_world}/set_pose',
            '--reqtype', 'gz.msgs.Pose',
            '--reptype', 'gz.msgs.Boolean',
            '--timeout', '1000',
            '--req', req,
        ], capture_output=True, text=True)

        if result.returncode != 0:
            self.get_logger().warn(f'Reset failed: {result.stderr.strip()}')

        import time; time.sleep(0.6)

    def goal_reached(self) -> bool:
        if self.current_goal is None:
            return False
        dx = self.collector.pos[0] - self.current_goal[0]
        dy = self.collector.pos[1] - self.current_goal[1]
        return np.hypot(dx, dy) < self.threshold

    def run_episode(self, goal_name=None, use_scripted=True) -> bool:
        if goal_name is None:
            goal_name = random.choice(list(self.goals.keys()))

        self.current_goal = self.goals[goal_name]
        instruction = random.choice(TEMPLATES).format(
            goal=goal_name.replace('_', ' '))

        # Pick start pose in living room area away from goal
        for _ in range(10):
            sx = random.uniform(0.5, 2.5)
            sy = random.uniform(-2.0, 0.0)
            if np.hypot(sx - self.current_goal[0],
                        sy - self.current_goal[1]) > 1.5:
                break

        self.reset_robot(sx, sy, random.uniform(-np.pi, np.pi))
        self.collector.start_episode(instruction)
        self.get_logger().info(
            f"'{instruction}' → goal {self.current_goal}")

        if use_scripted:
            gx, gy = self.current_goal
            success = self.policy.drive_to(gx, gy,
                                           max_steps=self.max_steps)
        else:
            success = self._wait_teleop()

        self.collector.end_episode(success=success)
        return success

    def _wait_teleop(self) -> bool:
        for _ in range(self.max_steps):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.goal_reached():
                return True
        return False

    def run_collection_loop(self, use_scripted=True):
        ok = 0
        n  = self.n_episodes
        for i in range(n):
            self.get_logger().info(f'─── Episode {i + 1}/{n} ───')
            if self.run_episode(use_scripted=use_scripted):
                ok += 1
            self.get_logger().info(f'Success rate: {ok}/{i + 1}')
        self.get_logger().info(
            f'Collection complete — {ok}/{n} successful.')


def main():
    if len(sys.argv) < 2:
        print('Usage: episode_manager.py <path/to/vla_config.yaml>')
        sys.exit(1)

    cfg_path = sys.argv[1]
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    rclpy.init()

    # Pass cfg_path directly to DataCollector constructor
    collector = DataCollector(cfg_path=cfg_path)
    policy    = ScriptedGoToGoal()
    manager   = EpisodeManager(collector, policy, cfg)

    manager.run_collection_loop(use_scripted=True)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
