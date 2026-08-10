#!/usr/bin/env python3

import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path, Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

class MPPINode(Node):
    """
    ROS 2 Model Predictive Path Integral (MPPI) Controller Node.
    Uses vectorized stochastic sampling (1000 rollouts) and exponential 
    softmax cost weighting to continuously compute optimal v and w controls.

    Subscribes:
      - /plan (nav_msgs/msg/Path)
      - /odom (nav_msgs/msg/Odometry)
      - /scan (sensor_msgs/msg/LaserScan)
    Publishes:
      - /cmd_vel (geometry_msgs/msg/Twist)
    """
    def __init__(self):
        super().__init__('mppi_node')

        # ROS 2 Subscriptions & Publishers
        self.path_sub = self.create_subscription(Path, '/plan', self.path_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Current Robot Pose (x, y, yaw)
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0

        # Global Path
        self.global_path = []

        # LiDAR Obstacles (world frame)
        self.obstacles = np.empty((0, 2))

        # MPPI Parameters
        self.num_samples = 800       # Number of sampled trajectories (K)
        self.horizon_N = 20          # Horizon steps
        self.dt = 0.05                # Time step (50ms -> 1.0s horizon)
        self.temperature = 0.2        # Softmax temperature lambda

        # Control Constraints & Noise Limits
        self.v_mean = 0.3            # Nominal linear velocity (m/s)
        self.v_std = 0.15
        self.w_std = 0.5             # Angular velocity noise std (rad/s)

        self.safe_distance = 0.75     # meters

        # Weights
        self.w_goal = 5.0
        self.w_obstacle = 50.0

        # High frequency control loop at 20 Hz (0.05s)
        self.timer = self.create_timer(self.dt, self.mppi_control_loop)
        self.get_logger().info('MPPI Sampling Controller Node Initialized.')

    def path_callback(self, msg: Path):
        self.global_path = np.array([(p.pose.position.x, p.pose.position.y) for p in msg.poses])
        self.get_logger().info(f'MPPI received global path with {len(self.global_path)} points.')

    def odom_callback(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def scan_callback(self, msg: LaserScan):
        points = []
        angle = msg.angle_min

        for r in msg.ranges:
            if msg.range_min < r < msg.range_max:
                lx = r * math.cos(angle)
                ly = r * math.sin(angle)
                wx = self.current_x + lx * math.cos(self.current_yaw) - ly * math.sin(self.current_yaw)
                wy = self.current_y + lx * math.sin(self.current_yaw) + ly * math.cos(self.current_yaw)
                points.append((wx, wy))
            angle += msg.angle_increment

        self.obstacles = np.array(points) if points else np.empty((0, 2))

    def mppi_control_loop(self):
        if len(self.global_path) == 0:
            return

        # 1. Sample control noise sequences for K trajectories
        # Shape: (K, N)
        v_samples = np.random.normal(self.v_mean, self.v_std, (self.num_samples, self.horizon_N))
        v_samples = np.clip(v_samples, 0.0, 0.5)

        w_samples = np.random.normal(0.0, self.w_std, (self.num_samples, self.horizon_N))
        w_samples = np.clip(w_samples, -1.0, 1.0)

        # 2. Vectorized Trajectory Rollout Simulation
        x_rollout = np.zeros((self.num_samples, self.horizon_N))
        y_rollout = np.zeros((self.num_samples, self.horizon_N))
        yaw_rollout = np.zeros((self.num_samples, self.horizon_N))

        x_curr = np.full(self.num_samples, self.current_x)
        y_curr = np.full(self.num_samples, self.current_y)
        yaw_curr = np.full(self.num_samples, self.current_yaw)

        costs = np.zeros(self.num_samples)

        target_goal = self.global_path[-1]  # Final goal point

        for k in range(self.horizon_N):
            v_k = v_samples[:, k]
            w_k = w_samples[:, k]

            x_curr += v_k * np.cos(yaw_curr) * self.dt
            y_curr += v_k * np.sin(yaw_curr) * self.dt
            yaw_curr += w_k * self.dt

            x_rollout[:, k] = x_curr
            y_rollout[:, k] = y_curr
            yaw_rollout[:, k] = yaw_curr

            # Evaluate Obstacle Cost at step k
            if len(self.obstacles) > 0:
                # Shape comparison: (K, 1, 2) vs (1, M, 2)
                pts = np.stack([x_curr, y_curr], axis=1)[:, np.newaxis, :]  # (K, 1, 2)
                obs_dists = np.linalg.norm(pts - self.obstacles[np.newaxis, :, :], axis=2) # (K, M)
                min_dists = np.min(obs_dists, axis=1) # (K,)

                # Barrier cost for obstacles closer than safe distance
                violators = min_dists < self.safe_distance
                costs[violators] += self.w_obstacle * ((self.safe_distance - min_dists[violators])**2)

        # Terminal Goal Cost
        goal_dists = np.hypot(target_goal[0] - x_curr, target_goal[1] - y_curr)
        costs += self.w_goal * goal_dists

        # 3. Compute Softmax Weights
        min_cost = np.min(costs)
        weights = np.exp(-1.0 / self.temperature * (costs - min_cost))
        weight_sum = np.sum(weights)

        if weight_sum < 1e-6:
            weights = np.ones(self.num_samples) / self.num_samples
        else:
            weights /= weight_sum

        # 4. Weighted Trajectory Averaging for first control step
        opt_v = np.sum(weights * v_samples[:, 0])
        opt_w = np.sum(weights * w_samples[:, 0])

        # Publish velocity command
        cmd = Twist()
        cmd.linear.x = float(opt_v)
        cmd.angular.z = float(opt_w)
        self.cmd_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = MPPINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
