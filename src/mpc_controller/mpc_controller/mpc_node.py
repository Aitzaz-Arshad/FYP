#!/usr/bin/env python3

import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path, Odometry
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

class MPCNode(Node):
    """
    ROS 2 Model Predictive Control (MPC) Node for Local Path Tracking
    and Dynamic LiDAR Obstacle Avoidance.

    Subscribes:
      - /plan (nav_msgs/msg/Path)
      - /odom (nav_msgs/msg/Odometry)
      - /scan (sensor_msgs/msg/LaserScan)
    Publishes:
      - /cmd_vel (geometry_msgs/msg/Twist)
    """
    def __init__(self):
        super().__init__('mpc_node')

        # Subscriptions
        self.path_sub = self.create_subscription(Path, '/plan', self.path_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

        # Velocity Publisher
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Robot State: (x, y, yaw, v, w)
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0

        # Global Path
        self.global_path = []

        # LiDAR Obstacles in world frame
        self.obstacles = []

        # MPC Hyperparameters
        self.horizon_N = 15          # Prediction steps
        self.dt = 0.1                # Time step (seconds)
        self.max_speed = 0.4         # m/s
        self.max_yaw_rate = 1.0      # rad/s
        self.safe_distance = 0.7     # Safety distance to obstacles in meters

        # MPC Cost Weights
        self.w_cte = 3.0             # Cross-track error
        self.w_etheta = 1.5          # Heading error
        self.w_speed = 1.0           # Speed tracking
        self.w_obstacle = 40.0       # Obstacle penalty
        self.w_control = 0.5          # Control effort

        # Timer loop running at 10 Hz (0.1s)
        self.timer = self.create_timer(self.dt, self.control_loop)
        self.get_logger().info('MPC Local Controller Node Initialized.')

    def path_callback(self, msg: Path):
        self.global_path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.get_logger().info(f'Received new global path with {len(self.global_path)} points.')

    def odom_callback(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def scan_callback(self, msg: LaserScan):
        points = []
        angle = msg.angle_min

        for r in msg.ranges:
            if msg.range_min < r < msg.range_max:
                # Convert laser polar to robot frame
                lx = r * math.cos(angle)
                ly = r * math.sin(angle)
                # Transform to world frame
                wx = self.current_x + lx * math.cos(self.current_yaw) - ly * math.sin(self.current_yaw)
                wy = self.current_y + lx * math.sin(self.current_yaw) + ly * math.cos(self.current_yaw)
                points.append((wx, wy))
            angle += msg.angle_increment

        self.obstacles = points

    def find_nearest_waypoint(self):
        if not self.global_path:
            return None, None

        min_d = float('inf')
        idx = 0

        for i, (wx, wy) in enumerate(self.global_path):
            d = math.hypot(wx - self.current_x, wy - self.current_y)
            if d < min_d:
                min_d = d
                idx = i

        return idx, self.global_path[idx]

    def control_loop(self):
        if not self.global_path:
            return

        target_idx, target_pt = self.find_nearest_waypoint()
        if target_idx is None:
            return

        # Lookahead reference path window for prediction horizon
        ref_points = []
        for k in range(self.horizon_N):
            look_idx = min(target_idx + k, len(self.global_path) - 1)
            ref_points.append(self.global_path[look_idx])

        # Grid search optimization over control candidates (v, w)
        v_candidates = np.linspace(0.0, self.max_speed, 10)
        w_candidates = np.linspace(-self.max_yaw_rate, self.max_yaw_rate, 21)

        best_cost = float('inf')
        best_v, best_w = 0.0, 0.0

        obs_arr = np.array(self.obstacles) if self.obstacles else np.empty((0, 2))

        for v in v_candidates:
            for w in w_candidates:
                # Forward state simulation over horizon
                x, y, yaw = self.current_x, self.current_y, self.current_yaw
                cost = 0.0

                for k in range(self.horizon_N):
                    x += v * math.cos(yaw) * self.dt
                    y += v * math.sin(yaw) * self.dt
                    yaw += w * self.dt

                    # 1. Reference path tracking cost
                    ref_x, ref_y = ref_points[k]
                    cte = math.hypot(ref_x - x, ref_y - y)
                    cost += self.w_cte * cte

                    # 2. Obstacle avoidance cost
                    if len(obs_arr) > 0:
                        dists = np.hypot(obs_arr[:, 0] - x, obs_arr[:, 1] - y)
                        min_obs_d = np.min(dists)
                        if min_obs_d < self.safe_distance:
                            cost += self.w_obstacle * ((self.safe_distance - min_obs_d)**2)

                # 3. Control effort cost
                cost += self.w_control * (w**2) - self.w_speed * v

                if cost < best_cost:
                    best_cost = cost
                    best_v, best_w = v, w

        # Publish optimized velocity
        cmd = Twist()
        cmd.linear.x = float(best_v)
        cmd.angular.z = float(best_w)
        self.cmd_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = MPCNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
