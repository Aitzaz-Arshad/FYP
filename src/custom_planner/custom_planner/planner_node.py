#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path, Odometry
from geometry_msgs.msg import PoseStamped
from custom_planner.astar import AStarPlanner
from custom_planner.smoothing import shortcut_path, smooth_trajectory_bspline

class CustomPlannerNode(Node):
    """
    ROS 2 Global Path Planner Node using A* and Trajectory Smoothing.
    Subscribes:
      - /map (OccupancyGrid)
      - /goal_pose (PoseStamped)
      - /odom (Odometry)
    Publishes:
      - /plan (Path)
    """
    def __init__(self):
        super().__init__('custom_planner_node')

        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        self.goal_sub = self.create_subscription(PoseStamped, '/goal_pose', self.goal_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        
        self.path_pub = self.create_publisher(Path, '/plan', 10)

        self.map_data = None
        self.current_pose = (0.0, 0.0)
        
        self.get_logger().info('Custom A* Planner Node Initialized.')

    def map_callback(self, msg: OccupancyGrid):
        self.map_data = msg

    def odom_callback(self, msg: Odometry):
        self.current_pose = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y
        )

    def goal_callback(self, msg: PoseStamped):
        if self.map_data is None:
            self.get_logger().warn('Cannot plan: No OccupancyGrid /map received yet!')
            return

        goal = (msg.pose.position.x, msg.pose.position.y)
        start = self.current_pose

        self.get_logger().info(f'Planning path from {start} to {goal}...')

        # Initialize A* Planner
        info = self.map_data.info
        planner = AStarPlanner(
            occupancy_grid=self.map_data.data,
            width=info.width,
            height=info.height,
            resolution=info.resolution,
            origin_x=info.origin_x,
            origin_y=info.origin_y,
            obstacle_threshold=50
        )

        # 1. Run A* Search
        raw_path = planner.plan(start, goal)

        if not raw_path:
            self.get_logger().error('A* Planner failed to find a valid path!')
            return

        self.get_logger().info(f'A* Path found with {len(raw_path)} waypoints. Applying smoothing...')

        # 2. Path Shortcutting & Line-of-sight smoothing
        def is_valid_fn(wx, wy):
            gx, gy = planner.world_to_grid(wx, wy)
            return planner.is_valid(gx, gy)

        shortcutted = shortcut_path(raw_path, is_valid_fn, step_size=info.resolution)
        
        # 3. B-Spline Curve Interpolation
        smoothed_path = smooth_trajectory_bspline(shortcutted, num_points=max(50, len(shortcutted)*3))

        # 4. Construct and publish nav_msgs/Path
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.map_data.header.frame_id or 'map'

        for x, y in smoothed_path:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)
        self.get_logger().info(f'Published smoothed path with {len(path_msg.poses)} points to /plan.')

def main(args=None):
    rclpy.init(args=args)
    node = CustomPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
