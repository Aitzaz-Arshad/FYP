#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from gazebo_msgs.msg import ModelStates
import math
import numpy as np

class ActorTrackerNode(Node):
    def __init__(self):
        super().__init__('actor_tracker_node')
        
        # Subscriptions
        self.scan_sub = self.create_subscription(LaserScan, '/scan_raw', self.scan_callback, 10)
        self.states_sub = self.create_subscription(ModelStates, '/model_states', self.states_callback, 10)
        
        # Publisher
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        
        # States
        self.robot_pose = None  # (x, y, yaw)
        self.actor_pose = None  # (x, y)
        self.actor_radius = 0.28  # meters (increased for a wider avoidance curve)
        self.lidar_offset_x = -0.064  # waffle lidar offset relative to base_link
        
        # Velocity projection states
        self.prev_actor_pose = None
        self.prev_time = None
        self.vx_smooth = 0.0
        self.vy_smooth = 0.0
        self.t_project = 1.5  # seconds to project ahead
        
        self.get_logger().info("Predictive Actor Tracker and LiDAR Injection Node Initialized.")

    def states_callback(self, msg: ModelStates):
        # Find index of waffle (robot) and walking_person (actor)
        waffle_idx = -1
        actor_idx = -1
        
        for idx, name in enumerate(msg.name):
            if name == 'waffle':
                waffle_idx = idx
            elif name == 'walking_person':
                actor_idx = idx
                
        if waffle_idx != -1:
            pose = msg.pose[waffle_idx]
            self.robot_pose = self.get_pose_2d(pose)
            
        if actor_idx != -1:
            pose = msg.pose[actor_idx]
            ax = pose.position.x
            ay = pose.position.y
            
            # Calculate time delta
            now = self.get_clock().now().nanoseconds / 1e9
            if self.prev_actor_pose is not None and self.prev_time is not None:
                dt = now - self.prev_time
                if dt > 0.01:
                    prev_ax, prev_ay = self.prev_actor_pose
                    vx = (ax - prev_ax) / dt
                    vy = (ay - prev_ay) / dt
                    
                    # Limit spikes (noise/teleports)
                    speed = math.hypot(vx, vy)
                    if speed > 1.5:
                        vx = (vx / speed) * 1.5
                        vy = (vy / speed) * 1.5
                        
                    # Low-pass filter for smooth velocity estimation
                    self.vx_smooth = 0.7 * self.vx_smooth + 0.3 * vx
                    self.vy_smooth = 0.7 * self.vy_smooth + 0.3 * vy
            
            self.prev_actor_pose = (ax, ay)
            self.prev_time = now
            
            # Project actor position 1.5 seconds ahead
            ax_proj = ax + self.vx_smooth * self.t_project
            ay_proj = ay + self.vy_smooth * self.t_project
            
            self.actor_pose = (ax_proj, ay_proj)

    def get_pose_2d(self, pose):
        x = pose.position.x
        y = pose.position.y
        q = pose.orientation
        
        # Yaw extraction from quaternion
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        return (x, y, yaw)

    def scan_callback(self, msg: LaserScan):
        # If we don't have the poses yet, republish the raw scan unchanged
        if self.robot_pose is None or self.actor_pose is None:
            self.scan_pub.publish(msg)
            return
            
        # Extract locations
        rx, ry, ryaw = self.robot_pose
        ax, ay = self.actor_pose
        
        # 1. Transform actor position into robot body frame (base_link)
        dx = ax - rx
        dy = ay - ry
        
        # Rotation by -yaw
        cos_yaw = math.cos(-ryaw)
        sin_yaw = math.sin(-ryaw)
        x_rel = dx * cos_yaw - dy * sin_yaw
        y_rel = dx * sin_yaw + dy * cos_yaw
        
        # 2. Shift relative to base_scan (LiDAR sensor link) position
        x_laser = x_rel - self.lidar_offset_x
        y_laser = y_rel
        
        # 3. Calculate distance and angle relative to the LiDAR
        dist_to_center = math.hypot(x_laser, y_laser)
        angle_to_center = math.atan2(y_laser, x_laser)
        
        # Match angle scale [0, 2pi]
        if angle_to_center < 0:
            angle_to_center += 2 * math.pi
            
        # If the actor is within scanner limits
        if dist_to_center > self.actor_radius and dist_to_center < msg.range_max:
            # Distance to outer edge of cylinder
            dist_to_edge = dist_to_center - self.actor_radius
            
            # Angular width of the cylinder footprint
            half_angular_width = math.asin(self.actor_radius / dist_to_center)
            
            angle_min_limit = angle_to_center - half_angular_width
            angle_max_limit = angle_to_center + half_angular_width
            
            # Handle wrap-around
            angles_to_check = []
            
            # Make a copy of ranges to modify
            ranges = list(msg.ranges)
            num_samples = len(ranges)
            
            for i in range(num_samples):
                angle = msg.angle_min + i * msg.angle_increment
                
                # Normalize angle to [0, 2pi]
                angle_norm = angle % (2 * math.pi)
                
                # Check if angle is within the cylinder's angular sweep
                in_sweep = False
                if angle_min_limit < 0:
                    # Sweep wraps around 0/2pi
                    lower_wrap = angle_min_limit + 2 * math.pi
                    if angle_norm >= lower_wrap or angle_norm <= angle_max_limit:
                        in_sweep = True
                elif angle_max_limit > 2 * math.pi:
                    # Sweep wraps around 2pi/0
                    upper_wrap = angle_max_limit - 2 * math.pi
                    if angle_norm >= angle_min_limit or angle_norm <= upper_wrap:
                        in_sweep = True
                else:
                    if angle_min_limit <= angle_norm <= angle_max_limit:
                        in_sweep = True
                        
                if in_sweep:
                    # Inject actor obstacle distance if it is closer than the raw scan
                    if dist_to_edge < ranges[i] or math.isnan(ranges[i]) or math.isinf(ranges[i]):
                        ranges[i] = dist_to_edge
            
            # Update scan message
            msg.ranges = ranges
            
        # Publish modified scan
        self.scan_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = ActorTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
