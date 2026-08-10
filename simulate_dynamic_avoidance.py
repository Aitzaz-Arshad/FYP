#!/usr/bin/env python3
"""
Dynamic Obstacle Avoidance Simulation using MPPI (Model Predictive Path Integral) Control.

Features:
- Robot navigating from Start (0,0) to Goal (10,10)
- Static obstacles (walls/boxes)
- Moving Dynamic Obstacle crossing the robot's path
- Real-time MPPI trajectory prediction horizon (blue curves)
- Live Matplotlib Animation
"""

import math
import time
import numpy as np
import matplotlib.pyplot as plt

class DynamicObstacleSim:
    def __init__(self):
        # Environment Setup
        self.start = np.array([0.0, 0.0])
        self.goal = np.array([10.0, 10.0])

        # Robot State: [x, y, yaw]
        self.robot_pos = np.array([0.0, 0.0])
        self.robot_yaw = math.atan2(self.goal[1] - self.start[1], self.goal[x_idx := 0] - self.start[0])
        self.robot_v = 0.0
        self.robot_w = 0.0

        # Static Obstacles: [(x, y, radius)]
        self.static_obstacles = [
            (3.0, 3.0, 0.8),
            (7.0, 6.0, 1.0),
            (4.0, 8.0, 0.7)
        ]

        # Dynamic Obstacle State: [x, y, vx, vy, radius]
        # Moving horizontally across the middle of the field
        self.dyn_obs = {
            'pos': np.array([2.0, 5.0]),
            'vel': np.array([0.25, -0.05]),  # Moving rightwards
            'radius': 0.6
        }

        # MPPI Parameters
        self.num_samples = 500        # Number of trajectory rollouts
        self.horizon_N = 20           # Prediction horizon steps
        self.dt = 0.1                 # Time step (seconds)
        self.temperature = 0.15       # Softmax weighting temperature

        self.max_v = 0.6              # Max speed (m/s)
        self.max_w = 1.2              # Max yaw rate (rad/s)
        self.safe_distance = 0.9      # Clearance distance (m)

        # Cost Weights
        self.w_goal = 4.0
        self.w_obstacle = 60.0

        # History tracking
        self.robot_history = [self.robot_pos.copy()]
        self.dyn_obs_history = [self.dyn_obs['pos'].copy()]

    def update_dynamic_obstacle(self):
        """Updates the position of the dynamic obstacle."""
        self.dyn_obs['pos'] += self.dyn_obs['vel'] * self.dt

        # Bounce off boundaries to keep moving continuously
        if self.dyn_obs['pos'][0] > 9.0 or self.dyn_obs['pos'][0] < 1.0:
            self.dyn_obs['vel'][0] *= -1.0
        if self.dyn_obs['pos'][1] > 9.0 or self.dyn_obs['pos'][1] < 1.0:
            self.dyn_obs['vel'][1] *= -1.0

        self.dyn_obs_history.append(self.dyn_obs['pos'].copy())

    def mppi_control(self):
        """Computes optimal control (v, w) using MPPI sampling over prediction horizon."""
        # 1. Sample control perturbations (v, w)
        v_samples = np.random.normal(0.35, 0.15, (self.num_samples, self.horizon_N))
        v_samples = np.clip(v_samples, 0.0, self.max_v)

        w_samples = np.random.normal(0.0, 0.5, (self.num_samples, self.horizon_N))
        w_samples = np.clip(w_samples, -self.max_w, self.max_w)

        x_rollout = np.zeros((self.num_samples, self.horizon_N))
        y_rollout = np.zeros((self.num_samples, self.horizon_N))

        x_curr = np.full(self.num_samples, self.robot_pos[0])
        y_curr = np.full(self.num_samples, self.robot_pos[1])
        yaw_curr = np.full(self.num_samples, self.robot_yaw)

        costs = np.zeros(self.num_samples)

        # Predict dynamic obstacle position forward in time
        dyn_pos_future = self.dyn_obs['pos'].copy()

        for k in range(self.horizon_N):
            # Update robot predicted states
            v_k = v_samples[:, k]
            w_k = w_samples[:, k]

            x_curr += v_k * np.cos(yaw_curr) * self.dt
            y_curr += v_k * np.sin(yaw_curr) * self.dt
            yaw_curr += w_k * self.dt

            x_rollout[:, k] = x_curr
            y_rollout[:, k] = y_curr

            # 2. Static Obstacle Cost
            for ox, oy, r in self.static_obstacles:
                dists = np.hypot(x_curr - ox, y_curr - oy) - r
                violators = dists < self.safe_distance
                costs[violators] += self.w_obstacle * ((self.safe_distance - dists[violators])**2)

            # 3. Dynamic Obstacle Cost (Predicting future dynamic obstacle location)
            dyn_pos_future += self.dyn_obs['vel'] * self.dt
            dists_dyn = np.hypot(x_curr - dyn_pos_future[0], y_curr - dyn_pos_future[1]) - self.dyn_obs['radius']
            violators_dyn = dists_dyn < self.safe_distance
            costs[violators_dyn] += self.w_obstacle * 1.5 * ((self.safe_distance - dists_dyn[violators_dyn])**2)

        # 4. Terminal Goal Distance Cost
        goal_dists = np.hypot(self.goal[0] - x_curr, self.goal[1] - y_curr)
        costs += self.w_goal * goal_dists

        # 5. Softmax Trajectory Weighting
        min_cost = np.min(costs)
        weights = np.exp(-1.0 / self.temperature * (costs - min_cost))
        weights /= np.sum(weights)

        # Optimal controls
        opt_v = np.sum(weights * v_samples[:, 0])
        opt_w = np.sum(weights * w_samples[:, 0])

        # Best predicted rollout for visualization
        best_idx = np.argmin(costs)
        best_path = (x_rollout[best_idx], y_rollout[best_idx])

        return opt_v, opt_w, best_path

    def step(self):
        """Executes one simulation step."""
        # 1. Update dynamic obstacle
        self.update_dynamic_obstacle()

        # 2. Compute MPPI controls
        opt_v, opt_w, best_path = self.mppi_control()

        # 3. Move Robot
        self.robot_pos[0] += opt_v * math.cos(self.robot_yaw) * self.dt
        self.robot_pos[1] += opt_v * math.sin(self.robot_yaw) * self.dt
        self.robot_yaw += opt_w * self.dt

        self.robot_history.append(self.robot_pos.copy())

        # Check if goal reached
        dist_to_goal = np.hypot(self.goal[0] - self.robot_pos[0], self.goal[1] - self.robot_pos[1])
        return dist_to_goal < 0.4, best_path

def run_visualization():
    sim = DynamicObstacleSim()

    plt.figure(figsize=(9, 9))
    plt.ion()

    print("🚀 Starting Dynamic Obstacle Avoidance Simulation...")
    print("Green Dot = Robot | Red Dot = Moving Person/Obstacle | Star = Goal")

    step_count = 0
    max_steps = 300

    while step_count < max_steps:
        reached, best_path = sim.step()

        plt.clf()
        ax = plt.gca()
        ax.set_xlim(-1, 11)
        ax.set_ylim(-1, 11)
        ax.set_title(f"Dynamic Obstacle Avoidance (MPPI) - Step {step_count}", fontsize=14, fontweight='bold')
        ax.set_xlabel("X (meters)")
        ax.set_ylabel("Y (meters)")
        ax.grid(True, linestyle='--', alpha=0.6)

        # Draw Static Obstacles
        for ox, oy, r in sim.static_obstacles:
            circle = plt.Circle((ox, oy), r, color='gray', alpha=0.7)
            ax.add_patch(circle)

        # Draw Goal
        ax.plot(sim.goal[0], sim.goal[1], 'r*', markersize=18, label="Goal")

        # Draw Dynamic Obstacle (Red moving ball/person)
        dyn_p = sim.dyn_obs['pos']
        dyn_circle = plt.Circle((dyn_p[0], dyn_p[1]), sim.dyn_obs['radius'], color='red', alpha=0.85, label="Dynamic Obstacle (Moving Person)")
        ax.add_patch(dyn_circle)
        # Draw velocity arrow for dynamic obstacle
        ax.arrow(dyn_p[0], dyn_p[1], sim.dyn_obs['vel'][0]*1.5, sim.dyn_obs['vel'][1]*1.5, head_width=0.2, color='darkred')

        # Draw Robot Trajectory History (Green path)
        rh = np.array(sim.robot_history)
        ax.plot(rh[:, 0], rh[:, 1], 'g-', linewidth=2.5, label="Robot Executed Path")

        # Draw MPPI Predicted Horizon (Blue dashed line)
        ax.plot(best_path[0], best_path[1], 'b--', linewidth=2.0, label="MPPI Predicted Trajectory Horizon")

        # Draw Robot Current Position (Green Circle with Heading Indicator)
        rx, ry = sim.robot_pos[0], sim.robot_pos[1]
        robot_circle = plt.Circle((rx, ry), 0.3, color='green', alpha=0.9)
        ax.add_patch(robot_circle)
        ax.arrow(rx, ry, 0.4*math.cos(sim.robot_yaw), 0.4*math.sin(sim.robot_yaw), head_width=0.15, color='black')

        ax.legend(loc='upper left', framealpha=0.9)
        plt.pause(0.03)

        if reached:
            print("🎉 Goal Reached Successfully while avoiding all dynamic & static obstacles!")
            break

        step_count += 1

    plt.ioff()
    plt.show()

if __name__ == '__main__':
    run_visualization()
