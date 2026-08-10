import heapq
import math
import numpy as np

class AStarPlanner:
    """
    8-connected A* Path Planner working on 2D OccupancyGrid data.
    """
    def __init__(self, occupancy_grid, width, height, resolution, origin_x, origin_y, obstacle_threshold=50):
        self.grid = np.array(occupancy_grid, dtype=np.int8).reshape((height, width))
        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.obstacle_threshold = obstacle_threshold

        # 8-connected movement directions (dx, dy, cost)
        self.movements = [
            (0, 1, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (-1, 0, 1.0),
            (1, 1, math.sqrt(2)),
            (1, -1, math.sqrt(2)),
            (-1, 1, math.sqrt(2)),
            (-1, -1, math.sqrt(2))
        ]

    def world_to_grid(self, wx, wy):
        """Converts world coordinates (meters) to grid indices (col, row)."""
        gx = int((wx - self.origin_x) / self.resolution)
        gy = int((wy - self.origin_y) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx, gy):
        """Converts grid indices (col, row) to world coordinates (meters)."""
        wx = self.origin_x + (gx + 0.5) * self.resolution
        wy = self.origin_y + (gy + 0.5) * self.resolution
        return wx, wy

    def is_valid(self, gx, gy):
        """Checks if grid cell is within bounds and free of obstacles."""
        if 0 <= gx < self.width and 0 <= gy < self.height:
            val = self.grid[gy, gx]
            # Unknown (-1) or cell value >= threshold is considered non-walkable
            return 0 <= val < self.obstacle_threshold
        return False

    def heuristic(self, gx1, gy1, gx2, gy2):
        """Euclidean distance heuristic."""
        return math.hypot(gx2 - gx1, gy2 - gy1)

    def plan(self, start_world, goal_world):
        """
        Executes A* search from start_world (x, y) to goal_world (x, y).
        Returns a list of (x, y) world coordinates.
        """
        start_g = self.world_to_grid(start_world[0], start_world[1])
        goal_g = self.world_to_grid(goal_world[0], goal_world[1])

        if not self.is_valid(start_g[0], start_g[1]):
            # If start cell is occupied, find nearest valid neighbor
            start_g = self._find_nearest_valid(start_g[0], start_g[1])
            if start_g is None:
                return []

        if not self.is_valid(goal_g[0], goal_g[1]):
            goal_g = self._find_nearest_valid(goal_g[0], goal_g[1])
            if goal_g is None:
                return []

        open_set = []
        heapq.heappush(open_set, (0.0, start_g))

        came_from = {}
        g_score = {start_g: 0.0}

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal_g:
                # Reconstruct path
                path_grid = [current]
                while current in came_from:
                    current = came_from[current]
                    path_grid.append(current)
                path_grid.reverse()

                # Convert to world coordinates
                path_world = [self.grid_to_world(gx, gy) for gx, gy in path_grid]
                return path_world

            for dx, dy, cost in self.movements:
                neighbor = (current[0] + dx, current[1] + dy)

                if not self.is_valid(neighbor[0], neighbor[1]):
                    continue

                tentative_g = g_score[current] + cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self.heuristic(neighbor[0], neighbor[1], goal_g[0], goal_g[1])
                    heapq.heappush(open_set, (f_score, neighbor))

        return []

    def _find_nearest_valid(self, gx, gy, max_radius=5):
        """Search outward around an invalid cell to find a valid walkable cell."""
        for r in range(1, max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx, ny = gx + dx, gy + dy
                    if self.is_valid(nx, ny):
                        return (nx, ny)
        return None
