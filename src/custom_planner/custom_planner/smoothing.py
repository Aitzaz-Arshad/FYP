import math
import numpy as np

def shortcut_path(path, is_valid_fn, step_size=0.05):
    """
    Raycast line-of-sight shortcutting to eliminate unnecessary waypoints.
    """
    if len(path) <= 2:
        return path

    smoothed = [path[0]]
    curr_idx = 0

    while curr_idx < len(path) - 1:
        next_idx = len(path) - 1
        found = False

        while next_idx > curr_idx + 1:
            p1 = path[curr_idx]
            p2 = path[next_idx]

            # Line of sight check between p1 and p2
            if line_of_sight(p1, p2, is_valid_fn, step_size):
                smoothed.append(p2)
                curr_idx = next_idx
                found = True
                break
            next_idx -= 1

        if not found:
            curr_idx += 1
            smoothed.append(path[curr_idx])

    return smoothed

def line_of_sight(p1, p2, is_valid_fn, step_size=0.05):
    """Checks line of sight between two 2D points with step_size resolution."""
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist < 1e-6:
        return True

    steps = int(math.ceil(dist / step_size))
    for i in range(steps + 1):
        t = i / float(steps)
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        if not is_valid_fn(x, y):
            return False
    return True

def smooth_trajectory_bspline(path, num_points=100):
    """
    Interpolates a list of (x, y) waypoints into a smooth parametric B-spline curve.
    """
    if len(path) < 3:
        return path

    path_arr = np.array(path)
    x = path_arr[:, 0]
    y = path_arr[:, 1]

    # Calculate cumulative distance along path
    distances = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    u = np.insert(np.cumsum(distances), 0, 0)
    
    if u[-1] == 0:
        return path

    u_norm = u / u[-1]
    u_fine = np.linspace(0, 1, num_points)

    # Quadratic/Cubic polynomial interpolation
    degree = min(3, len(path) - 1)
    
    try:
        from scipy.interpolate import make_interp_spline
        spl_x = make_interp_spline(u_norm, x, k=degree)
        spl_y = make_interp_spline(u_norm, y, k=degree)
        x_smooth = spl_x(u_fine)
        y_smooth = spl_y(u_fine)
        return list(zip(x_smooth, y_smooth))
    except ImportError:
        # Fallback linear interpolation if scipy is unavailable
        x_smooth = np.interp(u_fine, u_norm, x)
        y_smooth = np.interp(u_fine, u_norm, y)
        return list(zip(x_smooth, y_smooth))
