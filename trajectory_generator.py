"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.interpolate import CubicSpline


def generate_trajectory(path, cruise_speed=1.5, dt=0.05, save_figure_path="trajectory.png", show=True):
    """
    Generate a smooth trajectory passing through all path waypoints.

    Args:
        path: N×3 numpy array
        cruise_speed: nominal speed for time allocation (m/s)
        dt: trajectory sampling period (s)

    Returns:
        t: (M,) time stamps
        traj: (M,3) positions corresponding to t
        t_wp: (N,) time stamps for waypoints
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        raise ValueError("`path` must be an N×3 array with N>=2.")

    seg = np.diff(path, axis=0)
    seg_dist = np.linalg.norm(seg, axis=1)

    # time allocation: proportional to distance with a minimum dwell to avoid duplicate times
    seg_time = seg_dist / max(float(cruise_speed), 1e-6)
    seg_time = np.maximum(seg_time, 0.2)
    t_wp = np.concatenate([[0.0], np.cumsum(seg_time)])
    T = float(t_wp[-1])

    t = np.arange(0.0, T + dt, dt)

    # clamped end conditions reduce overshoot in many cases
    cs_x = CubicSpline(t_wp, path[:, 0], bc_type="clamped")
    cs_y = CubicSpline(t_wp, path[:, 1], bc_type="clamped")
    cs_z = CubicSpline(t_wp, path[:, 2], bc_type="clamped")

    x = cs_x(t)
    y = cs_y(t)
    z = cs_z(t)
    traj = np.vstack([x, y, z]).T

    # visualization
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    labels = ["x (m)", "y (m)", "z (m)"]
    data = [x, y, z]
    wp_data = [path[:, 0], path[:, 1], path[:, 2]]

    for k in range(3):
        axes[k].plot(t, data[k])
        axes[k].scatter(t_wp, wp_data[k], s=20)
        axes[k].set_ylabel(labels[k])
        axes[k].grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    axes[-1].set_xlabel("t (s)")
    fig.tight_layout()
    if save_figure_path is not None:
        fig.savefig(save_figure_path, dpi=200)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return t, traj, t_wp
