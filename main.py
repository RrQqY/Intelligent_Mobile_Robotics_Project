from flight_environment import FlightEnvironment

import numpy as np

from path_planner import plan_path
from trajectory_generator import generate_trajectory


def save_path_visualization(env, path, save_path="path_visualization.png"):
    """
    Save a 3D visualization (obstacles + path) for report usage.
    This function does not replace env.plot_cylinders(); it is only for saving.
    """
    import matplotlib.pyplot as plt

    path = np.asarray(path, dtype=float)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    cylinders = env.cylinders
    for cx, cy, h, r in cylinders:
        z = np.linspace(0, h, 30)
        theta = np.linspace(0, 2 * np.pi, 30)
        theta, z = np.meshgrid(theta, z)
        x = cx + r * np.cos(theta)
        y = cy + r * np.sin(theta)
        ax.plot_surface(x, y, z, color='skyblue', alpha=0.8)

    ax.set_xlim(0, env.env_width)
    ax.set_ylim(0, env.env_length)
    ax.set_zlim(0, env.env_height)

    ax.plot(path[:, 0], path[:, 1], path[:, 2], linewidth=2)
    ax.scatter(path[0, 0], path[0, 1], path[0, 2], s=40)
    ax.scatter(path[-1, 0], path[-1, 1], path[-1, 2], s=40)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


np.random.seed(0)
env = FlightEnvironment(50)
start = (1,2,0)
goal = (18,18,3)

# --------------------------------------------------------------------------------------------------- #
# Call your path planning algorithm here. 
# The planner should return a collision-free path and store it in the variable `path`. 
# `path` must be an N×3 numpy array, where:
#   - column 1 contains the x-coordinates of all path points
#   - column 2 contains the y-coordinates of all path points
#   - column 3 contains the z-coordinates of all path points
# This `path` array will be provided to the `env` object for visualization.

path = plan_path(env, start, goal, resolution=0.25, epsilon=0.2)

# --------------------------------------------------------------------------------------------------- #


# (Optional) save figures for the written report
save_path_visualization(env, path, save_path="imgs/path_visualization.png")

# show the 3D environment + planned path
env.plot_cylinders(path)

# trajectory generation + plot
generate_trajectory(path, cruise_speed=1.5, dt=0.05, save_figure_path="imgs/trajectory.png", show=True)


# You must manage this entire project using Git. 
# When submitting your assignment, upload the project to a code-hosting platform 
# such as GitHub or GitLab. The repository must be accessible and directly cloneable. 
#
# After cloning, running `python3 main.py` in the project root directory 
# should successfully execute your program and display:
#   1) the 3D path visualization, and
#   2) the trajectory plot.
#
# You must also include the link to your GitHub/GitLab repository in your written report.
