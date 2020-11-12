import numpy as np
import matplotlib.pyplot as plt

INPUT_FILE = "jeroen_path.txt"


def plot_cylinder_surface(ax, center=[0, 0.7, 0.1], R=0.16, L=1.0):
    """
    Visualize cylinder in matplotlib
    https://stackoverflow.com/a/49311446/6470906
    """
    x = np.linspace(0, L, 50) + center[0]
    theta = np.linspace(np.pi / 2, np.pi, 50)
    theta_grid, x_grid = np.meshgrid(theta, x)
    y_grid = R * np.cos(theta_grid) + center[1]
    z_grid = R * np.sin(theta_grid) + center[2]

    ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.3)


if __name__ == "__main__":
    # read the path data
    # (position), (end-effector normal vector), (tangent vector along path)
    path_data = np.loadtxt(INPUT_FILE)
    xt, yt, zt, nx, ny, nz, tx, ty, tz = path_data

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.quiver(xt, yt, zt, nx, ny, nz, length=0.05)
    ax.quiver(xt, yt, zt, tx, ty, tz, length=0.01, color="red")

    plot_cylinder_surface(ax)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    plt.show()
