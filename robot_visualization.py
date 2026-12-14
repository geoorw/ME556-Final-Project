
import numpy as np
import matplotlib.pyplot as plt

from config import (
    PLATE_X_MIN,
    PLATE_X_MAX,
    PLATE_Y_MIN,
    PLATE_Y_MAX,
    PLATE_HEIGHT,
    MAX_THEORETICAL_HEIGHT,
    PRINTER_X_MIN,
    PRINTER_X_MAX,
    PRINTER_Y_MIN,
    PRINTER_Y_MAX,
    PRINTER_Z_MIN,
    PRINTER_Z_MAX
)

from mpl_toolkits.mplot3d.art3d import Poly3DCollection


from forward_kinematics import forward_kinematics
from inverse_kinematics import inverse_kinematics


# ==================================================
# 1. DRAW BUILD PLATE
# ==================================================

def draw_build_plate(ax):

    x = np.array([
        [PLATE_X_MIN, PLATE_X_MAX],
        [PLATE_X_MIN, PLATE_X_MAX]
    ])

    y = np.array([
        [PLATE_Y_MIN, PLATE_Y_MIN],
        [PLATE_Y_MAX, PLATE_Y_MAX]
    ])

    z = np.full((2, 2), PLATE_HEIGHT)

    ax.plot_surface(
        x, y, z,
        color="gray",
        alpha=0.4
    )


# ==================================================
# DRAW PRINTER ENCLOSURE
# ==================================================

def draw_printer_enclosure(ax):

    xmin = PRINTER_X_MIN
    xmax = PRINTER_X_MAX

    ymin = PRINTER_Y_MIN
    ymax = PRINTER_Y_MAX

    zmin = PRINTER_Z_MIN
    zmax = PRINTER_Z_MAX

    # Eight enclosure vertices
    vertices = np.array([
        [xmin, ymin, zmin],  # 0
        [xmax, ymin, zmin],  # 1
        [xmax, ymax, zmin],  # 2
        [xmin, ymax, zmin],  # 3
        [xmin, ymin, zmax],  # 4
        [xmax, ymin, zmax],  # 5
        [xmax, ymax, zmax],  # 6
        [xmin, ymax, zmax]   # 7
    ])

    # Printer walls
    # Front face intentionally excluded
    faces = [
        [0, 1, 5, 4],  # Right wall
        [3, 2, 6, 7],  # Left wall
        [1, 2, 6, 5],  # Rear wall
        [4, 5, 6, 7],  # Upper boundary
        [0, 1, 2, 3]   # Lower boundary
    ]

    for face in faces:

        surface = Poly3DCollection(
            [vertices[face]],
            facecolor="lightgray",
            edgecolor="gray",
            linewidth=0.8,
            alpha=0.12
        )

        ax.add_collection3d(surface)

    # Highlight front opening
    opening = vertices[[0, 3, 7, 4, 0]]

    ax.plot(
        opening[:, 0],
        opening[:, 1],
        opening[:, 2],
        color="black",
        linewidth=2.5,
        label="Printer opening"
    )

    ax.text(
        xmin,
        0,
        zmax + 10,
        "Printer opening",
        fontsize=9
    )

# ==================================================
# 2. DRAW ROBOT
# ==================================================

def draw_robot(ax, joint_angles, color, label):

    positions = forward_kinematics(joint_angles)

    joint_order = [
        "base",
        "shoulder",
        "elbow",
        "wrist",
        "wrist_rotation",
        "tcp"
    ]

    points = np.array([
        positions[name] for name in joint_order
    ])

    ax.plot(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        color=color,
        linewidth=4,
        marker="o",
        markersize=7,
        label=label
    )

    for name, point in zip(joint_order, points):

        ax.text(
            point[0],
            point[1],
            point[2] + 8,
            name,
            fontsize=8,
            color=color
        )

    return positions


# ==================================================
# 3. DRAW TARGET TCP
# ==================================================

def draw_target(ax, target):

    ax.scatter(
        target[0],
        target[1],
        target[2],
        color="red",
        marker="*",
        s=180,
        label="Target TCP"
    )


# ==================================================
# 4. CONFIGURE 3D DISPLAY
# ==================================================

def configure_axes(ax):

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")

    ax.set_xlim(-400, 400)
    ax.set_ylim(-400, 400)
    ax.set_zlim(0, 500)

    # Maintain equal physical scale along all axes
    ax.set_box_aspect((800, 800, 500))

    ax.view_init(elev=25, azim=-60)

    ax.grid(True)
    ax.legend()


# ==================================================
# 5. MAIN VISUALIZATION
# ==================================================

if __name__ == "__main__":

    target = np.array([
        250.0,
        0.0,
        230.0
    ])

    tool_pitch = 90.0
    wrist_roll = 0.0

    solutions = inverse_kinematics(
        target[0],
        target[1],
        target[2],
        tool_pitch,
        wrist_roll
    )

    if not solutions:
        print("No valid inverse kinematics solutions.")
        raise SystemExit

    fig = plt.figure(figsize=(12, 9))

    ax = fig.add_subplot(111, projection="3d")

    draw_build_plate(ax)
    draw_build_plate(ax)
    draw_printer_enclosure(ax)

    colors = ["blue", "orange", "green", "purple"]

    for i, solution in enumerate(solutions):

        draw_robot(
            ax,
            solution["joint_angles"],
            colors[i % len(colors)],
            f"Solution {i + 1}"
        )

    draw_target(ax, target)

    configure_axes(ax)

    ax.set_title(
        "ME556 - Robot Inverse Kinematics Visualization"
    )

    plt.tight_layout()
    plt.show()
