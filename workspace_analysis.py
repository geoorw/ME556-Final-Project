
import numpy as np
import matplotlib.pyplot as plt

from config import (
    PLATE_X_MIN,
    PLATE_X_MAX,
    PLATE_Y_MIN,
    PLATE_Y_MAX,
    OBJECT_GRASP_Z,
    OBJECT_WIDTH,
    GRASP_PITCH_MIN,
    GRASP_PITCH_MAX,
    GRASP_PITCH_STEP,
    GRASP_ROLL_MIN,
    GRASP_ROLL_MAX,
    GRASP_ROLL_STEP,
    WORKSPACE_GRID_SPACING
)
from collision_detection import check_collision


from inverse_kinematics import inverse_kinematics


# ==================================================
# 1. GENERATE TOOL PITCH ANGLES
# ==================================================

def generate_pitch_angles():

    return np.arange(
        GRASP_PITCH_MIN,
        GRASP_PITCH_MAX + 0.001,
        GRASP_PITCH_STEP
    )



def evaluate_grasp_position(x, y):

    valid_solutions = []

    pitch_angles = generate_pitch_angles()

    roll_angles = np.arange(
        GRASP_ROLL_MIN,
        GRASP_ROLL_MAX + 0.001,
        GRASP_ROLL_STEP
    )

    for pitch in pitch_angles:

        for roll in roll_angles:

            solutions = inverse_kinematics(
                x,
                y,
                OBJECT_GRASP_Z,
                tool_pitch=pitch,
                wrist_roll=roll
            )

            for solution in solutions:

                collision_result = check_collision(
                    solution["joint_angles"],
                    gripper_open=True,
                    carrying_object=False
                )

                if collision_result["collision"]:
                    continue

                valid_solutions.append({
                    "tool_pitch": pitch,
                    "wrist_roll": roll,
                    "joint_angles": solution["joint_angles"],
                    "servo_positions": solution["servo_positions"]
                })

    return valid_solutions



# ==================================================
# 3. GENERATE BUILD PLATE GRID
# ==================================================

def generate_workspace_grid():

    # Keep the object center within the build plate
    # for an axis-aligned square object.
    offset = OBJECT_WIDTH / 2

    x_values = np.arange(
        PLATE_X_MIN + offset,
        PLATE_X_MAX - offset + 0.001,
        WORKSPACE_GRID_SPACING
    )

    y_values = np.arange(
        PLATE_Y_MIN + offset,
        PLATE_Y_MAX - offset + 0.001,
        WORKSPACE_GRID_SPACING
    )

    return x_values, y_values


# ==================================================
# 4. ANALYZE GRASPING WORKSPACE
# ==================================================

def analyze_workspace():

    x_values, y_values = generate_workspace_grid()

    results = []

    for x in x_values:

        for y in y_values:

            solutions = evaluate_grasp_position(x, y)

            valid_pitches = sorted(set(
                solution["tool_pitch"]
                for solution in solutions
            ))

            results.append({
                "x": x,
                "y": y,
                "z": OBJECT_GRASP_Z,
                "reachable": len(solutions) > 0,
                "number_of_solutions": len(solutions),
                "number_of_pitches": len(valid_pitches),
                "valid_pitches": valid_pitches,
                "solutions": solutions
            })

    return results


# ==================================================
# 5. VISUALIZE GRASPING WORKSPACE
# ==================================================

def visualize_workspace(results):

    fig, ax = plt.subplots(figsize=(10, 9))

    reachable = [
        result for result in results
        if result["reachable"]
    ]

    unreachable = [
        result for result in results
        if not result["reachable"]
    ]

    # Build plate outline
    plate_x = [
        PLATE_X_MIN,
        PLATE_X_MAX,
        PLATE_X_MAX,
        PLATE_X_MIN,
        PLATE_X_MIN
    ]

    plate_y = [
        PLATE_Y_MIN,
        PLATE_Y_MIN,
        PLATE_Y_MAX,
        PLATE_Y_MAX,
        PLATE_Y_MIN
    ]

    ax.plot(
        plate_y,
        plate_x,
        color="black",
        linewidth=2,
        label="Build plate"
    )

    # Unreachable positions
    if unreachable:

        ax.scatter(
            [r["y"] for r in unreachable],
            [r["x"] for r in unreachable],
            color="red",
            marker="x",
            s=30,
            label="No IK solution"
        )

    # Reachable positions
    if reachable:

        scatter = ax.scatter(
            [r["y"] for r in reachable],
            [r["x"] for r in reachable],
            c=[r["number_of_pitches"] for r in reachable],
            cmap="viridis",
            s=45,
            label="Reachable"
        )

        colorbar = fig.colorbar(scatter, ax=ax)

        colorbar.set_label(
            "Number of valid tool pitch angles"
        )

    # Robot base
    ax.scatter(
        0,
        0,
        color="blue",
        marker="o",
        s=150,
        label="Robot base"
    )

    ax.set_xlabel("Y Position (mm)")
    ax.set_ylabel("X Position (mm)")

    ax.set_title(
        f"Grasping Workspace at Z = "
        f"{OBJECT_GRASP_Z:.2f} mm"
    )

    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()


# ==================================================
# 6. TEST WORKSPACE ANALYSIS
# ==================================================

if __name__ == "__main__":

    results = analyze_workspace()

    total_positions = len(results)

    reachable_positions = sum(
        result["reachable"]
        for result in results
    )

    unreachable_positions = (
        total_positions - reachable_positions
    )

    coverage = (
        100 * reachable_positions / total_positions
    )

    print("\nGRASPING WORKSPACE ANALYSIS")
    print("=" * 45)

    print("Grasp height:", OBJECT_GRASP_Z, "mm")
    print("Grid spacing:", WORKSPACE_GRID_SPACING, "mm")

    print(
        "Tool pitch range:",
        GRASP_PITCH_MIN,
        "to",
        GRASP_PITCH_MAX,
        "degrees"
    )

    print("Total positions:", total_positions)
    print("Reachable positions:", reachable_positions)
    print("Unreachable positions:", unreachable_positions)

    print(
        "Kinematic workspace coverage:",
        round(coverage, 2),
        "%"
    )

    visualize_workspace(results)
