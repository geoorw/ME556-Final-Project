
import numpy as np

from config import (
    UPRIGHT_POSE,
    TRAJECTORY_ANGLE_STEP
)

from forward_kinematics import (
    forward_kinematics,
    pulses_to_angles
)

from inverse_kinematics import (
    inverse_kinematics,
    check_joint_limits,
    angles_to_pulses
)

from collision_detection import check_collision


# ==================================================
# 1. GENERATE JOINT SPACE TRAJECTORY
# ==================================================

def generate_trajectory(start_angles, goal_angles):

    start_angles = np.asarray(start_angles, dtype=float)
    goal_angles = np.asarray(goal_angles, dtype=float)

    # Angular displacement of each joint
    displacement = goal_angles - start_angles

    # Largest angular displacement
    max_displacement = np.max(np.abs(displacement))

    # Number of intermediate configurations
    number_of_steps = max(
        1,
        int(np.ceil(
            max_displacement / TRAJECTORY_ANGLE_STEP
        ))
    )

    # Linear interpolation
    trajectory = np.linspace(
        start_angles,
        goal_angles,
        number_of_steps + 1
    )

    return trajectory


# ==================================================
# 2. VALIDATE TRAJECTORY
# ==================================================

def validate_trajectory(trajectory):

    for index, joint_angles in enumerate(trajectory):

        # Check joint limits
        if not check_joint_limits(joint_angles):

            return {
                "valid": False,
                "failed_step": index,
                "reason": "Joint limit violation",
                "details": []
            }

        # Check for collisions
        result = check_collision(joint_angles)

        if result["collision"]:

            return {
                "valid": False,
                "failed_step": index,
                "reason": "Collision detected",
                "details": result["details"]
            }

    return {
        "valid": True,
        "failed_step": None,
        "reason": None,
        "details": []
    }


# ==================================================
# 3. CALCULATE TRAJECTORY TCP POSITIONS
# ==================================================

def calculate_tcp_path(trajectory):

    tcp_path = []

    for joint_angles in trajectory:

        positions = forward_kinematics(joint_angles)

        tcp_path.append(positions["tcp"])

    return np.array(tcp_path)


# ==================================================
# 4. CALCULATE TRAJECTORY LENGTH
# ==================================================

def calculate_path_length(tcp_path):

    differences = np.diff(tcp_path, axis=0)

    distances = np.linalg.norm(
        differences,
        axis=1
    )

    return np.sum(distances)


# ==================================================
# 5. PLAN TRAJECTORY TO TARGET
# ==================================================

def plan_trajectory(
    start_angles,
    x,
    y,
    z,
    tool_pitch,
    wrist_roll=0.0
):

    solutions = inverse_kinematics(
        x,
        y,
        z,
        tool_pitch,
        wrist_roll
    )

    results = []

    for index, solution in enumerate(solutions, start=1):

        goal_angles = solution["joint_angles"]

        trajectory = generate_trajectory(
            start_angles,
            goal_angles
        )

        validation = validate_trajectory(trajectory)

        tcp_path = calculate_tcp_path(trajectory)

        path_length = calculate_path_length(tcp_path)

        results.append({
            "solution": index,
            "valid": validation["valid"],
            "trajectory": trajectory,
            "tcp_path": tcp_path,
            "path_length": path_length,
            "goal_angles": goal_angles,
            "goal_pulses": angles_to_pulses(goal_angles),
            "validation": validation
        })

    return results


# ==================================================
# 6. TEST TRAJECTORY PLANNING
# ==================================================

if __name__ == "__main__":

    start_angles = pulses_to_angles(UPRIGHT_POSE)

    target = [250.0, 0.0, 230.0]

    results = plan_trajectory(
        start_angles,
        target[0],
        target[1],
        target[2],
        tool_pitch=90.0,
        wrist_roll=0.0
    )

    print("\nTRAJECTORY PLANNING TEST")
    print("=" * 45)

    print("Starting angles:", start_angles)
    print("Target TCP:", target)
    print("IK solutions:", len(results))

    valid_trajectories = []

    for result in results:

        print(f"\nSOLUTION {result['solution']}")
        print("-" * 40)

        print(
            "Number of configurations:",
            len(result["trajectory"])
        )

        print(
            "TCP path length:",
            round(result["path_length"], 2),
            "mm"
        )

        if result["valid"]:

            print("TRAJECTORY VALID IN MODEL")

            valid_trajectories.append(result)

        else:

            print("TRAJECTORY REJECTED")

            validation = result["validation"]

            print("Reason:", validation["reason"])

            print(
                "Failed configuration:",
                validation["failed_step"]
            )

            for detail in validation["details"]:

                print(
                    f'{detail["link"]} intersects '
                    f'{detail["obstacle"]}'
                )

    print("\nTRAJECTORY SUMMARY")
    print("=" * 45)

    print(
        "Valid trajectories:",
        len(valid_trajectories)
    )

    if valid_trajectories:

        best = min(
            valid_trajectories,
            key=lambda result: result["path_length"]
        )

        print("Selected solution:", best["solution"])

        print(
            "Selected path length:",
            round(best["path_length"], 2),
            "mm"
        )

        print("Destination pulses:", best["goal_pulses"])

    else:

        print("No valid direct trajectory found.")
