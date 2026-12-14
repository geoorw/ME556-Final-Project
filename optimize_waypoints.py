
import json
import numpy as np

from pathlib import Path

from forward_kinematics import (
    forward_kinematics,
    pulses_to_angles
)

from collision_detection import check_collision

from trajectory_planning import generate_trajectory

from inverse_kinematics import check_joint_limits


# ==================================================
# 1. SETTINGS
# ==================================================

INPUT_FILE = Path("waypoints.json")
OUTPUT_FILE = Path("optimized_waypoints.json")

MAX_PULSE_CHANGE = 400

# Essential configurations selected from
# the demonstrated trajectory.

MAJOR_WAYPOINTS = {
    0: "Upright",
    2: "Shoulder backward",
    7: "Elbow preparation",
    10: "Wrist preparation",
    14: "Grasp position",
    17: "Close gripper",
    18: "Initial extraction",
    19: "Further extraction",
    20: "Elbow adjustment",
    21: "Transfer preparation",
    25: "Rotate toward tabletop",
    28: "Above tabletop",
    35: "Placement position",
    36: "Release object",
    38: "Retract from tabletop"
}


# ==================================================
# 2. LOAD RECORDING
# ==================================================

def load_recording():

    with open(INPUT_FILE, "r") as file:
        recording = json.load(file)

    movements = {}

    for movement in recording["movements"]:

        index = movement["movement_index"]

        positions = {
            int(key): int(value)
            for key, value in
            movement["servo_positions"].items()
        }

        movements[index] = positions

    return movements


# ==================================================
# 3. IDENTIFY CHANGED SERVOS
# ==================================================

def changed_servos(start, goal):

    return [
        servo_id
        for servo_id in range(1, 7)
        if start[servo_id] != goal[servo_id]
    ]


# ==================================================
# 4. CHECK DEMONSTRATED SINGLE-JOINT SHORTCUT
# ==================================================

def demonstrated_shortcut(recording, start, end):

    initial = recording[start]
    final = recording[end]

    changed = changed_servos(initial, final)

    if len(changed) != 1:
        return False

    servo_id = changed[0]

    # All other servos must have remained fixed
    # throughout the original recorded interval.

    for index in range(start, end + 1):

        for other_id in range(1, 7):

            if other_id == servo_id:
                continue

            if (
                recording[index][other_id]
                != initial[other_id]
            ):
                return False

    return True


# ==================================================
# 5. CREATE WAYPOINT
# ==================================================

def create_waypoint(name, positions, major=False):

    angles = pulses_to_angles(positions)

    tcp = forward_kinematics(angles)["tcp"]

    return {
        "name": name,
        "servo_positions": positions.copy(),
        "joint_angles": angles.tolist(),
        "tcp": tcp.tolist(),
        "major_waypoint": major
    }


# ==================================================
# 6. INTERPOLATE SINGLE-SERVO MOVEMENT
# ==================================================

def interpolate_movement(start, goal, name):

    changed = changed_servos(start, goal)

    if not changed:
        return []

    if len(changed) != 1:

        raise ValueError(
            "Multi-servo shortcut is not permitted."
        )

    servo_id = changed[0]

    difference = (
        goal[servo_id] - start[servo_id]
    )

    steps = int(
        np.ceil(
            abs(difference) / MAX_PULSE_CHANGE
        )
    )

    pulses = np.linspace(
        start[servo_id],
        goal[servo_id],
        steps + 1
    )

    waypoints = []

    for index, pulse in enumerate(pulses[1:]):

        positions = start.copy()

        positions[servo_id] = int(round(pulse))

        final_step = index == steps - 1

        waypoint_name = (
            name if final_step
            else f"{name}_intermediate_{index + 1}"
        )

        waypoints.append(
            create_waypoint(
                waypoint_name,
                positions,
                major=final_step
            )
        )

    return waypoints


# ==================================================
# 7. OPTIMIZE RECORDED TRAJECTORY
# ==================================================

def optimize_trajectory(recording):

    indices = sorted(MAJOR_WAYPOINTS)

    optimized = [
        create_waypoint(
            "Upright",
            recording[0],
            major=True
        )
    ]

    for start, end in zip(
        indices[:-1],
        indices[1:]
    ):

        name = MAJOR_WAYPOINTS[end]

        print(f"\n{name}: {start} -> {end}")

        if demonstrated_shortcut(
            recording,
            start,
            end
        ):

            print(
                "Removing redundant "
                "single-servo waypoints."
            )

            optimized.extend(
                interpolate_movement(
                    recording[start],
                    recording[end],
                    name
                )
            )

        else:

            print(
                "Retaining demonstrated "
                "movement order."
            )

            for index in range(start + 1, end + 1):

                final_step = index == end

                waypoint_name = (
                    name if final_step
                    else f"Intermediate_{index}"
                )

                optimized.append(
                    create_waypoint(
                        waypoint_name,
                        recording[index],
                        major=final_step
                    )
                )

    return optimized


# ==================================================
# 8. VALIDATE OPTIMIZED TRAJECTORY
# ==================================================

def validate_trajectory(waypoints):

    issues = []

    grasp_angles = None

    from collision_detection import get_tool_rotation

    for waypoint in waypoints:

        if waypoint["name"] == "Grasp position":

            grasp_angles = np.asarray(
                waypoint["joint_angles"]
            )

            break

    grasp_rotation = get_tool_rotation(grasp_angles)

    carrying_object = False

    for index in range(1, len(waypoints)):

        start = waypoints[index - 1]
        goal = waypoints[index]

        start_angles = start["joint_angles"]
        goal_angles = goal["joint_angles"]

        trajectory = generate_trajectory(
            start_angles,
            goal_angles
        )

        # Conservatively model the payload during
        # closure and until release is completed.

        loaded_segment = (
            carrying_object
            or goal["name"] == "Close gripper"
            or (
                goal["servo_positions"][1] > 1000
                and start["servo_positions"][1]
                < goal["servo_positions"][1]
            )
        )

        for angles in trajectory:

            if not check_joint_limits(angles):

                issues.append({
                    "start": start["name"],
                    "goal": goal["name"],
                    "reason": "Joint limit violation"
                })

                break

            result = check_collision(
                angles,
                gripper_open=not loaded_segment,
                carrying_object=loaded_segment,
                object_orientation=0.0,
                grasp_rotation=grasp_rotation
            )

            if result["collision"]:

                issues.append({
                    "start": start["name"],
                    "goal": goal["name"],
                    "reason": "Collision detected",
                    "details": result["details"]
                })

                break

        if goal["name"] == "Close gripper":
            carrying_object = True

        if goal["name"] == "Release object":
            carrying_object = False

    return issues


# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

def display_results(waypoints, issues):

    print("\nOPTIMIZED TRAJECTORY")
    print("=" * 70)

    for index, waypoint in enumerate(waypoints):

        marker = (
            "MAJOR"
            if waypoint["major_waypoint"]
            else "intermediate"
        )

        tcp = np.round(waypoint["tcp"], 1)

        print(
            f"{index:02d} "
            f"{waypoint['name']:35s} "
            f"{marker:15s} "
            f"TCP: {tcp}"
        )

    major_count = sum(
        waypoint["major_waypoint"]
        for waypoint in waypoints
    )

    print("\nOPTIMIZATION SUMMARY")
    print("=" * 70)

    print("Original configurations: 39")
    print("Optimized configurations:", len(waypoints))
    print("Major waypoints:", major_count)
    print("Intermediate waypoints:",
          len(waypoints) - major_count)

    reduction = (
        1 - len(waypoints) / 39
    ) * 100

    print(
        f"Waypoint reduction: {reduction:.1f}%"
    )

    print("\nCOLLISION VALIDATION")
    print("=" * 70)

    print("Valid trajectory:", len(issues) == 0)
    print("Flagged segments:", len(issues))

    for issue in issues:

        print(
            f"\n{issue['start']} "
            f"-> {issue['goal']}"
        )

        print(issue["reason"])
        print(issue.get("details", []))


# ==================================================
# 10. MAIN
# ==================================================

def main():

    recording = load_recording()

    waypoints = optimize_trajectory(recording)

    issues = validate_trajectory(waypoints)

    display_results(waypoints, issues)

    output = {
        "original_waypoint_count": len(recording),
        "optimized_waypoint_count": len(waypoints),
        "collision_valid": len(issues) == 0,
        "collision_issues": issues,
        "waypoints": waypoints
    }

    with open(OUTPUT_FILE, "w") as file:

        json.dump(output, file, indent=4)

    print(f"\nSaved to {OUTPUT_FILE}")

    print("No servo commands transmitted.")


if __name__ == "__main__":

    main()
