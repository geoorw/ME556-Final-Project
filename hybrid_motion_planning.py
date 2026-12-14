
import json
import numpy as np

from pathlib import Path

from config import (
    UPRIGHT_POSE,
    OBJECT_GRASP_Z
)

from forward_kinematics import (
    forward_kinematics,
    pulses_to_angles
)

from inverse_kinematics import (
    inverse_kinematics,
    angles_to_pulses,
    check_joint_limits
)

from collision_detection import (
    check_collision,
    get_tool_rotation
)

from trajectory_planning import (
    generate_trajectory,
    calculate_tcp_path,
    calculate_path_length
)


# ==================================================
# 1. SETTINGS
# ==================================================

WAYPOINT_FILE = Path("waypoints.json")

REFERENCE_X = 258.0
REFERENCE_Y = 0.0

OBJECT_ORIENTATION = 0.0

GRIPPER_OPEN = 1000
GRIPPER_CLOSED = 1400
GRIPPER_RELEASE = 1200

REFERENCE_GRASP_INDEX = 14

MAX_GRASP_JOINT_CHANGE = 25.0

REFERENCE_ENTRY = [
    0, 1, 2, 7, 8, 9, 10, 11, 12
]

REFERENCE_EXTRACTION = [
    18, 19, 20, 21, 22, 23, 24, 25
]

REFERENCE_PLACEMENT = [
    26, 27, 28, 29, 30,
    31, 32, 33, 34, 35
]

REFERENCE_RETURN = [
    37, 38
]


# ==================================================
# 2. LOAD RECORDED MOVEMENTS
# ==================================================

def load_reference():

    with open(WAYPOINT_FILE, "r") as file:
        recording = json.load(file)

    movements = recording["movements"]

    return {
        movement["movement_index"]: movement
        for movement in movements
    }


def get_reference_angles(reference, index):

    return np.asarray(
        reference[index]["joint_angles"],
        dtype=float
    )


# ==================================================
# 3. CALCULATE ADJUSTED GRASP
# ==================================================

def calculate_grasp(reference, x, y):

    reference_angles = get_reference_angles(
        reference,
        REFERENCE_GRASP_INDEX
    )

    reference_tcp = forward_kinematics(
        reference_angles
    )["tcp"]

    # Apply displacement relative to the
    # demonstrated center-object grasp.

    target = reference_tcp.copy()

    target[0] += x - REFERENCE_X
    target[1] += y - REFERENCE_Y

    reference_pitch = np.sum(
        reference_angles[1:4]
    )

    reference_roll = reference_angles[4]

    candidates = []

    for pitch_offset in [0, -5, 5, -10, 10]:

        pitch = reference_pitch + pitch_offset

        solutions = inverse_kinematics(
            target[0],
            target[1],
            target[2],
            tool_pitch=pitch,
            wrist_roll=reference_roll
        )

        for solution in solutions:

            angles = solution["joint_angles"]

            difference = np.abs(
                angles - reference_angles
            )

            if np.max(difference) > MAX_GRASP_JOINT_CHANGE:
                continue

            score = np.sum(difference)

            candidates.append({
                "joint_angles": angles,
                "target": target,
                "tool_pitch": pitch,
                "wrist_roll": reference_roll,
                "score": score
            })

    if not candidates:
        return None

    candidates.sort(
        key=lambda candidate: candidate["score"]
    )

    return candidates[0]


# ==================================================
# 4. CREATE MOVEMENT COMMAND
# ==================================================

def create_waypoint(
    name,
    angles,
    gripper,
    carrying_object=False
):

    angles = np.asarray(
        angles,
        dtype=float
    )

    servo_positions = angles_to_pulses(
        angles
    )

    servo_positions[1] = gripper

    tcp = forward_kinematics(
        angles
    )["tcp"]

    return {
        "name": name,
        "joint_angles": angles,
        "servo_positions": servo_positions,
        "tcp": tcp,
        "gripper": gripper,
        "carrying_object": carrying_object
    }


# ==================================================
# 5. BUILD HYBRID TRAJECTORY
# ==================================================

def plan_hybrid_motion(x, y, color="red"):

    reference = load_reference()

    grasp = calculate_grasp(
        reference,
        x,
        y
    )

    if grasp is None:

        print("No suitable grasp configuration.")

        return None

    waypoints = []

    grasp_angles = grasp["joint_angles"]

    target_base = grasp_angles[0]

    # ----------------------------------------------
    # ENTRY
    # ----------------------------------------------

    for index in REFERENCE_ENTRY:

        angles = get_reference_angles(
            reference,
            index
        ).copy()

        # Align base after moving shoulder backward.
        if index >= 2:
            angles[0] = target_base

        waypoints.append(
            create_waypoint(
                f"Entry_{index}",
                angles,
                GRIPPER_OPEN
            )
        )

    # ----------------------------------------------
    # DYNAMIC GRASP
    # ----------------------------------------------

    waypoints.append(
        create_waypoint(
            "Grasp",
            grasp_angles,
            GRIPPER_OPEN
        )
    )

    waypoints.append(
        create_waypoint(
            "Close_gripper",
            grasp_angles,
            GRIPPER_CLOSED,
            carrying_object=True
        )
    )

    # ----------------------------------------------
    # EXTRACTION
    # ----------------------------------------------

    for index in REFERENCE_EXTRACTION:

        angles = get_reference_angles(
            reference,
            index
        ).copy()

        if index <= 21:
            angles[0] = target_base

        waypoints.append(
            create_waypoint(
                f"Extraction_{index}",
                angles,
                GRIPPER_CLOSED,
                carrying_object=True
            )
        )

    # ----------------------------------------------
    # PLACEMENT
    # ----------------------------------------------

    for index in REFERENCE_PLACEMENT:

        angles = get_reference_angles(
            reference,
            index
        )

        waypoints.append(
            create_waypoint(
                f"Placement_{index}",
                angles,
                GRIPPER_CLOSED,
                carrying_object=True
            )
        )

    # ----------------------------------------------
    # RELEASE
    # ----------------------------------------------

    dropoff_angles = get_reference_angles(
        reference,
        35
    )

    waypoints.append(
        create_waypoint(
            "Release_object",
            dropoff_angles,
            GRIPPER_RELEASE
        )
    )

    # ----------------------------------------------
    # RETRACTION
    # ----------------------------------------------

    for index in REFERENCE_RETURN:

        angles = get_reference_angles(
            reference,
            index
        )

        waypoints.append(
            create_waypoint(
                f"Retract_{index}",
                angles,
                GRIPPER_RELEASE
            )
        )

    # ----------------------------------------------
    # PROPOSED RETURN TO ZERO
    # ----------------------------------------------

    angles = get_reference_angles(
        reference,
        38
    ).copy()

    # Return wrist, elbow, shoulder, wrist rotation,
    # and finally base, one joint at a time.

    for joint_index in [3, 2, 1, 4, 0]:

        angles[joint_index] = 0.0

        waypoints.append(
            create_waypoint(
                f"Return_joint_{joint_index + 1}",
                angles.copy(),
                GRIPPER_OPEN
            )
        )

    return {
        "color": color,
        "object_position": [x, y],
        "object_orientation": OBJECT_ORIENTATION,
        "grasp": grasp,
        "waypoints": waypoints
    }


# ==================================================
# 6. VALIDATE TRAJECTORY
# ==================================================

def validate_hybrid_motion(plan):

    waypoints = plan["waypoints"]

    grasp_rotation = get_tool_rotation(
        plan["grasp"]["joint_angles"]
    )

    issues = []

    complete_trajectory = []

    for index in range(len(waypoints) - 1):

        start = waypoints[index]
        goal = waypoints[index + 1]

        trajectory = generate_trajectory(
            start["joint_angles"],
            goal["joint_angles"]
        )

        # Include payload throughout a loaded
        # segment, including the release endpoint.

        carrying_object = (
            start["carrying_object"]
            or goal["carrying_object"]
        )

        gripper_open = not carrying_object

        for step, angles in enumerate(trajectory):

            if not check_joint_limits(angles):

                issues.append({
                    "segment": index,
                    "start": start["name"],
                    "goal": goal["name"],
                    "step": step,
                    "reason": "Joint limit violation"
                })

                break

            result = check_collision(
                angles,
                gripper_open=gripper_open,
                carrying_object=carrying_object,
                object_orientation=OBJECT_ORIENTATION,
                grasp_rotation=grasp_rotation
            )

            if result["collision"]:

                issues.append({
                    "segment": index,
                    "start": start["name"],
                    "goal": goal["name"],
                    "step": step,
                    "reason": "Collision detected",
                    "details": result["details"]
                })

                break

        complete_trajectory.extend(
            trajectory.tolist()
        )

    complete_trajectory = np.asarray(
        complete_trajectory
    )

    tcp_path = calculate_tcp_path(
        complete_trajectory
    )

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "trajectory": complete_trajectory,
        "tcp_path": tcp_path,
        "path_length": calculate_path_length(
            tcp_path
        )
    }


# ==================================================
# 7. DISPLAY PLAN
# ==================================================

def display_plan(plan, validation):

    print("\nHYBRID MOTION PLAN")
    print("=" * 70)

    print("Object color:", plan["color"])
    print("Object position:", plan["object_position"])

    print(
        "Grasp target:",
        np.round(plan["grasp"]["target"], 2)
    )

    print(
        "Grasp angles:",
        np.round(plan["grasp"]["joint_angles"], 2)
    )

    print(
        "Grasp pitch:",
        round(plan["grasp"]["tool_pitch"], 2)
    )

    print("\nWAYPOINTS")
    print("-" * 70)

    for index, waypoint in enumerate(
        plan["waypoints"]
    ):

        print(
            f"{index:02d} "
            f"{waypoint['name']:25s} "
            f"TCP: {np.round(waypoint['tcp'], 1)}"
        )

    print("\nVALIDATION RESULTS")
    print("-" * 70)

    print("Valid trajectory:", validation["valid"])

    print(
        "Total waypoints:",
        len(plan["waypoints"])
    )

    print(
        "Total configurations:",
        len(validation["trajectory"])
    )

    print(
        "Path length:",
        round(validation["path_length"], 2),
        "mm"
    )

    print(
        "Flagged segments:",
        len(validation["issues"])
    )

    for issue in validation["issues"]:

        print(
            f"\nSegment {issue['segment']}: "
            f"{issue['start']} -> {issue['goal']}"
        )

        print("Reason:", issue["reason"])

        if "details" in issue:

            print("Details:", issue["details"])


# ==================================================
# 8. TEST HYBRID PLANNER
# ==================================================

if __name__ == "__main__":

    test_positions = [
        (258.0, 0.0),
        (230.0, 0.0),
        (280.0, 0.0),
        (258.0, -40.0),
        (258.0, 40.0)
    ]

    for x, y in test_positions:

        print("\n" + "=" * 70)
        print(f"TEST OBJECT: X={x}, Y={y}")
        print("=" * 70)

        plan = plan_hybrid_motion(
            x,
            y,
            color="red"
        )

        if plan is None:

            print("Planning failed.")

            continue

        validation = validate_hybrid_motion(
            plan
        )

        display_plan(
            plan,
            validation
        )
