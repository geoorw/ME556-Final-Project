
import numpy as np

from config import (
    UPRIGHT_POSE,
    OBJECT_GRASP_Z,
    PRE_GRASP_DISTANCE
)

from forward_kinematics import (
    forward_kinematics,
    pulses_to_angles
)

from inverse_kinematics import (
    inverse_kinematics,
    check_joint_limits
)

from collision_detection import (
    get_tool_rotation,
    check_collision
)

from grasp_planning import generate_grasp_candidates

from trajectory_planning import (
    generate_trajectory,
    validate_trajectory,
    calculate_tcp_path,
    calculate_path_length
)


# ==================================================
# 1. APPROACH PLANNING PARAMETERS
# ==================================================

CARTESIAN_STEP = 2.0

MAX_CARTESIAN_JOINT_CHANGE = 10.0

SHOULDER_BACK_ANGLES = [
    -20.0,
    -30.0,
    -40.0,
    -50.0,
    -60.0,
    -70.0
]

ELBOW_ENTRY_ANGLES = [
    30.0,
    45.0,
    60.0,
    75.0
]

ENTRY_TOOL_PITCHES = [
    75.0,
    90.0,
    105.0,
    120.0
]


# ==================================================
# 2. CALCULATE PRE-GRASP POSITION
# ==================================================

def calculate_pre_grasp_position(grasp_candidate):

    grasp_position = grasp_candidate["target"]

    joint_angles = grasp_candidate["joint_angles"]

    rotation = get_tool_rotation(joint_angles)

    tool_direction = rotation[:, 2]

    pre_grasp_position = (
        grasp_position
        - PRE_GRASP_DISTANCE * tool_direction
    )

    return pre_grasp_position


# ==================================================
# 3. VALIDATE MOVEMENT BETWEEN WAYPOINTS
# ==================================================

def validate_waypoint_path(waypoints):

    complete_trajectory = [
        np.asarray(waypoints[0], dtype=float)
    ]

    for index in range(len(waypoints) - 1):

        start = waypoints[index]
        goal = waypoints[index + 1]

        segment = generate_trajectory(
            start,
            goal
        )

        validation = validate_trajectory(segment)

        if not validation["valid"]:

            return {
                "valid": False,
                "trajectory": None,
                "failed_segment": index + 1,
                "validation": validation
            }

        complete_trajectory.extend(segment[1:])

    return {
        "valid": True,
        "trajectory": np.asarray(complete_trajectory),
        "failed_segment": None,
        "validation": None
    }


# ==================================================
# 4. GENERATE INTERMEDIATE ENTRY WAYPOINTS
# ==================================================

def generate_entry_waypoints(
    start_angles,
    pre_grasp_angles
):

    start_angles = np.asarray(
        start_angles,
        dtype=float
    )

    pre_grasp_angles = np.asarray(
        pre_grasp_angles,
        dtype=float
    )

    target_base = pre_grasp_angles[0]
    target_roll = pre_grasp_angles[4]

    for shoulder_back in SHOULDER_BACK_ANGLES:

        # ------------------------------------------
        # Waypoint 1: Move shoulder backward
        # ------------------------------------------

        shoulder_waypoint = start_angles.copy()

        shoulder_waypoint[1] = shoulder_back

        if not check_joint_limits(shoulder_waypoint):
            continue

        collision = check_collision(
            shoulder_waypoint
        )

        if collision["collision"]:
            continue

        # ------------------------------------------
        # Waypoint 2: Align base and wrist rotation
        # ------------------------------------------

        rotation_waypoint = shoulder_waypoint.copy()

        rotation_waypoint[0] = target_base
        rotation_waypoint[4] = target_roll

        if not check_joint_limits(rotation_waypoint):
            continue

        collision = check_collision(
            rotation_waypoint
        )

        if collision["collision"]:
            continue

        # ------------------------------------------
        # Waypoint 3: Bend elbow forward
        # ------------------------------------------

        for elbow_angle in ELBOW_ENTRY_ANGLES:

            elbow_waypoint = rotation_waypoint.copy()

            elbow_waypoint[2] = elbow_angle

            if not check_joint_limits(elbow_waypoint):
                continue

            collision = check_collision(
                elbow_waypoint
            )

            if collision["collision"]:
                continue

            # --------------------------------------
            # Waypoint 4: Adjust tool pitch
            # --------------------------------------

            for tool_pitch in ENTRY_TOOL_PITCHES:

                entry_waypoint = elbow_waypoint.copy()

                wrist_pitch = (
                    tool_pitch
                    - shoulder_back
                    - elbow_angle
                )

                entry_waypoint[3] = wrist_pitch

                if not check_joint_limits(entry_waypoint):
                    continue

                collision = check_collision(
                    entry_waypoint
                )

                if collision["collision"]:
                    continue

                # ----------------------------------
                # Waypoint 5: Move toward pre-grasp
                # ----------------------------------

                yield [
                    start_angles,
                    shoulder_waypoint.copy(),
                    rotation_waypoint.copy(),
                    elbow_waypoint.copy(),
                    entry_waypoint.copy(),
                    pre_grasp_angles
                ]



def plan_entry_trajectory(
    start_angles,
    pre_grasp_angles
):

    start_angles = np.asarray(
        start_angles,
        dtype=float
    )

    pre_grasp_angles = np.asarray(
        pre_grasp_angles,
        dtype=float
    )

    target_base = pre_grasp_angles[0]
    target_roll = pre_grasp_angles[4]

    # Previously successful entry configuration
    waypoints = [

        start_angles,

        # Move shoulder backward
        np.array([
            start_angles[0],
            -40.0,
            0.0,
            0.0,
            start_angles[4]
        ]),

        # Align base and wrist rotation
        np.array([
            target_base,
            -40.0,
            0.0,
            0.0,
            target_roll
        ]),

        # Bend elbow forward
        np.array([
            target_base,
            -40.0,
            45.0,
            0.0,
            target_roll
        ]),

        # Point gripper toward printer entrance
        np.array([
            target_base,
            -40.0,
            45.0,
            70.0,
            target_roll
        ]),

        # Move to dynamically calculated pre-grasp
        pre_grasp_angles
    ]

    result = validate_waypoint_path(waypoints)

    if result["valid"]:

        print("Default entry trajectory accepted.")

        return {
            "trajectory": result["trajectory"],
            "method": "default_waypoints",
            "waypoints": waypoints
        }

    print("Default entry trajectory rejected.")

    print(
        "Failed segment:",
        result["failed_segment"]
    )

    print(
        "Reason:",
        result["validation"]["reason"]
    )

    for detail in result["validation"]["details"]:
        print(" ", detail)

    # Try alternative waypoints only if necessary
    print("Searching alternative entry waypoints...")

    tested_paths = 0

    for alternative_waypoints in generate_entry_waypoints(
        start_angles,
        pre_grasp_angles
    ):

        tested_paths += 1

        result = validate_waypoint_path(
            alternative_waypoints
        )

        if result["valid"]:

            print(
                "Alternative paths tested:",
                tested_paths
            )

            return {
                "trajectory": result["trajectory"],
                "method": "alternative_waypoints",
                "waypoints": alternative_waypoints
            }

    print("No valid entry trajectory found.")

    return None

# ==================================================
# 6. GENERATE STRAIGHT-LINE CARTESIAN APPROACH
# ==================================================

def generate_cartesian_approach(
    pre_grasp_angles,
    grasp_candidate
):

    pre_grasp_position = forward_kinematics(
        pre_grasp_angles
    )["tcp"]

    grasp_position = grasp_candidate["target"]

    pitch = grasp_candidate["tool_pitch"]
    roll = grasp_candidate["wrist_roll"]

    distance = np.linalg.norm(
        grasp_position - pre_grasp_position
    )

    number_of_steps = max(
        1,
        int(np.ceil(distance / CARTESIAN_STEP))
    )

    cartesian_points = np.linspace(
        pre_grasp_position,
        grasp_position,
        number_of_steps + 1
    )

    trajectory = [
        np.asarray(pre_grasp_angles, dtype=float)
    ]

    previous_angles = trajectory[0]

    for index, point in enumerate(
        cartesian_points[1:],
        start=1
    ):

        solutions = inverse_kinematics(
            *point,
            tool_pitch=pitch,
            wrist_roll=roll
        )

        if not solutions:

            print(
                "Cartesian IK failed at step:",
                index
            )

            return None

        solutions.sort(
            key=lambda solution: np.linalg.norm(
                solution["joint_angles"]
                - previous_angles
            )
        )

        selected_angles = None
        selected_segment = None

        for solution in solutions:

            joint_angles = solution["joint_angles"]

            joint_change = np.max(
                np.abs(
                    joint_angles - previous_angles
                )
            )

            if joint_change > MAX_CARTESIAN_JOINT_CHANGE:
                continue

            segment = generate_trajectory(
                previous_angles,
                joint_angles
            )

            validation = validate_trajectory(segment)

            if validation["valid"]:

                selected_angles = joint_angles
                selected_segment = segment

                break

        if selected_angles is None:

            print(
                "Cartesian approach rejected at step:",
                index
            )

            return None

        trajectory.extend(selected_segment[1:])

        previous_angles = selected_angles

    # Confirm final grasp configuration
    if not np.allclose(
        trajectory[-1],
        grasp_candidate["joint_angles"],
        atol=0.01
    ):

        print("Final IK branch does not match grasp.")

        return None

    return np.asarray(trajectory)


# ==================================================
# 7. PLAN APPROACH FOR ONE GRASP CANDIDATE
# ==================================================

def plan_grasp_approach(
    start_angles,
    grasp_candidate
):

    valid_approaches = []

    pre_grasp_position = calculate_pre_grasp_position(
        grasp_candidate
    )

    pitch = grasp_candidate["tool_pitch"]
    roll = grasp_candidate["wrist_roll"]

    pre_grasp_solutions = inverse_kinematics(
        *pre_grasp_position,
        tool_pitch=pitch,
        wrist_roll=roll
    )

    print(
        "Pre-grasp position:",
        np.round(pre_grasp_position, 2)
    )

    print(
        "Pre-grasp IK solutions:",
        len(pre_grasp_solutions)
    )

    if not pre_grasp_solutions:

        print("FAILED: Pre-grasp IK")

        return valid_approaches

    for solution in pre_grasp_solutions:

        pre_grasp_angles = solution["joint_angles"]

        # ------------------------------------------
        # Check pre-grasp configuration
        # ------------------------------------------

        pre_grasp_collision = check_collision(
            pre_grasp_angles
        )

        if pre_grasp_collision["collision"]:

            print("FAILED: Pre-grasp collision")

            for detail in pre_grasp_collision["details"]:
                print(" ", detail)

            continue

        # ------------------------------------------
        # Validate final Cartesian approach first
        # ------------------------------------------

        approach_trajectory = generate_cartesian_approach(
            pre_grasp_angles,
            grasp_candidate
        )

        if approach_trajectory is None:

            print("FAILED: Cartesian approach")

            continue

        # ------------------------------------------
        # Plan entry trajectory
        # ------------------------------------------

        entry_result = plan_entry_trajectory(
            start_angles,
            pre_grasp_angles
        )

        if entry_result is None:

            print("FAILED: Entry trajectory")

            continue

        entry_trajectory = entry_result["trajectory"]

        # ------------------------------------------
        # Combine entry and Cartesian trajectories
        # ------------------------------------------

        complete_trajectory = np.vstack([
            entry_trajectory,
            approach_trajectory[1:]
        ])

        tcp_path = calculate_tcp_path(
            complete_trajectory
        )

        path_length = calculate_path_length(
            tcp_path
        )

        joint_travel = np.sum(
            np.abs(
                np.diff(
                    complete_trajectory,
                    axis=0
                )
            )
        )

        valid_approaches.append({

            "grasp_candidate": grasp_candidate,

            "pre_grasp_position": pre_grasp_position,

            "pre_grasp_angles": pre_grasp_angles,

            "entry_method": entry_result["method"],

            "entry_waypoints": entry_result["waypoints"],

            "entry_trajectory": entry_trajectory,

            "approach_trajectory": approach_trajectory,

            "complete_trajectory": complete_trajectory,

            "tcp_path": tcp_path,

            "path_length": path_length,

            "joint_travel": joint_travel
        })

    return valid_approaches


# ==================================================
# 8. EVALUATE ALL GRASP CANDIDATES
# ==================================================

def plan_approach(
    start_angles,
    x,
    y,
    object_orientation,
    z=OBJECT_GRASP_Z
):

    grasp_candidates = generate_grasp_candidates(
        x,
        y,
        object_orientation,
        z
    )

    valid_approaches = []

    print(
        "Grasp candidates:",
        len(grasp_candidates)
    )

    for index, candidate in enumerate(
        grasp_candidates,
        start=1
    ):

        print(
            f"\nEvaluating candidate "
            f"{index}/{len(grasp_candidates)}"
        )

        print("-" * 45)

        print("Pitch:", candidate["tool_pitch"])
        print("Roll:", candidate["wrist_roll"])

        approaches = plan_grasp_approach(
            start_angles,
            candidate
        )

        if approaches:

            print("VALID APPROACH FOUND")

            valid_approaches.extend(approaches)

        else:

            print("APPROACH REJECTED")

    valid_approaches.sort(
        key=lambda approach: (
            approach["joint_travel"],
            approach["path_length"],
            approach["grasp_candidate"]["score"]
        )
    )

    return valid_approaches


# ==================================================
# 9. TEST APPROACH PLANNING
# ==================================================

if __name__ == "__main__":

    start_angles = pulses_to_angles(UPRIGHT_POSE)

    x = 300.0
    y = 0.0

    object_orientation = 0.0

    print("\nAPPROACH TRAJECTORY PLANNING")
    print("=" * 50)

    print("Starting angles:", start_angles)

    print(
        "Target:",
        [x, y, OBJECT_GRASP_Z]
    )

    print(
        "Object orientation:",
        object_orientation
    )

    print(
        "Pre-grasp distance:",
        PRE_GRASP_DISTANCE,
        "mm"
    )

    approaches = plan_approach(
        start_angles,
        x,
        y,
        object_orientation
    )

    print("\nAPPROACH PLANNING SUMMARY")
    print("=" * 50)

    print(
        "Valid approaches:",
        len(approaches)
    )

    if approaches:

        best = approaches[0]

        grasp = best["grasp_candidate"]

        print("\nBEST APPROACH")
        print("-" * 45)

        print(
            "Entry method:",
            best["entry_method"]
        )

        print(
            "Tool pitch:",
            grasp["tool_pitch"]
        )

        print(
            "Wrist roll:",
            grasp["wrist_roll"]
        )

        print(
            "Pre-grasp position:",
            np.round(
                best["pre_grasp_position"],
                2
            )
        )

        print(
            "Final grasp angles:",
            np.round(
                grasp["joint_angles"],
                2
            )
        )

        print("\nENTRY WAYPOINTS")
        print("-" * 45)

        for index, waypoint in enumerate(
            best["entry_waypoints"],
            start=1
        ):

            print(
                f"Waypoint {index}:",
                np.round(waypoint, 2)
            )

            tcp = forward_kinematics(
                waypoint
            )["tcp"]

            print(
                "TCP:",
                np.round(tcp, 2)
            )

        print("\nTRAJECTORY STATISTICS")
        print("-" * 45)

        print(
            "Entry configurations:",
            len(best["entry_trajectory"])
        )

        print(
            "Approach configurations:",
            len(best["approach_trajectory"])
        )

        print(
            "Total configurations:",
            len(best["complete_trajectory"])
        )

        print(
            "TCP path length:",
            round(best["path_length"], 2),
            "mm"
        )

        print(
            "Total joint travel:",
            round(best["joint_travel"], 2),
            "degrees"
        )

    else:

        print("\nNo valid approach trajectories found.")
