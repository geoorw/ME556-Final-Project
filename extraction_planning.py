
import numpy as np

from config import (
    UPRIGHT_POSE,
    OBJECT_GRASP_Z,
    PLATE_HEIGHT,
    PRINTER_X_MIN,
    PAYLOAD_LENGTH,
    PAYLOAD_WIDTH,
    PAYLOAD_HEIGHT,
    PAYLOAD_SAFETY_MARGIN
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
    check_collision,
    get_tool_rotation,
    get_gripper_geometry
)

from trajectory_planning import generate_trajectory

from approach_planning import plan_approach


# ==================================================
# 1. EXTRACTION PARAMETERS
# ==================================================

CARTESIAN_STEP = 5.0

MAX_JOINT_CHANGE = 15.0

EXTRACTION_HEIGHT_OFFSETS = [
    0.0,
    20.0,
    40.0,
    60.0,
    80.0,
    100.0,
    120.0
]


# ==================================================
# 2. PAYLOAD GEOMETRY
# ==================================================

def get_payload_geometry(
    joint_angles,
    grasp_rotation,
    object_orientation
):

    theta = np.radians(object_orientation)

    initial_rotation = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta),  np.cos(theta), 0],
        [0, 0, 1]
    ])

    payload_rotation = (
        get_tool_rotation(joint_angles)
        @ grasp_rotation.T
        @ initial_rotation
    )

    center = forward_kinematics(
        joint_angles
    )["tcp"]

    dimensions = np.array([
        PAYLOAD_LENGTH,
        PAYLOAD_WIDTH,
        PAYLOAD_HEIGHT
    ])

    extent = (
        np.abs(payload_rotation)
        @ (dimensions / 2)
    )

    return {
        "center": center,
        "minimum": center - extent,
        "maximum": center + extent
    }


# ==================================================
# 3. CHECK PAYLOAD COLLISIONS
# ==================================================

def validate_loaded_configuration(
    joint_angles,
    grasp_rotation,
    object_orientation
):

    if not check_joint_limits(joint_angles):
        return False

    payload = get_payload_geometry(
        joint_angles,
        grasp_rotation,
        object_orientation
    )

    result = check_collision(
        joint_angles,
        gripper_open=False,
        carrying_object=True,
        object_orientation=object_orientation,
        grasp_rotation=grasp_rotation
    )

    for detail in result["details"]:

        # Permit support contact without penetration
        if (
            detail["link"] == "carried_object"
            and detail["obstacle"] in [
                "build_plate",
                "lower_boundary"
            ]
            and payload["minimum"][2]
                >= PLATE_HEIGHT - 0.001
            and payload["minimum"][2]
                < PLATE_HEIGHT + PAYLOAD_SAFETY_MARGIN
        ):
            continue

        return False

    return True


# ==================================================
# 4. CHECK LOADED TRAJECTORY
# ==================================================

def validate_loaded_trajectory(
    trajectory,
    grasp_rotation,
    object_orientation
):

    for joint_angles in trajectory:

        if not validate_loaded_configuration(
            joint_angles,
            grasp_rotation,
            object_orientation
        ):
            return False

    return True


# ==================================================
# 5. CHECK PRINTER CLEARANCE
# ==================================================

def outside_printer(
    joint_angles,
    grasp_rotation,
    object_orientation
):

    payload = get_payload_geometry(
        joint_angles,
        grasp_rotation,
        object_orientation
    )

    if (
        payload["maximum"][0]
        + PAYLOAD_SAFETY_MARGIN
        >= PRINTER_X_MIN
    ):
        return False

    components = get_gripper_geometry(
        joint_angles,
        gripper_open=False
    )

    for component in components.values():

        center = np.asarray(
            component["center"]
        )

        dimensions = np.asarray(
            component["dimensions"]
        )

        rotation = component["rotation"]

        extent = (
            np.abs(rotation)
            @ (dimensions / 2)
        )

        if (
            center[0] + extent[0]
            + PAYLOAD_SAFETY_MARGIN
            >= PRINTER_X_MIN
        ):
            return False

    return True


# ==================================================
# 6. GENERATE LOADED CARTESIAN MOVEMENT
# ==================================================

def generate_loaded_movement(
    start_angles,
    target_position,
    pitch,
    roll,
    grasp_rotation,
    object_orientation
):

    start_position = forward_kinematics(
        start_angles
    )["tcp"]

    distance = np.linalg.norm(
        target_position - start_position
    )

    steps = max(
        1,
        int(np.ceil(distance / CARTESIAN_STEP))
    )

    points = np.linspace(
        start_position,
        target_position,
        steps + 1
    )

    trajectory = [
        np.asarray(start_angles, dtype=float)
    ]

    previous_angles = trajectory[0]

    for point in points[1:]:

        solutions = inverse_kinematics(
            *point,
            tool_pitch=pitch,
            wrist_roll=roll
        )

        solutions.sort(
            key=lambda solution: np.linalg.norm(
                solution["joint_angles"]
                - previous_angles
            )
        )

        selected_segment = None

        for solution in solutions:

            angles = solution["joint_angles"]

            if np.max(
                np.abs(angles - previous_angles)
            ) > MAX_JOINT_CHANGE:
                continue

            segment = generate_trajectory(
                previous_angles,
                angles
            )

            if validate_loaded_trajectory(
                segment,
                grasp_rotation,
                object_orientation
            ):

                selected_segment = segment

                break

        if selected_segment is None:
            return None

        trajectory.extend(
            selected_segment[1:]
        )

        previous_angles = selected_segment[-1]

    return np.asarray(trajectory)


# ==================================================
# 7. PLAN EXTRACTION
# ==================================================

def plan_extraction(approach):

    grasp = approach["grasp_candidate"]

    grasp_angles = grasp["joint_angles"]

    grasp_rotation = get_tool_rotation(
        grasp_angles
    )

    object_orientation = grasp[
        "object_orientation"
    ]

    pitch = grasp["tool_pitch"]
    roll = grasp["wrist_roll"]

    # Reverse only the final Cartesian approach
    initial_retraction = approach[
        "approach_trajectory"
    ][::-1]

    if not validate_loaded_trajectory(
        initial_retraction,
        grasp_rotation,
        object_orientation
    ):

        print("Initial retraction rejected.")

        return None

    print("Initial retraction accepted.")

    pre_grasp_angles = initial_retraction[-1]

    pre_grasp_position = forward_kinematics(
        pre_grasp_angles
    )["tcp"]

    # Preserve the radial direction of the arm
    base_angle = np.radians(
        pre_grasp_angles[0]
    )

    radial_direction = np.array([
        np.cos(base_angle),
        np.sin(base_angle),
        0.0
    ])

    initial_radius = np.hypot(
        pre_grasp_position[0],
        pre_grasp_position[1]
    )

    for height_offset in EXTRACTION_HEIGHT_OFFSETS:

        extraction_z = (
            pre_grasp_position[2]
            + height_offset
        )

        print(
            "Testing extraction height:",
            round(extraction_z, 2)
        )

        lift_position = pre_grasp_position.copy()

        lift_position[2] = extraction_z

        lift = generate_loaded_movement(
            pre_grasp_angles,
            lift_position,
            pitch,
            roll,
            grasp_rotation,
            object_orientation
        )

        if lift is None:

            print("  Lift rejected.")

            continue

        trajectory = list(initial_retraction)

        trajectory.extend(lift[1:])

        current_angles = lift[-1]

        radius = initial_radius

        # Withdraw incrementally toward robot base
        while radius > 0:

            radius = max(
                0.0,
                radius - CARTESIAN_STEP
            )

            target = radius * radial_direction

            target[2] = extraction_z

            movement = generate_loaded_movement(
                current_angles,
                target,
                pitch,
                roll,
                grasp_rotation,
                object_orientation
            )

            if movement is None:

                print(
                    "  Withdrawal rejected at:",
                    np.round(target, 2)
                )

                break

            trajectory.extend(movement[1:])

            current_angles = movement[-1]

            if outside_printer(
                current_angles,
                grasp_rotation,
                object_orientation
            ):

                print("OBJECT CLEAR OF PRINTER")

                return np.asarray(trajectory)

    return None


# ==================================================
# 8. TEST EXTRACTION PLANNING
# ==================================================

if __name__ == "__main__":

    start_angles = pulses_to_angles(
        UPRIGHT_POSE
    )

    approaches = plan_approach(
        start_angles,
        300.0,
        0.0,
        0.0
    )

    print("\nEXTRACTION PLANNING")
    print("=" * 50)

    successful_extraction = None

    for index, approach in enumerate(
        approaches,
        start=1
    ):

        grasp = approach["grasp_candidate"]

        print(f"\nTesting approach {index}")

        print("Pitch:", grasp["tool_pitch"])
        print("Roll:", grasp["wrist_roll"])

        extraction = plan_extraction(approach)

        if extraction is not None:

            successful_extraction = extraction

            print("\nVALID EXTRACTION FOUND")

            print(
                "Extraction configurations:",
                len(extraction)
            )

            print(
                "Final joint angles:",
                np.round(extraction[-1], 2)
            )

            print(
                "Final TCP:",
                np.round(
                    forward_kinematics(
                        extraction[-1]
                    )["tcp"],
                    2
                )
            )

            break

    if successful_extraction is None:

        print("\nNO VALID EXTRACTION FOUND")
