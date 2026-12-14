
import numpy as np

from config import (
    OBJECT_GRASP_Z,
    GRASP_PITCH_MIN,
    GRASP_PITCH_MAX,
    GRASP_PITCH_STEP,
    GRASP_ROLL_MIN,
    GRASP_ROLL_MAX,
    GRASP_ROLL_STEP
)

from inverse_kinematics import inverse_kinematics

from collision_detection import (
    check_collision,
    get_tool_rotation
)


# ==================================================
# 1. GRASP PLANNING PARAMETERS
# ==================================================

MAX_ALIGNMENT_ERROR = 10.0
MAX_VERTICAL_TILT = 10.0


# ==================================================
# 2. GENERATE OBJECT GRASP AXES
# ==================================================

def get_object_grasp_axes(object_orientation):

    theta = np.radians(object_orientation)

    axis_1 = np.array([
        np.cos(theta),
        np.sin(theta),
        0.0
    ])

    axis_2 = np.array([
        -np.sin(theta),
        np.cos(theta),
        0.0
    ])

    return [axis_1, axis_2]


# ==================================================
# 3. DETERMINE GRIPPER CLOSING AXIS
# ==================================================

def get_gripper_closing_axis(joint_angles):

    rotation = get_tool_rotation(joint_angles)

    # Local X axis represents the closing direction
    closing_axis = rotation[:, 0]

    return closing_axis


# ==================================================
# 4. CALCULATE GRASP ALIGNMENT ERROR
# ==================================================

def calculate_grasp_alignment(
    joint_angles,
    object_orientation
):

    closing_axis = get_gripper_closing_axis(
        joint_angles
    )

    object_axes = get_object_grasp_axes(
        object_orientation
    )

    # Calculate vertical inclination
    vertical_tilt = np.degrees(
        np.arcsin(
            np.clip(abs(closing_axis[2]), 0.0, 1.0)
        )
    )

    # Project closing axis onto horizontal plane
    horizontal_axis = closing_axis.copy()

    horizontal_axis[2] = 0.0

    horizontal_norm = np.linalg.norm(
        horizontal_axis
    )

    if horizontal_norm < 1e-8:

        return {
            "alignment_error": 90.0,
            "vertical_tilt": 90.0,
            "grasp_axis": None
        }

    horizontal_axis /= horizontal_norm

    alignment_errors = []

    for object_axis in object_axes:

        dot_product = abs(
            np.dot(horizontal_axis, object_axis)
        )

        error = np.degrees(
            np.arccos(
                np.clip(dot_product, 0.0, 1.0)
            )
        )

        alignment_errors.append(error)

    best_axis = int(np.argmin(alignment_errors))

    return {
        "alignment_error": alignment_errors[best_axis],
        "vertical_tilt": vertical_tilt,
        "grasp_axis": best_axis + 1
    }


# ==================================================
# 5. GENERATE GRASP CANDIDATES
# ==================================================

def generate_grasp_candidates(
    x,
    y,
    object_orientation,
    z=OBJECT_GRASP_Z
):

    candidates = []

    pitch_angles = np.arange(
        GRASP_PITCH_MIN,
        GRASP_PITCH_MAX + 0.001,
        GRASP_PITCH_STEP
    )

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
                z,
                tool_pitch=pitch,
                wrist_roll=roll
            )

            for solution in solutions:

                joint_angles = solution["joint_angles"]

                # Evaluate grasp alignment
                alignment = calculate_grasp_alignment(
                    joint_angles,
                    object_orientation
                )



                if (
                    alignment["vertical_tilt"]
                    > MAX_VERTICAL_TILT
                ):
                    continue

                # Check open gripper configuration
                open_collision = check_collision(
                    joint_angles,
                    gripper_open=True,
                    carrying_object=False
                )

                if open_collision["collision"]:
                    continue

                # Check nominal closed configuration
                closed_collision = check_collision(
                    joint_angles,
                    gripper_open=False,
                    carrying_object=False
                )

                if closed_collision["collision"]:
                    continue

                # Lower score indicates better alignment
                score = (
                    0.25 * alignment["alignment_error"]
                    + alignment["vertical_tilt"]
                )

                candidates.append({

                    "target": np.array([x, y, z]),

                    "object_orientation": object_orientation,

                    "tool_pitch": pitch,

                    "wrist_roll": roll,

                    "joint_angles": joint_angles,

                    "servo_positions": solution["servo_positions"],

                    "alignment_error": alignment["alignment_error"],

                    "vertical_tilt": alignment["vertical_tilt"],

                    "grasp_axis": alignment["grasp_axis"],

                    "score": score
                })

    # Sort candidates by alignment quality
    candidates.sort(
        key=lambda candidate: candidate["score"]
    )

    return candidates


# ==================================================
# 6. SELECT BEST GRASP
# ==================================================

def select_best_grasp(
    x,
    y,
    object_orientation,
    z=OBJECT_GRASP_Z
):

    candidates = generate_grasp_candidates(
        x,
        y,
        object_orientation,
        z
    )

    if not candidates:
        return None

    return candidates[0]


# ==================================================
# 7. TEST GRASP PLANNING
# ==================================================


# ==================================================
# 7. TEST MULTIPLE GRASP SCENARIOS
# ==================================================

if __name__ == "__main__":

    test_cases = [
        (300.0, 0.0, 0.0),
        (300.0, 0.0, 15.0),
        (300.0, 0.0, 30.0),
        (300.0, 0.0, 45.0),
        (250.0, 50.0, 25.0),
        (250.0, -50.0, 35.0),
        (180.0, 0.0, 20.0)
    ]

    print("\nMULTIPLE GRASP SCENARIO TEST")
    print("=" * 50)

    successful_cases = 0

    for index, (x, y, orientation) in enumerate(
        test_cases,
        start=1
    ):

        candidates = generate_grasp_candidates(
            x,
            y,
            orientation
        )

        print(f"\nTest Case {index}")
        print("-" * 40)

        print(f"Position: ({x}, {y}, {OBJECT_GRASP_Z})")
        print(f"Object orientation: {orientation} degrees")
        print(f"Valid candidates: {len(candidates)}")

        if candidates:

            successful_cases += 1

            best = candidates[0]

            print("Best pitch:", best["tool_pitch"])
            print("Best roll:", best["wrist_roll"])

            print(
                "Alignment error:",
                round(best["alignment_error"], 2)
            )

            print(
                "Vertical tilt:",
                round(best["vertical_tilt"], 2)
            )

            print(
                "Grasp score:",
                round(best["score"], 2)
            )

        else:

            print("NO VALID GRASP FOUND")

    print("\nTEST SUMMARY")
    print("=" * 50)

    print("Total test cases:", len(test_cases))
    print("Successful cases:", successful_cases)

    print(
        "Success rate:",
        round(
            100 * successful_cases / len(test_cases),
            2
        ),
        "%"
    )
