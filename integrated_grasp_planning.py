
import json
import numpy as np

from pathlib import Path

from inverse_kinematics import inverse_kinematics
from forward_kinematics import forward_kinematics
from collision_detection import check_collision


DETECTION_FILE = Path("detected_objects.json")
REFERENCE_FILE = Path("reference_grasp.json")
OUTPUT_FILE = Path("integrated_grasps.json")

COLOR_ORDER = ["red", "orange", "blue"]

PITCH_OFFSETS = [0, -5, 5, -10, 10]


def load_json(path):

    with open(path, "r") as file:
        return json.load(file)


def plan_grasp(obj, reference):

    object_position = np.array(
        obj["grasp_position"],
        dtype=float
    )

    grasp_offset = np.array(
        reference["grasp_offset"],
        dtype=float
    )

    reference_angles = np.array(
        reference["joint_angles"],
        dtype=float
    )

    target = object_position + grasp_offset

    reference_pitch = reference["tool_pitch"]
    wrist_roll = reference["wrist_roll"]

    candidates = []

    for offset in PITCH_OFFSETS:

        pitch = reference_pitch + offset

        solutions = inverse_kinematics(
            target[0],
            target[1],
            target[2],
            pitch,
            wrist_roll
        )

        for solution in solutions:

            angles = np.array(
                solution["joint_angles"],
                dtype=float
            )

            pulses = {
                int(k): int(v)
                for k, v in
                solution["servo_positions"].items()
            }

            pulses[1] = 1000

            holding_pulses = pulses.copy()
            holding_pulses[1] = 1400

            tcp = np.array(
                forward_kinematics(angles)["tcp"]
            )

            joint_difference = (
                angles - reference_angles
            )

            joint_distance = float(
                np.linalg.norm(joint_difference)
            )

            position_error = float(
                np.linalg.norm(tcp - target)
            )

            collision = check_collision(
                angles,
                gripper_open=True,
                carrying_object=False
            )

            score = (
                joint_distance
                + 2 * abs(offset)
            )

            candidates.append({
                "color": obj["color"],
                "object_position":
                    object_position.tolist(),
                "object_orientation":
                    obj["orientation"],
                "corrected_target":
                    target.tolist(),
                "joint_angles":
                    angles.tolist(),
                "joint_difference":
                    joint_difference.tolist(),
                "servo_positions": pulses,
                "holding_servo_positions":
                    holding_pulses,
                "tcp": tcp.tolist(),
                "tool_pitch": pitch,
                "wrist_roll": wrist_roll,
                "position_error": position_error,
                "joint_distance": joint_distance,
                "collision": bool(
                    collision["collision"]
                ),
                "collision_details":
                    collision["details"],
                "score": score
            })

    if not candidates:
        return None, 0

    candidates.sort(
        key=lambda candidate: (
            candidate["collision"],
            candidate["score"]
        )
    )

    return candidates[0], len(candidates)


def display_grasp(grasp, count):

    print("\n" + "=" * 60)

    print("COLOR:", grasp["color"].upper())

    print("IK candidates:", count)

    print(
        "Detected position:",
        np.round(grasp["object_position"], 2)
    )

    print(
        "Corrected target:",
        np.round(grasp["corrected_target"], 2)
    )

    print(
        "Calculated TCP:",
        np.round(grasp["tcp"], 2)
    )

    print(
        "Tool pitch:",
        grasp["tool_pitch"]
    )

    print(
        "Joint angles:",
        np.round(grasp["joint_angles"], 2)
    )

    print(
        "Difference from reference:",
        np.round(grasp["joint_difference"], 2)
    )

    print(
        "Position error:",
        round(grasp["position_error"], 4),
        "mm"
    )

    print("\nGRASP SERVO POSITIONS")

    for servo_id in range(1, 7):

        print(
            f"Servo {servo_id}:",
            grasp["servo_positions"][servo_id]
        )

    print(
        "\nCollision detected:",
        grasp["collision"]
    )

    if grasp["collision"]:

        for detail in grasp["collision_details"]:

            print("WARNING:", detail)


def main():

    detection = load_json(DETECTION_FILE)
    reference = load_json(REFERENCE_FILE)

    if not reference.get(
        "grasp_contact_confirmed"
    ):

        raise RuntimeError(
            "Reference grasp not physically verified."
        )

    objects = {
        obj["color"]: obj
        for obj in detection["objects"]
        if obj["vision_ready"]
    }

    results = []

    print("INTEGRATED GRASP PLANNING")
    print("Planning only. No robot movements.")

    print(
        "\nReference grasp offset:",
        np.round(reference["grasp_offset"], 2)
    )

    for color in COLOR_ORDER:

        if color not in objects:

            print(color, "not detected.")

            continue

        grasp, count = plan_grasp(
            objects[color],
            reference
        )

        if grasp is None:

            print(
                "\nNo IK solution for",
                color
            )

            continue

        display_grasp(grasp, count)

        results.append(grasp)

    collision_free = sum(
        not grasp["collision"]
        for grasp in results
    )

    output = {
        "detection_timestamp":
            detection["timestamp"],
        "reference_grasp_offset":
            reference["grasp_offset"],
        "requested_order": COLOR_ORDER,
        "planned_count": len(results),
        "collision_free_grasp_count":
            collision_free,
        "execution_authorized": False,
        "grasps": results
    }

    with open(OUTPUT_FILE, "w") as file:

        json.dump(output, file, indent=4)

    print("\n" + "=" * 60)
    print("PLANNING SUMMARY")

    print(
        "Objects detected:",
        len(objects)
    )

    print(
        "Grasps calculated:",
        len(results)
    )

    print(
        "Collision-free grasp configurations:",
        collision_free
    )

    print("Saved:", OUTPUT_FILE)

    print("No robot movements commanded.")


if __name__ == "__main__":

    main()
