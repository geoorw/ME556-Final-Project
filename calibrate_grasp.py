
import cv2
import json
import time
import serial
import argparse
import numpy as np

from pathlib import Path

from config import (
    PORT,
    BAUD_RATE,
    SERIAL_TIMEOUT,
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    SERVO_NAMES
)

from model_based_detection import ModelBasedDetector
from coordinate_transform import robot_to_pixel
from servo_control import move_servo

from forward_kinematics import (
    forward_kinematics,
    pulses_to_angles
)

from execute_trajectory import (
    load_trajectory,
    get_positions,
    positions_match
)


# ==================================================
# 1. SETTINGS
# ==================================================

OUTPUT_FILE = Path("reference_grasp.json")
OBJECT_FILE = Path("reference_object.json")

MOVE_DURATION = 2000
MAX_ADJUSTMENT = 50
POSITION_TOLERANCE = 10

REFERENCE_X = 258.0
REFERENCE_Y = 0.0

REFERENCE_POSITION_TOLERANCE = 5.0
REFERENCE_ORIENTATION_TOLERANCE = 5.0

SERVO_LIMITS = {
    1: (500, 1400),
    2: (500, 2500),
    3: (500, 2500),
    4: (500, 2500),
    5: (500, 2500),
    6: (500, 2500)
}


# ==================================================
# 2. CONFIRMATION FUNCTION
# ==================================================

def confirm(prompt):

    while True:

        answer = input(prompt).strip().lower()

        if answer == "y":
            return True

        if answer == "n":
            return False

        print("Please enter y or n.")


# ==================================================
# 3. CAMERA DETECTION
# ==================================================

def detect_reference_object():

    camera = cv2.VideoCapture(
        CAMERA_ID,
        cv2.CAP_AVFOUNDATION
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT_PIXELS
    )

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            "Camera could not open."
        )

    detector = ModelBasedDetector()

    print("\nREFERENCE OBJECT DETECTION")
    print("=" * 60)

    print("Place one object near X=258, Y=0.")
    print("Keep the object facing forward.")
    print("Press S to save a stable detection.")
    print("Press Q to quit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:

                raise RuntimeError(
                    "Camera frame unavailable."
                )

            if frame.shape[:2] != (
                CAMERA_HEIGHT_PIXELS,
                CAMERA_WIDTH
            ):

                raise RuntimeError(
                    "Camera resolution differs "
                    "from calibration."
                )

            detector.process_frame(frame)

            objects = detector.get_ready_objects()

            display = frame.copy()

            for obj in objects:

                x = float(obj["x"])
                y = float(obj["y"])

                orientation = float(
                    obj["orientation"]
                )

                top_z = float(
                    obj["top_center"][2]
                )

                pixel = robot_to_pixel(
                    x, y, top_z
                )

                u, v = np.asarray(pixel).reshape(2)

                center = (
                    int(round(u)),
                    int(round(v))
                )

                cv2.circle(
                    display,
                    center,
                    7,
                    (0, 255, 0),
                    -1
                )

                label = (
                    f"{obj['color']} "
                    f"X:{x:.1f} "
                    f"Y:{y:.1f} "
                    f"A:{orientation:.1f}"
                )

                cv2.putText(
                    display,
                    label,
                    (center[0] + 10, center[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(
                "Reference Grasp Calibration",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                return None

            if key == ord("s"):

                objects = detector.get_ready_objects()

                if len(objects) != 1:

                    print(
                        "Exactly one stable object "
                        "is required."
                    )

                    continue

                obj = objects[0]

                distance = np.hypot(
                    obj["x"] - REFERENCE_X,
                    obj["y"] - REFERENCE_Y
                )

                if distance > REFERENCE_POSITION_TOLERANCE:

                    print(
                        "Object is too far from "
                        "the reference position."
                    )

                    print(
                        "Distance:",
                        round(distance, 2)
                    )

                    continue

                orientation_error = abs(
                    (float(obj["orientation"]) + 45)
                    % 90 - 45
                )

                if (
                    orientation_error
                    > REFERENCE_ORIENTATION_TOLERANCE
                ):

                    print(
                        "Align object facing forward."
                    )

                    continue

                reference = {
                    "color": obj["color"],

                    "x": float(obj["x"]),

                    "y": float(obj["y"]),

                    "orientation": float(
                        obj["orientation"]
                    ),

                    "top_center": np.asarray(
                        obj["top_center"]
                    ).tolist(),

                    "grasp_position": np.asarray(
                        obj["grasp_position"]
                    ).tolist(),

                    "position_std": float(
                        obj["position_std"]
                    ),

                    "orientation_std": float(
                        obj["orientation_std"]
                    )
                }

                with open(OBJECT_FILE, "w") as file:

                    json.dump(
                        reference,
                        file,
                        indent=4
                    )

                print("\nREFERENCE OBJECT DETECTED")

                print(
                    json.dumps(
                        reference,
                        indent=4
                    )
                )

                print(
                    "\nObject coordinates saved to:",
                    OBJECT_FILE
                )

                return reference

    finally:

        camera.release()
        cv2.destroyAllWindows()


# ==================================================
# 4. SIMPLIFIED ENTRY TRAJECTORY
# ==================================================

def move_to_grasp(robot):

    waypoints, issues = load_trajectory()

    required_waypoints = [
        "Upright",
        "Shoulder backward",
        "Elbow preparation",
        "Wrist preparation",
        "Grasp position_intermediate_1",
        "Grasp position"
    ]

    entry = []

    for name in required_waypoints:

        matches = [
            waypoint
            for waypoint in waypoints
            if waypoint["name"] == name
        ]

        if len(matches) != 1:

            raise RuntimeError(
                f"Missing or duplicate waypoint: {name}"
            )

        entry.append(matches[0])

    # Explicit limits for consolidated movements.

    movement_limits = {
        "Elbow preparation": 490,
        "Wrist preparation": 600
    }

    movement_durations = {
        "Elbow preparation": 6000,
        "Wrist preparation": 6000
    }

    expected = entry[0]["servo_positions"].copy()

    current = get_positions(robot)

    if not positions_match(current, expected):

        print("\nIncorrect starting configuration.")

        print("Required:", expected)
        print("Current:", current)

        return False

    print("\nSIMPLIFIED ENTRY TRAJECTORY")
    print("=" * 60)

    print("Total movements:", len(entry) - 1)

    print(
        "Upper-boundary collision warnings "
        "remain unresolved."
    )

    for index, waypoint in enumerate(
        entry[1:], start=1
    ):

        name = waypoint["name"]

        target = waypoint["servo_positions"]

        current = get_positions(robot)

        if not positions_match(current, expected):

            print("Unexpected servo positions.")

            print("Expected:", expected)
            print("Current:", current)

            return False

        changed = [
            servo_id
            for servo_id in range(1, 7)
            if expected[servo_id] != target[servo_id]
        ]

        if len(changed) != 1:

            print("Invalid single-servo movement.")

            return False

        servo_id = changed[0]

        for i in range(1, 7):

            minimum, maximum = SERVO_LIMITS[i]

            if not minimum <= target[i] <= maximum:

                print("Servo limit exceeded.")

                return False

        difference = abs(
            target[servo_id] - current[servo_id]
        )

        limit = movement_limits.get(name, 400)

        if difference > limit:

            print("Movement limit exceeded.")

            return False

        duration = movement_durations.get(
            name, 3000
        )

        print("\n" + "=" * 60)

        print(f"MOVEMENT {index}: {name}")

        print(
            SERVO_NAMES[servo_id],
            current[servo_id],
            "->",
            target[servo_id]
        )

        print(
            "Target TCP:",
            np.round(waypoint["tcp"], 2)
        )

        print(
            "Duration:",
            duration / 1000,
            "seconds"
        )

        # Preserve collision warnings from
        # removed intermediate configurations.

        relevant_goals = [name]

        if name == "Elbow preparation":

            relevant_goals.append(
                "Elbow preparation_intermediate_1"
            )

        if name == "Wrist preparation":

            relevant_goals.append(
                "Wrist preparation_intermediate_1"
            )

        for issue in issues:

            if issue["goal"] in relevant_goals:

                print("COLLISION MODEL WARNING:")

                print(
                    issue.get("details", [])
                )

        if not confirm(
            "Confirm entire movement path "
            "is clear (y/n): "
        ):

            print("Entry stopped.")

            return False

        move_servo(
            robot,
            servo_id,
            target[servo_id],
            duration
        )

        time.sleep(
            duration / 1000 + 0.5
        )

        actual = get_positions(robot)

        if not positions_match(actual, target):

            print("Servo readback mismatch.")

            print("Expected:", target)
            print("Actual:", actual)

            return False

        if not confirm(
            "Movement completed safely (y/n): "
        ):

            print("Entry stopped.")

            return False

        expected = target.copy()

    print("\nGRASP POSITION REACHED")

    print("Gripper remains open.")

    print("Starting manual calibration.")

    return True


# ==================================================
# 5. DISPLAY CURRENT CONFIGURATION
# ==================================================

def display_configuration(positions):

    angles = pulses_to_angles(positions)

    tcp = forward_kinematics(angles)["tcp"]

    pitch = float(
        np.sum(angles[1:4])
    )

    print("\nCURRENT CONFIGURATION")
    print("=" * 60)

    for servo_id in range(1, 7):

        print(
            f"{servo_id}: "
            f"{SERVO_NAMES[servo_id]:20s} "
            f"{positions[servo_id]}"
        )

    print(
        "\nJoint angles:",
        np.round(angles, 2)
    )

    print(
        "TCP:",
        np.round(tcp, 2)
    )

    print(
        "Tool pitch:",
        round(pitch, 2)
    )

    print(
        "Wrist rotation:",
        round(angles[4], 2)
    )


# ==================================================
# 6. SAVE REFERENCE GRASP
# ==================================================

def save_reference(
    positions,
    reference_object,
    holding_positions=None
):

    angles = pulses_to_angles(positions)

    tcp = forward_kinematics(angles)["tcp"]

    object_center = np.asarray(
        reference_object["grasp_position"]
    )

    offset = tcp - object_center

    data = {
        "reference_object": reference_object,

        "servo_positions": positions,

        "joint_angles": angles.tolist(),

        "tcp": tcp.tolist(),

        "tool_pitch": float(
            np.sum(angles[1:4])
        ),

        "wrist_roll": float(
            angles[4]
        ),

        "grasp_offset": offset.tolist(),

        "holding_servo_positions":
            holding_positions,

        "grasp_contact_confirmed":
            holding_positions is not None,

        "loaded_extraction_verified": False
    }

    with open(OUTPUT_FILE, "w") as file:

        json.dump(
            data,
            file,
            indent=4
        )

    print("\nREFERENCE GRASP SAVED")
    print("=" * 60)

    print(
        json.dumps(
            data,
            indent=4
        )
    )

    print("\nFile:", OUTPUT_FILE)


# ==================================================
# 7. MANUAL SERVO ADJUSTMENT
# ==================================================

def calibrate_grasp(robot, reference_object):

    print("\nMANUAL GRASP CALIBRATION")
    print("=" * 60)

    print("Enter servo ID and pulse adjustment.")

    print("Example: 5 20")
    print("Example: 3 -10")

    print(
        "Maximum adjustment:",
        MAX_ADJUSTMENT,
        "pulses."
    )

    print("\nCommands:")

    print("p = display current configuration")
    print("s = save aligned open-gripper pose")
    print("g = save confirmed gripping position")
    print("q = quit without further movement")

    open_grasp = None

    # Recover a previously saved open grasp
    # only if it belongs to this reference object.

    if OUTPUT_FILE.exists():

        with open(OUTPUT_FILE, "r") as file:

            saved = json.load(file)

        if saved.get("reference_object") == reference_object:

            if confirm(
                "Reuse previously saved open "
                "grasp configuration (y/n): "
            ):

                open_grasp = {
                    int(key): int(value)
                    for key, value in
                    saved["servo_positions"].items()
                }

    while True:

        positions = get_positions(robot)

        display_configuration(positions)

        command = input(
            "\nEnter command: "
        ).strip().lower()

        # ------------------------------------------
        # Quit
        # ------------------------------------------

        if command == "q":

            print("Calibration stopped.")

            return

        # ------------------------------------------
        # Display current positions
        # ------------------------------------------

        if command == "p":

            continue

        # ------------------------------------------
        # Save open grasp
        # ------------------------------------------

        if command == "s":

            if confirm(
                "Confirm object has not moved and "
                "open gripper is correctly aligned "
                "(y/n): "
            ):

                open_grasp = positions.copy()

                save_reference(
                    open_grasp,
                    reference_object
                )

            continue

        # ------------------------------------------
        # Save confirmed gripping configuration
        # ------------------------------------------

        if command == "g":

            if open_grasp is None:

                print(
                    "Save the open grasp first "
                    "using command s."
                )

                continue

            if any(
                abs(
                    positions[i] - open_grasp[i]
                ) > POSITION_TOLERANCE
                for i in range(2, 7)
            ):

                print(
                    "Arm configuration changed "
                    "since saving the open grasp."
                )

                continue

            if positions[1] <= open_grasp[1]:

                print(
                    "Gripper has not closed "
                    "relative to the saved pose."
                )

                continue

            if confirm(
                "Confirm secure grip without "
                "excessive pressure (y/n): "
            ):

                save_reference(
                    open_grasp,
                    reference_object,
                    holding_positions=positions.copy()
                )

                print(
                    "Grip recorded. Loaded extraction "
                    "has not yet been verified."
                )

            continue

        # ------------------------------------------
        # Parse manual servo command
        # ------------------------------------------

        try:

            servo_id, adjustment = map(
                int,
                command.split()
            )

        except ValueError:

            print("Invalid command.")

            print("Example: 5 20")

            continue

        if servo_id not in SERVO_LIMITS:

            print("Invalid servo ID.")

            continue

        if abs(adjustment) > MAX_ADJUSTMENT:

            print(
                "Adjustment exceeds",
                MAX_ADJUSTMENT,
                "pulses."
            )

            continue

        if adjustment == 0:

            continue

        target = (
            positions[servo_id] + adjustment
        )

        minimum, maximum = SERVO_LIMITS[servo_id]

        if not minimum <= target <= maximum:

            print("Servo pulse limit exceeded.")

            continue

        # ------------------------------------------
        # Calculate proposed configuration
        # ------------------------------------------

        proposed = positions.copy()

        proposed[servo_id] = target

        angles = pulses_to_angles(proposed)

        tcp = forward_kinematics(angles)["tcp"]

        current_angles = pulses_to_angles(
            positions
        )

        current_tcp = forward_kinematics(
            current_angles
        )["tcp"]

        tcp_change = tcp - current_tcp

        print("\nPROPOSED MOVEMENT")
        print("=" * 60)

        print(
            SERVO_NAMES[servo_id],
            positions[servo_id],
            "->",
            target
        )

        print(
            "Predicted TCP:",
            np.round(tcp, 2)
        )

        print(
            "TCP change:",
            np.round(tcp_change, 2)
        )

        print(
            "Predicted pitch:",
            round(
                float(np.sum(angles[1:4])),
                2
            )
        )

        print(
            "Manual adjustment is not "
            "collision-certified."
        )

        # ------------------------------------------
        # Confirm movement
        # ------------------------------------------

        if not confirm(
            "Confirm entire movement is clear "
            "(y/n): "
        ):

            print("Movement cancelled.")

            continue

        # ------------------------------------------
        # Execute movement
        # ------------------------------------------

        move_servo(
            robot,
            servo_id,
            target,
            MOVE_DURATION
        )

        time.sleep(
            MOVE_DURATION / 1000 + 0.5
        )

        actual = get_positions(robot)

        if not positions_match(actual, proposed):

            print("Servo readback mismatch.")

            print("Expected:", proposed)
            print("Actual:", actual)

            print(
                "Calibration stopped. "
                "Verify physical configuration."
            )

            return

        # Invalid input will repeat the prompt
        # instead of terminating the script.

        if not confirm(
            "Movement completed safely (y/n): "
        ):

            print("Calibration stopped.")

            return


# ==================================================
# 8. MAIN PROGRAM
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume manual calibration without entry."
    )

    args = parser.parse_args()

    # ----------------------------------------------
    # Resume an existing calibration
    # ----------------------------------------------

    if args.resume:

        print("\nRESUME GRASP CALIBRATION")

        if not OBJECT_FILE.exists():

            print(
                "Reference object file not found."
            )

            print(
                "The original camera measurement "
                "is required."
            )

            return

        with open(OBJECT_FILE, "r") as file:

            reference_object = json.load(file)

        print("\nSaved reference object:")

        print(
            json.dumps(
                reference_object,
                indent=4
            )
        )

        print(
            "The entry trajectory will be skipped."
        )

        if not confirm(
            "Confirm object and camera calibration "
            "have not changed since detection "
            "(y/n): "
        ):

            return

    # ----------------------------------------------
    # Start a new calibration
    # ----------------------------------------------

    else:

        reference_object = detect_reference_object()

        if reference_object is None:

            return

    # ----------------------------------------------
    # Workspace confirmation
    # ----------------------------------------------

    print("\nBefore continuing:")

    print("Keep printer idle.")
    print("Keep hands outside movement area.")
    print("Verify robot and build plate are secured.")
    print("Verify the object is loose and upright.")
    print("Keep power cutoff accessible.")

    if not confirm(
        "Confirm workspace is ready (y/n): "
    ):

        return

    # ----------------------------------------------
    # Connect to robot
    # ----------------------------------------------

    try:

        with serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=SERIAL_TIMEOUT
        ) as robot:

            time.sleep(2)

            if args.resume:

                current = get_positions(robot)

                display_configuration(current)

                if not confirm(
                    "Confirm current physical pose "
                    "is known and suitable for manual "
                    "grasp calibration (y/n): "
                ):

                    return

                calibrate_grasp(
                    robot,
                    reference_object
                )

            else:

                if move_to_grasp(robot):

                    calibrate_grasp(
                        robot,
                        reference_object
                    )

    except KeyboardInterrupt:

        print("\nCalibration interrupted.")

        print(
            "An already transmitted movement "
            "may still finish."
        )

    except Exception as error:

        print("\nERROR:", error)

    finally:

        print("No further movements commanded.")


if __name__ == "__main__":

    main()
