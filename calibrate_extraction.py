
import json
import time
import serial
import numpy as np

from pathlib import Path

from config import (
    PORT,
    BAUD_RATE,
    SERIAL_TIMEOUT,
    SERVO_NAMES
)

from servo_control import move_servo

from forward_kinematics import (
    forward_kinematics,
    pulses_to_angles
)

from execute_trajectory import (
    get_positions,
    positions_match
)


# ==================================================
# SETTINGS
# ==================================================

GRASP_FILE = Path("reference_grasp.json")
OUTPUT_FILE = Path("reference_extraction.json")

MOVE_DURATION = 3000
MAX_ADJUSTMENT = 400

SERVO_LIMITS = {
    i: (500, 2500)
    for i in range(2, 7)
}


# ==================================================
# CONFIRMATION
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
# CREATE WAYPOINT
# ==================================================

def create_waypoint(
    positions,
    name,
    moved_servo=None,
    major_waypoint=False
):

    angles = pulses_to_angles(positions)

    tcp = forward_kinematics(angles)["tcp"]

    return {
        "name": name,
        "servo_positions": positions.copy(),
        "joint_angles": angles.tolist(),
        "tcp": tcp.tolist(),
        "tool_pitch": float(np.sum(angles[1:4])),
        "wrist_roll": float(angles[4]),
        "moved_servo": moved_servo,
        "major_waypoint": major_waypoint,
        "carrying_object": True
    }


# ==================================================
# SAVE EXTRACTION
# ==================================================

def save_extraction(
    reference,
    waypoints,
    completed=False
):

    data = {
        "reference_object":
            reference["reference_object"],

        "starting_configuration":
            reference["holding_servo_positions"],

        "waypoint_count": len(waypoints),

        "loaded_extraction_verified": completed,

        "collision_certified": False,

        "waypoints": waypoints
    }

    with open(OUTPUT_FILE, "w") as file:

        json.dump(data, file, indent=4)

    print(
        f"Saved {len(waypoints)} configurations "
        f"to {OUTPUT_FILE}"
    )


# ==================================================
# DISPLAY CONFIGURATION
# ==================================================

def display_configuration(positions):

    angles = pulses_to_angles(positions)

    tcp = forward_kinematics(angles)["tcp"]

    print("\nCURRENT CONFIGURATION")
    print("=" * 60)

    for i in range(1, 7):

        print(
            f"{i}: "
            f"{SERVO_NAMES[i]:20s} "
            f"{positions[i]}"
        )

    print("\nJoint angles:", np.round(angles, 2))
    print("TCP:", np.round(tcp, 2))
    print("Tool pitch:", round(np.sum(angles[1:4]), 2))


# ==================================================
# EXTRACTION CALIBRATION
# ==================================================

def calibrate_extraction(robot, reference):

    expected = {
        int(k): int(v)
        for k, v in
        reference["holding_servo_positions"].items()
    }

    current = get_positions(robot)

    if not positions_match(current, expected):

        print("Incorrect starting configuration.")
        print("Expected:", expected)
        print("Current:", current)

        return

    if not confirm(
        "Confirm the object is securely held (y/n): "
    ):

        return

    waypoints = [
        create_waypoint(
            current,
            "Calibrated grasp",
            major_waypoint=True
        )
    ]

    save_extraction(reference, waypoints)

    print("\nEXTRACTION CALIBRATION")
    print("=" * 60)

    print("Gripper movement is disabled.")

    print("\nCommands:")
    print("5 -20 = adjust shoulder")
    print("4 20  = adjust elbow")
    print("3 20  = adjust wrist pitch")
    print("p     = display configuration")
    print("s     = label current waypoint")
    print("f     = finish extraction")
    print("q     = quit")

    while True:

        positions = get_positions(robot)

        if not positions_match(
            positions,
            waypoints[-1]["servo_positions"]
        ):

            print("Unexpected configuration change.")
            print("Calibration stopped.")

            return

        display_configuration(positions)

        command = input(
            "\nEnter command: "
        ).strip().lower()

        # ------------------------------------------
        # Quit
        # ------------------------------------------

        if command == "q":

            save_extraction(reference, waypoints)

            return

        # ------------------------------------------
        # Display configuration
        # ------------------------------------------

        if command == "p":

            continue

        # ------------------------------------------
        # Label important waypoint
        # ------------------------------------------

        if command == "s":

            name = input(
                "Waypoint name: "
            ).strip()

            if not name:

                print("Waypoint name required.")

                continue

            waypoints[-1]["name"] = name
            waypoints[-1]["major_waypoint"] = True

            save_extraction(reference, waypoints)

            continue

        # ------------------------------------------
        # Finish extraction
        # ------------------------------------------

        if command == "f":

            if not confirm(
                "Confirm the entire object and "
                "gripper have cleared the printer "
                "(y/n): "
            ):

                continue

            if not confirm(
                "Confirm all recorded movements "
                "were completed without collision "
                "or object slipping (y/n): "
            ):

                continue

            waypoints[-1]["name"] = (
                "Extraction complete"
            )

            waypoints[-1]["major_waypoint"] = True

            save_extraction(
                reference,
                waypoints,
                completed=True
            )

            print("\nEXTRACTION COMPLETE")
            print("Object remains in gripper.")

            return

        # ------------------------------------------
        # Parse servo command
        # ------------------------------------------

        try:

            servo_id, adjustment = map(
                int,
                command.split()
            )

        except ValueError:

            print("Invalid command.")

            continue

        if servo_id == 1:

            print(
                "Gripper movement is disabled "
                "during extraction."
            )

            continue

        if servo_id not in SERVO_LIMITS:

            print("Invalid servo ID.")

            continue

        if abs(adjustment) > MAX_ADJUSTMENT:

            print(
                "Maximum adjustment:",
                MAX_ADJUSTMENT
            )

            continue

        if adjustment == 0:

            continue

        target = positions[servo_id] + adjustment

        minimum, maximum = SERVO_LIMITS[servo_id]

        if not minimum <= target <= maximum:

            print("Servo limit exceeded.")

            continue

        # ------------------------------------------
        # Calculate proposed movement
        # ------------------------------------------

        proposed = positions.copy()

        proposed[servo_id] = target

        angles = pulses_to_angles(proposed)

        tcp = forward_kinematics(angles)["tcp"]

        current_tcp = forward_kinematics(
            pulses_to_angles(positions)
        )["tcp"]

        print("\nPROPOSED MOVEMENT")
        print("=" * 60)

        print(
            SERVO_NAMES[servo_id],
            positions[servo_id],
            "->",
            target
        )

        print("Predicted TCP:", np.round(tcp, 2))

        print(
            "TCP change:",
            np.round(tcp - current_tcp, 2)
        )

        print(
            "Predicted tool pitch:",
            round(np.sum(angles[1:4]), 2)
        )

        print(
            "WARNING: Movement is not "
            "collision-certified."
        )

        if not confirm(
            "Confirm entire movement path "
            "is clear (y/n): "
        ):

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
            print("Calibration stopped.")

            return

        if not confirm(
            "Movement completed safely "
            "without object slipping (y/n): "
        ):

            print("Calibration stopped.")

            return

        # ------------------------------------------
        # Automatically record movement
        # ------------------------------------------

        waypoint = create_waypoint(
            actual,
            name=f"Movement_{len(waypoints):03d}",
            moved_servo=servo_id
        )

        waypoints.append(waypoint)

        save_extraction(reference, waypoints)


# ==================================================
# MAIN
# ==================================================

def main():

    if not GRASP_FILE.exists():

        print("reference_grasp.json not found.")

        return

    if OUTPUT_FILE.exists():

        print("An extraction recording already exists.")
        print("Back it up before starting a new test.")

        return

    with open(GRASP_FILE, "r") as file:

        reference = json.load(file)

    if not reference.get("grasp_contact_confirmed"):

        print("Reference grasp has not been confirmed.")

        return

    print("Starting loaded extraction calibration.")
    print("No automatic entry movements will occur.")
    print("Keep the printer idle and hands clear.")
    print("Keep power cutoff accessible.")

    if not confirm(
        "Confirm workspace is ready (y/n): "
    ):

        return

    try:

        with serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=SERIAL_TIMEOUT
        ) as robot:

            time.sleep(2)

            calibrate_extraction(robot, reference)

    except KeyboardInterrupt:

        print("\nCalibration interrupted.")
        print("An already transmitted move may finish.")

    except Exception as error:

        print("\nERROR:", error)

    finally:

        print("No further movements commanded.")


if __name__ == "__main__":

    main()
