
import json
import time
import serial
import numpy as np

from pathlib import Path

from config import (
    PORT,
    BAUD_RATE,
    SERIAL_TIMEOUT,
    SERVO_NAMES,
    UPRIGHT_POSE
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

EXTRACTION_FILE = Path("reference_extraction.json")
OUTPUT_FILE = Path("reference_placement.json")

MAX_ADJUSTMENT = 400

SERVO_LIMITS = {
    1: (500, 1400),
    2: (500, 2500),
    3: (500, 2500),
    4: (500, 2500),
    5: (500, 2500),
    6: (500, 2500)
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
# MOVEMENT DURATION
# ==================================================

def movement_duration(adjustment):

    magnitude = abs(adjustment)

    if magnitude <= 50:
        return 2000

    if magnitude <= 200:
        return 3000

    return 4000


# ==================================================
# CREATE WAYPOINT
# ==================================================

def create_waypoint(
    positions,
    name,
    carrying_object,
    moved_servo=None,
    major_waypoint=False,
    duration_ms=0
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
        "carrying_object": carrying_object,
        "duration_ms": duration_ms
    }


# ==================================================
# SAVE PLACEMENT
# ==================================================

def save_placement(
    reference,
    waypoints,
    released=False,
    completed=False
):

    data = {
        "reference_object":
            reference["reference_object"],

        "starting_configuration":
            reference["waypoints"][-1]["servo_positions"],

        "waypoint_count": len(waypoints),

        "object_released": released,

        "placement_verified": completed,

        "collision_certified": False,

        "waypoints": waypoints
    }

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    with open(temporary_file, "w") as file:

        json.dump(data, file, indent=4)

    temporary_file.replace(OUTPUT_FILE)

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

    print(
        "Tool pitch:",
        round(np.sum(angles[1:4]), 2)
    )


# ==================================================
# MANUAL PLACEMENT CALIBRATION
# ==================================================

def calibrate_placement(robot, reference):

    expected = {
        int(k): int(v)
        for k, v in
        reference["waypoints"][-1]["servo_positions"].items()
    }

    current = get_positions(robot)

    if not positions_match(current, expected):

        print("Incorrect starting configuration.")

        print("Expected:", expected)
        print("Current:", current)

        return

    if not confirm(
        "Confirm object is securely held and "
        "the entire arm is clear of the printer "
        "(y/n): "
    ):

        return

    carrying_object = True
    released = False

    waypoints = [
        create_waypoint(
            current,
            "Extraction complete",
            carrying_object=True,
            major_waypoint=True
        )
    ]

    save_placement(reference, waypoints)

    print("\nPLACEMENT CALIBRATION")
    print("=" * 60)

    print("Maximum adjustment:", MAX_ADJUSTMENT)

    print("\nCommands:")
    print("6 -100 = adjust base")
    print("5 100  = adjust shoulder")
    print("4 100  = adjust elbow")
    print("3 100  = adjust wrist pitch")
    print("2 100  = adjust wrist rotation")
    print("1 -50  = open gripper")
    print("p      = display configuration")
    print("s      = label current waypoint")
    print("r      = confirm object released")
    print("z      = display difference from upright")
    print("f      = finish calibration")
    print("q      = quit")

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

        print("Carrying object:", carrying_object)

        command = input(
            "\nEnter command: "
        ).strip().lower()

        # ------------------------------------------
        # Quit
        # ------------------------------------------

        if command == "q":

            save_placement(
                reference,
                waypoints,
                released=released
            )

            return

        # ------------------------------------------
        # Display current configuration
        # ------------------------------------------

        if command == "p":

            continue

        # ------------------------------------------
        # Label waypoint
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

            save_placement(
                reference,
                waypoints,
                released=released
            )

            continue

        # ------------------------------------------
        # Confirm object release
        # ------------------------------------------

        if command == "r":

            if released:

                print("Object release already recorded.")

                continue

            if positions[1] >= 1400:

                print("Open the gripper first.")

                continue

            if not confirm(
                "Confirm object is fully supported "
                "by the tabletop and no longer "
                "held by the gripper (y/n): "
            ):

                continue

            carrying_object = False
            released = True

            waypoints[-1]["name"] = "Object released"

            waypoints[-1]["major_waypoint"] = True

            waypoints[-1]["carrying_object"] = False

            save_placement(
                reference,
                waypoints,
                released=True
            )

            continue

        # ------------------------------------------
        # Display difference from upright
        # ------------------------------------------

        if command == "z":

            print("\nUPRIGHT CONFIGURATION")
            print("=" * 60)

            for i in range(1, 7):

                target = UPRIGHT_POSE[i]

                difference = target - positions[i]

                print(
                    f"{i}: {SERVO_NAMES[i]:20s} "
                    f"Current: {positions[i]} "
                    f"Target: {target} "
                    f"Difference: {difference:+d}"
                )

            print("No movements commanded.")

            continue

        # ------------------------------------------
        # Finish calibration
        # ------------------------------------------

        if command == "f":

            if not released:

                print("Object release not confirmed.")

                continue

            if not positions_match(
                positions,
                UPRIGHT_POSE
            ):

                print("Robot is not upright.")
                print("Enter z to display differences.")

                continue

            if not confirm(
                "Confirm object is safely placed, "
                "robot is upright, and all movements "
                "were completed safely (y/n): "
            ):

                continue

            waypoints[-1]["name"] = "Return upright"

            waypoints[-1]["major_waypoint"] = True

            save_placement(
                reference,
                waypoints,
                released=True,
                completed=True
            )

            print("\nPLACEMENT COMPLETE")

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
        # Gripper safety confirmation
        # ------------------------------------------

        if servo_id == 1 and carrying_object:

            if adjustment < 0:

                if not confirm(
                    "Confirm object is fully supported "
                    "by the tabletop before opening "
                    "the gripper (y/n): "
                ):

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

        duration = movement_duration(adjustment)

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

        print("Duration:", duration / 1000, "seconds")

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
            duration
        )

        time.sleep(duration / 1000 + 0.5)

        actual = get_positions(robot)

        if not positions_match(actual, proposed):

            print("Servo readback mismatch.")

            print("Expected:", proposed)
            print("Actual:", actual)

            print("Calibration stopped.")

            return

        if not confirm(
            "Movement completed safely (y/n): "
        ):

            print("Calibration stopped.")

            return

        # ------------------------------------------
        # Automatically record movement
        # ------------------------------------------

        waypoint = create_waypoint(
            actual,
            name=f"Movement_{len(waypoints):03d}",
            carrying_object=carrying_object,
            moved_servo=servo_id,
            duration_ms=duration
        )

        waypoints.append(waypoint)

        save_placement(
            reference,
            waypoints,
            released=released
        )

        if servo_id == 1 and carrying_object:

            print(
                "If the object is fully released, "
                "enter r before moving the arm."
            )

            if adjustment < 0:

                while True:

                    if confirm(
                        "Has the object been fully "
                        "released (y/n): "
                    ):

                        carrying_object = False
                        released = True

                        waypoints[-1]["name"] = (
                            "Object released"
                        )

                        waypoints[-1]["major_waypoint"] = True

                        waypoints[-1]["carrying_object"] = False

                        save_placement(
                            reference,
                            waypoints,
                            released=True
                        )

                        break

                    if confirm(
                        "Is the object still securely "
                        "held (y/n): "
                    ):

                        break

                    print(
                        "Object holding state uncertain. "
                        "No further movement commanded."
                    )

                    return


# ==================================================
# MAIN
# ==================================================

def main():

    if not EXTRACTION_FILE.exists():

        print("reference_extraction.json not found.")

        return

    if OUTPUT_FILE.exists():

        print("A placement recording already exists.")
        print("Back it up before starting another test.")

        return

    with open(EXTRACTION_FILE, "r") as file:

        reference = json.load(file)

    if not reference.get("loaded_extraction_verified"):

        print("Loaded extraction has not been verified.")

        return

    print("\nStarting placement calibration.")

    print("No automatic movements will occur.")

    print("Keep hands clear of the robot.")

    print("Keep power cutoff accessible.")

    if not confirm(
        "Confirm workspace and drop-off area "
        "are clear (y/n): "
    ):

        return

    try:

        with serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=SERIAL_TIMEOUT
        ) as robot:

            time.sleep(2)

            calibrate_placement(robot, reference)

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
