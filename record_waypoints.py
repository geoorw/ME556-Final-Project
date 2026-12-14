
import json
import time
import serial
import numpy as np

from pathlib import Path
from datetime import datetime

from config import (
    PORT,
    BAUD_RATE,
    SERIAL_TIMEOUT,
    SERVO_NAMES,
    UPRIGHT_POSE,
    GRIPPER_OPEN_PULSE,
    GRIPPER_OBJECT_PULSE
)

from servo_control import (
    read_servo_positions,
    move_servo
)

from forward_kinematics import (
    pulses_to_angles,
    forward_kinematics
)


# ==================================================
# 1. SETTINGS
# ==================================================

MOVE_DURATION = 2000
MAX_PULSE_CHANGE = 400

WAYPOINT_FILE = Path("waypoints.json")

SERVO_LIMITS = {
    1: (500, 1500),
    2: (500, 2500),
    3: (500, 2500),
    4: (500, 2500),
    5: (500, 2500),
    6: (500, 2500)
}

recording = {
    "created": datetime.now().isoformat(),
    "movements": [],
    "waypoints": []
}


# ==================================================
# 2. READ SERVO POSITIONS
# ==================================================

def get_positions(robot):

    positions = read_servo_positions(robot)

    if not positions or any(
        servo_id not in positions
        for servo_id in range(1, 7)
    ):
        raise RuntimeError(
            "Could not read all six servo positions."
        )

    return positions


# ==================================================
# 3. CALCULATE ROBOT CONFIGURATION
# ==================================================

def get_configuration(positions):

    joint_angles = pulses_to_angles(positions)

    tcp = forward_kinematics(
        joint_angles
    )["tcp"]

    return {
        "servo_positions": {
            str(k): int(v)
            for k, v in positions.items()
        },
        "joint_angles": joint_angles.tolist(),
        "tcp": tcp.tolist()
    }


# ==================================================
# 4. DISPLAY CURRENT POSITION
# ==================================================

def display_position(positions):

    configuration = get_configuration(positions)

    print("\nCURRENT ROBOT POSITION")
    print("-" * 50)

    for servo_id in range(1, 7):

        print(
            f"Servo {servo_id} "
            f"({SERVO_NAMES[servo_id]}): "
            f"{positions[servo_id]}"
        )

    print(
        "\nJoint angles:",
        np.round(configuration["joint_angles"], 2)
    )

    print(
        "TCP:",
        np.round(configuration["tcp"], 2)
    )


# ==================================================
# 5. SAVE JSON FILE
# ==================================================

def save_recording():

    temporary_file = WAYPOINT_FILE.with_suffix(
        ".tmp"
    )

    with open(temporary_file, "w") as file:

        json.dump(
            recording,
            file,
            indent=4
        )

    temporary_file.replace(WAYPOINT_FILE)


# ==================================================
# 6. AUTOMATICALLY RECORD EVERY MOVEMENT
# ==================================================

def record_movement(
    positions,
    servo_id=None,
    previous_pulse=None,
    target_pulse=None
):

    configuration = get_configuration(positions)

    configuration["movement_index"] = len(
        recording["movements"]
    )

    configuration["timestamp"] = (
        datetime.now().isoformat()
    )

    configuration["moved_servo"] = servo_id
    configuration["previous_pulse"] = previous_pulse
    configuration["target_pulse"] = target_pulse
    configuration["duration_ms"] = (
        MOVE_DURATION if servo_id is not None else 0
    )

    recording["movements"].append(configuration)

    save_recording()

    print(
        "Movement recorded:",
        configuration["movement_index"]
    )


# ==================================================
# 7. SAVE NAMED WAYPOINT
# ==================================================

def record_waypoint(name, positions):

    configuration = get_configuration(positions)

    configuration["name"] = name

    configuration["movement_index"] = (
        len(recording["movements"]) - 1
    )

    configuration["timestamp"] = (
        datetime.now().isoformat()
    )

    recording["waypoints"].append(configuration)

    save_recording()

    print(f"\nWAYPOINT SAVED: {name}")

    print(
        "Joint angles:",
        np.round(configuration["joint_angles"], 2)
    )

    print(
        "TCP:",
        np.round(configuration["tcp"], 2)
    )

    print(
        "Total named waypoints:",
        len(recording["waypoints"])
    )


# ==================================================
# 8. MOVE INDIVIDUAL SERVO
# ==================================================

def adjust_servo(
    robot,
    positions,
    servo_id,
    pulse_change
):

    if servo_id not in SERVO_LIMITS:

        print("Invalid servo ID.")

        return positions

    if abs(pulse_change) > MAX_PULSE_CHANGE:

        print(
            "Maximum pulse change:",
            MAX_PULSE_CHANGE
        )

        return positions

    current_pulse = positions[servo_id]

    target_pulse = current_pulse + pulse_change

    minimum, maximum = SERVO_LIMITS[servo_id]

    if not minimum <= target_pulse <= maximum:

        print("Servo pulse limit exceeded.")

        print(
            f"Allowed range: {minimum} to {maximum}"
        )

        return positions

    if (
        servo_id == 1
        and target_pulse > GRIPPER_OBJECT_PULSE
    ):

        print("Gripper closure limit exceeded.")

        print(
            "Maximum gripper pulse:",
            GRIPPER_OBJECT_PULSE
        )

        return positions

    print("\nPROPOSED MOVEMENT")
    print("-" * 50)

    print("Servo:", SERVO_NAMES[servo_id])
    print("Current pulse:", current_pulse)
    print("Pulse change:", pulse_change)
    print("Target pulse:", target_pulse)

    confirmation = input(
        "Confirm movement? (y/n): "
    ).strip().lower()

    if confirmation != "y":

        print("Movement cancelled.")

        return positions

    move_servo(
        robot,
        servo_id,
        target_pulse,
        MOVE_DURATION
    )

    time.sleep(
        MOVE_DURATION / 1000 + 0.3
    )

    positions = get_positions(robot)

    record_movement(
        positions,
        servo_id=servo_id,
        previous_pulse=current_pulse,
        target_pulse=target_pulse
    )

    display_position(positions)

    return positions


# ==================================================
# 9. LIST SAVED WAYPOINTS
# ==================================================

def list_waypoints():

    print("\nSAVED WAYPOINTS")
    print("=" * 50)

    if not recording["waypoints"]:

        print("No named waypoints saved.")

        return

    for index, waypoint in enumerate(
        recording["waypoints"],
        start=1
    ):

        print(
            f"{index}. {waypoint['name']}"
        )

        print(
            "   Movement index:",
            waypoint["movement_index"]
        )

        print(
            "   Joint angles:",
            np.round(waypoint["joint_angles"], 2)
        )

        print(
            "   TCP:",
            np.round(waypoint["tcp"], 2)
        )


# ==================================================
# 10. DISPLAY ZERO POSITION
# ==================================================

def display_zero_position(positions):

    print("\nZERO POSITION REFERENCE")
    print("-" * 50)

    for servo_id in range(1, 7):

        current = positions[servo_id]
        target = UPRIGHT_POSE[servo_id]

        difference = target - current

        print(
            f"Servo {servo_id} "
            f"({SERVO_NAMES[servo_id]}): "
            f"Current={current}, "
            f"Zero={target}, "
            f"Difference={difference:+d}"
        )


# ==================================================
# 11. DISPLAY COMMANDS
# ==================================================

def display_help():

    print("\nAVAILABLE COMMANDS")
    print("=" * 50)

    print("1 100      Close gripper")
    print("1 -100     Open gripper")
    print("2 400      Rotate wrist")
    print("3 -400     Adjust wrist pitch")
    print("4 400      Adjust elbow")
    print("5 -400     Adjust shoulder")
    print("6 -400     Rotate base")

    print()

    print("s NAME     Save named waypoint")
    print("p          Display current position")
    print("l          List saved waypoints")
    print("z          Show differences from zero")
    print("h          Display commands")
    print("q          Save and quit")

    print()

    print(
        "Maximum increment:",
        MAX_PULSE_CHANGE
    )


# ==================================================
# 12. MAIN PROGRAM
# ==================================================

def main():

    if WAYPOINT_FILE.exists():

        confirmation = input(
            "waypoints.json already exists. "
            "Overwrite? (y/n): "
        ).strip().lower()

        if confirmation != "y":

            print("Existing recording preserved.")

            return

    print("\nROBOT WAYPOINT RECORDING")
    print("=" * 50)

    print("Serial port:", PORT)
    print("Movement duration:", MOVE_DURATION, "ms")
    print("Maximum increment:", MAX_PULSE_CHANGE)
    print("Gripper open:", GRIPPER_OPEN_PULSE)
    print("Gripper closed:", GRIPPER_OBJECT_PULSE)

    with serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=SERIAL_TIMEOUT
    ) as robot:

        time.sleep(2)

        positions = get_positions(robot)

        record_movement(positions)

        display_position(positions)

        display_help()

        try:

            while True:

                command = input(
                    "\nCommand: "
                ).strip()

                if not command:
                    continue

                # Quit program
                if command.lower() == "q":

                    break

                # Display current position
                elif command.lower() == "p":

                    positions = get_positions(robot)

                    display_position(positions)

                # List named waypoints
                elif command.lower() == "l":

                    list_waypoints()

                # Display zero position reference
                elif command.lower() == "z":

                    positions = get_positions(robot)

                    display_zero_position(positions)

                # Display help
                elif command.lower() == "h":

                    display_help()

                # Save named waypoint
                elif command.lower().startswith("s "):

                    name = command[2:].strip()

                    if not name:

                        print("Enter a waypoint name.")

                        continue

                    positions = get_positions(robot)

                    record_waypoint(
                        name,
                        positions
                    )

                # Move individual servo
                else:

                    try:

                        servo_id, pulse_change = map(
                            int,
                            command.split()
                        )

                    except ValueError:

                        print("Invalid command.")

                        continue

                    positions = get_positions(robot)

                    positions = adjust_servo(
                        robot,
                        positions,
                        servo_id,
                        pulse_change
                    )

        except KeyboardInterrupt:

            print("\nRecording interrupted.")

        finally:

            save_recording()

            print("\nRECORDING SUMMARY")
            print("=" * 50)

            print(
                "Recorded configurations:",
                len(recording["movements"])
            )

            print(
                "Named waypoints:",
                len(recording["waypoints"])
            )

            print(
                "Saved to:",
                WAYPOINT_FILE.resolve()
            )


if __name__ == "__main__":

    main()
