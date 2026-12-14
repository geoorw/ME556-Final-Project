import serial
import time

from servo_control import (
    PORT,
    BAUD_RATE,
    SERVO_NAMES,
    move_servo,
    read_servo_positions
)

from config import (
    SERVO_MIN_PULSE,
    SERVO_MAX_PULSE,
    GRIPPER_MIN_PULSE,
    GRIPPER_MAX_PULSE
)

with serial.Serial(PORT, BAUD_RATE, timeout=2) as robot:

    time.sleep(2)

    print("Connected to robotic arm.")

    while True:

        positions = read_servo_positions(robot)

        if not positions:
            print("Unable to read servo positions.")
            break

        print("\nCurrent servo positions:")

        for servo_id, pulse in positions.items():
            print(f"{servo_id}: {SERVO_NAMES[servo_id]} = {pulse}")

        selection = input(
            "\nSelect servo ID (1-6) or q to quit: "
        )

        if selection.lower() == "q":
            break

        try:

            servo_id = int(selection)

            if servo_id not in SERVO_NAMES:
                print("Invalid servo ID.")
                continue

            increment = int(input(
                "Enter pulse increment (-400 to +400): "
            ))

            if not -400 <= increment <= 400:
                print("Increment too large.")
                continue

            current = positions[servo_id]
            target = current + increment

            # Provisional limits, not calibrated mechanical limits
            if servo_id == 1:
                min_pulse = GRIPPER_MIN_PULSE
                max_pulse = GRIPPER_MAX_PULSE

            else:
                min_pulse = SERVO_MIN_PULSE
                max_pulse = SERVO_MAX_PULSE
            if not min_pulse <= target <= max_pulse:
                print(f"Target must be between {min_pulse} and {max_pulse}.")
                continue

            print("\nMovement request:")
            print("Joint:", SERVO_NAMES[servo_id])
            print("Current pulse:", current)
            print("Target pulse:", target)

            confirm = input("Execute movement? (y/n): ")

            if confirm.lower() != "y":
                continue

            move_servo(
                robot,
                servo_id=servo_id,
                pulse_width=target,
                duration=1000
            )

            time.sleep(2)

            final = read_servo_positions(robot)

            if not final:
                print("Unable to verify movement.")
                break

            reported = final[servo_id]

            print("\nMOVEMENT RESULTS")
            print("------------------------")
            print("Joint:", SERVO_NAMES[servo_id])
            print("Initial:", current)
            print("Target:", target)
            print("Reported final:", reported)
            print("Reported change:", reported - current)

            if reported == target:
                print("Controller accepted target.")
            else:
                print("Controller target mismatch.")

        except ValueError:
            print("Invalid input.")

print("Calibration session ended.")