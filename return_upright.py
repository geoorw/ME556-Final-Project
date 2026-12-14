
import serial
import time

from config import (
    PORT,
    BAUD_RATE,
    SERIAL_TIMEOUT,
    UPRIGHT_POSE,
    SERVO_NAMES
)

from servo_control import (
    move_servo,
    read_servo_positions
)


MOVEMENT_DURATION = 2000

# Move base last to reduce unnecessary sweeping
MOVEMENT_ORDER = [1, 3, 4, 5, 2, 6]


with serial.Serial(
    PORT,
    BAUD_RATE,
    timeout=SERIAL_TIMEOUT
) as robot:

    time.sleep(2)

    print("Connected to robotic arm.")

    positions = read_servo_positions(robot)

    if not positions:
        raise RuntimeError("Unable to read servo positions.")

    print("\nRETURN TO UPRIGHT POSITION")
    print("=" * 40)

    for servo_id in MOVEMENT_ORDER:

        current = positions[servo_id]
        target = UPRIGHT_POSE[servo_id]

        print(
            f"{SERVO_NAMES[servo_id]}: "
            f"{current} -> {target}"
        )

    confirm = input(
        "\nIs the robot clear of all obstacles "
        "and not holding an object? (y/n): "
    )

    if confirm.lower() == "y":

        for servo_id in MOVEMENT_ORDER:

            target = UPRIGHT_POSE[servo_id]

            if positions[servo_id] == target:
                continue

            confirm = input(
                f"\nMove {SERVO_NAMES[servo_id]} "
                f"to {target}? (y/n): "
            )

            if confirm.lower() != "y":
                print("Sequence stopped.")
                break

            move_servo(
                robot,
                servo_id=servo_id,
                pulse_width=target,
                duration=MOVEMENT_DURATION
            )

            time.sleep(MOVEMENT_DURATION / 1000 + 0.5)

        final_positions = read_servo_positions(robot)

        print("\nFINAL SERVO POSITIONS")
        print("=" * 40)

        for servo_id, target in UPRIGHT_POSE.items():

            reported = final_positions.get(servo_id)

            print(
                f"{SERVO_NAMES[servo_id]}: "
                f"{reported} / {target}"
            )

        if all(
            final_positions.get(s) == p
            for s, p in UPRIGHT_POSE.items()
        ):
            print("\nAll upright targets accepted by controller.")
        else:
            print("\nUpright sequence incomplete.")

    else:
        print("Movement cancelled.")
