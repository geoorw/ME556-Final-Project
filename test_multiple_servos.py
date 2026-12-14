import serial
import time

from servo_control import (
    PORT,
    BAUD_RATE,
    SERVO_NAMES,
    move_multiple_servos,
    read_servo_positions
)


with serial.Serial(
    PORT,
    BAUD_RATE,
    timeout=2
) as robot:

    time.sleep(2)

    print("Connected to robotic arm.")

    # ==============================================
    # READ INITIAL POSITIONS
    # ==============================================

    print("\nInitial servo positions:\n")

    initial = read_servo_positions(robot)

    if not initial:
        raise RuntimeError("Unable to read servo positions.")

    for servo_id, pulse in initial.items():

        print(f"{SERVO_NAMES[servo_id]}: {pulse}")

    # Verify expected starting positions
    if initial.get(6) not in (1500, 1550):
        raise RuntimeError("Unexpected base position.")

    if initial.get(2) != 1500:
        raise RuntimeError("Unexpected wrist position.")

    # ==============================================
    # DEFINE TARGET POSITIONS
    # ==============================================

    targets = {
        2: 1550,  # Wrist rotation
        6: 1525   # Base rotation
    }

    duration = 2000

    print("\nTarget positions:\n")

    for servo_id, pulse in targets.items():

        print(f"{SERVO_NAMES[servo_id]}: {pulse}")

    # ==============================================
    # EXECUTE MOVEMENT
    # ==============================================

    input("\nClear the area and press Enter to move...")

    move_multiple_servos(
        robot,
        positions=targets,
        duration=duration
    )

    time.sleep(3)

    # ==============================================
    # READ FINAL POSITIONS
    # ==============================================

    print("\nFinal servo positions:\n")

    final = read_servo_positions(robot)

    if not final:
        raise RuntimeError("Unable to read final positions.")

    for servo_id, pulse in final.items():

        print(f"{SERVO_NAMES[servo_id]}: {pulse}")

    # ==============================================
    # COMPARE RESULTS
    # ==============================================

    print("\nMovement results:\n")

    for servo_id, target in targets.items():

        actual = final.get(servo_id)

        print(f"Servo: {SERVO_NAMES[servo_id]}")
        print(f"Initial: {initial[servo_id]}")
        print(f"Target: {target}")
        print(f"Reported final: {actual}")

        if actual == target:
            print("Target reported successfully.\n")
        else:
            print("Target mismatch.\n")


print("Test complete.")