import serial
import time

from servo_control import (
    PORT,
    BAUD_RATE,
    move_servo,
    read_servo_positions
)

with serial.Serial(PORT, BAUD_RATE, timeout=2) as robot:

    time.sleep(2)

    print("Reading initial positions...")
    initial = read_servo_positions(robot)

    if initial.get(6) != 1500:
        raise RuntimeError("Unexpected initial base position.")

    print("Initial base position:", initial[6])

    input("Clear the area and press Enter to move the base...")

    move_servo(
        robot,
        servo_id=6,
        pulse_width=1550,
        duration=2000
    )

    time.sleep(3)

    final = read_servo_positions(robot)

    print("Final base position:", final.get(6))

print("Test complete.")