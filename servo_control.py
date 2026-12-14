import serial
import time

# ==================================================
# SERIAL COMMUNICATION SETTINGS
# ==================================================

PORT = "/dev/cu.wchusbserial1130"
BAUD_RATE = 9600

SERVO_NAMES = {
    1: "Gripper",
    2: "Wrist Rotation",
    3: "Wrist Pitch",
    4: "Elbow",
    5: "Shoulder",
    6: "Base"
}


# ==================================================
# SEND COMMAND
# ==================================================

def send_command(robot, command_id, parameters=None):

    if parameters is None:
        parameters = []

    length = len(parameters) + 2

    packet = bytes([
        0x55,
        0x55,
        length,
        command_id
    ] + parameters)

    robot.reset_input_buffer()
    robot.write(packet)
    robot.flush()

    print("Command sent:", packet.hex(" ").upper())


# ==================================================
# QUERY FIRMWARE
# ==================================================

def query_firmware(robot):

    send_command(robot, 1)

    response = robot.read(6)

    if (len(response) == 6
            and response[:4] == bytes([0x55, 0x55, 4, 1])):

        servo_type = response[4]
        firmware_version = response[5]

        print("Servo type:", servo_type)
        print("Firmware version:", firmware_version)

    else:
        print("Invalid firmware response:", response.hex(" "))


# ==================================================
# READ SERVO POSITIONS
# ==================================================

def read_servo_positions(robot):

    send_command(robot, 13)

    response = robot.read(22)

    print("Raw response:", response.hex(" ").upper())

    if (len(response) != 22
            or response[:4] != bytes([0x55, 0x55, 20, 13])):

        print("Invalid or incomplete response.")
        return {}

    positions = {}

    for i in range(4, 22, 3):

        servo_id = response[i]
        low_byte = response[i + 1]
        high_byte = response[i + 2]

        pulse_width = low_byte + (high_byte * 256)

        positions[servo_id] = pulse_width

    if set(positions) != set(SERVO_NAMES):
        print("Invalid servo IDs in response.")
        return {}

    return positions


# ==================================================
# MOVE SINGLE SERVO
# ==================================================

def move_servo(robot, servo_id, pulse_width, duration):

    move_multiple_servos(
        robot,
        positions={servo_id: pulse_width},
        duration=duration
    )


# ==================================================
# MOVE MULTIPLE SERVOS
# ==================================================

def move_multiple_servos(robot, positions, duration):

    # Validate number of servos
    if not positions or len(positions) > 6:
        raise ValueError("Specify between 1 and 6 servos.")

    # Validate duration
    if not isinstance(duration, int) or not 1 <= duration <= 65535:
        raise ValueError("Invalid movement duration.")

    num_servos = len(positions)

    # Convert duration into two bytes
    time_low = duration & 0xFF
    time_high = (duration >> 8) & 0xFF

    parameters = [
        num_servos,
        time_low,
        time_high
    ]

    # Add each servo to the command
    for servo_id, pulse_width in positions.items():

        if servo_id not in SERVO_NAMES:
            raise ValueError("Invalid servo ID.")

        if not isinstance(pulse_width, int) or not 0 <= pulse_width <= 65535:
            raise ValueError("Invalid pulse width encoding.")

        # Convert pulse width into two bytes
        pulse_low = pulse_width & 0xFF
        pulse_high = (pulse_width >> 8) & 0xFF

        parameters.extend([
            servo_id,
            pulse_low,
            pulse_high
        ])

    send_command(robot, 3, parameters)


# ==================================================
# MAIN PROGRAM - CONNECTION DIAGNOSTICS
# ==================================================

if __name__ == "__main__":

    with serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=2
    ) as robot:

        time.sleep(2)

        print("Connected to robotic arm.\n")

        query_firmware(robot)

        print("\nReading servo positions...\n")

        positions = read_servo_positions(robot)

        for servo_id, pulse in positions.items():

            name = SERVO_NAMES.get(servo_id, "Unknown")

            print(f"Servo {servo_id} ({name}): {pulse}")

    print("\nConnection closed.")