# ==================================================
# JOINT CALIBRATION
# ==================================================

ZERO_POSITIONS = {
    1: 1500,  # Gripper reference
    2: 1000,  # Wrist rotation
    3: 1869,  # Wrist pitch
    4: 1286,  # Elbow
    5: 1355,  # Shoulder
    6: 2150   # Base
}

# Nominal servo specifications
MIN_PULSE = 500
MAX_PULSE = 2500
SERVO_RANGE = 180

DEGREES_PER_PULSE = SERVO_RANGE / (MAX_PULSE - MIN_PULSE)

# Provisional rotation directions
# These must be verified experimentally
JOINT_DIRECTIONS = {
    2: 1,
    3: 1,
    4: 1,
    5: 1,
    6: 1
}


# ==================================================
# PULSE WIDTH TO RELATIVE ANGLE
# ==================================================

def pulse_to_angle(servo_id, pulse_width):

    zero = ZERO_POSITIONS[servo_id]
    direction = JOINT_DIRECTIONS[servo_id]

    angle = (
        direction
        * (pulse_width - zero)
        * DEGREES_PER_PULSE
    )

    return angle


# ==================================================
# RELATIVE ANGLE TO PULSE WIDTH
# ==================================================

def angle_to_pulse(servo_id, angle):

    zero = ZERO_POSITIONS[servo_id]
    direction = JOINT_DIRECTIONS[servo_id]

    pulse = round(
        zero + direction * angle / DEGREES_PER_PULSE
    )

    if not MIN_PULSE <= pulse <= MAX_PULSE:
        raise ValueError("Angle exceeds nominal servo range.")

    return pulse


# ==================================================
# TEST CALIBRATION
# ==================================================

if __name__ == "__main__":

    for servo_id in JOINT_DIRECTIONS:

        pulse = ZERO_POSITIONS[servo_id]
        angle = pulse_to_angle(servo_id, pulse)

        print(f"Servo {servo_id}: {pulse} = {angle:.2f} degrees")