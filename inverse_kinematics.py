
import numpy as np

from config import (
    L1, L2, L3, L4, L5,
    JOINT_TO_SERVO,
    JOINT_REFERENCE_PULSES,
    JOINT_REFERENCE_ANGLES,
    JOINT_DEGREES_PER_PULSE,
    JOINT_ANGLE_LIMITS,
    JOINT_PULSE_LIMITS
)

from forward_kinematics import forward_kinematics


# ==================================================
# 1. CONVERT JOINT ANGLES TO SERVO PULSES
# ==================================================

def angles_to_pulses(joint_angles):

    servo_positions = {}

    for joint_id, angle in enumerate(joint_angles, start=1):

        servo_id = JOINT_TO_SERVO[joint_id]

        reference_pulse = JOINT_REFERENCE_PULSES[joint_id]
        reference_angle = JOINT_REFERENCE_ANGLES[joint_id]

        conversion = JOINT_DEGREES_PER_PULSE[joint_id]

        pulse = reference_pulse + (
            angle - reference_angle
        ) / conversion

        servo_positions[servo_id] = int(round(pulse))

    return servo_positions


# ==================================================
# 2. CHECK JOINT LIMITS
# ==================================================

def check_joint_limits(joint_angles):

    for joint_id, angle in enumerate(joint_angles, start=1):

        min_angle, max_angle = JOINT_ANGLE_LIMITS[joint_id]

        if not min_angle <= angle <= max_angle:
            return False

    return True


def check_pulse_limits(servo_positions):

    for joint_id, servo_id in JOINT_TO_SERVO.items():

        min_pulse, max_pulse = JOINT_PULSE_LIMITS[joint_id]

        pulse = servo_positions[servo_id]

        if not min_pulse <= pulse <= max_pulse:
            return False

    return True


# ==================================================
# 3. ANALYTICAL INVERSE KINEMATICS
# ==================================================

def inverse_kinematics(x, y, z, tool_pitch, wrist_roll=0.0):

    solutions = []

    phi = np.radians(tool_pitch)
    psi = np.radians(wrist_roll)

    tool_length = L4 + L5

    # Base rotation and radial distance
    q1 = np.arctan2(y, x)

    r = np.hypot(x, y)

    # Calculate wrist position relative to shoulder
    rw = r - tool_length * np.sin(phi)

    zw = z - L1 - tool_length * np.cos(phi)

    # Law of cosines
    D = (
        rw**2 + zw**2 - L2**2 - L3**2
    ) / (2 * L2 * L3)

    # Check geometric reachability
    if D < -1.0 - 1e-9 or D > 1.0 + 1e-9:
        return solutions

    # Prevent numerical rounding errors
    D = np.clip(D, -1.0, 1.0)

    # Two possible elbow configurations
    elbow_angles = [
        np.arccos(D),
        -np.arccos(D)
    ]

    for q3 in elbow_angles:

        # Shoulder angle
        q2 = np.arctan2(rw, zw) - np.arctan2(
            L3 * np.sin(q3),
            L2 + L3 * np.cos(q3)
        )

        # Wrist pitch
        q4 = phi - q2 - q3

        # Wrist rotation
        q5 = psi

        # Convert joint angles to degrees
        joint_angles = np.degrees([
            q1, q2, q3, q4, q5
        ])

        # Normalize angles
        joint_angles = (
            joint_angles + 180
        ) % 360 - 180

        # Reject invalid joint configurations
        if not check_joint_limits(joint_angles):
            continue

        # Convert angles to servo pulses
        servo_positions = angles_to_pulses(joint_angles)

        if not check_pulse_limits(servo_positions):
            continue

        # Verify solution using forward kinematics
        positions = forward_kinematics(joint_angles)

        calculated_tcp = positions["tcp"]

        target_tcp = np.array([x, y, z])

        error = np.linalg.norm(
            calculated_tcp - target_tcp
        )

        if error > 0.001:
            continue

        # Avoid duplicate solutions
        if any(
            np.allclose(joint_angles, s["joint_angles"])
            for s in solutions
        ):
            continue

        solutions.append({
            "joint_angles": joint_angles,
            "servo_positions": servo_positions,
            "tcp": calculated_tcp,
            "position_error": error
        })

    return solutions


# ==================================================
# 4. TEST INVERSE KINEMATICS
# ==================================================

if __name__ == "__main__":

    target_x = 250.0
    target_y = 0.0
    target_z = 230.0

    tool_pitch = 90.0
    wrist_roll = 0.0

    solutions = inverse_kinematics(
        target_x,
        target_y,
        target_z,
        tool_pitch,
        wrist_roll
    )

    print("\nINVERSE KINEMATICS TEST")
    print("=" * 45)

    print("\nTarget TCP:")
    print("X:", target_x)
    print("Y:", target_y)
    print("Z:", target_z)

    print("Tool pitch:", tool_pitch)
    print("Wrist roll:", wrist_roll)

    print("\nValid solutions:", len(solutions))

    if not solutions:
        print("No valid solution found.")

    for i, solution in enumerate(solutions, start=1):

        print(f"\nSOLUTION {i}")
        print("-" * 40)

        print("\nJoint angles (degrees):")

        for j, angle in enumerate(
            solution["joint_angles"], start=1
        ):
            print(f"J{j}: {angle:.2f}")

        print("\nServo pulses:")

        for servo_id, pulse in sorted(
            solution["servo_positions"].items()
        ):
            print(f"Servo {servo_id}: {pulse}")

        print("\nCalculated TCP:", solution["tcp"])

        print(
            "Position error:",
            solution["position_error"],
            "mm"
        )
