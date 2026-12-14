
import numpy as np

from config import (
    L1, L2, L3, L4, L5,
    JOINT_TO_SERVO,
    JOINT_REFERENCE_PULSES,
    JOINT_REFERENCE_ANGLES,
    JOINT_DEGREES_PER_PULSE,
    UPRIGHT_POSE
)


# ==================================================
# 1. CONVERT SERVO PULSES TO JOINT ANGLES
# ==================================================

def pulses_to_angles(servo_positions):

    joint_angles = []

    for joint_id in range(1, 6):

        servo_id = JOINT_TO_SERVO[joint_id]

        pulse = servo_positions[servo_id]

        reference = JOINT_REFERENCE_PULSES[joint_id]

        conversion = JOINT_DEGREES_PER_PULSE[joint_id]

        angle = JOINT_REFERENCE_ANGLES[joint_id] + (
            pulse - reference
        ) * conversion

        joint_angles.append(angle)

    return np.array(joint_angles)


# ==================================================
# 2. GEOMETRIC FORWARD KINEMATICS
# ==================================================

def forward_kinematics(joint_angles):

    # Convert degrees to radians
    q1, q2, q3, q4, q5 = np.radians(joint_angles)

    # Cumulative pitch angles
    shoulder_angle = q2
    elbow_angle = q2 + q3
    wrist_angle = q2 + q3 + q4

    # Base origin
    base = np.array([0.0, 0.0, 0.0])

    # Shoulder position
    shoulder = np.array([0.0, 0.0, L1])

    # Shoulder to elbow
    elbow = shoulder + L2 * np.array([
        np.sin(shoulder_angle) * np.cos(q1),
        np.sin(shoulder_angle) * np.sin(q1),
        np.cos(shoulder_angle)
    ])

    # Elbow to wrist pitch
    wrist = elbow + L3 * np.array([
        np.sin(elbow_angle) * np.cos(q1),
        np.sin(elbow_angle) * np.sin(q1),
        np.cos(elbow_angle)
    ])

    # Tool direction
    tool_direction = np.array([
        np.sin(wrist_angle) * np.cos(q1),
        np.sin(wrist_angle) * np.sin(q1),
        np.cos(wrist_angle)
    ])

    # Wrist rotation position
    wrist_rotation = wrist + L4 * tool_direction

    # Tool center point
    tcp = wrist_rotation + L5 * tool_direction

    return {
        "base": base,
        "shoulder": shoulder,
        "elbow": elbow,
        "wrist": wrist,
        "wrist_rotation": wrist_rotation,
        "tcp": tcp
    }


# ==================================================
# 3. TEST FORWARD KINEMATICS
# ==================================================

if __name__ == "__main__":

    joint_angles = pulses_to_angles(UPRIGHT_POSE)

    positions = forward_kinematics(joint_angles)

    print("\nFORWARD KINEMATICS TEST")
    print("=" * 45)

    print("\nJoint angles (degrees):")

    for i, angle in enumerate(joint_angles, start=1):
        print(f"J{i}: {angle:.2f}")

    print("\nJoint positions (mm):")

    for name, position in positions.items():

        x, y, z = position

        print(
            f"{name:16s}: "
            f"X = {x:8.2f}, "
            f"Y = {y:8.2f}, "
            f"Z = {z:8.2f}"
        )

    print("\nTCP position:", positions["tcp"])
