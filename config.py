
# ==================================================
# ME556 Final Project
# Vision-Guided Robotic Pick-and-Place System
# Experimental Setup Configuration
#
# All physical dimensions are in millimeters.
# All angles are in degrees unless otherwise specified.
# ==================================================


# ==================================================
# 1. SERIAL COMMUNICATION
# ==================================================

PORT = "/dev/cu.wchusbserial1130"
BAUD_RATE = 9600
SERIAL_TIMEOUT = 2


# ==================================================
# 2. SERVO CONFIGURATION
# ==================================================

SERVO_NAMES = {
    1: "Gripper",
    2: "Wrist Rotation",
    3: "Wrist Pitch",
    4: "Elbow",
    5: "Shoulder",
    6: "Base"
}

# Servo positions when the robot is powered on
STARTUP_POSE = {
    1: 770,
    2: 1500,
    3: 644,
    4: 511,
    5: 1255,
    6: 1500
}

# Experimentally established upright reference pose
UPRIGHT_POSE = {
    1: 1000,
    2: 1500,
    3: 1790,
    4: 1390,
    5: 1380,
    6: 2200
}

SERVO_MIN_PULSE = 500
SERVO_MAX_PULSE = 2500

# ==================================================
# 3. CAMERA CONFIGURATION
# ==================================================

CAMERA_ID = 1

CAMERA_WIDTH = 1280
CAMERA_HEIGHT_PIXELS = 720

# Measured vertical distance from lens to build plate
CAMERA_TO_PLATE = (
    304.8
    + 2.7
    + 3.75
    + 72.69
    + 3.5
)


# ==================================================
# 4. BUILD PLATE GEOMETRY
# ==================================================

PLATE_WIDTH = 256.0
PLATE_LENGTH = 256.0

# Build plate surface above tabletop
PLATE_HEIGHT = 63.32


# ==================================================
# 5. ROBOT PLACEMENT
# ==================================================

# Horizontal distance from robot rotation axis
# to the front edge of the build plate
ROBOT_TO_PLATE = 130.0

# Robot lateral offset relative to plate centerline
ROBOT_LATERAL_OFFSET = 0.0

# Tabletop reference
TABLE_Z = 0.0

# Robot coordinate system origin
ROBOT_ORIGIN = (0.0, 0.0, 0.0)

# Coordinate system:
# +X: Toward the printer
# +Y: Left when facing the printer
# +Z: Vertically upward


# ==================================================
# 6. BUILD PLATE COORDINATES
# ==================================================

PLATE_X_MIN = ROBOT_TO_PLATE
PLATE_X_MAX = ROBOT_TO_PLATE + PLATE_LENGTH

PLATE_Y_MIN = -PLATE_WIDTH / 2
PLATE_Y_MAX = PLATE_WIDTH / 2

PLATE_CENTER_X = ROBOT_TO_PLATE + PLATE_LENGTH / 2
PLATE_CENTER_Y = 0.0

PLATE_CENTER = (
    PLATE_CENTER_X,
    PLATE_CENTER_Y,
    PLATE_HEIGHT
)

PLATE_CORNERS = {
    "front_left": (
        PLATE_X_MIN,
        PLATE_Y_MAX,
        PLATE_HEIGHT
    ),

    "front_right": (
        PLATE_X_MIN,
        PLATE_Y_MIN,
        PLATE_HEIGHT
    ),

    "rear_left": (
        PLATE_X_MAX,
        PLATE_Y_MAX,
        PLATE_HEIGHT
    ),

    "rear_right": (
        PLATE_X_MAX,
        PLATE_Y_MIN,
        PLATE_HEIGHT
    )
}


# ==================================================
# 7. PRINTED OBJECT GEOMETRY AND COLOR CONFIGURATION
# ==================================================

OBJECT_LENGTH = 25.6
OBJECT_WIDTH = 25.6
OBJECT_HEIGHT = 70.0

OBJECT_COLORS = [
    "red",
    "blue",
    "orange"
]

# File containing experimentally calibrated HSV thresholds
COLOR_THRESHOLDS_FILE = "color_thresholds.json"


# ==================================================
# 8. DERIVED VERTICAL COORDINATES
# ==================================================

# Camera lens height above tabletop
CAMERA_HEIGHT = PLATE_HEIGHT + CAMERA_TO_PLATE

# Object top surface above tabletop
OBJECT_TOP_Z = PLATE_HEIGHT + OBJECT_HEIGHT

# Preliminary grasping height at object midpoint
OBJECT_GRASP_Z = PLATE_HEIGHT + OBJECT_HEIGHT / 2

# Distance between camera lens and object top
CAMERA_TO_OBJECT = CAMERA_TO_PLATE - OBJECT_HEIGHT

# Preliminary approach clearance
APPROACH_CLEARANCE = 30.0

# Approach target above object
OBJECT_APPROACH_Z = OBJECT_TOP_Z + APPROACH_CLEARANCE


# ==================================================
# 9. CAMERA PERSPECTIVE COMPENSATION
# ==================================================

# Idealized magnification of object top surface
# relative to build plate surface
PERSPECTIVE_MAGNIFICATION = (
    CAMERA_TO_PLATE / CAMERA_TO_OBJECT
)

# Idealized height correction factor
HEIGHT_CORRECTION_FACTOR = (
    CAMERA_TO_OBJECT / CAMERA_TO_PLATE
)

# These factors are retained for reference.
# Calibrated coordinate transformations use
# the intrinsic and extrinsic camera parameters.


# ==================================================
# 10. CHECKERBOARD INTRINSIC CALIBRATION
# ==================================================

# Number of internal checkerboard corners
CHECKERBOARD_COLUMNS = 9
CHECKERBOARD_ROWS = 6

CHECKERBOARD_SIZE = (
    CHECKERBOARD_COLUMNS,
    CHECKERBOARD_ROWS
)

# Physical size of each square
CHECKERBOARD_SQUARE_SIZE = 20.0

# Number of calibration images
CALIBRATION_IMAGE_COUNT = 20

# Calibration image directory
CALIBRATION_IMAGE_DIR = "calibration_images"

# Output files
CAMERA_CALIBRATION_FILE = "camera_calibration.npz"
PLATE_CALIBRATION_FILE = "plate_calibration.npz"


# ==================================================
# 11. CHECKERBOARD EXTRINSIC CALIBRATION
# ==================================================

CHECKERBOARD_FRONT_OFFSET = 56.0
CHECKERBOARD_LEFT_OFFSET = 67.0

CHECKERBOARD_PAPER_THICKNESS = 0.0

CHECKERBOARD_REFERENCE_X = (
    ROBOT_TO_PLATE + CHECKERBOARD_FRONT_OFFSET
)

CHECKERBOARD_REFERENCE_Y = (
    PLATE_WIDTH / 2 - CHECKERBOARD_LEFT_OFFSET
)

CHECKERBOARD_REFERENCE_Z = (
    PLATE_HEIGHT + CHECKERBOARD_PAPER_THICKNESS
)

CHECKERBOARD_REFERENCE = (
    CHECKERBOARD_REFERENCE_X,
    CHECKERBOARD_REFERENCE_Y,
    CHECKERBOARD_REFERENCE_Z
)


# ==================================================
# 12. DISPLAY CONFIGURATION
# ==================================================

CAMERA_WINDOW_NAME = "ME556 - Build Plate Camera"

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720


# ==================================================
# 13. ROBOT ARM GEOMETRY
# ==================================================

# Experimentally measured link dimensions

L1 = 96.0   # Tabletop to shoulder axis
L2 = 103.0  # Shoulder to elbow axis
L3 = 87.0   # Elbow to wrist pitch axis
L4 = 56.0   # Wrist pitch to wrist rotation reference
L5 = 102.5   # Wrist rotation reference to gripping center

# Joint axis offsets
D1 = 0.0    # Base-to-shoulder offset
D2 = 0.0    # Wrist pitch-to-roll offset


# ==================================================
# 14. GRIPPER GEOMETRY AND CALIBRATION
# ==================================================

GRIPPER_MAX_WIDTH = 59.0
GRIPPER_MIN_WIDTH = 10.0

GRIPPER_PAD_HEIGHT = 17.0
# Gripper collision geometry (mm)

GRIPPER_BODY_WIDTH = 95.0
GRIPPER_BODY_LENGTH = 40.0
GRIPPER_BODY_DEPTH = 40.0

GRIPPER_FINGER_LENGTH = 55.0
GRIPPER_FINGER_THICKNESS = 12.0
GRIPPER_FINGER_DEPTH = 20.0

GRIPPER_PAD_WIDTH = 20.0

GRIPPER_BODY_OFFSET = (
    L5
    - GRIPPER_BODY_LENGTH
    - GRIPPER_FINGER_LENGTH
    + GRIPPER_PAD_HEIGHT / 2
)

# Carried object collision geometry

PAYLOAD_LENGTH = OBJECT_LENGTH
PAYLOAD_WIDTH = OBJECT_WIDTH
PAYLOAD_HEIGHT = OBJECT_HEIGHT

PAYLOAD_SAFETY_MARGIN = 10.0

# Gripper servo pulse limits
GRIPPER_MIN_PULSE = 500
GRIPPER_MAX_PULSE = 1500

# Operational positions
GRIPPER_OPEN_PULSE = 770
GRIPPER_CLOSE_PULSE = 1500
GRIPPER_OBJECT_PULSE = 1400

# Experimental calibration: pulse width -> opening (mm)
GRIPPER_CALIBRATION = {
    500: 59.0,
    770: 58.0,
    1500: 10.0
}

# ==================================================
# 15. DERIVED ROBOT GEOMETRY
# ==================================================

# Combined shoulder-to-wrist length
MAIN_ARM_LENGTH = L2 + L3

# Wrist pitch axis to tool center point
TOOL_LENGTH = L4 + L5

# Total articulated length above shoulder
ARM_LENGTH = L2 + L3 + L4 + L5

# Idealized maximum vertical TCP height
MAX_THEORETICAL_HEIGHT = L1 + ARM_LENGTH

# Idealized maximum horizontal reach
# Does not account for joint limits or tool orientation
MAX_THEORETICAL_REACH = ARM_LENGTH

# Total gripper opening range
GRIPPER_OPENING_RANGE = (
    GRIPPER_MAX_WIDTH - GRIPPER_MIN_WIDTH
)

# Clearance around an aligned and centered block
GRIPPER_TOTAL_CLEARANCE = (
    GRIPPER_MAX_WIDTH - OBJECT_WIDTH
)

GRIPPER_SIDE_CLEARANCE = (
    GRIPPER_TOTAL_CLEARANCE / 2
)


# ==================================================
# 16. JOINT CONFIGURATION
# ==================================================

# Kinematic joint numbering differs from servo IDs.
# J1-J5 describe the five rotational joints.
# The gripper is controlled separately.

JOINT_TO_SERVO = {
    1: 6,   # Base rotation
    2: 5,   # Shoulder pitch
    3: 4,   # Elbow pitch
    4: 3,   # Wrist pitch
    5: 2    # Wrist rotation
}

JOINT_NAMES = {
    1: "Base",
    2: "Shoulder",
    3: "Elbow",
    4: "Wrist Pitch",
    5: "Wrist Rotation"
}

# Reference pulses from the upright configuration.
# Physical angular alignment still requires validation.

JOINT_REFERENCE_PULSES = {
    joint_id: UPRIGHT_POSE[servo_id]
    for joint_id, servo_id in JOINT_TO_SERVO.items()
}

# Provisional angular reference convention
JOINT_REFERENCE_ANGLES = {
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.0
}

# To be determined experimentally.
# Signed degrees of rotation per pulse unit.

JOINT_DEGREES_PER_PULSE = {
    1: .09,
    2: .09,
    3: -.09,
    4: -.09,
    5: .09
}

# To be determined experimentally.
# Each entry will contain (minimum, maximum).

JOINT_PULSE_LIMITS = {
    1: (500, 2500),
    2: (500, 2500),
    3: (500, 2500),
    4: (500, 2500),
    5: (500, 2500)
}

JOINT_ANGLE_LIMITS = {
    1: (-154.8, 25.2),
    2: (-79.2, 100.8),
    3: (-99.9, 80.1),
    4: (-63.9, 116.1),
    5: (-90.0, 90.0)
}

# ==================================================
# 17. PRINTER ENCLOSURE GEOMETRY
# ==================================================

PRINTER_OPENING_WIDTH = 280.0
PRINTER_OPENING_HEIGHT = 310.0  # Measured from build plate
PRINTER_OPENING_BOTTOM = 60.0

ROBOT_TO_PRINTER = 80.0
PRINTER_INTERNAL_DEPTH = 300.0

# Printer boundaries in robot coordinates
PRINTER_X_MIN = ROBOT_TO_PRINTER
PRINTER_X_MAX = PRINTER_X_MIN + PRINTER_INTERNAL_DEPTH

PRINTER_Y_MIN = -PRINTER_OPENING_WIDTH / 2
PRINTER_Y_MAX = PRINTER_OPENING_WIDTH / 2

PRINTER_Z_MIN = PRINTER_OPENING_BOTTOM
PRINTER_Z_MAX = PLATE_HEIGHT + PRINTER_OPENING_HEIGHT


# ==================================================
# 18. COLLISION DETECTION CONFIGURATION
# ==================================================

COLLISION_SAMPLE_SPACING = 2.0  # mm
COLLISION_SAFETY_MARGIN = 10.0   # mm

# Provisional bounding radii for robot links (mm)
LINK_COLLISION_RADII = {
    "upper_arm": 25.0,
    "forearm": 25.0,
    "wrist": 25.0,
    "gripper": 40.0
}

# ==================================================
# 19. TRAJECTORY PLANNING CONFIGURATION
# ==================================================

TRAJECTORY_ANGLE_STEP = 1.0  # Maximum joint step (degrees)


# ==================================================
# 20. GRASPING WORKSPACE CONFIGURATION
# ==================================================

GRASP_PITCH_MIN = 75.0
GRASP_PITCH_MAX = 160.0
GRASP_PITCH_STEP = 5.0

GRASP_ROLL_MIN = -90.0
GRASP_ROLL_MAX = 90.0
GRASP_ROLL_STEP = 15.0

WORKSPACE_GRID_SPACING = 10.0



GRIPPER_MAX_WIDTH = 59.0
GRIPPER_MIN_WIDTH = 10.0

GRIPPER_OPEN_PULSE = 770
GRIPPER_OPEN_WIDTH = 58.0

GRIPPER_OBJECT_PULSE = 1400

PRE_GRASP_DISTANCE = 40.0  # mm

# ==================================================
# 18. PRINT CONFIGURATION SUMMARY
# ==================================================

if __name__ == "__main__":

    print("\nME556 FINAL PROJECT CONFIGURATION")
    print("=" * 55)

    print("\nSerial Communication")
    print(f"Port: {PORT}")
    print(f"Baud rate: {BAUD_RATE}")

    print("\nCamera Geometry")
    print(f"Camera to plate: {CAMERA_TO_PLATE:.2f} mm")
    print(f"Camera height: {CAMERA_HEIGHT:.2f} mm")
    print(f"Camera to object: {CAMERA_TO_OBJECT:.2f} mm")

    print("\nBuild Plate Geometry")
    print(f"Plate width: {PLATE_WIDTH:.2f} mm")
    print(f"Plate length: {PLATE_LENGTH:.2f} mm")
    print(f"Plate height: {PLATE_HEIGHT:.2f} mm")
    print(f"Plate center: {PLATE_CENTER}")

    print("\nRobot Placement")
    print(f"Robot to plate: {ROBOT_TO_PLATE:.2f} mm")
    print(f"Lateral offset: {ROBOT_LATERAL_OFFSET:.2f} mm")

    print("\nObject Geometry")
    print(f"Object length: {OBJECT_LENGTH:.2f} mm")
    print(f"Object width: {OBJECT_WIDTH:.2f} mm")
    print(f"Object height: {OBJECT_HEIGHT:.2f} mm")
    print(f"Object colors: {OBJECT_COLORS}")

    print("\nGrasping Coordinates")
    print(f"Object top Z: {OBJECT_TOP_Z:.2f} mm")
    print(f"Grasp Z: {OBJECT_GRASP_Z:.2f} mm")
    print(f"Approach Z: {OBJECT_APPROACH_Z:.2f} mm")

    print("\nPerspective Compensation")
    print(f"Magnification: {PERSPECTIVE_MAGNIFICATION:.4f}")
    print(f"Correction factor: {HEIGHT_CORRECTION_FACTOR:.4f}")

    print("\nCheckerboard Configuration")
    print(f"Internal corners: {CHECKERBOARD_SIZE}")
    print(f"Square size: {CHECKERBOARD_SQUARE_SIZE:.2f} mm")
    print(f"Calibration images: {CALIBRATION_IMAGE_COUNT}")
    print(f"Reference point: {CHECKERBOARD_REFERENCE}")

    print("\nRobot Arm Geometry")
    print(f"L1 - Shoulder height: {L1:.2f} mm")
    print(f"L2 - Upper arm: {L2:.2f} mm")
    print(f"L3 - Forearm: {L3:.2f} mm")
    print(f"L4 - Wrist length: {L4:.2f} mm")
    print(f"L5 - Gripper length: {L5:.2f} mm")
    print(f"D1 - Shoulder offset: {D1:.2f} mm")
    print(f"D2 - Wrist offset: {D2:.2f} mm")

    print("\nDerived Robot Geometry")
    print(f"Main arm length: {MAIN_ARM_LENGTH:.2f} mm")
    print(f"Tool length: {TOOL_LENGTH:.2f} mm")
    print(f"Total arm length: {ARM_LENGTH:.2f} mm")
    print(f"Theoretical height: {MAX_THEORETICAL_HEIGHT:.2f} mm")
    print(f"Theoretical reach: {MAX_THEORETICAL_REACH:.2f} mm")

    print("\nGripper Geometry")
    print(f"Maximum opening: {GRIPPER_MAX_WIDTH:.2f} mm")
    print(f"Minimum opening: {GRIPPER_MIN_WIDTH:.2f} mm")
    print(f"Opening range: {GRIPPER_OPENING_RANGE:.2f} mm")
    print(f"Pad height: {GRIPPER_PAD_HEIGHT:.2f} mm")
    print(f"Pad width: {GRIPPER_PAD_WIDTH}")
    print(f"Side clearance: {GRIPPER_SIDE_CLEARANCE:.2f} mm")

    print("\nJoint Configuration")

    for joint_id, joint_name in JOINT_NAMES.items():

        servo_id = JOINT_TO_SERVO[joint_id]
        reference = JOINT_REFERENCE_PULSES[joint_id]
        calibration = JOINT_DEGREES_PER_PULSE[joint_id]

        print(
            f"J{joint_id}: {joint_name} | "
            f"Servo {servo_id} | "
            f"Reference pulse: {reference} | "
            f"Calibration: {calibration}"
        )

    print("\n" + "=" * 55)
