
from pathlib import Path
import shutil

path = Path("main.py")

source = path.read_text()

backup = Path("main_before_execution.py")

if backup.exists():
    raise RuntimeError(
        "Backup already exists. "
        "Do not apply this update twice."
    )

# ============================================================
# ADD EXECUTION IMPORTS
# ============================================================

source = """
import sys
import time
import serial

from servo_control import (
    move_servo,
    read_servo_positions,
    PORT,
    BAUD_RATE
)
""" + source


# ============================================================
# IMPROVE PRINTER ENTRY CLEARANCE
# ============================================================

old = """        5, 980,
        "Shoulder backward","""

new = """        5, 880,
        "Shoulder backward","""

if old not in source:
    raise RuntimeError(
        "Expected shoulder preparation not found."
    )

source = source.replace(old, new, 1)


# ============================================================
# CORRECT PAYLOAD SUPPORT MARGIN
# ============================================================

old = """                if (
                    not payload_lifted
                    and nonpenetrating
                    and moving_away
                ):"""

new = """                if (
                    nonpenetrating
                    and (
                        clearance >= PAYLOAD_SAFETY_MARGIN
                        or (
                            not payload_lifted
                            and moving_away
                        )
                    )
                ):"""

if old not in source:
    raise RuntimeError(
        "Expected payload validation not found."
    )

source = source.replace(old, new, 1)


# ============================================================
# SUPERVISED EXECUTION
# ============================================================

execution_code = '''

# ============================================================
# PHYSICAL ROBOT EXECUTION
# ============================================================

MOVE_DURATION = 3000

SETTLE_TIME = 0.5

POSITION_TOLERANCE = 10


def get_positions(robot):

    positions = read_servo_positions(robot)

    if set(positions) != set(range(1, 7)):

        raise RuntimeError(
            "Unable to read all servo positions."
        )

    return normalize_positions(positions)


def positions_match(actual, expected):

    return all(
        abs(actual[s] - expected[s])
        <= POSITION_TOLERANCE
        for s in expected
    )


def execute_trajectory(robot, waypoints, grasp):

    valid, issues = validate_trajectory(
        waypoints,
        grasp
    )

    if not valid:

        print_validation(
            waypoints,
            valid,
            issues
        )

        raise RuntimeError(
            "Trajectory validation failed. "
            "Execution blocked."
        )

    expected = normalize_positions(
        waypoints[0]["servo_positions"]
    )

    actual = get_positions(robot)

    if not positions_match(actual, expected):

        raise RuntimeError(
            "Robot is not in the expected upright pose."
        )

    print("\\\\nSUPERVISED EXECUTION")
    print("=" * 60)
    print("Press Ctrl+C to abort further commands.")
    print("Keep the physical power cutoff accessible.")
    print("Keep hands clear of the robot.")

    confirmation = input(
        "Type START to begin: "
    ).strip()

    if confirmation != "START":

        raise RuntimeError(
            "Execution cancelled."
        )

    for index, waypoint in enumerate(
        waypoints[1:], 1
    ):

        target = normalize_positions(
            waypoint["servo_positions"]
        )

        actual = get_positions(robot)

        if not positions_match(actual, expected):

            raise RuntimeError(
                "Unexpected servo position."
            )

        changed = [
            servo
            for servo in target
            if target[servo] != expected[servo]
        ]

        if not changed:

            continue

        if len(changed) != 1:

            raise RuntimeError(
                "Multiple servo changes detected."
            )

        servo = changed[0]

        pulse = target[servo]

        minimum, maximum = SERVO_LIMITS[servo]

        if not minimum <= pulse <= maximum:

            raise RuntimeError(
                "Servo limit exceeded."
            )

        if abs(
            pulse - expected[servo]
        ) > MAX_PULSE_CHANGE:

            raise RuntimeError(
                "Movement exceeds pulse change limit."
            )

        print("\\\\n" + "-" * 60)

        print(
            f"Waypoint {index}: "
            f"{waypoint['name']}"
        )

        print(
            f"Servo: {SERVO_NAMES[servo]}"
        )

        print(
            f"Pulse: {actual[servo]} -> {pulse}"
        )

        print(
            "Target TCP:",
            np.round(waypoint["tcp"], 1)
        )

        if waypoint["name"] == "Object released":

            print(
                "Verify actual object clearance "
                "and clear collection area."
            )

        response = input(
            "Enter = move, Q = abort: "
        ).strip().lower()

        if response != "":

            raise RuntimeError(
                "Execution aborted."
            )

        move_servo(
            robot,
            servo,
            pulse,
            MOVE_DURATION
        )

        time.sleep(
            MOVE_DURATION / 1000
            + SETTLE_TIME
        )

        actual = get_positions(robot)

        if not positions_match(actual, target):

            raise RuntimeError(
                "Servo readback mismatch."
            )

        if waypoint["name"] == "Close gripper":

            response = input(
                "Is the object securely held? "
                "[y/N]: "
            ).strip().lower()

            if response != "y":

                raise RuntimeError(
                    "Grasp not confirmed."
                )

        response = input(
            "Movement physically clear? "
            "[y/N]: "
        ).strip().lower()

        if response != "y":

            raise RuntimeError(
                "Physical movement not confirmed."
            )

        expected = target

    print("\\\\nPick-and-place sequence complete.")


def run_robot():

    reference = load_json(REFERENCE_FILE)

    if not reference.get(
        "grasp_contact_confirmed"
    ):

        raise RuntimeError(
            "Reference grasp not confirmed."
        )

    completed_colors = set()

    with serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=2
    ) as robot:

        time.sleep(2)

        while True:

            actual = get_positions(robot)

            if not positions_match(
                actual,
                UPRIGHT_POSE
            ):

                raise RuntimeError(
                    "Robot must start upright."
                )

            objects = detect_objects(
                excluded_colors=completed_colors
            )

            if not objects:

                print("No remaining objects.")
                break

            objects.sort(key=object_distance)

            print("\\\\nPICKING SEQUENCE")

            for index, obj in enumerate(
                objects, 1
            ):

                print(
                    f"{index}. "
                    f"{obj['color'].upper()} - "
                    f"{object_distance(obj):.2f} mm"
                )

            selected = objects[0]

            print(
                "\\\\nSelected:",
                selected["color"].upper()
            )

            result = plan_grasp(
                selected,
                reference
            )

            grasp = (
                result[0]
                if isinstance(result, tuple)
                else result
            )

            if not grasp:

                raise RuntimeError(
                    "No grasp solution."
                )

            waypoints = generate_trajectory(grasp)

            valid, issues = validate_trajectory(
                waypoints,
                grasp
            )

            print_trajectory(waypoints)

            print_validation(
                waypoints,
                valid,
                issues
            )

            save_json(
                TRAJECTORY_FILE,
                {
                    "color": selected["color"],
                    "detected_object": selected,
                    "grasp": grasp,
                    "waypoint_count": len(waypoints),
                    "collision_valid": valid,
                    "collision_issues": issues,
                    "execution_authorized": False,
                    "waypoints": waypoints
                }
            )

            if not valid:

                raise RuntimeError(
                    "Collision validation failed."
                )

            execute_trajectory(
                robot,
                waypoints,
                grasp
            )

            completed_colors.add(
                selected["color"]
            )

            if len(completed_colors) >= 3:

                print("\\\\nAll three objects processed.")
                break

            response = input(
                "\\\\nRemove the released object. "
                "Enter = continue, Q = quit: "
            ).strip().lower()

            if response != "":

                break

'''

# ============================================================
# UPDATE PROGRAM ENTRY
# ============================================================

marker = 'if __name__ == "__main__":'

if marker not in source:

    raise RuntimeError(
        "Program entry not found."
    )

source = source.split(marker)[0]

source += execution_code

source += '''

if __name__ == "__main__":

    try:

        if "--execute" in sys.argv:

            run_robot()

        else:

            main()

    except KeyboardInterrupt:

        print("\\\\nABORTED BY USER.")
        print("No additional commands will be sent.")
        print(
            "The last commanded movement "
            "may still be active."
        )

    except Exception as error:

        print(f"\\\\nERROR: {error}")

    finally:

        print("No further movements commanded.")

'''

# Normalize generated newline escapes.

source = source.replace("\\\\n", "\\n")

# Check Python syntax before replacing main.py.

compile(source, "main.py", "exec")

shutil.copy2(path, backup)

path.write_text(source)

print("main.py successfully updated.")
print("Backup: main_before_execution.py")
