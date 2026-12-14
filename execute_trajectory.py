
import time
import json
import argparse
import serial

from pathlib import Path

from config import (
    PORT,
    BAUD_RATE,
    SERIAL_TIMEOUT,
    SERVO_NAMES
)

from servo_control import (
    read_servo_positions,
    move_servo
)


# ==================================================
# 1. SETTINGS
# ==================================================

WAYPOINT_FILE = Path("optimized_waypoints.json")

MOVE_DURATION = 3000
SETTLE_TIME = 0.5

MAX_PULSE_CHANGE = 400
POSITION_TOLERANCE = 10

STOP_AT = "Transfer preparation"

SERVO_LIMITS = {
    1: (500, 1400),
    2: (500, 2500),
    3: (500, 2500),
    4: (500, 2500),
    5: (500, 2500),
    6: (500, 2500)
}


# ==================================================
# 2. LOAD OPTIMIZED TRAJECTORY
# ==================================================

def load_trajectory():

    with open(WAYPOINT_FILE, "r") as file:
        data = json.load(file)

    waypoints = data["waypoints"]

    for waypoint in waypoints:

        waypoint["servo_positions"] = {
            int(key): int(value)
            for key, value in
            waypoint["servo_positions"].items()
        }

    return waypoints, data["collision_issues"]


# ==================================================
# 3. SERVO POSITION CHECKS
# ==================================================

def get_positions(robot):

    positions = read_servo_positions(robot)

    if not positions or any(
        servo_id not in positions
        for servo_id in range(1, 7)
    ):
        raise RuntimeError(
            "Unable to read servo positions."
        )

    return positions


def positions_match(current, target):

    return all(
        abs(current[servo_id] - target[servo_id])
        <= POSITION_TOLERANCE
        for servo_id in range(1, 7)
    )


def changed_servos(start, goal):

    return [
        servo_id
        for servo_id in range(1, 7)
        if start[servo_id] != goal[servo_id]
    ]


# ==================================================
# 4. PREFLIGHT CHECK
# ==================================================

def preflight_check(waypoints):

    if not waypoints:
        raise RuntimeError("Empty trajectory.")

    for index, waypoint in enumerate(waypoints):

        positions = waypoint["servo_positions"]

        for servo_id in range(1, 7):

            minimum, maximum = SERVO_LIMITS[servo_id]

            if not minimum <= positions[servo_id] <= maximum:

                raise RuntimeError(
                    f"Pulse limit violation: "
                    f"{waypoint['name']}"
                )

        if index == 0:
            continue

        previous = waypoints[index - 1][
            "servo_positions"
        ]

        changed = changed_servos(
            previous,
            positions
        )

        if len(changed) > 1:

            raise RuntimeError(
                f"Multiple servos change at "
                f"{waypoint['name']}"
            )

        for servo_id in changed:

            difference = abs(
                positions[servo_id]
                - previous[servo_id]
            )

            if difference > MAX_PULSE_CHANGE:

                raise RuntimeError(
                    f"Maximum pulse change exceeded "
                    f"at {waypoint['name']}"
                )

    print("Preflight checks passed.")


# ==================================================
# 5. GROUP INTO MAJOR MOVEMENT STAGES
# ==================================================

def group_stages(waypoints):

    stages = []
    pending = []

    for waypoint in waypoints[1:]:

        pending.append(waypoint)

        if waypoint["major_waypoint"]:

            stages.append({
                "name": waypoint["name"],
                "waypoints": pending.copy()
            })

            pending = []

    if pending:

        raise RuntimeError(
            "Incomplete final movement stage."
        )

    return stages


# ==================================================
# 6. DISPLAY MOVEMENT STAGE
# ==================================================

def display_stage(stage, current, issues):

    print("\n" + "=" * 70)
    print("STAGE:", stage["name"])
    print("=" * 70)

    previous = current.copy()

    for waypoint in stage["waypoints"]:

        target = waypoint["servo_positions"]

        print("\nWaypoint:", waypoint["name"])

        for servo_id in changed_servos(
            previous,
            target
        ):

            print(
                f"{SERVO_NAMES[servo_id]}: "
                f"{previous[servo_id]} "
                f"-> {target[servo_id]}"
            )

        print(
            "Target TCP:",
            [round(value, 1)
             for value in waypoint["tcp"]]
        )

        for issue in issues:

            if issue["goal"] == waypoint["name"]:

                print("COLLISION MODEL WARNING:")
                print(issue.get("details", []))

        previous = target.copy()


# ==================================================
# 7. EXECUTE SINGLE MOVEMENT
# ==================================================

def execute_movement(robot, waypoint, expected):

    target = waypoint["servo_positions"]

    current = get_positions(robot)

    if not positions_match(current, expected):

        print("Unexpected starting position.")
        print("Expected:", expected)
        print("Readback:", current)

        return False

    changed = changed_servos(expected, target)

    if not changed:
        return positions_match(current, target)

    if len(changed) != 1:
        return False

    servo_id = changed[0]

    if abs(
        target[servo_id] - current[servo_id]
    ) > MAX_PULSE_CHANGE:

        print("Movement exceeds pulse limit.")

        return False

    print(
        f"Moving {SERVO_NAMES[servo_id]}: "
        f"{current[servo_id]} "
        f"-> {target[servo_id]}"
    )

    move_servo(
        robot,
        servo_id,
        target[servo_id],
        MOVE_DURATION
    )

    time.sleep(
        MOVE_DURATION / 1000 + SETTLE_TIME
    )

    actual = get_positions(robot)

    if not positions_match(actual, target):

        print("Servo readback mismatch.")
        print("Expected:", target)
        print("Readback:", actual)

        return False

    return True


# ==================================================
# 8. SUPERVISED PHYSICAL TEST
# ==================================================

def supervised_test(
    robot,
    waypoints,
    issues,
    dry_run=True
):

    preflight_check(waypoints)

    stages = group_stages(waypoints)

    expected = waypoints[0]["servo_positions"].copy()

    if not dry_run:

        current = get_positions(robot)

        if not positions_match(current, expected):

            print("\nIncorrect starting position.")
            print("Required:", expected)
            print("Current:", current)

            return False

        print("\nSUPERVISED EMPTY-GRIPPER TEST")

        print(
            "Collision warnings remain unresolved."
        )

        print(
            "Keep printer idle, hands clear, "
            "and power cutoff accessible."
        )

        answer = input(
            "Confirm empty build plate and "
            "clear workspace (y/n): "
        ).strip().lower()

        if answer != "y":
            return False

    for index, stage in enumerate(stages, start=1):

        print(f"\nMAJOR MOVEMENT {index}")

        display_stage(
            stage,
            expected,
            issues
        )

        if not dry_run:

            answer = input(
                "\nApprove this stage? (y/n): "
            ).strip().lower()

            if answer != "y":

                print("Test stopped before movement.")

                return False

        for waypoint in stage["waypoints"]:

            if not dry_run:

                # Confirm individual intermediate
                # movements within a major stage.

                if len(stage["waypoints"]) > 1:

                    answer = input(
                        f"Execute {waypoint['name']} "
                        f"(y/n): "
                    ).strip().lower()

                    if answer != "y":

                        print("Test stopped.")

                        return False

                success = execute_movement(
                    robot,
                    waypoint,
                    expected
                )

                if not success:

                    print("Movement failed.")

                    return False

                answer = input(
                    "Movement completed without "
                    "contact? (y/n): "
                ).strip().lower()

                if answer != "y":

                    print("Test stopped.")

                    return False

            expected = waypoint[
                "servo_positions"
            ].copy()

        print("\nStage completed:", stage["name"])

        if stage["name"] == STOP_AT:

            print("\nEXTRACTION TEST COMPLETE")

            print(
                "Stopping before base rotation."
            )

            print("Final servo positions:", expected)

            if dry_run:

                print(
                    "Dry run only. "
                    "No servo commands transmitted."
                )

            else:

                print(
                    "Visually verify gripper and "
                    "arm clearance from printer."
                )

                print(
                    "Robot remains at its "
                    "current configuration."
                )

            return True

    return False


# ==================================================
# 9. MAIN PROGRAM
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    waypoints, issues = load_trajectory()

    if not args.execute:

        supervised_test(
            robot=None,
            waypoints=waypoints,
            issues=issues,
            dry_run=True
        )

        return

    try:

        with serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=SERIAL_TIMEOUT
        ) as robot:

            time.sleep(2)

            supervised_test(
                robot=robot,
                waypoints=waypoints,
                issues=issues,
                dry_run=False
            )

    except KeyboardInterrupt:

        print("\nTest interrupted.")

        print(
            "An already transmitted movement "
            "may still finish."
        )

    except Exception as error:

        print("\nERROR:", error)

        print("No further movements commanded.")


if __name__ == "__main__":

    main()
