import json
import sys
import time
import cv2
import numpy as np
from config import (CAMERA_ID, CAMERA_WIDTH, CAMERA_HEIGHT_PIXELS, UPRIGHT_POSE,
                    SERVO_NAMES, PLATE_HEIGHT, OBJECT_HEIGHT, PAYLOAD_SAFETY_MARGIN)
from model_based_detection import ModelBasedDetector
from integrated_grasp_planning import plan_grasp
from forward_kinematics import forward_kinematics, pulses_to_angles
from collision_detection import check_collision, get_tool_rotation, get_payload_clearance

REFERENCE_FILE = 'reference_grasp.json'
EXTRACTION_FILE = 'reference_extraction.json'
TRAJECTORY_FILE = 'integrated_trajectory.json'
MAX_PULSE_CHANGE = 400
SERVO_LIMITS = {i: (500, 1400 if i == 1 else 2500) for i in range(1, 7)}


def load_json(filename):
    with open(filename) as f:
        return json.load(f)


def json_converter(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save_json(filename, data):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4, default=json_converter)


def normalize_positions(p):
    return {int(k): int(v) for k, v in p.items()}


def object_distance(obj):
    return float(np.hypot(obj['x'], obj['y']))


def detect_objects(excluded_colors=None, automatic=False):
    deadline = time.monotonic() + 45
    stable_since = None
    expected_colors = {'red', 'blue', 'orange'} - (excluded_colors or set())
    detector = ModelBasedDetector()
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT_PIXELS)
    print('Waiting for stable detections; Q to abort.' if automatic else 'Press S to accept stable detections; Q to quit.')
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera unavailable')
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera frame unavailable')
            detector.process_frame(frame)
            objects = [o for o in detector.get_ready_objects()
                       if o['color'] not in (excluded_colors or set())]
            display = frame.copy()
            for i, o in enumerate(objects):
                cv2.putText(display, f"{o['color']} X={o['x']:.1f} Y={o['y']:.1f}",
                            (15, 30 + 30*i), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
            cv2.imshow('ME556 Object Detection', display)
            key = cv2.waitKey(1) & 255
            if key in (ord('q'), 27):
                return []
            if automatic:
                if time.monotonic() > deadline:
                    raise RuntimeError('Timed out waiting for all remaining blocks')
                if {o['color'] for o in objects} == expected_colors:
                    if stable_since is None:
                        stable_since = time.monotonic()
                    if time.monotonic() - stable_since >= 2:
                        return objects
                else:
                    stable_since = None
            elif key == ord('s') and objects:
                return objects
    finally:
        cap.release()
        cv2.destroyAllWindows()


def create_waypoint(name, positions, carrying=False, major=False):
    p = normalize_positions(positions)
    q = np.asarray(pulses_to_angles(p))
    return dict(name=name, servo_positions=p, joint_angles=q.tolist(),
                tcp=np.asarray(forward_kinematics(q)['tcp']).tolist(),
                carrying_object=carrying, major_waypoint=major)


def add_movement(w, servo, pulse, name, carrying=False, major=False):
    p = w[-1]['servo_positions'].copy()
    start = p[servo]
    pulse = int(pulse)
    lo, hi = SERVO_LIMITS[servo]
    if not lo <= pulse <= hi:
        raise RuntimeError(f'Servo {servo} limit: {pulse}')
    if start == pulse:
        return
    n = int(np.ceil(abs(pulse-start)/MAX_PULSE_CHANGE))
    for i, v in enumerate(np.linspace(start, pulse, n+1)[1:], 1):
        p[servo] = int(round(v))
        w.append(create_waypoint(name if i == n else name+' intermediate', p,
                                 carrying, major and i == n))


def payload_parameters(grasp, q):
    center = np.array([*grasp['object_position'][:2], PLATE_HEIGHT+OBJECT_HEIGHT/2])
    return dict(grasp_rotation=get_tool_rotation(q),
                object_orientation=float(grasp['object_orientation']),
                payload_offset=center-np.asarray(forward_kinematics(q)['tcp']))


def validate_trajectory(w, grasp):
    g = next(x for x in w if x['name'] == 'Grasp position')
    params = payload_parameters(grasp, np.array(g['joint_angles']))
    issues = []
    lifted = False
    previous = None
    for i, wp in enumerate(w):
        p = wp['servo_positions']
        if any(not SERVO_LIMITS[s][0] <= v <= SERVO_LIMITS[s][1] for s,v in p.items()):
            issues.append(dict(waypoint=i, name=wp['name'], details=['Servo limit']))
        a = np.array(w[max(0,i-1)]['joint_angles'])
        b = np.array(wp['joint_angles'])
        carrying = wp['carrying_object'] or w[max(0,i-1)]['carrying_object']
        n = max(1, int(np.ceil(np.max(np.abs(b-a)))))
        first = None
        for q in np.linspace(a,b,n+1):
            result = check_collision(q, gripper_open=not carrying, carrying_object=carrying, **params)
            details = list(result['details'])
            if carrying and (wp['name'] == 'Close gripper' or wp['name'].startswith('Extraction')):
                c = get_payload_clearance(q, surface_z=PLATE_HEIGHT, **params)
                if c >= PAYLOAD_SAFETY_MARGIN:
                    lifted = True
                if c >= PAYLOAD_SAFETY_MARGIN or (not lifted and c >= -.001 and (previous is None or c >= previous-.001)):
                    details = [d for d in details if not (d.get('link') == 'carried_object' and d.get('obstacle') in ('build_plate','lower_boundary'))]
                if c < -.001:
                    details.append(dict(link='carried_object', obstacle='plate penetration'))
                previous = c
            if (details or (result['collision'] and not result['details'])) and first is None:
                first = dict(waypoint=i, name=wp['name'], details=details or ['Unspecified collision'], joint_angles=q.tolist())
        if first:
            issues.append(first)
        if wp['name'] == 'Object released':
            r = check_collision(b, gripper_open=True, carrying_object=False)
            if r['collision']:
                issues.append(dict(waypoint=i,name=wp['name'],details=r['details']))
    return not issues, issues


def plan_release_position(p, params):
    candidates = []
    for pulse in range(p[5],1801,5):
        q = pulses_to_angles(dict(p, **{}) | {5:pulse})
        if check_collision(q, gripper_open=False, carrying_object=True, **params)['collision']:
            break
        c = get_payload_clearance(q, **params)
        if 10 <= c <= 20 and not check_collision(q,gripper_open=True,carrying_object=False)['collision']:
            candidates.append((abs(c-15),pulse,c))
    if not candidates:
        raise RuntimeError('No valid release position')
    return min(candidates)[1:]


def generate_trajectory(grasp, shoulder):
    target = normalize_positions(grasp['servo_positions'])
    w = [create_waypoint('Upright', UPRIGHT_POSE, major=True)]
    def move(s,p,name,carrying=False,major=False):
        add_movement(w,s,p,name,carrying,major)
    move(1,1000,'Open gripper')
    move(5,shoulder,'Shoulder backward',major=True)
    move(6,target[6],'Align base with object',major=True)
    move(2,target[2],'Align wrist rotation')
    move(4,900,'Elbow preparation',major=True)
    move(3,1190,'Wrist preparation',major=True)
    move(4,target[4],'Grasp elbow adjustment')
    move(3,target[3],'Grasp wrist adjustment')
    move(5,target[5],'Grasp position',major=True)
    w[-1].update(name='Grasp position',major_waypoint=True)
    params = payload_parameters(grasp,np.array(w[-1]['joint_angles']))
    move(1,1400,'Close gripper',True,True)
    extraction = load_json(EXTRACTION_FILE)
    if not extraction.get('loaded_extraction_verified'):
        raise RuntimeError('Reference extraction not verified')
    for i, wp in enumerate(extraction['waypoints'][1:],1):
        move(5,normalize_positions(wp['servo_positions'])[5],f'Extraction {i}',True,True)
    move(4,700,'Transfer elbow',True)
    move(3,1190,'Transfer wrist',True)
    move(5,830,'Transfer preparation',True,True)
    move(6,1200,'Rotate toward tabletop',True,True)
    pulse,clearance = plan_release_position(w[-1]['servo_positions'],params)
    move(5,pulse,'Above tabletop - release position',True,True)
    move(1,1000,'Object released',False,True)
    # Return shoulder before elbow to avoid the outward elbow sweep.
    for s in (1,5,3,4,2,6):
        move(s,UPRIGHT_POSE[s],'Return '+SERVO_NAMES[s],major=True)
    w[-1].update(name='Return upright',major_waypoint=True)
    return w,clearance


def plan(grasp):
    best = None
    for shoulder in (880,830,780,730,680,630,600,930,980):
        print(f'Testing entry shoulder {shoulder}...',flush=True)
        try:
            w,c = generate_trajectory(grasp,shoulder)
        except RuntimeError as e:
            print(e)
            continue
        valid,issues = validate_trajectory(w,grasp)
        candidate = (w,c,valid,issues)
        if valid:
            return candidate
        if best is None or len(issues)<len(best[3]):
            best = candidate
    if best is None:
        raise RuntimeError('No complete trajectory generated')
    return best


def print_trajectory(w):
    for i,wp in enumerate(w):
        if wp['major_waypoint']:
            print(f"{i:02d}. {wp['name']}: {np.round(wp['tcp'],1)}")


def print_validation(w,valid,issues):
    print('Total waypoints:',len(w))
    print('Collision valid:',valid)
    print('Flagged segments:',len(issues))
    for issue in issues:
        print(issue['waypoint'],issue['name'],issue['details'])


import serial
from servo_control import move_multiple_servos, move_servo, read_servo_positions, PORT, BAUD_RATE


# ============================================================
# PHYSICAL ROBOT EXECUTION
# ============================================================

MOVE_DURATION = 3000

SETTLE_TIME = 0.5
RELEASE_DURATION = 4000
RELEASE_SETTLE_TIME = 1.0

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


def consolidate_waypoints(waypoints):
    """Merge only monotonic single-servo runs; preserve grasp/release stops."""
    result = [dict(waypoints[0], original_indices=[0])]
    previous_servo = None
    previous_direction = 0
    protected = {'Grasp position', 'Close gripper', 'Above tabletop - release position', 'Object released'}
    for i, wp in enumerate(waypoints[1:], 1):
        a = waypoints[i-1]['servo_positions']
        b = wp['servo_positions']
        changed = [j for j in b if a[j] != b[j]]
        servo = changed[0] if len(changed) == 1 else None
        direction = (1 if b[servo] > a[servo] else -1) if servo else 0
        last = result[-1]
        merge = (servo is not None and servo != 1 and servo == previous_servo
                 and direction == previous_direction
                 and last['name'] not in protected
                 and last['carrying_object'] == wp['carrying_object'])
        item = dict(wp, original_indices=[i])
        if merge:
            item['original_indices'] = last['original_indices'] + [i]
            result[-1] = item
        else:
            result.append(item)
        previous_servo, previous_direction = servo, direction
    return result


SPEED_FACTOR = 2

def coordinate_waypoints(w, grasp):
    """Combine only adjacent base and wrist-roll alignment moves."""
    out = [w[0]]
    i = 1
    while i < len(w):
        if i+1 < len(w) and w[i]['name'] == 'Align base with object' and w[i+1]['name'] == 'Align wrist rotation':
            a, b, c = out[-1], w[i], w[i+1]
            start, end = a['servo_positions'], c['servo_positions']
            changed = {j for j in end if start[j] != end[j]}
            if changed == {2, 6}:
                merged = dict(c, name='Coordinated base and wrist alignment', major_waypoint=True,
                              original_indices=b.get('original_indices', [])+c.get('original_indices', []))
                # Check asynchronous extremes and intermediate combinations.
                safe = True
                qa, qc = np.array(a['joint_angles']), np.array(c['joint_angles'])
                for base in np.linspace(qa[0], qc[0], max(2,int(np.ceil(abs(qc[0]-qa[0])))+1)):
                    for roll in np.linspace(qa[4], qc[4], max(2,int(np.ceil(abs(qc[4]-qa[4])))+1)):
                        q = qa.copy(); q[0]=base; q[4]=roll
                        if check_collision(q, gripper_open=True, carrying_object=False)['collision']:
                            safe=False; break
                    if not safe: break
                candidate = out+[merged]+w[i+2:]
                if safe and validate_trajectory(candidate, grasp)[0]:
                    out.append(merged); i+=2; continue
        out.append(w[i]); i+=1
    return out


def movement_duration(delta):
    return max(
        1000,
        int(np.ceil(abs(delta) * 3000 / (400 * SPEED_FACTOR)))
    )


def execute_trajectory(robot, waypoints, grasp, smooth=False, automatic=False):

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

    print("\nMONITORED AUTOMATIC EXECUTION" if automatic else "\nSUPERVISED EXECUTION")
    print("=" * 60)
    print("Press Ctrl+C to abort further commands.")
    print("Keep the physical power cutoff accessible.")
    print("Keep hands clear of the robot.")

    confirmation = "START" if automatic else input(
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

        if len(changed) != 1 and not (set(changed) == {2, 6} and waypoint["name"] == "Coordinated base and wrist alignment" and "--coordinated" in sys.argv):

            raise RuntimeError(
                "Multiple servo changes detected."
            )

        servo = changed[0]

        pulse = target[servo]

        minimum, maximum = SERVO_LIMITS[servo]

        if any(not SERVO_LIMITS[j][0] <= target[j] <= SERVO_LIMITS[j][1] for j in changed):

            raise RuntimeError(
                "Servo limit exceeded."
            )

        if abs(
            pulse - expected[servo]
        ) > MAX_PULSE_CHANGE and not smooth:

            raise RuntimeError(
                "Movement exceeds pulse change limit."
            )

        print("\n" + "-" * 60)

        print(
            f"Waypoint {index}: "
            f"{waypoint['name']}"
        )

        print(
            f"Servos: {[(SERVO_NAMES[j], actual[j], target[j]) for j in changed]}"
        )

        print(
            f"Pulse: {actual[servo]} -> {pulse}"
        )

        print(
            "Target TCP:",
            np.round(waypoint["tcp"], 1)
        )

        if waypoint["name"] == "Object released":
            if automatic:
                print("Release clearance is modeled, not independently sensed.")

            print(
                "Verify actual object clearance "
                "and clear collection area."
            )

        response = "" if automatic else input(
            "Enter = move, Q = abort: "
        ).strip().lower()

        if response != "":

            raise RuntimeError(
                "Execution aborted."
            )

        duration = movement_duration(max(abs(target[j]-actual[j]) for j in changed)) if smooth else MOVE_DURATION
        releasing = servo == 1 and waypoint["name"] == "Object released"
        if releasing:
            duration = RELEASE_DURATION
        print(f"Duration: {duration / 1000:.2f} seconds")
        if smooth:
            print("Original waypoints:", waypoint.get("original_indices", []))

        if len(changed) > 1:
            move_multiple_servos(robot, {j:target[j] for j in changed}, max(duration, 3000))
            duration = max(duration, 3000)
        else:
            move_servo(robot, servo, pulse, duration)

        time.sleep(
            duration / 1000
            + (RELEASE_SETTLE_TIME if releasing else SETTLE_TIME)
        )

        actual = get_positions(robot)

        if not positions_match(actual, target):

            raise RuntimeError(
                "Servo readback mismatch."
            )

        if waypoint["name"] == "Close gripper" and not automatic:

            response = input(
                "Is the object securely held? "
                "[y/N]: "
            ).strip().lower()

            if response != "y":

                raise RuntimeError(
                    "Grasp not confirmed."
                )

        response = "y" if automatic else input(
            "Movement physically clear? "
            "[y/N]: "
        ).strip().lower()

        if response != "y":

            raise RuntimeError(
                "Physical movement not confirmed."
            )

        expected = target

    print("\nPick-and-place sequence complete.")



def main():
    automatic = '--auto' in sys.argv
    if automatic and '--coordinated' in sys.argv:
        raise RuntimeError('Test coordinated mode under supervision using --smooth --coordinated first.')
    smooth = automatic or '--smooth' in sys.argv or '--plan-smooth' in sys.argv
    execute = automatic or '--execute' in sys.argv or '--smooth' in sys.argv
    if '--plan-smooth' in sys.argv:
        execute = False
    print('ME556 ROBOTIC PICK AND PLACE SYSTEM')
    print('Mode:', ('MONITORED AUTO' if automatic else 'SUPERVISED SMOOTH' if smooth else 'SUPERVISED EXECUTION') if execute else 'PLANNING ONLY')
    reference = load_json(REFERENCE_FILE)
    if not reference.get('grasp_contact_confirmed'):
        raise RuntimeError('Reference grasp not confirmed')
    completed = set()
    if automatic and execute:
        if '--clear-collection' not in sys.argv:
            raise RuntimeError('Automatic operation requires a collection arrangement that clears blocks without hands entering the robot workspace. Use --auto --clear-collection only when this is established.')
        print('Monitored automatic motion. Grasp and release are not independently sensed.')
        print('Before launch: upright, printer idle and cool, blocks loose, door clear, base secure, power cutoff accessible.')
        print('Keep hands outside the robot workspace throughout the run.')
        for seconds in range(5, 0, -1):
            print(f'Starting in {seconds} seconds; Ctrl+C to abort.', flush=True)
            time.sleep(1)
    while True:
        objects = detect_objects(completed, automatic=automatic)
        if not objects:
            return
        objects.sort(key=object_distance)
        for obj in objects:
            print(obj['color'],round(object_distance(obj),2),'mm')
        selected = objects[0]
        print('Selected:',selected['color'])
        result = plan_grasp(selected,reference)
        grasp = result[0] if isinstance(result,tuple) else result
        if not grasp:
            raise RuntimeError('No grasp solution')
        w,c,valid,issues = plan(grasp)
        print('Estimated release clearance:',round(c,2),'mm')
        print_trajectory(w)
        print_validation(w,valid,issues)
        save_json(TRAJECTORY_FILE,dict(color=selected['color'],detected_object=selected,
                  grasp=grasp,waypoint_count=len(w),collision_valid=valid,
                  collision_issues=issues,execution_authorized=False,waypoints=w))
        if smooth and valid:
            original = w
            w = consolidate_waypoints(original)
            if "--coordinated" in sys.argv:
                w = coordinate_waypoints(w, grasp)
            valid, issues = validate_trajectory(w, grasp)
            print('Original movements:', len(original)-1)
            print('Smooth movements:', len(w)-1)
            for i, wp in enumerate(w[1:], 1):
                print(f"{i:02d}. {wp['name']} | original {wp['original_indices']}")
            print_validation(w, valid, issues)
            save_json('smooth_trajectory.json', dict(color=selected['color'], grasp=grasp,
                      collision_valid=valid, collision_issues=issues, waypoints=w,
                      execution_authorized=False))
        if not execute or not valid:
            print('No robot movements commanded.')
            return
        print('Confirm printer is idle and cool, blocks loose, base secure, and collection area clear.')
        with serial.Serial(PORT,BAUD_RATE,timeout=2) as robot:
            time.sleep(2)
            execute_trajectory(robot,w,grasp,smooth=smooth,automatic=automatic)
        completed.add(selected['color'])
        if len(completed) >= 3:
            print('All three cycles completed (grasp success not independently sensed).')
            return
        if automatic:
            print('Upright cycle complete. Five-second pause; keep hands outside the workspace.', flush=True)
            time.sleep(5)
        elif input('Remove released object. Enter to continue, Q to quit: ').strip():
            return


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nAborted. Last commanded movement may still be active.')
    except Exception as error:
        print(f'ERROR: {error}')
        raise
    finally:
        print('No further movements commanded.')
