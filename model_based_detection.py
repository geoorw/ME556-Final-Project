
import cv2
import numpy as np
import json
import time

from collections import deque
from scipy.optimize import minimize

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    PLATE_HEIGHT,
    PLATE_CORNERS,
    PLATE_X_MIN,
    PLATE_X_MAX,
    PLATE_Y_MIN,
    PLATE_Y_MAX,
    OBJECT_LENGTH,
    OBJECT_WIDTH,
    OBJECT_HEIGHT,
    OBJECT_COLORS,
    OBJECT_TOP_Z,
    OBJECT_GRASP_Z,
    OBJECT_APPROACH_Z,
)

from coordinate_transform import (
    camera_matrix,
    distortion_coefficients,
    rotation_vector,
    translation_vector,
    image_size,
    pixel_to_robot,
    robot_to_pixel,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

WINDOW_NAME = "ME556 - Continuous Model Based Detection"

COLOR_THRESHOLDS_FILE = "color_thresholds.json"

OUTPUT_FILE = "detected_objects.json"

# Segmentation parameters
MIN_CONTOUR_AREA = 500
ROI_MARGIN = 15

OPENING_KERNEL = np.ones((3, 3), dtype=np.uint8)
CLOSING_KERNEL = np.ones((5, 5), dtype=np.uint8)

# Model fitting parameters
MIN_IOU = 0.65
MIN_SOLIDARITY = 0.75

POSITION_SEARCH_RANGE = 30.0

# Tracking parameters
TRACKING_BUFFER_SIZE = 10
MIN_VALID_FRAMES = 10

MAX_POSITION_STD = 1.0          # mm
MAX_ORIENTATION_STD = 3.0       # degrees

MAX_POSITION_JUMP = 4.0         # mm
MAX_ORIENTATION_JUMP = 10.0     # degrees

MAX_FRAME_GAP = 0.5             # seconds

TARGET_DETECTION_HZ = 10.0

# Previous pose optimization
LOCAL_POSITION_RANGE = 8.0      # mm
LOCAL_ANGLE_RANGE = 15.0        # degrees
LOCAL_FIT_IOU = 0.92

# Display colors in BGR format
COLOR_BGR = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "orange": (0, 165, 255),
}

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GRAY = (160, 160, 160)


# ============================================================
# 2. LOAD HSV COLOR THRESHOLDS
# ============================================================

with open(COLOR_THRESHOLDS_FILE, "r") as file:
    thresholds = json.load(file)


# ============================================================
# 3. BUILD PLATE REGION OF INTEREST
# ============================================================

def create_roi():

    points = []

    for corner in PLATE_CORNERS.values():

        x, y, z = corner

        for height in [PLATE_HEIGHT, OBJECT_TOP_Z]:

            u, v = robot_to_pixel(x, y, height)

            points.append([
                round(u),
                round(v)
            ])

    polygon = cv2.convexHull(
        np.array(points, dtype=np.int32)
    )

    mask = np.zeros(
        (image_size[1], image_size[0]),
        dtype=np.uint8
    )

    cv2.fillPoly(mask, [polygon], 255)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (ROI_MARGIN * 2 + 1, ROI_MARGIN * 2 + 1)
    )

    mask = cv2.dilate(mask, kernel)

    return mask


ROI_MASK = create_roi()


# ============================================================
# 4. COLOR SEGMENTATION
# ============================================================

def create_color_mask(hsv, color):

    values = thresholds[color]

    h_min = values["h_min"]
    h_max = values["h_max"]

    s_min = values["s_min"]
    s_max = values["s_max"]

    v_min = values["v_min"]
    v_max = values["v_max"]

    # Standard HSV range
    if h_min <= h_max:

        lower = np.array([
            h_min, s_min, v_min
        ])

        upper = np.array([
            h_max, s_max, v_max
        ])

        mask = cv2.inRange(hsv, lower, upper)

    # Hue wraparound, particularly useful for red
    else:

        lower_1 = np.array([
            h_min, s_min, v_min
        ])

        upper_1 = np.array([
            179, s_max, v_max
        ])

        lower_2 = np.array([
            0, s_min, v_min
        ])

        upper_2 = np.array([
            h_max, s_max, v_max
        ])

        mask_1 = cv2.inRange(
            hsv, lower_1, upper_1
        )

        mask_2 = cv2.inRange(
            hsv, lower_2, upper_2
        )

        mask = cv2.bitwise_or(mask_1, mask_2)

    # Restrict segmentation to the build plate
    mask = cv2.bitwise_and(mask, ROI_MASK)

    # Remove small noise
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        OPENING_KERNEL
    )

    # Fill small gaps
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        CLOSING_KERNEL
    )

    mask = cv2.bitwise_and(mask, ROI_MASK)

    return mask


def detect_contours(frame):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    objects = {}
    masks = {}

    for color in OBJECT_COLORS:

        mask = create_color_mask(hsv, color)

        masks[color] = mask

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        valid_contours = [
            contour
            for contour in contours
            if cv2.contourArea(contour) >= MIN_CONTOUR_AREA
        ]

        # Assumes one object per color
        if valid_contours:

            largest_contour = max(
                valid_contours,
                key=cv2.contourArea
            )

            objects[color] = largest_contour

    return objects, masks


# ============================================================
# 5. GENERATE THE 3D CUBOID MODEL
# ============================================================

def generate_cuboid(x, y, theta):

    half_length = OBJECT_LENGTH / 2
    half_width = OBJECT_WIDTH / 2

    vertices = np.array([

        # Bottom vertices
        [-half_length, -half_width, 0],
        [ half_length, -half_width, 0],
        [ half_length,  half_width, 0],
        [-half_length,  half_width, 0],

        # Top vertices
        [-half_length, -half_width, OBJECT_HEIGHT],
        [ half_length, -half_width, OBJECT_HEIGHT],
        [ half_length,  half_width, OBJECT_HEIGHT],
        [-half_length,  half_width, OBJECT_HEIGHT],

    ], dtype=np.float64)

    angle = np.radians(theta)

    rotation_z = np.array([

        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle),  np.cos(angle), 0],
        [0,              0,            1]

    ])

    rotated_vertices = vertices @ rotation_z.T

    translated_vertices = (
        rotated_vertices
        + np.array([x, y, PLATE_HEIGHT])
    )

    return translated_vertices


# ============================================================
# 6. PROJECT THE CUBOID INTO THE CAMERA IMAGE
# ============================================================

def project_cuboid(x, y, theta):

    vertices = generate_cuboid(x, y, theta)

    projected_points, _ = cv2.projectPoints(

        vertices,
        rotation_vector,
        translation_vector,
        camera_matrix,
        distortion_coefficients

    )

    return projected_points.reshape(-1, 2)


def projected_silhouette(x, y, theta):

    projected_points = project_cuboid(x, y, theta)

    hull = cv2.convexHull(
        projected_points.astype(np.float32)
    )

    return hull


# ============================================================
# 7. BUILD PLATE BOUNDARY VALIDATION
# ============================================================

def inside_build_plate(x, y, theta):

    vertices = generate_cuboid(x, y, theta)

    bottom_vertices = vertices[:4]

    tolerance = 2.0

    for px, py, pz in bottom_vertices:

        if not (
            PLATE_X_MIN - tolerance
            <= px
            <= PLATE_X_MAX + tolerance
        ):
            return False

        if not (
            PLATE_Y_MIN - tolerance
            <= py
            <= PLATE_Y_MAX + tolerance
        ):
            return False

    return True


# ============================================================
# 8. INTERSECTION OVER UNION
# ============================================================

def calculate_iou(observed_hull, model_hull):

    observed_area = cv2.contourArea(
        observed_hull
    )

    model_area = cv2.contourArea(
        model_hull
    )

    intersection_area, _ = cv2.intersectConvexConvex(
        observed_hull,
        model_hull
    )

    intersection_area = max(
        0.0,
        intersection_area
    )

    union_area = (
        observed_area
        + model_area
        - intersection_area
    )

    if union_area <= 0:
        return 0.0

    iou = intersection_area / union_area

    return float(np.clip(iou, 0.0, 1.0))


# ============================================================
# 9. MODEL FITTING OBJECTIVE FUNCTION
# ============================================================

def objective(parameters, observed_hull):

    x, y, theta = parameters

    model_hull = projected_silhouette(
        x, y, theta
    )

    iou = calculate_iou(
        observed_hull,
        model_hull
    )

    return 1.0 - iou


# ============================================================
# 10. ORIENTATION UTILITIES
# ============================================================

def normalize_angle(angle):

    # Square objects repeat every 90 degrees
    return ((angle + 45.0) % 90.0) - 45.0


def angle_difference(angle_1, angle_2):

    return normalize_angle(
        angle_1 - angle_2
    )


def average_orientation(angles):

    angles = np.asarray(
        angles,
        dtype=np.float64
    )

    # Account for 90-degree rotational symmetry
    angles_rad = np.radians(4.0 * angles)

    mean_sin = np.mean(np.sin(angles_rad))
    mean_cos = np.mean(np.cos(angles_rad))

    mean_angle = np.degrees(
        np.arctan2(mean_sin, mean_cos)
    ) / 4.0

    return float(normalize_angle(mean_angle))


def orientation_std(angles, mean_angle):

    differences = [

        angle_difference(angle, mean_angle)

        for angle in angles

    ]

    return float(
        np.sqrt(
            np.mean(
                np.square(differences)
            )
        )
    )


# ============================================================
# 11. OPTIMIZATION
# ============================================================

def optimize_pose(
    initial_pose,
    bounds,
    observed_hull
):

    result = minimize(

        objective,

        np.array(
            initial_pose,
            dtype=np.float64
        ),

        args=(observed_hull,),

        method="Powell",

        bounds=bounds,

        options={
            "maxiter": 100,
            "xtol": 0.05,
            "ftol": 0.0001
        }

    )

    if not np.isfinite(result.fun):
        return None

    if not np.all(np.isfinite(result.x)):
        return None

    return result


# ============================================================
# 12. FIT THE 3D MODEL TO THE OBSERVED OBJECT
# ============================================================

def fit_cuboid(
    contour,
    color,
    previous_pose=None
):

    observed_hull = cv2.convexHull(
        contour.astype(np.float32)
    )

    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return None

    # Observed silhouette centroid
    u = moments["m10"] / moments["m00"]
    v = moments["m01"] / moments["m00"]

    # Initial estimate using the middle height
    initial_position = pixel_to_robot(
        u,
        v,
        OBJECT_GRASP_Z
    )

    x_initial = float(initial_position[0])
    y_initial = float(initial_position[1])

    best_result = None

    # --------------------------------------------------------
    # A. Fast local optimization using previous pose
    # --------------------------------------------------------

    if previous_pose is not None:

        previous_x = previous_pose["x"]
        previous_y = previous_pose["y"]
        previous_theta = previous_pose["orientation"]

        local_bounds = [

            (
                max(
                    PLATE_X_MIN,
                    previous_x - LOCAL_POSITION_RANGE
                ),
                min(
                    PLATE_X_MAX,
                    previous_x + LOCAL_POSITION_RANGE
                )
            ),

            (
                max(
                    PLATE_Y_MIN,
                    previous_y - LOCAL_POSITION_RANGE
                ),
                min(
                    PLATE_Y_MAX,
                    previous_y + LOCAL_POSITION_RANGE
                )
            ),

            (
                previous_theta - LOCAL_ANGLE_RANGE,
                previous_theta + LOCAL_ANGLE_RANGE
            )

        ]

        local_result = optimize_pose(

            [
                previous_x,
                previous_y,
                previous_theta
            ],

            local_bounds,
            observed_hull

        )

        if local_result is not None:

            best_result = local_result

    # --------------------------------------------------------
    # B. Full optimization fallback
    # --------------------------------------------------------

    use_full_search = True

    if best_result is not None:

        local_iou = 1.0 - best_result.fun

        local_x, local_y, local_theta = best_result.x

        if (
            local_iou >= LOCAL_FIT_IOU
            and best_result.success
            and inside_build_plate(
                local_x,
                local_y,
                local_theta
            )
        ):

            use_full_search = False

    if use_full_search:

        x_lower = max(
            PLATE_X_MIN,
            x_initial - POSITION_SEARCH_RANGE
        )

        x_upper = min(
            PLATE_X_MAX,
            x_initial + POSITION_SEARCH_RANGE
        )

        y_lower = max(
            PLATE_Y_MIN,
            y_initial - POSITION_SEARCH_RANGE
        )

        y_upper = min(
            PLATE_Y_MAX,
            y_initial + POSITION_SEARCH_RANGE
        )

        if x_lower >= x_upper:
            return None

        if y_lower >= y_upper:
            return None

        x_initial = np.clip(
            x_initial,
            x_lower,
            x_upper
        )

        y_initial = np.clip(
            y_initial,
            y_lower,
            y_upper
        )

        bounds = [

            (x_lower, x_upper),
            (y_lower, y_upper),
            (-90.0, 90.0)

        ]

        # Multiple starting angles reduce local minima
        for initial_angle in [-30.0, 0.0, 30.0]:

            result = optimize_pose(

                [
                    x_initial,
                    y_initial,
                    initial_angle
                ],

                bounds,
                observed_hull

            )

            if result is None:
                continue

            if best_result is None:

                best_result = result

            elif (
                result.success
                and not best_result.success
            ):

                best_result = result

            elif (
                result.success == best_result.success
                and result.fun < best_result.fun
            ):

                best_result = result

    if best_result is None:
        return None

    # --------------------------------------------------------
    # C. Extract optimized pose
    # --------------------------------------------------------

    x, y, theta = best_result.x

    x = float(x)
    y = float(y)

    theta = float(
        normalize_angle(theta)
    )

    model_points = project_cuboid(
        x, y, theta
    )

    model_hull = projected_silhouette(
        x, y, theta
    )

    iou = calculate_iou(
        observed_hull,
        model_hull
    )

    # --------------------------------------------------------
    # D. Geometric validation
    # --------------------------------------------------------

    contour_area = cv2.contourArea(contour)

    hull_area = cv2.contourArea(
        observed_hull
    )

    if hull_area > 0:

        solidity = contour_area / hull_area

    else:

        solidity = 0.0

    valid_location = inside_build_plate(
        x, y, theta
    )

    accepted = (

        iou >= MIN_IOU

        and solidity >= MIN_SOLIDARITY

        and valid_location

        and best_result.success

    )

    return {

        "color": color,

        "x": x,
        "y": y,

        "orientation": theta,

        "top_center": (
            x, y, OBJECT_TOP_Z
        ),

        "grasp_position": (
            x, y, OBJECT_GRASP_Z
        ),

        "approach_position": (
            x, y, OBJECT_APPROACH_Z
        ),

        "pixel_center": robot_to_pixel(
            x, y, OBJECT_TOP_Z
        ),

        "model_points": model_points,

        "observed_hull": observed_hull,

        "model_hull": model_hull,

        "iou": float(iou),

        "solidity": float(solidity),

        "inside_plate": bool(valid_location),

        "optimizer_success": bool(
            best_result.success
        ),

        "accepted": bool(accepted)

    }


# ============================================================
# 13. TEMPORAL OBJECT TRACKER
# ============================================================

class ObjectTracker:

    def __init__(self, color):

        self.color = color

        self.history = deque(
            maxlen=TRACKING_BUFFER_SIZE
        )

        self.previous_pose = None

        self.latest_result = None

        self.last_update = None

        self.filtered_pose = None

        self.vision_ready = False

        self.status = "NOT DETECTED"


    def reset(self, status="NOT DETECTED"):

        self.history.clear()

        self.previous_pose = None

        self.latest_result = None

        self.last_update = None

        self.filtered_pose = None

        self.vision_ready = False

        self.status = status


    def update(self, result, timestamp):

        # Reject missing or invalid detections
        if result is None:

            self.reset("NOT DETECTED")

            return

        if not result["accepted"]:

            self.reset("FIT REJECTED")

            self.latest_result = result

            return

        # Reset after a long interruption
        if self.last_update is not None:

            frame_gap = timestamp - self.last_update

            if frame_gap > MAX_FRAME_GAP:

                self.reset("TRACKING")

        # Detect significant object movement
        if self.previous_pose is not None:

            dx = (
                result["x"]
                - self.previous_pose["x"]
            )

            dy = (
                result["y"]
                - self.previous_pose["y"]
            )

            position_jump = np.hypot(dx, dy)

            rotation_jump = abs(

                angle_difference(

                    result["orientation"],

                    self.previous_pose["orientation"]

                )

            )

            if (

                position_jump > MAX_POSITION_JUMP

                or rotation_jump > MAX_ORIENTATION_JUMP

            ):

                self.reset("TRACKING")

        # Store the latest valid pose
        self.history.append({

            "x": result["x"],

            "y": result["y"],

            "orientation": result["orientation"],

            "iou": result["iou"],

            "solidity": result["solidity"]

        })

        self.previous_pose = {

            "x": result["x"],

            "y": result["y"],

            "orientation": result["orientation"]

        }

        self.latest_result = result

        self.last_update = timestamp

        self.calculate_filtered_pose()


    def calculate_filtered_pose(self):

        if not self.history:

            self.filtered_pose = None

            self.vision_ready = False

            return

        # Extract position measurements
        x_values = np.array([

            pose["x"]
            for pose in self.history

        ])

        y_values = np.array([

            pose["y"]
            for pose in self.history

        ])

        angles = np.array([

            pose["orientation"]
            for pose in self.history

        ])

        # Average Cartesian position
        mean_x = float(np.mean(x_values))
        mean_y = float(np.mean(y_values))

        # Position standard deviations
        std_x = float(np.std(x_values))
        std_y = float(np.std(y_values))

        position_std = float(
            np.hypot(std_x, std_y)
        )

        # Circular orientation averaging
        mean_angle = average_orientation(angles)

        angle_std = orientation_std(
            angles,
            mean_angle
        )

        mean_iou = float(np.mean([

            pose["iou"]
            for pose in self.history

        ]))

        mean_solidity = float(np.mean([

            pose["solidity"]
            for pose in self.history

        ]))

        valid_frames = len(self.history)

        # ----------------------------------------------------
        # Vision readiness conditions
        # ----------------------------------------------------

        self.vision_ready = bool(

            valid_frames >= MIN_VALID_FRAMES

            and position_std <= MAX_POSITION_STD

            and angle_std <= MAX_ORIENTATION_STD

            and mean_iou >= MIN_IOU

            and mean_solidity >= MIN_SOLIDARITY

            and inside_build_plate(
                mean_x,
                mean_y,
                mean_angle
            )

        )

        if self.vision_ready:

            self.status = "VISION READY"

        else:

            self.status = "TRACKING"

        # ----------------------------------------------------
        # Structured output
        # ----------------------------------------------------

        self.filtered_pose = {

            "color": self.color,

            "vision_ready": self.vision_ready,

            "status": self.status,

            "x": mean_x,

            "y": mean_y,

            "top_center": [

                mean_x,
                mean_y,
                OBJECT_TOP_Z

            ],

            "grasp_position": [

                mean_x,
                mean_y,
                OBJECT_GRASP_Z

            ],

            "approach_position": [

                mean_x,
                mean_y,
                OBJECT_APPROACH_Z

            ],

            "orientation": mean_angle,

            "position_std": position_std,

            "x_std": std_x,

            "y_std": std_y,

            "orientation_std": angle_std,

            "mean_iou": mean_iou,

            "mean_solidity": mean_solidity,

            "valid_frames": valid_frames

        }


    def get_ready_pose(self):

        if not self.vision_ready:
            return None

        if self.last_update is None:
            return None

        age = time.perf_counter() - self.last_update

        if age > MAX_FRAME_GAP:
            return None

        return {

            **self.filtered_pose,

            "measurement_age_seconds": age

        }


# ============================================================
# 14. DETECTION SYSTEM
# ============================================================

class ModelBasedDetector:

    def __init__(self):

        self.trackers = {

            color: ObjectTracker(color)

            for color in OBJECT_COLORS

        }

        self.results = {}

        self.masks = {}

        self.processing_time = 0.0

        self.processing_hz = 0.0

        self.last_frame_time = None

        self.frame_intervals = deque(maxlen=20)


    def process_frame(self, frame):

        start_time = time.perf_counter()

        objects, self.masks = detect_contours(frame)

        self.results = {}

        for color in OBJECT_COLORS:

            tracker = self.trackers[color]

            contour = objects.get(color)

            if contour is None:

                tracker.update(
                    None,
                    start_time
                )

                continue

            fit_start = time.perf_counter()

            result = fit_cuboid(

                contour,

                color,

                previous_pose=tracker.previous_pose

            )

            if result is not None:

                result["processing_time"] = (

                    time.perf_counter() - fit_start

                )

                self.results[color] = result

            tracker.update(
                result,
                start_time
            )

        self.processing_time = (

            time.perf_counter() - start_time

        )

        if self.last_frame_time is not None:

            interval = (

                start_time - self.last_frame_time

            )

            if interval > 0:

                self.frame_intervals.append(interval)

                self.processing_hz = float(

                    1.0 / np.mean(
                        self.frame_intervals
                    )

                )

        self.last_frame_time = start_time

        return self.results


    def get_ready_objects(self):

        ready_objects = []

        for tracker in self.trackers.values():

            pose = tracker.get_ready_pose()

            if pose is not None:

                ready_objects.append(pose)

        return ready_objects


    def reset_tracking(self):

        for tracker in self.trackers.values():

            tracker.reset()

        self.results = {}

        self.last_frame_time = None

        self.frame_intervals.clear()

        self.processing_hz = 0.0


# ============================================================
# 15. DISPLAY UTILITIES
# ============================================================

def draw_text(
    image,
    text,
    position,
    color=WHITE,
    scale=0.5
):

    # Black outline for readability
    cv2.putText(

        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        3,
        cv2.LINE_AA

    )

    cv2.putText(

        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA

    )


def get_status_color(status):

    if status == "VISION READY":
        return GREEN

    if status == "TRACKING":
        return YELLOW

    if status == "FIT REJECTED":
        return RED

    return GRAY


# ============================================================
# 16. DRAW PROJECTED CUBOID
# ============================================================

def draw_model(frame, result, tracker):

    color = COLOR_BGR[result["color"]]

    points = np.round(

        result["model_points"]

    ).astype(np.int32)

    observed_hull = np.round(

        result["observed_hull"]

    ).astype(np.int32)

    # Observed silhouette
    cv2.polylines(

        frame,
        [observed_hull],
        True,
        WHITE,
        1,
        cv2.LINE_AA

    )

    # Bottom face
    cv2.polylines(

        frame,
        [points[:4]],
        True,
        color,
        2,
        cv2.LINE_AA

    )

    # Top face
    top_color = get_status_color(
        tracker.status
    )

    cv2.polylines(

        frame,
        [points[4:]],
        True,
        top_color,
        2,
        cv2.LINE_AA

    )

    # Vertical edges
    for index in range(4):

        cv2.line(

            frame,

            tuple(points[index]),

            tuple(points[index + 4]),

            color,

            1,

            cv2.LINE_AA

        )

    # Raw estimated center
    u, v = result["pixel_center"]

    u = int(round(u))
    v = int(round(v))

    cv2.circle(

        frame,
        (u, v),
        4,
        WHITE,
        -1

    )

    # Filtered center
    if tracker.filtered_pose is not None:

        pose = tracker.filtered_pose

        filtered_u, filtered_v = robot_to_pixel(

            pose["x"],
            pose["y"],
            OBJECT_TOP_Z

        )

        filtered_u = int(round(filtered_u))
        filtered_v = int(round(filtered_v))

        cv2.drawMarker(

            frame,

            (filtered_u, filtered_v),

            top_color,

            cv2.MARKER_CROSS,

            18,

            2

        )

        display_x = pose["x"]
        display_y = pose["y"]
        display_angle = pose["orientation"]

    else:

        display_x = result["x"]
        display_y = result["y"]
        display_angle = result["orientation"]

    # Object label
    label_x = int(np.min(points[:, 0]))

    label_y = int(np.min(points[:, 1])) - 12

    label_x = max(
        5,
        min(label_x, frame.shape[1] - 210)
    )

    label_y = max(95, label_y)

    draw_text(

        frame,

        f"{result['color'].upper()} | {tracker.status}",

        (label_x, label_y),

        top_color,

        0.45

    )

    draw_text(

        frame,

        f"X:{display_x:.1f} Y:{display_y:.1f}",

        (label_x, label_y + 18),

        WHITE,

        0.45

    )

    draw_text(

        frame,

        f"Angle:{display_angle:.1f} IoU:{result['iou']:.3f}",

        (label_x, label_y + 36),

        WHITE,

        0.45

    )


# ============================================================
# 17. DRAW TRACKING STATUS PANEL
# ============================================================

def draw_status_panel(frame, detector):

    overlay = frame.copy()

    panel_height = 85 + 58 * len(OBJECT_COLORS)

    cv2.rectangle(

        overlay,

        (5, 5),

        (350, panel_height),

        (0, 0, 0),

        -1

    )

    cv2.addWeighted(

        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame

    )

    ready_objects = detector.get_ready_objects()

    draw_text(

        frame,

        "ME556 - MODEL BASED DETECTION",

        (15, 25),

        WHITE,

        0.52

    )

    draw_text(

        frame,

        f"Detection rate: {detector.processing_hz:.1f} Hz",

        (15, 45),

        WHITE,

        0.48

    )

    draw_text(

        frame,

        f"Processing: {detector.processing_time * 1000:.1f} ms",

        (15, 65),

        WHITE,

        0.48

    )

    draw_text(

        frame,

        f"Ready objects: {len(ready_objects)}/{len(OBJECT_COLORS)}",

        (15, 83),

        GREEN if ready_objects else YELLOW,

        0.48

    )

    y = 105

    for color in OBJECT_COLORS:

        tracker = detector.trackers[color]

        status_color = get_status_color(
            tracker.status
        )

        draw_text(

            frame,

            f"{color.upper()}: {tracker.status}",

            (15, y),

            status_color,

            0.48

        )

        valid_frames = len(tracker.history)

        if tracker.filtered_pose is not None:

            pose = tracker.filtered_pose

            draw_text(

                frame,

                f"Frames: {valid_frames}/{MIN_VALID_FRAMES}"
                f" | IoU: {pose['mean_iou']:.3f}",

                (15, y + 17),

                WHITE,

                0.43

            )

            draw_text(

                frame,

                f"XY std: {pose['position_std']:.2f} mm"
                f" | Angle std: {pose['orientation_std']:.2f}",

                (15, y + 34),

                WHITE,

                0.43

            )

        elif tracker.latest_result is not None:

            result = tracker.latest_result

            draw_text(

                frame,

                f"IoU: {result['iou']:.3f}"
                f" | Solidity: {result['solidity']:.3f}",

                (15, y + 17),

                WHITE,

                0.43

            )

        else:

            draw_text(

                frame,

                "Waiting for object...",

                (15, y + 17),

                GRAY,

                0.43

            )

        y += 58


# ============================================================
# 18. DRAW COMPLETE DETECTION FRAME
# ============================================================

def draw_detection_frame(frame, detector):

    display = frame.copy()

    for color, result in detector.results.items():

        tracker = detector.trackers[color]

        draw_model(

            display,

            result,

            tracker

        )

    draw_status_panel(
        display,
        detector
    )

    draw_text(

        display,

        "P: Print | M: Masks | R: Reset | S: Save | Q: Quit",

        (15, display.shape[0] - 15),

        WHITE,

        0.5

    )

    return display


# ============================================================
# 19. MASK DISPLAY
# ============================================================

def draw_masks(frame, masks):

    height, width = frame.shape[:2]

    small_width = width // 2
    small_height = height // 2

    original = cv2.resize(

        frame,

        (small_width, small_height)

    )

    draw_text(

        original,

        "ORIGINAL IMAGE",

        (10, 20)

    )

    images = [original]

    for color in ["red", "blue", "orange"]:

        mask = masks.get(color)

        if mask is None:

            mask = np.zeros(

                (height, width),

                dtype=np.uint8

            )

        mask_bgr = cv2.cvtColor(

            mask,

            cv2.COLOR_GRAY2BGR

        )

        mask_bgr = cv2.resize(

            mask_bgr,

            (small_width, small_height)

        )

        draw_text(

            mask_bgr,

            f"{color.upper()} MASK",

            (10, 20),

            COLOR_BGR[color]

        )

        images.append(mask_bgr)

    top_row = np.hstack([

        images[0],

        images[1]

    ])

    bottom_row = np.hstack([

        images[2],

        images[3]

    ])

    return np.vstack([

        top_row,

        bottom_row

    ])


# ============================================================
# 20. PRINT DETECTION RESULTS
# ============================================================

def print_results(detector):

    print("\n" + "=" * 60)

    print("CONTINUOUS MODEL BASED DETECTION")

    print("=" * 60)

    print(

        f"Detection rate: "
        f"{detector.processing_hz:.2f} Hz"

    )

    print(

        f"Frame processing time: "
        f"{detector.processing_time * 1000:.2f} ms"

    )

    for color in OBJECT_COLORS:

        tracker = detector.trackers[color]

        print("\n" + "-" * 60)

        print(f"Color: {color.upper()}")

        print(f"Status: {tracker.status}")

        print(

            f"Valid frames: "
            f"{len(tracker.history)}/{MIN_VALID_FRAMES}"

        )

        if tracker.latest_result is not None:

            result = tracker.latest_result

            print("\nRaw detection:")

            print(

                "Top center:",

                np.round(result["top_center"], 3)

            )

            print(

                f"Orientation: "
                f"{result['orientation']:.3f} degrees"

            )

            print(f"IoU: {result['iou']:.4f}")

            print(

                f"Solidity: "
                f"{result['solidity']:.4f}"

            )

            print(

                f"Fit accepted: "
                f"{result['accepted']}"

            )

        if tracker.filtered_pose is None:

            print("No filtered pose available.")

            continue

        pose = tracker.filtered_pose

        print("\nFiltered detection:")

        print(

            "Top center:",

            np.round(pose["top_center"], 3)

        )

        print(

            "Grasp position:",

            np.round(pose["grasp_position"], 3)

        )

        print(

            "Approach position:",

            np.round(pose["approach_position"], 3)

        )

        print(

            f"Orientation: "
            f"{pose['orientation']:.3f} degrees"

        )

        print(

            f"Position std: "
            f"{pose['position_std']:.3f} mm"

        )

        print(

            f"Orientation std: "
            f"{pose['orientation_std']:.3f} degrees"

        )

        print(

            f"Mean IoU: "
            f"{pose['mean_iou']:.4f}"

        )

        print(

            f"Mean solidity: "
            f"{pose['mean_solidity']:.4f}"

        )

        print(

            f"Vision ready: "
            f"{tracker.get_ready_pose() is not None}"

        )

    print("\n" + "=" * 60)

    print(

        f"TOTAL READY OBJECTS: "
        f"{len(detector.get_ready_objects())}"

    )

    print("=" * 60)


# ============================================================
# 21. SAVE VALIDATED OBJECT COORDINATES
# ============================================================

def save_results(detector, display):

    ready_objects = detector.get_ready_objects()

    output = {

        "timestamp": time.time(),

        "coordinate_system": "robot",

        "units": {

            "position": "mm",

            "orientation": "degrees"

        },

        "detection_hz": detector.processing_hz,

        "ready_object_count": len(ready_objects),

        "objects": ready_objects

    }

    with open(OUTPUT_FILE, "w") as file:

        json.dump(

            output,

            file,

            indent=4

        )

    image_saved = cv2.imwrite(

        "continuous_detection_result.png",

        display

    )

    print(f"\nSaved coordinates: {OUTPUT_FILE}")

    if image_saved:

        print(

            "Saved image: "
            "continuous_detection_result.png"

        )

    else:

        print("Warning: image could not be saved.")

    print(

        f"Ready objects saved: "
        f"{len(ready_objects)}"

    )


# ============================================================
# 22. MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 60)

    print("ME556 - CONTINUOUS MODEL BASED DETECTION")

    print("=" * 60)

    print("\nOpening camera...")

    cap = cv2.VideoCapture(

        CAMERA_ID,

        cv2.CAP_AVFOUNDATION

    )

    if not cap.isOpened():

        raise RuntimeError(

            "Could not open camera."

        )

    try:

        cap.set(

            cv2.CAP_PROP_FRAME_WIDTH,

            CAMERA_WIDTH

        )

        cap.set(

            cv2.CAP_PROP_FRAME_HEIGHT,

            CAMERA_HEIGHT_PIXELS

        )

        success, frame = cap.read()

        if not success:

            raise RuntimeError(

                "Could not read camera frame."

            )

        actual_height, actual_width = frame.shape[:2]

        actual_size = (

            actual_width,

            actual_height

        )

        if actual_size != image_size:

            raise RuntimeError(

                f"Camera resolution {actual_size} "
                f"does not match calibration {image_size}."

            )

        print(

            f"Camera resolution: "
            f"{actual_width} x {actual_height}"

        )

        print(f"Minimum IoU: {MIN_IOU}")

        print(f"Minimum solidity: {MIN_SOLIDARITY}")

        print(

            f"Required valid frames: "
            f"{MIN_VALID_FRAMES}"

        )

        print("\nControls:")

        print("P - Print detection results")

        print("M - Toggle color masks")

        print("R - Reset tracking")

        print("S - Save ready object coordinates")

        print("Q - Quit")

        detector = ModelBasedDetector()

        show_masks = False

        detection_interval = (

            1.0 / TARGET_DETECTION_HZ

        )

        next_detection_time = 0.0

        last_display = frame.copy()

        cv2.namedWindow(

            WINDOW_NAME,

            cv2.WINDOW_NORMAL

        )

        cv2.resizeWindow(

            WINDOW_NAME,

            CAMERA_WIDTH,

            CAMERA_HEIGHT_PIXELS

        )

        # ----------------------------------------------------
        # Continuous camera and detection loop
        # ----------------------------------------------------

        while True:

            success, frame = cap.read()

            if not success:

                detector.reset_tracking()

                print("Camera frame acquisition failed.")

                break

            if (

                frame.shape[1],

                frame.shape[0]

            ) != image_size:

                detector.reset_tracking()

                print("Camera resolution changed.")

                break

            current_time = time.perf_counter()

            if current_time >= next_detection_time:

                detector.process_frame(frame)

                next_detection_time = (

                    current_time + detection_interval

                )

                if show_masks:

                    last_display = draw_masks(

                        frame,

                        detector.masks

                    )

                else:

                    last_display = draw_detection_frame(

                        frame,

                        detector

                    )

            cv2.imshow(

                WINDOW_NAME,

                last_display

            )

            key = cv2.waitKey(1) & 0xFF

            # Print results
            if key == ord("p"):

                print_results(detector)

            # Toggle masks
            elif key == ord("m"):

                show_masks = not show_masks

            # Reset tracking
            elif key == ord("r"):

                detector.reset_tracking()

                print("\nTracking reset.")

                next_detection_time = 0.0

            # Save results
            elif key == ord("s"):

                save_results(

                    detector,

                    last_display

                )

            # Quit
            elif key == ord("q"):

                break

    finally:

        cap.release()

        cv2.destroyAllWindows()

        print("\nCamera released.")

        print("Program terminated.")


# ============================================================
# 23. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
