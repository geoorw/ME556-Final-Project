import cv2
import numpy as np

from config import (
    CAMERA_ID,
    CAMERA_WIDTH,
    CAMERA_HEIGHT_PIXELS,
    PLATE_HEIGHT,
    OBJECT_TOP_Z
)

from coordinate_transform import (
    pixel_to_robot,
    pixel_to_grasp,
    robot_to_pixel,
    image_size
)


# ==================================================
# 1. INITIALIZE VARIABLES
# ==================================================

WINDOW_NAME = "ME556 - Coordinate Testing"

z_plane = PLATE_HEIGHT

plane_name = "Build Plate"

selected_points = []


# ==================================================
# 2. MOUSE CALLBACK FUNCTION
# ==================================================

def mouse_callback(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        try:

            robot_point = pixel_to_robot(
                x,
                y,
                z_plane
            )

        except ValueError as error:

            print(error)

            return

        if len(selected_points) >= 2:

            selected_points.clear()

        selected_points.append({
            "pixel": (x, y),
            "robot": robot_point
        })

        print("\nSelected Point")
        print("=" * 35)

        print(f"Pixel: ({x}, {y})")

        print(f"Plane: {plane_name}")

        print(f"X: {robot_point[0]:.3f} mm")
        print(f"Y: {robot_point[1]:.3f} mm")
        print(f"Z: {robot_point[2]:.3f} mm")

        if plane_name == "Object Top":

            grasp = pixel_to_grasp(x, y)

            print("\nCorresponding grasp position:")

            print(f"X: {grasp[0]:.3f} mm")
            print(f"Y: {grasp[1]:.3f} mm")
            print(f"Z: {grasp[2]:.3f} mm")

        if len(selected_points) == 2:

            point_1 = selected_points[0]["robot"]

            point_2 = selected_points[1]["robot"]

            difference = point_2 - point_1

            distance = np.linalg.norm(difference)

            print("\nDistance Measurement")
            print("=" * 35)

            print(f"Delta X: {difference[0]:.3f} mm")
            print(f"Delta Y: {difference[1]:.3f} mm")
            print(f"Delta Z: {difference[2]:.3f} mm")

            print(f"Distance: {distance:.3f} mm")


# ==================================================
# 3. CONNECT TO CAMERA
# ==================================================

camera = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():

    raise RuntimeError("Unable to connect to camera.")

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT_PIXELS
)

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_AUTOSIZE
)

cv2.setMouseCallback(
    WINDOW_NAME,
    mouse_callback
)


# ==================================================
# 4. DISPLAY CONTROLS
# ==================================================

print("\nCoordinate Testing Controls")
print("=" * 40)

print("Left click - Select a point")
print("1 - Build plate plane")
print("2 - Object top plane")
print("C - Clear selected points")
print("S - Save measurement image")
print("Q - Quit")


# ==================================================
# 5. LIVE CAMERA LOOP
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Unable to capture image.")

            break

        height, width = frame.shape[:2]

        if (width, height) != image_size:

            raise RuntimeError(
                "Camera resolution does not match calibration."
            )

        display = frame.copy()


        # ==========================================
        # 6. DISPLAY ACTIVE HEIGHT PLANE
        # ==========================================

        cv2.putText(
            display,
            f"Plane: {plane_name}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Z = {z_plane:.2f} mm",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        # ==========================================
        # 7. DRAW SELECTED POINTS
        # ==========================================

        for index, point in enumerate(selected_points):

            u, v = point["pixel"]

            x, y, z = point["robot"]

            cv2.circle(
                display,
                (u, v),
                6,
                (0, 0, 255),
                -1
            )

            label = (
                f"P{index + 1}: "
                f"({x:.1f}, {y:.1f}, {z:.1f})"
            )

            cv2.putText(
                display,
                label,
                (u + 10, v - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )


        # ==========================================
        # 8. DRAW DISTANCE MEASUREMENT
        # ==========================================

        if len(selected_points) == 2:

            pixel_1 = selected_points[0]["pixel"]

            pixel_2 = selected_points[1]["pixel"]

            robot_1 = selected_points[0]["robot"]

            robot_2 = selected_points[1]["robot"]

            distance = np.linalg.norm(
                robot_2 - robot_1
            )

            cv2.line(
                display,
                pixel_1,
                pixel_2,
                (255, 255, 0),
                2
            )

            cv2.putText(
                display,
                f"Distance: {distance:.2f} mm",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )


        # ==========================================
        # 9. DISPLAY CAMERA IMAGE
        # ==========================================

        cv2.imshow(
            WINDOW_NAME,
            display
        )

        key = cv2.waitKey(1) & 0xFF


        # ==========================================
        # 10. KEYBOARD CONTROLS
        # ==========================================

        if key == ord("1"):

            z_plane = PLATE_HEIGHT

            plane_name = "Build Plate"

            selected_points.clear()

            print("\nBuild plate plane selected.")


        elif key == ord("2"):

            z_plane = OBJECT_TOP_Z

            plane_name = "Object Top"

            selected_points.clear()

            print("\nObject top plane selected.")


        elif key in (ord("c"), ord("C")):

            selected_points.clear()

            print("\nSelected points cleared.")


        elif key in (ord("s"), ord("S")):

            cv2.imwrite(
                "coordinate_test.png",
                display
            )

            print("\nMeasurement image saved.")


        elif key in (ord("q"), ord("Q")):

            break


# ==================================================
# 11. RELEASE CAMERA
# ==================================================

finally:

    camera.release()

    cv2.destroyAllWindows()

    print("\nCamera disconnected.")