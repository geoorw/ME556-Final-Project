import cv2

# Camera settings
CAMERA_ID = 1

# Establish camera connection
camera = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():
    print("Unable to connect to camera.")
    exit()

print("Camera connected successfully.")



# Request camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Read actual camera properties
width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = camera.get(cv2.CAP_PROP_FPS)

print(f"Resolution: {width} x {height}")
print(f"Frame rate: {fps} FPS")

print("\nPress S to save an image.")
print("Press Q to close the camera.")

while True:

    # Capture a frame
    success, frame = camera.read()

    if not success:
        print("Unable to capture image.")
        break

    # Display live camera feed
    cv2.imshow("ME556 - Build Plate Camera", frame)

    key = cv2.waitKey(1) & 0xFF

    # Save current image
    if key == ord("s"):

        cv2.imwrite("build_plate.jpg", frame)
        print("Image saved as build_plate.jpg")

    # Exit camera feed
    elif key == ord("q"):
        break

# Release camera resources
camera.release()
cv2.destroyAllWindows()

print("Camera disconnected.")