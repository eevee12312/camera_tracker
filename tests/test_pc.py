
import cv2

# Load the face detection model
model_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)
detector = cv2.CascadeClassifier(model_path)

if detector.empty():
    raise RuntimeError("Could not load face detector")

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")


def calculate_offset(frame, x, y, w, h):
    height, width = frame.shape[:2]

    # Frame center
    cx = width // 2
    cy = height // 2

    # Face center (used as an estimate of head position)
    hx = x + w // 2
    hy = y + h // 2

    # Pixel offset
    dx = hx - cx
    dy = hy - cy

    # Normalized offset
    nx = dx / (width / 2)
    ny = dy / (height / 2)

    return hx, hy, dx, dy, nx, ny


try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        height, width = frame.shape[:2]
        cx, cy = width // 2, height // 2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # Draw the frame center
        cv2.drawMarker(
            frame, (cx, cy), (255, 0, 0),
            cv2.MARKER_CROSS, 25, 2
        )

        if len(faces) > 0:
            # Track the largest detected face
            x, y, w, h = max(
                faces, key=lambda f: f[2] * f[3]
            )

            hx, hy, dx, dy, nx, ny = calculate_offset(
                frame, x, y, w, h
            )

            # Face bounding box
            cv2.rectangle(
                frame, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

            # Face center
            cv2.circle(frame, (hx, hy), 5, (0, 255, 0), -1)

            # Offset vector
            cv2.line(
                frame, (cx, cy), (hx, hy),
                (0, 255, 255), 2
            )

            cv2.putText(
                frame, f"DX: {dx:+d}  DY: {dy:+d}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.putText(
                frame, f"NX: {nx:+.2f}  NY: {ny:+.2f}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        else:
            cv2.putText(
                frame, "No face detected",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2
            )

        cv2.imshow("Head Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
