
import cv2
import ev3_dc as ev3
from time import sleep
import os
from dotenv import load_dotenv
# ==============================
# CONFIGURATION
# ==============================

EV3_MAC = str(os.getenv("EV3_MAC"))
MOTOR_PORT = ev3.PORT_A

CAMERA_INDEX = 0

# How far from the center the face can be
DEADZONE = 0.08

# Motor speed limits
MAX_SPEED = 50
MIN_SPEED = 12

# Controller strength
KP = 45

# ==============================
# FACE DETECTOR
# ==============================

model_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

detector = cv2.CascadeClassifier(model_path)

if detector.empty():
    raise RuntimeError("Could not load face detector")

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")


# ==============================
# EV3 MOTOR
# ==============================

motor = ev3.Motor(
    MOTOR_PORT,
    protocol=ev3.BLUETOOTH,
    host=EV3_MAC
)

print("Motor connected!")
print("Head tracking started. Press Q to quit.")


# ==============================
# MOTOR CONTROL
# ==============================



def control_motor(nx):
    if abs(nx) < DEADZONE:
        motor.stop()
        return 0

    speed = int(abs(nx) * KP)
    speed = max(MIN_SPEED, min(speed, MAX_SPEED))

    # direction must be either -1 or 1
    direction = -1 if nx > 0 else 1

    motor.start_move(
        speed=speed,
        direction=direction
    )

    return speed * direction



# ==============================
# MAIN LOOP
# ==============================

try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        height, width = frame.shape[:2]

        cx = width // 2
        cy = height // 2

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # Camera center
        cv2.drawMarker(
            frame,
            (cx, cy),
            (255, 0, 0),
            cv2.MARKER_CROSS,
            25,
            2
        )

        if len(faces) > 0:

            # Largest face
            x, y, w, h = max(
                faces,
                key=lambda f: f[2] * f[3]
            )

            # Face center
            hx = x + w // 2
            hy = y + h // 2

            # Normalized horizontal offset
            dx = hx - cx
            nx = dx / (width / 2)

            # Control motor
            motor_speed = control_motor(nx)

            # Draw face
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (hx, hy),
                5,
                (0, 255, 0),
                -1
            )

            # Draw tracking line
            cv2.line(
                frame,
                (cx, cy),
                (hx, hy),
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"X Offset: {nx:+.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Motor Speed: {motor_speed}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            if abs(nx) < DEADZONE:
                status = "CENTERED"
                color = (0, 255, 0)
            else:
                status = "TRACKING"
                color = (0, 165, 255)

            cv2.putText(
                frame,
                status,
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        else:
            motor.stop()

            cv2.putText(
                frame,
                "No face detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow("EV3 Head Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    motor.stop()
    camera.release()
    cv2.destroyAllWindows()

    print("Tracking stopped.")

