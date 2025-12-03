import cv2
import numpy as np
import winsound

# -----------------------------
# PARAMETERS
# -----------------------------
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

RECT_TOP_LEFT = (200, 150)
RECT_BOTTOM_RIGHT = (440, 330)

SAFE_DIST = 100
WARNING_DIST = 50

FREQ = 1000
DUR = 400


# -----------------------------
# FUNCTIONS
# -----------------------------
def skin_mask_hsv(frame):
    """Extract skin mask"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower = np.array([0, 30, 60], np.uint8)
    upper = np.array([20, 150, 255], np.uint8)

    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    return mask


def get_largest_contour(mask):
    """Return largest contour"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 1500:
            return largest
    return None


def get_fingertip(contour):
    """Get fingertip as top-most point of convex hull"""
    hull = cv2.convexHull(contour)
    topmost = tuple(hull[hull[:, :, 1].argmin()][0])
    return topmost


def distance_to_rect(point, tl, br):
    x, y = point
    left, top = tl
    right, bottom = br

    if left <= x <= right and top <= y <= bottom:
        return 0
    dx = max(left - x, 0, x - right)
    dy = max(top - y, 0, y - bottom)
    return np.sqrt(dx * dx + dy * dy)


def get_state(dist):
    if dist == 0 or dist < WARNING_DIST:
        return "DANGER"
    elif dist < SAFE_DIST:
        return "WARNING"
    else:
        return "SAFE"


def draw(frame, tl, br, state, fingertip):
    color = (0, 255, 0)
    if state == "WARNING":
        color = (0, 255, 255)
    elif state == "DANGER":
        color = (0, 0, 255)

    cv2.rectangle(frame, tl, br, color, 2)

    if fingertip:
        cv2.circle(frame, fingertip, 8, (255, 0, 0), -1)

    cv2.putText(frame, state, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    if state == "DANGER":
        cv2.putText(frame, "DANGER ZONE!", (150, 450), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)


# -----------------------------
# MAIN PROGRAM
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(3, FRAME_WIDTH)
cap.set(4, FRAME_HEIGHT)

prev_state = "SAFE"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    mask = skin_mask_hsv(frame)
    contour = get_largest_contour(mask)

    fingertip = None

    if contour is not None:
        fingertip = get_fingertip(contour)
        dist = distance_to_rect(fingertip, RECT_TOP_LEFT, RECT_BOTTOM_RIGHT)
        state = get_state(dist)
    else:
        state = "SAFE"

    if state == "DANGER" and prev_state != "DANGER":
        winsound.Beep(FREQ, DUR)

    prev_state = state

    draw(frame, RECT_TOP_LEFT, RECT_BOTTOM_RIGHT, state, fingertip)

    cv2.imshow("OpenCV Hand Detector (Python 3.13 Compatible)", frame)

    if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()