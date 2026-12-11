import cv2
import json

points = []


def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        cv2.circle(param, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Click 4 Belt Corners (TL, TR, BR, BL)", param)


cap = cv2.VideoCapture("input_belt.mp4")
ret, frame = cap.read()
cap.release()

if not ret or frame is None:
    raise FileNotFoundError("Could not read first frame from input_belt.mp4")

cv2.imshow("Click 4 Belt Corners (TL, TR, BR, BL)", frame)
cv2.setMouseCallback("Click 4 Belt Corners (TL, TR, BR, BL)", click_event, frame)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(points) == 4:
    config = {
        "real_width_cm": 40.0,
        "real_length_cm": 80.0,
        "src_pts": points,
    }
    with open("roi_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("Saved roi_config.json successfully!")
else:
    print(f"Expected 4 clicks, got {len(points)}. Try again.")