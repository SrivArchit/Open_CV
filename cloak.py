import cv2
import numpy as np

cap = cv2.VideoCapture(0)

cloak_color = None

H_TOL = 10
S_TOL = 60
V_TOL = 80

kernel = np.ones((3, 3), np.uint8)   # NEW: the 3x3 "brush" used to clean the mask

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    box = 20

    cv2.rectangle(frame, (cx - box, cy - box), (cx + box, cy + box), (0, 255, 0), 2)

    if cloak_color is None:
        message = "Cloth in box, press C"
    else:
        message = f"Cloak: {cloak_color}"
    cv2.putText(frame, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    if cloak_color is not None:
        hue, sat, val = cloak_color
        lower = np.array([hue - H_TOL, sat - S_TOL, val - V_TOL])
        upper = np.array([hue + H_TOL, sat + S_TOL, val + V_TOL])
        lower = np.clip(lower, 0, 255)
        upper = np.clip(upper, 0, 255)
        mask = cv2.inRange(hsv, lower, upper)

        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        clean = cv2.dilate(clean, kernel, iterations=2)

        cv2.imshow("Mask", np.hstack([mask, clean]))

    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    if key == ord("c"):
        patch = hsv[cy - box:cy + box, cx - box:cx + box]
        cloak_h = int(np.bincount(patch[:, :, 0].flatten()).argmax())
        cloak_s = int(np.median(patch[:, :, 1]))
        cloak_v = int(np.median(patch[:, :, 2]))
        cloak_color = (cloak_h, cloak_s, cloak_v)
        print("Learned cloak color:", cloak_color)

cap.release()
cv2.destroyAllWindows()