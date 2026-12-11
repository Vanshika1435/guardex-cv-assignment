import argparse
import cv2
import numpy as np


def segment_class_instances(hsv_img, gray_clahe, lower_hsv, upper_hsv, min_area=600, max_area=60000):
    mask = cv2.inRange(hsv_img, np.array(lower_hsv, dtype=np.uint8), np.array(upper_hsv, dtype=np.uint8))

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_close)

    # Distance transform splits touching round items (e.g., touching apples or oranges)
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)

    _, sure_fg = cv2.threshold(dist_norm, 0.42, 1.0, cv2.THRESH_BINARY)
    sure_fg = (sure_fg * 255).astype(np.uint8)

    sure_bg = cv2.dilate(clean, kernel_close, iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    color_for_ws = cv2.cvtColor(gray_clahe, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color_for_ws, markers)

    boxes = []
    for marker_id in range(2, num_markers + 1):
        region = np.uint8(markers == marker_id)
        cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)

        # Match criterion: compact/round-ish region rather than thin noise strip
        if circularity < 0.35:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append((x, y, w, h, area, circularity))

    return boxes


def find_objects(image_path, output_path="output_labeled.jpg"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Resize down if camera photo is huge so edge runtime stays fast
    h, w = img.shape[:2]
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    blurred = cv2.GaussianBlur(img, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    # Tune HSV ranges if needed for your lighting and fruit/object shades
    # Oranges: typically Hue ~ 8..22 in OpenCV (0..179)
    orange_boxes = segment_class_instances(
        hsv, gray_clahe, lower_hsv=(8, 90, 80), upper_hsv=(22, 255, 255)
    )

    # Red/Green apples: handle two hue bands (red wraps around 0/179; green is ~35..85)
    red_low = segment_class_instances(
        hsv, gray_clahe, lower_hsv=(0, 95, 70), upper_hsv=(7, 255, 255)
    )
    red_high = segment_class_instances(
        hsv, gray_clahe, lower_hsv=(170, 95, 70), upper_hsv=(179, 255, 255)
    )
    green_apple = segment_class_instances(
        hsv, gray_clahe, lower_hsv=(36, 70, 60), upper_hsv=(85, 255, 255)
    )
    apple_boxes = red_low + red_high + green_apple

    annotated = img.copy()

    for idx, (x, y, bw, bh, area, circ) in enumerate(apple_boxes, start=1):
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 220, 100), 2)
        cv2.putText(
            annotated, f"Apple #{idx}", (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 100), 2
        )

    for idx, (x, y, bw, bh, area, circ) in enumerate(orange_boxes, start=1):
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 165, 255), 2)
        cv2.putText(
            annotated, f"Orange #{idx}", (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2
        )

    summary = f"Apples: {len(apple_boxes)} | Oranges: {len(orange_boxes)}"
    cv2.rectangle(annotated, (12, 12), (340, 48), (25, 25, 25), -1)
    cv2.putText(annotated, summary, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imwrite(output_path, annotated)
    print(f"Saved {output_path} -> {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="input_items.jpg")
    parser.add_argument("--output", default="output_labeled.jpg")
    args = parser.parse_args()
    find_objects(args.input, args.output)