import argparse
import cv2
import numpy as np


def find_round_color_objects(
    bgr_smooth,
    hsv,
    masks_hsv,
    min_area=800,
    max_area=130000,
    min_circularity=0.22,
    fg_thresh=60,
    close_ksize=7,
):
    combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in masks_hsv:
        m = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
        combined_mask = cv2.bitwise_or(combined_mask, m)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    clean = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_close)

    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return []

    dist_norm = dist / dist.max()
    _, sure_fg = cv2.threshold((dist_norm * 255).astype(np.uint8), fg_thresh, 255, cv2.THRESH_BINARY)

    # Keep background strictly outside clean mask so watershed doesn't flood the table
    sure_bg = cv2.dilate(clean, kernel_open, iterations=2)
    bg_outside = cv2.bitwise_not(sure_bg)
    unknown = cv2.subtract(clean, sure_fg)

    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[bg_outside == 255] = 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(bgr_smooth, markers)

    boxes = []
    for marker_id in range(2, num_markers + 1):
        # Constrain region strictly to clean color mask
        region = np.uint8((markers == marker_id) & (clean > 0))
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
        if circularity < min_circularity:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        is_duplicate = False
        for ex, ey, ew, eh in boxes:
            inter_x1 = max(x, ex)
            inter_y1 = max(y, ey)
            inter_x2 = min(x + w, ex + ew)
            inter_y2 = min(y + h, ey + eh)
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                min_box_area = min(w * h, ew * eh)
                if inter_area / max(1, min_box_area) > 0.35:
                    is_duplicate = True
                    break

        if not is_duplicate:
            boxes.append((x, y, w, h))

    return boxes


def find_objects(image_path, output_path="output_labeled.jpg"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = img.shape[:2]
    target_w = 900
    if w > target_w:
        scale = target_w / float(w)
        img = cv2.resize(img, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)

    blurred = cv2.GaussianBlur(img, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    apple_ranges = [
        ((0, 45, 50), (8, 255, 255)),
        ((166, 45, 50), (179, 255, 255)),
    ]

    orange_ranges = [
        ((8, 70, 60), (27, 255, 255)),
    ]

    apple_boxes = find_round_color_objects(
        blurred, hsv, apple_ranges, min_area=1800, max_area=130000, min_circularity=0.25, fg_thresh=80, close_ksize=9
    )
    orange_boxes = find_round_color_objects(
        blurred, hsv, orange_ranges, min_area=600, max_area=160000, min_circularity=0.15, fg_thresh=45, close_ksize=7
    )

    annotated = img.copy()

    for idx, (x, y, bw, bh) in enumerate(apple_boxes, start=1):
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 220, 100), 2)
        cv2.putText(
            annotated,
            f"Apple #{idx}",
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 100),
            2,
        )

    for idx, (x, y, bw, bh) in enumerate(orange_boxes, start=1):
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 165, 255), 2)
        cv2.putText(
            annotated,
            f"Orange #{idx}",
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
        )

    summary = f"Apples: {len(apple_boxes)} | Oranges: {len(orange_boxes)}"
    cv2.rectangle(annotated, (12, 12), (350, 48), (25, 25, 25), -1)
    cv2.putText(annotated, summary, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imwrite(output_path, annotated)
    print(f"Saved {output_path} -> {summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="input_items.png")
    parser.add_argument("--output", default="output_labeled.jpg")
    args = parser.parse_args()
    find_objects(args.input, args.output)