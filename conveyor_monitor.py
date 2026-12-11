import cv2
import json
import numpy as np
from collections import deque


class TrackedObject:
    def __init__(self, obj_id, wx, wy, frame_idx):
        self.id = obj_id
        self.history = deque(maxlen=8)
        self.history.append((frame_idx, wx, wy))
        self.counted = False
        self.missed_frames = 0
        self.speed_cm_s = 0.0


class ConveyorMonitor:
    def __init__(self, config_path="roi_config.json"):
        with open(config_path, "r") as f:
            cfg = json.load(f)

        self.real_w = cfg["real_width_cm"]
        self.real_l = cfg["real_length_cm"]
        self.warp_w, self.warp_h = 400, 800
        self.px_per_cm = self.warp_h / self.real_l

        self.src_pts = np.float32(cfg["src_pts"])
        self.dst_pts = np.float32(
            [[0, 0], [self.warp_w, 0], [self.warp_w, self.warp_h], [0, self.warp_h]]
        )
        self.H = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)
        self.H_inv = np.linalg.inv(self.H)

        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=36, detectShadows=False
        )

        self.next_id = 1
        self.tracks = {}
        self.total_count = 0
        self.line_y = int(self.warp_h * 0.65)

        self.prev_gray = None
        self.belt_points = None
        self.belt_speed_history = deque(maxlen=10)

    def warp_points(self, pts_xy):
        arr = np.array(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, self.H).reshape(-1, 2)

    def unwarp_points(self, pts_xy):
        arr = np.array(pts_xy, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, self.H_inv).reshape(-1, 2)

    def detect_objects_warped(self, warped_gray):
        fg = self.bg_subtractor.apply(warped_gray)
        _, thresh = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_open)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        object_mask = np.zeros_like(warped_gray)
        min_area = 900

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            detections.append((cx, cy, x, y, bw, bh))
            cv2.rectangle(
                object_mask,
                (max(0, x - 12), max(0, y - 12)),
                (min(self.warp_w, x + bw + 12), min(self.warp_h, y + bh + 12)),
                255,
                -1,
            )

        return detections, object_mask

    def update_tracks(self, detections, frame_idx, fps):
        matched_track_ids = set()
        max_match_dist = 85.0

        for cx, cy, x, y, bw, bh in detections:
            best_id = None
            best_dist = max_match_dist

            for tid, trk in self.tracks.items():
                if tid in matched_track_ids:
                    continue
                _, last_x, last_y = trk.history[-1]
                dist = np.hypot(cx - last_x, cy - last_y)
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid

            if best_id is not None:
                trk = self.tracks[best_id]
                trk.missed_frames = 0
                prev_f, prev_x, prev_y = trk.history[-1]
                trk.history.append((frame_idx, cx, cy))
                matched_track_ids.add(best_id)

                if len(trk.history) >= 2:
                    f0, x0, y0 = trk.history[0]
                    f1, x1, y1 = trk.history[-1]
                    dt_frames = max(1, f1 - f0)
                    dist_cm = np.hypot(x1 - x0, y1 - y0) / self.px_per_cm
                    trk.speed_cm_s = (dist_cm / dt_frames) * fps

                if not trk.counted and prev_y < self.line_y <= cy:
                    trk.counted = True
                    self.total_count += 1
            else:
                new_trk = TrackedObject(self.next_id, cx, cy, frame_idx)
                self.tracks[self.next_id] = new_trk
                matched_track_ids.add(self.next_id)
                self.next_id += 1

        stale_ids = []
        for tid, trk in self.tracks.items():
            if tid not in matched_track_ids:
                trk.missed_frames += 1
                if trk.missed_frames > 10:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self.tracks[tid]

    def estimate_belt_speed(self, warped_gray, object_mask, fps):
        valid_mask = cv2.bitwise_not(object_mask)

        if self.prev_gray is None or self.belt_points is None or len(self.belt_points) < 15:
            self.belt_points = cv2.goodFeaturesToTrack(
                warped_gray,
                maxCorners=100,
                qualityLevel=0.03,
                minDistance=12,
                mask=valid_mask,
            )
            self.prev_gray = warped_gray.copy()
            return 0.0

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            warped_gray,
            self.belt_points,
            None,
            winSize=(15, 15),
            maxLevel=2,
        )

        if next_pts is not None and status is not None:
            good_new = next_pts[status == 1]
            good_old = self.belt_points[status == 1]

            if len(good_new) >= 5:
                dy = good_new[:, 1] - good_old[:, 1]
                median_dy = float(np.median(dy))

                if abs(median_dy) < 0.45:
                    speed_cm_s = 0.0
                else:
                    speed_cm_s = (abs(median_dy) / self.px_per_cm) * fps

                self.belt_speed_history.append(speed_cm_s)
                self.belt_points = good_new.reshape(-1, 1, 2)
            else:
                self.belt_points = None
        else:
            self.belt_points = None

        self.prev_gray = warped_gray.copy()
        return float(np.mean(self.belt_speed_history)) if self.belt_speed_history else 0.0

    def process_video(self, input_path, output_path="output_demo.mp4"):
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        frame_idx = 0

        tripwire_orig = self.unwarp_points([[0, self.line_y], [self.warp_w, self.line_y]]).astype(np.int32)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = cv2.getTickCount()
            frame_idx += 1

            warped = cv2.warpPerspective(frame, self.H, (self.warp_w, self.warp_h))
            warped_gray = clahe.apply(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))

            detections, object_mask = self.detect_objects_warped(warped_gray)
            self.update_tracks(detections, frame_idx, fps)
            belt_speed = self.estimate_belt_speed(warped_gray, object_mask, fps)

            proc_fps = cv2.getTickFrequency() / max(1, (cv2.getTickCount() - t0))

            cv2.polylines(frame, [self.src_pts.astype(np.int32)], True, (255, 200, 0), 2)
            cv2.line(frame, tuple(tripwire_orig[0]), tuple(tripwire_orig[1]), (0, 140, 255), 2)

            for tid, trk in self.tracks.items():
                if trk.missed_frames > 0:
                    continue
                _, wx, wy = trk.history[-1]
                box_w = [
                    [wx - 30, wy - 30],
                    [wx + 30, wy - 30],
                    [wx + 30, wy + 30],
                    [wx - 30, wy + 30],
                ]
                poly = self.unwarp_points(box_w).astype(np.int32)
                cv2.polylines(frame, [poly], True, (0, 220, 120), 2)
                tx, ty = poly[0]
                cv2.putText(
                    frame,
                    f"ID:{tid} | {trk.speed_cm_s:.1f} cm/s",
                    (int(tx), max(25, int(ty) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 120),
                    2,
                )

            cv2.rectangle(frame, (15, 15), (370, 145), (20, 20, 20), -1)
            cv2.putText(
                frame, f"Objects Passed: {self.total_count}",
                (25, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Belt Speed: {belt_speed:.1f} cm/s",
                (25, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 215, 255), 2
            )
            cv2.putText(
                frame, f"Edge FPS: {proc_fps:.1f}",
                (25, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 255, 180), 2
            )

            out.write(frame)

        cap.release()
        out.release()
        print(f"Done! Saved demo to {output_path}")


if __name__ == "__main__":
    monitor = ConveyorMonitor("roi_config.json")
    monitor.process_video("input_belt.mp4", "output_demo.mp4")