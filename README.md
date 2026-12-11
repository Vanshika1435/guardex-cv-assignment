# Guardex AI Task 1 — Real-Time Conveyor Belt Counter

Lightweight edge computer vision pipeline using pure OpenCV and NumPy (no heavy deep-learning runtime required) to compute:
1. Total objects passed across a virtual tripwire.
2. Speed of each tracked object (cm/s) on a perspective-corrected plane.
3. Speed of the conveyor belt itself (cm/s), including slowdowns and stops.

## How It Works
1. **Perspective Calibration (`calibrate_roi.py`):** Click 4 corners of the belt ROI to generate `roi_config.json` and warp the off-angle CCTV frame into a metric top-down view (`cv2.getPerspectiveTransform`).
2. **Object Detection & Tracking (`conveyor_monitor.py`):** Uses CLAHE + MOG2 background subtraction with morphological cleanup and centroid tracking to count unique objects once and measure smoothed speeds.
3. **Belt Speed Estimation (`conveyor_monitor.py`):** Masks out detected objects and applies Lucas-Kanade sparse optical flow (`cv2.calcOpticalFlowPyrLK`) with median vertical displacement and a stop deadband.

## Usage
```powershell
python calibrate_roi.py
python conveyor_monitor.py