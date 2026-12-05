# Real-Time Multi-Object Traffic & Flow Analytics System

A containerized Computer Vision traffic telemetry pipeline built with **OpenCV**, **Flask**, and **Docker**. It combines shadow-free MOG2 background subtraction, Shi-Tomasi + Lucas-Kanade Optical Flow vectors, and stateful Euclidean centroid tracking to count bi-directional vehicle flow, estimate speed (`km/h`), and log overspeed violations in real time.

## Technical Pipeline
1. **Shadow-Free Foreground Segmentation:** Uses `cv2.createBackgroundSubtractorMOG2(detectShadows=True)` thresholded at `254` with elliptical morphological opening (`5×5`) and closing (`11×11`) to separate vehicles from road shadows.
2. **Pyramidal Lucas-Kanade Optical Flow:** Extracts Shi-Tomasi corner features (`cv2.goodFeaturesToTrack`) restricted to foreground vehicle masks and computes frame-to-frame motion vectors via `cv2.calcOpticalFlowPyrLK`.
3. **Stateful Euclidean Centroid Tracker:** Associates detections across frames via greedy minimum Euclidean distance matching, maintaining unique vehicle IDs, fading trajectory trails, and rolling speed estimates (`km/h`).
4. **Virtual Tripwire Directional Counting:** Detects sign changes across `y = 250` (`Approaching ↓` vs `Departing ↑`) with zero duplicate counting and saves snapshots of vehicles exceeding `80 km/h` to `logs/`.

## Run Locally with Docker
```bash
docker build -t traffic-flow-analytics .
docker run -p 7860:7860 -v "${PWD}/logs:/app/logs" traffic-flow-analytics