import os
import glob
import random
import cv2
import numpy as np

# Load Kaggle API token if stored in ~/.kaggle/access_token
token_file = os.path.expanduser("~/.kaggle/access_token")
if os.path.exists(token_file) and "KGAT_ed772a6431f1630bbdbfb1de04796158" not in os.environ:
    with open(token_file, "r", encoding="utf-8") as f:
        os.environ["KGAT_ed772a6431f1630bbdbfb1de04796158"] = f.read().strip()


def generate_fallback_highway_video(output_path="traffic_real.mp4"):
    """Generates a realistic 2-lane overhead highway video if Kaggle is unavailable."""
    width, height = 800, 450
    fps = 25
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Vehicles: [x_lane, y_start, vy_speed, w, h, bgr_color]
    vehicles = [
        [270, -80,   6.0, 54, 92,  (220, 225, 230)],   # Normal Approaching Car
        [480, 520,  -6.5, 56, 95,  (60, 130, 230)],    # Normal Departing Car
        [270, -340, 11.5, 58, 100, (50, 50, 235)],     # Overspeed Approaching Car
        [480, 820,  -5.5, 68, 130, (200, 180, 140)],   # Departing Van
        [270, -680,  6.5, 54, 90,  (90, 200, 120)],    # Normal Approaching Car
        [480, 1150, -11.0, 55, 92, (40, 210, 240)],    # Overspeed Departing Car
    ]

    for frame_idx in range(300):
        frame = np.full((height, width, 3), (52, 56, 62), dtype=np.uint8)

        # Highway shoulders & lane dividers
        cv2.rectangle(frame, (0, 0), (160, height), (38, 65, 42), -1)
        cv2.rectangle(frame, (640, 0), (width, height), (38, 65, 42), -1)
        cv2.line(frame, (165, 0), (165, height), (220, 220, 220), 3)
        cv2.line(frame, (635, 0), (635, height), (220, 220, 220), 3)

        # Dashed center yellow divider
        for y in range(-40, height + 40, 50):
            cv2.line(frame, (400, y), (400, y + 26), (0, 200, 255), 3)

        for v in vehicles:
            vx, vy_start, speed, vw, vh, color = v
            cy = int(vy_start + frame_idx * speed)
            x1, y1 = vx - vw // 2, cy - vh // 2
            x2, y2 = vx + vw // 2, cy + vh // 2

            if y2 > 0 and y1 < height:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (25, 25, 25), 2)
                # Windshield detail for Shi-Tomasi corners
                ws_y1 = y1 + int(vh * 0.62) if speed > 0 else y1 + int(vh * 0.15)
                ws_y2 = ws_y1 + int(vh * 0.22)
                cv2.rectangle(frame, (x1 + 6, ws_y1), (x2 - 6, ws_y2), (30, 35, 42), -1)

        writer.write(frame)

    writer.release()
    print(f"[INFO] Fallback highway video created: {output_path}")


def build_kaggle_traffic_video(output_path="traffic_real.mp4", num_clips=6):
    try:
        import kagglehub

        dataset_path = kagglehub.dataset_download("aryashah2k/highway-traffic-videos-dataset")
        print("[INFO] Kaggle Highway Traffic dataset cached at:", dataset_path)

        video_files = (
            glob.glob(os.path.join(dataset_path, "**", "*.avi"), recursive=True)
            + glob.glob(os.path.join(dataset_path, "**", "*.mp4"), recursive=True)
        )

        if not video_files:
            raise FileNotFoundError("No video clips found inside dataset folder.")

        random.seed(42)
        selected_clips = random.sample(sorted(video_files), min(num_clips, len(video_files)))

        width, height = 800, 450
        fps = 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        total_written = 0
        for clip_path in selected_clips:
            cap = cv2.VideoCapture(clip_path)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                resized = cv2.resize(frame, (width, height))
                writer.write(resized)
                total_written += 1
            cap.release()

        writer.release()
        print(f"[INFO] Stitched {len(selected_clips)} real highway CCTV clips ({total_written} frames) -> {output_path}")

    except Exception as e:
        print(f"[WARN] Could not fetch Kaggle dataset ({e}). Generating fallback highway video...")
        generate_fallback_highway_video(output_path)


if __name__ == "__main__":
    build_kaggle_traffic_video()