import cv2
import os

VIDEO_FOLDER = "test_videos"
OUTPUT_FOLDER = "test_video_frames"
FRAME_INTERVAL = 40  # 1 frame every 5 seconds approx

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(".mp4")]
total_saved = 0

for video_file in sorted(video_files):
    video_path = os.path.join(VIDEO_FOLDER, video_file)
    cap = cv2.VideoCapture(video_path)
    frame_count = saved = 0

    print(f"\nProcessing: {video_file}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % FRAME_INTERVAL == 0:
            filename = f"{os.path.splitext(video_file)[0]}_frame_{saved:05d}.jpg"
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, filename), frame)
            saved += 1
        frame_count += 1

    cap.release()
    print(f"Saved {saved} frames from {video_file}")
    total_saved += saved

print(f"\nTotal frames extracted: {total_saved}")


