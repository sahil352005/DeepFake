import cv2
import sys

video_path = r"C:\Users\22102A0065\Downloads\deepfake\Celeb-DF-v2\Celeb-real\id0_0000.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Failed to open video: {video_path}", file=sys.stderr)
    sys.exit(1)

ret, frame = cap.read()
if not ret:
    print(f"Failed to read frame from video: {video_path}", file=sys.stderr)
    sys.exit(1)

print(f"Successfully opened and read frame from video: {video_path}")
print(f"Frame shape: {frame.shape}")