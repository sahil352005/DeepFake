import os
import cv2
import librosa
import numpy as np
import mediapipe as mp
from moviepy.editor import VideoFileClip
from tqdm import tqdm

# Paths for Celeb-DF-v2 dataset
DATASET_ROOT = r"C:\Users\22102A0065\Downloads\Celeb-DF-v2"
VIDEO_DIR = os.path.join(DATASET_ROOT, "Celeb-synthesis")
REAL_DIR = os.path.join(DATASET_ROOT, "Celeb-real")
OUTPUT_DIR = os.path.join(DATASET_ROOT, "processed")

# Create output directories
OUTPUT_REAL = os.path.join(OUTPUT_DIR, "real")
OUTPUT_FAKE = os.path.join(OUTPUT_DIR, "fake")
os.makedirs(OUTPUT_REAL, exist_ok=True)
os.makedirs(OUTPUT_FAKE, exist_ok=True)

# Initialize face detector
mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=1,  # 0 for close range, 1 for far range
    min_detection_confidence=0.5
)

def extract_faces(video_path, save_dir, frame_interval=5, size=(256, 256)):
    """
    Extract faces from video frames at specified intervals
    Args:
        video_path: Path to video file
        save_dir: Directory to save extracted faces
        frame_interval: Extract face every N frames
        size: Output face image size
    """
    os.makedirs(save_dir, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Process every Nth frame
        if frame_count % frame_interval == 0:
            # Convert to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = mp_face.process(frame_rgb)
            
            if results.detections:
                for idx, detection in enumerate(results.detections):
                    bbox = detection.location_data.relative_bounding_box
                    h, w, _ = frame.shape
                    
                    # Convert relative coordinates to absolute
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    # Add margin
                    margin = 0.3
                    x = max(0, int(x - width * margin))
                    y = max(0, int(y - height * margin))
                    width = min(w - x, int(width * (1 + 2 * margin)))
                    height = min(h - y, int(height * (1 + 2 * margin)))
                    
                    # Extract and resize face
                    face = frame[y:y+height, x:x+width]
                    face = cv2.resize(face, size)
                    
                    # Save face
                    save_path = os.path.join(
                        save_dir, 
                        f"{video_name}_frame{frame_count}_face{idx}.jpg"
                    )
                    cv2.imwrite(save_path, face)
                    saved_count += 1
                    
        frame_count += 1
    
    cap.release()
    return saved_count

def process_videos(input_dir, output_dir, is_real=True):
    """Process all videos in a directory"""
    print(f"Processing {'real' if is_real else 'fake'} videos from {input_dir}")
    total_faces = 0
    video_count = 0
    
    for video_file in tqdm(os.listdir(input_dir)):
        if not video_file.endswith(('.mp4', '.avi')):
            continue
            
        video_path = os.path.join(input_dir, video_file)
        save_dir = os.path.join(output_dir, os.path.splitext(video_file)[0])
        
        faces = extract_faces(video_path, save_dir)
        total_faces += faces
        video_count += 1
        
    print(f"Processed {video_count} videos, extracted {total_faces} faces")
    return total_faces, video_count

def main():
    # Process real videos
    real_faces, real_videos = process_videos(REAL_DIR, OUTPUT_REAL, is_real=True)
    
    # Process fake videos
    fake_faces, fake_videos = process_videos(VIDEO_DIR, OUTPUT_FAKE, is_real=False)
    
    # Print summary
    print("\nProcessing Complete!")
    print(f"Real Videos: {real_videos}, Faces: {real_faces}")
    print(f"Fake Videos: {fake_videos}, Faces: {fake_faces}")
    print(f"Total Videos: {real_videos + fake_videos}")
    print(f"Total Faces: {real_faces + fake_faces}")

if __name__ == "__main__":
    main()