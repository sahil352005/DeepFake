import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
from pathlib import Path

# Paths for Celeb-DF-v2 dataset
DATASET_ROOT = Path(r"C:\Users\22102A0065\Downloads\deepfake\Celeb-DF-v2")
REAL_PATHS = [
    DATASET_ROOT / "Celeb-real",
    DATASET_ROOT / "YouTube-real"
]
FAKE_PATHS = [DATASET_ROOT / "Celeb-synthesis"]

# Output paths
OUTPUT_DIR = Path(r"C:\Users\22102A0065\Downloads\deepfake\processed")
OUTPUT_FRAMES = OUTPUT_DIR / "frames"

# Create output directories
for dir_path in [OUTPUT_FRAMES/"real", OUTPUT_FRAMES/"fake"]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Mediapipe face detector
mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.5
)

def verify_video_file(video_path):
    """Verify that video file exists and is accessible as a valid video."""
    try:
        video_path_str = str(video_path)
        
        # Check if file exists
        if not os.path.isfile(video_path_str):
            print(f"File does not exist: {video_path_str}")
            return False
            
        # Check if file is readable
        try:
            with open(video_path_str, 'rb') as f:
                # Read first few bytes
                f.read(1024)
        except IOError as e:
            print(f"Cannot read file {video_path_str}: {e}")
            return False
            
        # Try to open with OpenCV
        cap = cv2.VideoCapture(video_path_str)
        if not cap.isOpened():
            print(f"OpenCV cannot open video: {video_path_str}")
            cap.release()
            return False
            
        # Try to read first frame
        ret, frame = cap.read()
        cap.release()
        
        if not ret or frame is None:
            print(f"Cannot read frames from video: {video_path_str}")
            return False
            
        return True
        
    except Exception as e:
        print(f"Error verifying video {video_path}: {str(e)}")
        return False

def extract_faces(video_path, save_dir, frame_interval=5, frame_size=(224,224)):
    """Extract faces from video frames at specified intervals."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        video_path_str = str(video_path)
        
        cap = cv2.VideoCapture(video_path_str)
        if not cap.isOpened():
            raise IOError(f"Failed to open video: {video_path_str}")
        
        frame_count = 0
        faces_extracted = 0
        
        while True:
            try:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                    
                # Process every Nth frame
                if frame_count % frame_interval == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = mp_face.process(frame_rgb)
                    
                    if results.detections:
                        for i, det in enumerate(results.detections):
                            bbox = det.location_data.relative_bounding_box
                            h, w, _ = frame.shape
                            
                            # Convert relative coordinates to absolute
                            x1 = int(bbox.xmin * w)
                            y1 = int(bbox.ymin * h)
                            width = int(bbox.width * w)
                            height = int(bbox.height * h)
                            
                            # Add margin
                            margin = 0.3
                            x1 = max(0, int(x1 - width * margin))
                            y1 = max(0, int(y1 - height * margin))
                            width = min(w - x1, int(width * (1 + 2 * margin)))
                            height = min(h - y1, int(height * (1 + 2 * margin)))
                            
                            face = frame[y1:y1+height, x1:x1+width]
                            if face.size == 0:
                                continue
                                
                            face = cv2.resize(face, frame_size)
                            save_path = Path(save_dir) / f"frame_{frame_count:04d}_face_{i:02d}.jpg"
                            cv2.imwrite(str(save_path), face)
                            faces_extracted += 1
                            
                frame_count += 1
                
            except Exception as e:
                print(f"Error processing frame {frame_count} from {video_path}: {str(e)}")
                continue
                
    except Exception as e:
        print(f"Error in extract_faces for {video_path}: {str(e)}")
        return 0
    finally:
        if 'cap' in locals():
            cap.release()
            
    return faces_extracted

def process_videos(video_paths, is_real=True):
    """Process a list of videos, extracting faces."""
    label = "real" if is_real else "fake"
    total_faces = 0
    errors = []
    
    for video_path in tqdm(video_paths, desc=f"Processing {label} videos"):
        try:
            # Verify video is accessible
            if not verify_video_file(video_path):
                errors.append(f"Failed to verify video: {video_path}")
                continue
                
            # Extract faces
            faces = extract_faces(
                video_path,
                OUTPUT_FRAMES / label / video_path.stem
            )
            
            if faces > 0:
                total_faces += faces
            else:
                errors.append(f"No faces detected in {video_path}")
                
        except KeyboardInterrupt:
            print("\nProcessing interrupted by user")
            break
        except Exception as e:
            errors.append(f"Error processing {video_path}: {str(e)}")
            continue
    
    # Print errors at the end
    if errors:
        print("\nEncountered the following errors:")
        for error in errors:
            print(f"- {error}")
    
    return total_faces

def main():
    print("Starting preprocessing of Celeb-DF-v2 dataset...")
    print("\nVerifying dataset structure...")
    
    # Verify dataset paths
    for path in REAL_PATHS + FAKE_PATHS:
        if not path.exists():
            print(f"Warning: Directory not found: {path}")
        else:
            print(f"Found directory: {path}")
            
    # Try to verify file access permissions
    test_file = next(REAL_PATHS[0].glob('*.mp4'), None)
    if test_file:
        print(f"\nTesting file access with: {test_file}")
        try:
            with open(test_file, 'rb') as f:
                f.read(1024)
            print("✓ File read test successful")
        except Exception as e:
            print(f"✗ File read test failed: {e}")
    
    # Get all video paths with verification
    real_videos = []
    for path in REAL_PATHS:
        if path.exists():
            all_videos = list(path.glob('*.mp4'))
            verified_videos = []
            for v in all_videos:
                if verify_video_file(v):
                    verified_videos.append(v)
            print(f"\nIn {path.name}:")
            print(f"- Found {len(all_videos)} video paths")
            print(f"- Verified {len(verified_videos)} accessible videos")
            real_videos.extend(verified_videos)
    
    fake_videos = []
    for path in FAKE_PATHS:
        if path.exists():
            all_videos = list(path.glob('*.mp4'))
            verified_videos = []
            for v in all_videos:
                if verify_video_file(v):
                    verified_videos.append(v)
            print(f"\nIn {path.name}:")
            print(f"- Found {len(all_videos)} video paths")
            print(f"- Verified {len(verified_videos)} accessible videos")
            fake_videos.extend(verified_videos)
    
    if len(real_videos) == 0 and len(fake_videos) == 0:
        print("\nError: No accessible videos found. Please check the dataset directory structure and file permissions.")
        return
    
    # Process videos
    try:
        # Process real videos if any found
        if len(real_videos) > 0:
            print(f"\nProcessing {len(real_videos)} real videos...")
            real_faces = process_videos(real_videos, is_real=True)
        else:
            print("\nSkipping real videos - no accessible videos found")
            real_faces = 0

        # Process fake videos if any found
        if len(fake_videos) > 0:
            print(f"\nProcessing {len(fake_videos)} fake videos...")
            fake_faces = process_videos(fake_videos, is_real=False)
        else:
            print("\nSkipping fake videos - no accessible videos found")
            fake_faces = 0
        
        # Print summary
        print("\n" + "="*50)
        print("Processing Complete!")
        print("="*50)
        print(f"Real Videos Processed: {len(real_videos)}")
        print(f"- Faces extracted: {real_faces}")
        print(f"\nFake Videos Processed: {len(fake_videos)}")
        print(f"- Faces extracted: {fake_faces}")
        print("="*50)
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
        print("Partial results may have been saved")
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        print("Please check the error message above")

if __name__ == "__main__":
    main()