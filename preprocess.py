import os
import cv2
import librosa
import numpy as np
import mediapipe as mp
from tqdm import tqdm
from pathlib import Path
import subprocess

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
OUTPUT_SPECTRO = OUTPUT_DIR / "spectrograms"

# Create output directories
for dir_path in [OUTPUT_FRAMES/"real", OUTPUT_FRAMES/"fake", 
                OUTPUT_SPECTRO/"real", OUTPUT_SPECTRO/"fake"]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Mediapipe face detector
mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.5
)

def extract_faces(video_path, save_dir, frame_interval=5, frame_size=(224,224)):
    """Extract faces from video frames at specified intervals."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Try to open video file
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Failed to open video file: {video_path}")
    except Exception as e:
        raise IOError(f"Error opening video file: {video_path} - {str(e)}")
        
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
                    if face.size == 0: continue
                    
                    face = cv2.resize(face, frame_size)
                    save_path = Path(save_dir) / f"frame_{frame_count:04d}_face_{i:02d}.jpg"
                    cv2.imwrite(str(save_path), face)
                    faces_extracted += 1
                    
        frame_count += 1
    
    cap.release()
    return faces_extracted

def extract_spectrogram(audio_path, save_path, sr=16000, n_mels=128):
    """Extract mel-spectrogram from audio file."""
    try:
        y, sr = librosa.load(str(audio_path), sr=sr)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        log_S = librosa.power_to_db(S, ref=np.max)
        np.save(str(save_path), log_S)
        return True
    except Exception as e:
        print(f"Error processing audio {audio_path}: {str(e)}")
        return False

def process_videos(video_paths, is_real=True):
    """Process a list of videos, extracting faces and audio features."""
    label = "real" if is_real else "fake"
    total_faces = 0
    total_spectros = 0
    errors = []
    
    # All videos in video_paths should already be verified
    if not video_paths:
        print(f"\nNo {label} videos to process")
        return 0, 0
        
    for video_path in tqdm(video_paths, desc=f"Processing {label} videos"):
        try:
            # Extract faces
            faces = extract_faces(
                video_path,
                OUTPUT_FRAMES / label / video_path.stem
            )
            if faces > 0:
                total_faces += faces
            else:
                print(f"No faces detected in {video_path.name}")
                continue
                
        except KeyboardInterrupt:
            print("\nProcessing interrupted by user")
            break
        except Exception as e:
            errors.append(f"Error processing {video_path.name}: {str(e)}")
            continue
        
        # Extract audio and create spectrogram
        if faces > 0:  # Only process audio if faces were found
            spectro_path = OUTPUT_SPECTRO / label / f"{video_path.stem}.npy"
            
            # Try to extract audio from video using ffmpeg
            try:
                temp_audio = f"temp_{video_path.stem}.wav"
                command = [
                    'ffmpeg', '-i', str(video_path),
                    '-ab', '160k', '-ac', '2', '-ar', '44100', '-vn', temp_audio,
                    '-y'  # Overwrite output files
                ]
                
                subprocess.run(command, capture_output=True, text=True)
                
                if os.path.exists(temp_audio):
                    if extract_spectrogram(temp_audio, spectro_path):
                        total_spectros += 1
                    # Cleanup
                    os.remove(temp_audio)
                    
            except Exception as e:
                print(f"Error processing video {video_path}: {str(e)}")
    
    return total_faces, total_spectros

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
        return False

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
            verified_videos = [v for v in all_videos if verify_video_file(v)]
            print(f"\nIn {path.name}:")
            print(f"- Found {len(all_videos)} video paths")
            print(f"- Verified {len(verified_videos)} accessible videos")
            real_videos.extend(verified_videos)
    
    fake_videos = []
    for path in FAKE_PATHS:
        if path.exists():
            all_videos = list(path.glob('*.mp4'))
            verified_videos = [v for v in all_videos if verify_video_file(v)]
            print(f"\nIn {path.name}:")
            print(f"- Found {len(all_videos)} video paths")
            print(f"- Verified {len(verified_videos)} accessible videos")
            fake_videos.extend(verified_videos)
    
    print(f"\nTotal dataset: {len(real_videos)} real videos and {len(fake_videos)} fake videos")
    
    # Create output directories if they don't exist
    print("\nChecking output directories...")
    for dir_path in [OUTPUT_FRAMES/"real", OUTPUT_FRAMES/"fake", 
                    OUTPUT_SPECTRO/"real", OUTPUT_SPECTRO/"fake"]:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created {dir_path}")
    
    # Process videos
    try:
        print("\nProcessing real videos...")
        real_faces, real_spectros = process_videos(real_videos, is_real=True)
        
        print("\nProcessing fake videos...")
        fake_faces, fake_spectros = process_videos(fake_videos, is_real=False)
        
        # Print summary
        print("\n" + "="*50)
        print("Processing Complete!")
        print("="*50)
        print(f"Real Videos Processed: {len(real_videos)}")
        print(f"- Faces extracted: {real_faces}")
        print(f"- Spectrograms created: {real_spectros}")
        print(f"\nFake Videos Processed: {len(fake_videos)}")
        print(f"- Faces extracted: {fake_faces}")
        print(f"- Spectrograms created: {fake_spectros}")
        print("="*50)
        
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
        print("Partial results may have been saved")
    except Exception as e:
        print(f"\nAn error occurred: {str(e)}")
        print("Please check the error message above")

if __name__ == "__main__":
    main()
