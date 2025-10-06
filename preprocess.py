import os
import cv2
import librosa
import numpy as np
import mediapipe as mp
from moviepy.editor import VideoFileClip
from tqdm import tqdm

# Paths (update these to your Celeb-DF-v2 locations)
VIDEO_DIR = r"C:\Users\22102A0065\Downloads\Celeb-DF-v2\videos"
AUDIO_DIR = r"C:\Users\22102A0065\Downloads\Celeb-DF-v2\audio"
OUTPUT_FRAMES = r"C:\Users\22102A0065\Downloads\Celeb-DF-v2\processed\frames"
OUTPUT_SPECTRO = r"C:\Users\22102A0065\Downloads\Celeb-DF-v2\processed\spectrograms"

os.makedirs(OUTPUT_FRAMES, exist_ok=True)
os.makedirs(OUTPUT_SPECTRO, exist_ok=True)

# Mediapipe face detector
mp_face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

def extract_faces(video_path, save_dir, frame_size=(224,224)):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face.process(frame_rgb)
        if results.detections:
            for i, det in enumerate(results.detections):
                bbox = det.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x1, y1 = int(bbox.xmin * w), int(bbox.ymin * h)
                x2, y2 = x1 + int(bbox.width * w), y1 + int(bbox.height * h)
                face = frame[max(0,y1):y2, max(0,x1):x2]
                if face.size == 0: continue
                face = cv2.resize(face, frame_size)
                cv2.imwrite(f"{save_dir}/frame_{frame_count}_{i}.jpg", face)
        frame_count += 1
    cap.release()

def extract_spectrogram(audio_path, save_path, sr=16000, n_mels=128):
    y, sr = librosa.load(audio_path, sr=sr)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    log_S = librosa.power_to_db(S, ref=np.max)
    np.save(save_path, log_S)

# Loop over dataset
for video_file in tqdm(os.listdir(VIDEO_DIR)):
    if not video_file.endswith(".mp4"): 
        continue
    vid_path = os.path.join(VIDEO_DIR, video_file)
    base = os.path.splitext(video_file)[0]

    # 1. Extract faces
    extract_faces(vid_path, os.path.join(OUTPUT_FRAMES, base))

    # 2. Extract spectrogram (from audio folder if exists, else from video)
    audio_file = os.path.join(AUDIO_DIR, base + ".wav")
    if os.path.exists(audio_file):
        extract_spectrogram(audio_file, os.path.join(OUTPUT_SPECTRO, base + ".npy"))
    else:
        # fallback: extract audio from video
        clip = VideoFileClip(vid_path)
        audio_path = f"./temp_{base}.wav"
        clip.audio.write_audiofile(audio_path, verbose=False, logger=None)
        extract_spectrogram(audio_path, os.path.join(OUTPUT_SPECTRO, base + ".npy"))
        os.remove(audio_path)
