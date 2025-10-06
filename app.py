import streamlit as st
import torch
import cv2
import numpy as np
from pathlib import Path
from train import DeepfakeDetector
import tempfile
from moviepy.editor import VideoFileClip
import librosa
import mediapipe as mp
from torchvision import transforms

# Setup
MODELS_DIR = Path(r"C:\Users\22102A0065\Downloads\deepfake\models")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize face detector
mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.5
)

# Load model
@st.cache_resource
def load_model():
    model = DeepfakeDetector().to(device)
    model.load_state_dict(torch.load(MODELS_DIR / 'best_model.pth'))
    model.eval()
    return model

def process_frame(frame, transform):
    """Process a single frame to detect and extract face."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face.process(frame_rgb)
    
    if results.detections:
        detection = results.detections[0]  # Use first face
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
        
        face = frame[y:y+height, x:x+width]
        face = cv2.resize(face, (224, 224))
        
        # Apply transforms
        face_tensor = transform(face).unsqueeze(0)
        return face_tensor, face
    
    return None, None

def extract_audio_features(video_path):
    """Extract mel-spectrogram from video's audio."""
    try:
        video = VideoFileClip(str(video_path))
        if video.audio is None:
            return None
        
        # Save audio temporarily
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
            video.audio.write_audiofile(temp_audio.name, verbose=False, logger=None)
            
            # Load audio and convert to mel-spectrogram
            y, sr = librosa.load(temp_audio.name, sr=16000)
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            log_S = librosa.power_to_db(S, ref=np.max)
            
            # Convert to tensor
            spectro_tensor = torch.from_numpy(log_S).float().unsqueeze(0)
            return spectro_tensor
            
    except Exception as e:
        st.error(f"Error processing audio: {str(e)}")
        return None

def main():
    st.title("Deepfake Detection Demo")
    st.write("Upload a video to check if it's real or fake")
    
    # Load model
    model = load_model()
    
    # Setup transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # File uploader
    video_file = st.file_uploader("Choose a video file", type=['mp4'])
    
    if video_file:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(video_file.read())
            video_path = tmp_file.name
        
        # Process video
        cap = cv2.VideoCapture(video_path)
        
        # Extract audio features
        audio_features = extract_audio_features(video_path)
        if audio_features is None:
            st.error("Could not extract audio from video")
            return
        
        # Process frames
        predictions = []
        frames_processed = 0
        max_frames = 30  # Limit number of frames to process
        
        progress_bar = st.progress(0)
        frame_placeholder = st.empty()
        
        while cap.isOpened() and frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 5th frame
            if frames_processed % 5 == 0:
                face_tensor, face = process_frame(frame, transform)
                if face_tensor is not None:
                    # Make prediction
                    with torch.no_grad():
                        face_tensor = face_tensor.to(device)
                        audio_features = audio_features.to(device)
                        output = model(face_tensor, audio_features)
                        pred = float(output.squeeze().cpu().numpy())
                        predictions.append(pred)
                        
                        # Display frame with prediction
                        frame_placeholder.image(face, caption=f"Confidence of being real: {(1-pred)*100:.2f}%")
            
            frames_processed += 1
            progress_bar.progress(frames_processed / max_frames)
        
        cap.release()
        
        # Final prediction
        if predictions:
            avg_pred = np.mean(predictions)
            st.write("---")
            st.write("### Results")
            st.write(f"Average confidence of being fake: {avg_pred*100:.2f}%")
            if avg_pred > 0.5:
                st.error("⚠️ This video is likely FAKE")
            else:
                st.success("✅ This video is likely REAL")
        else:
            st.error("No faces detected in the video")

if __name__ == "__main__":
    main()