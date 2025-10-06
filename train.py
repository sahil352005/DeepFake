import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

# Paths
PROCESSED_ROOT = Path(r"C:\Users\22102A0065\Downloads\deepfake\processed")
FRAMES_DIR = PROCESSED_ROOT / "frames"
SPECTRO_DIR = PROCESSED_ROOT / "spectrograms"
MODELS_DIR = Path(r"C:\Users\22102A0065\Downloads\deepfake\models")
MODELS_DIR.mkdir(exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DeepfakeDataset(Dataset):
    def __init__(self, frames_dir, spectro_dir, transform=None):
        self.transform = transform
        self.frames = []
        self.spectros = []
        self.labels = []
        
        # Load real samples
        real_frames = list((frames_dir/"real").glob("*.jpg"))
        real_spectros = list((spectro_dir/"real").glob("*.npy"))
        self.frames.extend(real_frames)
        self.spectros.extend(real_spectros)
        self.labels.extend([1] * len(real_frames))
        
        # Load fake samples
        fake_frames = list((frames_dir/"fake").glob("*.jpg"))
        fake_spectros = list((spectro_dir/"fake").glob("*.npy"))
        self.frames.extend(fake_frames)
        self.spectros.extend(fake_spectros)
        self.labels.extend([0] * len(fake_frames))
    
    def __len__(self):
        return len(self.frames)
    
    def __getitem__(self, idx):
        # Load and transform frame
        frame_path = str(self.frames[idx])
        frame = plt.imread(frame_path)
        if self.transform:
            frame = self.transform(frame)
        
        # Load spectrogram
        spectro_path = str(self.spectros[idx])
        spectro = torch.from_numpy(np.load(spectro_path)).float()
        
        label = self.labels[idx]
        return frame, spectro, label

class DeepfakeDetector(nn.Module):
    def __init__(self):
        super(DeepfakeDetector, self).__init__()
        
        # Visual feature extractor (EfficientNet)
        self.visual_net = models.efficientnet_b0(pretrained=True)
        num_ftrs = self.visual_net.classifier[1].in_features
        self.visual_net.classifier = nn.Identity()
        
        # Audio feature extractor (1D CNN)
        self.audio_net = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Flatten()
        )
        
        # Fusion and classification
        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs + 32 * 32, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
    
    def forward(self, visual, audio):
        visual_features = self.visual_net(visual)
        audio_features = self.audio_net(audio)
        combined = torch.cat((visual_features, audio_features), dim=1)
        return self.classifier(combined)

def train_model(model, train_loader, val_loader, num_epochs=10):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_val_loss = float('inf')
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for visual, audio, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            visual = visual.to(device)
            audio = audio.to(device)
            labels = labels.float().to(device)
            
            optimizer.zero_grad()
            outputs = model(visual, audio)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for visual, audio, labels in val_loader:
                visual = visual.to(device)
                audio = audio.to(device)
                labels = labels.float().to(device)
                
                outputs = model(visual, audio)
                loss = criterion(outputs.squeeze(), labels)
                val_loss += loss.item()
                
                predicted = (outputs.squeeze() > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        accuracy = 100 * correct / total
        
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        print(f'Val Accuracy: {accuracy:.2f}%')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODELS_DIR / 'best_model.pth')
    
    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(MODELS_DIR / 'training_curves.png')
    plt.close()

def main():
    # Data transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create dataset
    dataset = DeepfakeDataset(FRAMES_DIR, SPECTRO_DIR, transform=transform)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # Initialize model
    model = DeepfakeDetector().to(device)
    
    # Train model
    train_model(model, train_loader, val_loader)

if __name__ == "__main__":
    main()