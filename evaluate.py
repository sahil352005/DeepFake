import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from train import DeepfakeDetector, DeepfakeDataset
from torchvision import transforms

# Paths
PROCESSED_ROOT = Path(r"C:\Users\22102A0065\Downloads\deepfake\processed")
FRAMES_DIR = PROCESSED_ROOT / "frames"
SPECTRO_DIR = PROCESSED_ROOT / "spectrograms"
MODELS_DIR = Path(r"C:\Users\22102A0065\Downloads\deepfake\models")

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def evaluate_model(model, test_loader):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for visual, audio, labels in test_loader:
            visual = visual.to(device)
            audio = audio.to(device)
            
            outputs = model(visual, audio)
            predicted = (outputs.squeeze() > 0.5).float().cpu().numpy()
            
            all_preds.extend(predicted)
            all_labels.extend(labels.numpy())
    
    return np.array(all_preds), np.array(all_labels)

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(MODELS_DIR / 'confusion_matrix.png')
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
    test_size = int(0.2 * len(dataset))
    train_size = len(dataset) - test_size
    _, test_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loader
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    # Load model
    model = DeepfakeDetector().to(device)
    model.load_state_dict(torch.load(MODELS_DIR / 'best_model.pth'))
    
    # Evaluate model
    predictions, labels = evaluate_model(model, test_loader)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    
    print("Model Evaluation Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(labels, predictions)

if __name__ == "__main__":
    main()