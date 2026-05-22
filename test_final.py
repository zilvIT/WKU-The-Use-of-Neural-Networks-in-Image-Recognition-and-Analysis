import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ====================== Configuration ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = r"F:\PythonProject\Capstone\data\102 flower\flowers"
MODEL_PATH = "best_flower_model.pth"

# Image preprocessing (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Load test dataset
test_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
num_classes = len(test_dataset.classes)

# Build and load the trained model
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, num_classes)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Evaluate on test set
test_correct = 0
test_total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, pred = torch.max(outputs, 1)
        test_correct += (pred == labels).sum().item()
        test_total += labels.size(0)

test_acc = test_correct / test_total
print(f"Test set accuracy: {test_acc:.4f}")
print(f"Best validation accuracy: 0.8655")