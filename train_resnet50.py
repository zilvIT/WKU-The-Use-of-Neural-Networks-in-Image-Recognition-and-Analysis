import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import time

# ====================== Configuration (CPU 友好版) ======================
BATCH_SIZE = 16
EPOCHS = 30
LR_HEAD = 1e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = r"F:\PythonProject\Capstone\data\102 flower\flowers"
SAVE_PATH = "best_flower_model_final.pth"
LOG_FILE = "training_log_final.txt"
IMG_SIZE = 224   # ResNet50 
LABEL_SMOOTHING = 0.1

# ====================== Data Transforms ======================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ====================== Load Datasets ======================
train_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=train_transform)
val_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "valid"), transform=val_test_transform)
test_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

num_classes = len(train_dataset.classes)
print(f"Number of classes: {num_classes}")
print("="*80)
print("CLASS NAMES (COPY THESE TO app.py):")
print(train_dataset.classes)
print("="*80)

# ====================== Build Model (ResNet50 - Super stable on CPU) ======================
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

# 替换分类头
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, num_classes)
)

model.to(DEVICE)

# ====================== Label Smoothing Loss ======================
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(1)
        log_preds = nn.functional.log_softmax(pred, dim=1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_preds, dim=1))

criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING)

# ====================== Optimizer ======================
param_groups = [
    {'params': model.layer4.parameters(), 'lr': LR_BACKBONE},
    {'params': model.fc.parameters(), 'lr': LR_HEAD}
]
optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# ====================== Early Stopping ======================
best_val_acc = 0.0
patience = 5
early_stop_count = 0

# ====================== Training Loop ======================
train_losses, val_losses = [], []
train_accs, val_accs = [], []

print("Starting training on CPU...")

for epoch in range(EPOCHS):
    start_time = time.time()
    model.train()
    train_loss, correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        _, pred = torch.max(outputs, 1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

    train_loss /= total
    train_acc = correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, pred = torch.max(outputs, 1)
            val_correct += (pred == labels).sum().item()
            val_total += labels.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        early_stop_count = 0
    else:
        early_stop_count += 1
        if early_stop_count >= patience:
            print(f"Early stopping at Epoch {epoch+1}")
            break

    elapsed = time.time() - start_time
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Time: {elapsed:.1f}s")
    print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
    print(f"BEST VAL ACC: {best_val_acc:.4f}")
    print("-"*50)

    scheduler.step()

# ====================== Plot Results ======================
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Loss Curve')
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Acc')
plt.plot(val_accs, label='Val Acc')
plt.title('Accuracy Curve')
plt.legend()

plt.savefig('train_result_final.png')
plt.close()

# ====================== Final Test Evaluation ======================
model.load_state_dict(torch.load(SAVE_PATH))
model.eval()
test_correct, test_total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        _, pred = torch.max(outputs, 1)
        test_correct += (pred == labels).sum().item()
        test_total += labels.size(0)

test_acc = test_correct / test_total
print("\n" + "="*60)
print(f"FINAL TEST ACCURACY: {test_acc:.4f}")
print(f"BEST VAL ACCURACY: {best_val_acc:.4f}")
print("="*60)

with open(LOG_FILE, "a") as f:
    f.write(f"\nTest Accuracy: {test_acc:.4f}\n")
    f.write(f"Best Val Accuracy: {best_val_acc:.4f}\n")