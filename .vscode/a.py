import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import os, copy
import numpy as np

# --- CONFIG ---
DATA_DIR = '/content/drive/MyDrive/neural-nexus-hackathon/training_dataset_organised'
MODEL_SAVE_DIR = '/content/drive/MyDrive/neural_nexus/trained_model'
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, 'bag_classifier_cnn.pth')

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = 3
VALIDATION_SPLIT = 0.2
LR = 1e-3

# --- Data Augmentation ---
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'validation': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
}

# --- Dataset ---
full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms['train'])
dataset_size = len(full_dataset)
val_size = int(np.floor(VALIDATION_SPLIT * dataset_size))
train_size = dataset_size - val_size

train_subset, val_subset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

val_subset.dataset.transform = data_transforms['validation']

dataloaders = {
    'train': DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2),
    'validation': DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
}

# --- Model ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
num_ftrs = model.fc.in_features

# Add dropout before final FC
model.fc = nn.Sequential(
    nn.Dropout(0.3),       # dropout to reduce overfitting
    nn.Linear(num_ftrs, NUM_CLASSES)
)
model = model.to(device)

# --- Loss & Optimizer ---
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)   # reduced label smoothing
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)  # stronger regularization
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# --- Training Loop ---
def train_model(model, criterion, optimizer, scheduler, num_epochs=EPOCHS):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print('-' * 20)

        for phase in ['train', 'validation']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == 'validation' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        scheduler.step()

    print(f"Best validation Acc: {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model

# --- Train ---
model = train_model(model, criterion, optimizer, scheduler, num_epochs=EPOCHS)

# --- Save ---
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Model saved to {MODEL_SAVE_PATH}")
