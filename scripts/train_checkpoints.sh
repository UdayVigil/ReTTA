#!/bin/bash
# Train ResNet-50 (BN) checkpoints for all 3 datasets on GPU
# Usage: bash train_checkpoints.sh
# Prerequisites:
#   - GPU node active (srun -p cse-gpu-all --nodelist=dgx-v100-01 --pty bash)
#   - conda activate retta

CKPT_DIR=/u/student/2021/cs21resch15002/ReTTA/checkpoints
DATA_DIR=/u/student/2021/cs21resch15002/ReTTA/ReTTA_exe/datasets
LOG_DIR=/u/student/2021/cs21resch15002/ReTTA/logs

mkdir -p $CKPT_DIR $LOG_DIR

python3 - << 'EOF'
import torch, torchvision, torchvision.transforms as T, torch.nn as nn, os

CKPT_DIR = "/u/student/2021/cs21resch15002/ReTTA/checkpoints"
DATA_DIR = "/u/student/2021/cs21resch15002/ReTTA/ReTTA_exe/datasets"
device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def train(dataset_name, num_classes, epochs=10):
    print(f"\n=== Training ResNet-50 on {dataset_name} ({num_classes} classes) ===")
    save_path = os.path.join(CKPT_DIR, f"resnet50_{dataset_name.lower()}.pth")
    if os.path.exists(save_path):
        print(f"Already exists: {save_path} — skipping.")
        return

    if "cifar" in dataset_name.lower():
        tf = T.Compose([
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),  # [0,1] — matches TEA's data loading (no normalization)
        ])
    elif "tiny" in dataset_name.lower():
        tf = T.Compose([
            T.RandomResizedCrop(64, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            T.ToTensor(),  # [0,1] — matches TEA's data loading (no normalization)
        ])

    if dataset_name == "cifar10":
        ds = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=tf)
    elif dataset_name == "cifar100":
        ds = torchvision.datasets.CIFAR100(root=DATA_DIR, train=True, download=False, transform=tf)
    elif dataset_name == "tinyimagenet":
        ds = torchvision.datasets.ImageFolder(os.path.join(DATA_DIR, "tiny-imagenet-200", "train"), transform=tf)

    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)

    model = torchvision.models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if "cifar" in dataset_name.lower():
        # Adapt stem for small 32x32 images (no aggressive downsampling)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif "tiny" in dataset_name.lower():
        pass  # Keep standard 7x7 stem — matches main.py checkpoint loading
    model = model.to(device)

    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total, correct = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        scheduler.step()
        print(f"  Epoch {epoch+1}/{epochs} — Train Acc: {100*correct/total:.2f}%")

    torch.save(model.state_dict(), save_path)
    print(f"  Saved: {save_path}")

train("cifar10",      num_classes=10,  epochs=10)
train("cifar100",     num_classes=100, epochs=10)
train("tinyimagenet", num_classes=200, epochs=50)

print("\nAll 3 checkpoints ready!")
EOF
