# How to Get Results — MEMO, DeYO, AEA, ReTTA
## ResNet-50 (BN) | CIFAR-10-C, CIFAR-100-C, TinyImageNet-C | Severity 5
srun -p cse-gpu-all --nodelist=dgx-v100-01 --pty bash


source ~/.bashrc && conda activate retta
bash /u/student/2021/cs21resch15002/ReTTA/train_checkpoints.sh

 CUDA_VISIBLE_DEVICES=1 bash /u/student/2021/cs21resch15002/ReTTA/run_all_experiments.sh

> TEA, TENT, EATA, SAR results → copy from paper into RESULTS_TABLE.md
> MEMO, DeYO, AEA, ReTTA results → run using instructions below

---

## Prerequisites

```bash
# 1. Get GPU node
srun -p cse-gpu-all --nodelist=cse-node009 --pty bash

# 2. Activate conda
source ~/.bashrc
conda activate retta
```

---

## Step 1 — Train Checkpoints (ResNet-50 BN on clean data)

Run each script once. Takes ~10-15 min each.

### CIFAR-10 (already running or done)
```bash
# Check if done:
ls /u/student/2021/cs21resch15002/ReTTA/checkpoints/resnet50_cifar10.pth
```

### CIFAR-100
```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
python3 - << 'EOF'
import torch, torchvision, torchvision.transforms as T, torch.nn as nn
transform = T.Compose([T.Resize(224), T.ToTensor(), T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
train = torchvision.datasets.CIFAR100(root='../datasets', train=True, download=True, transform=transform)
loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=4)
model = torchvision.models.resnet50(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, 100)
model = model.cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
for epoch in range(5):
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad()
        torch.nn.CrossEntropyLoss()(model(x), y).backward()
        opt.step()
    print(f"Epoch {epoch+1} done")
torch.save(model.state_dict(), '../checkpoints/resnet50_cifar100.pth')
print("Saved!")
EOF
```

### TinyImageNet
```bash
python3 - << 'EOF'
import torch, torchvision, torchvision.transforms as T, torch.nn as nn
from torchvision.datasets import ImageFolder
transform = T.Compose([T.Resize(224), T.ToTensor(), T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
train = ImageFolder('../datasets/tiny-imagenet-200/train', transform=transform)
loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=4)
model = torchvision.models.resnet50(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, 200)
model = model.cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
for epoch in range(5):
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad()
        torch.nn.CrossEntropyLoss()(model(x), y).backward()
        opt.step()
    print(f"Epoch {epoch+1} done")
torch.save(model.state_dict(), '../checkpoints/resnet50_tinyimagenet.pth')
print("Saved!")
EOF
```

---

## Step 2 — Download Datasets (if not already done)

```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
python datasets/download_datasets.py --root ../datasets --dataset cifar10
python datasets/download_datasets.py --root ../datasets --dataset cifar100
python datasets/download_datasets.py --root ../datasets --dataset tinyimagenet
```

---

## Step 3 — Run ReTTA

```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
mkdir -p ../logs

# CIFAR-10
python main.py --dataset cifar10 --arch resnet50_bn --method retta \
  --ckpt ../checkpoints/resnet50_cifar10.pth --num_classes 10 --data_root ../datasets \
  2>&1 | tee ../logs/retta_cifar10.log

# CIFAR-100
python main.py --dataset cifar100 --arch resnet50_bn --method retta \
  --ckpt ../checkpoints/resnet50_cifar100.pth --num_classes 100 --data_root ../datasets \
  2>&1 | tee ../logs/retta_cifar100.log

# TinyImageNet
python main.py --dataset tinyimagenet --arch resnet50_bn --method retta \
  --ckpt ../checkpoints/resnet50_tinyimagenet.pth --num_classes 200 --data_root ../datasets \
  2>&1 | tee ../logs/retta_tinyimagenet.log
```

---

## Step 4 — Run MEMO

```bash
cd /u/student/2021/cs21resch15002/ReTTA
git clone https://github.com/zhangmarvin/memo.git
cd memo
pip install -r requirements.txt 2>/dev/null || true
# Check memo README for exact run command
# Expected commands (verify with README):
python test_time.py --dataset cifar10 --arch resnet50 \
  --ckpt ../checkpoints/resnet50_cifar10.pth --data_root ../datasets \
  2>&1 | tee ../logs/memo_cifar10.log
```

---

## Step 5 — Run DeYO

```bash
cd /u/student/2021/cs21resch15002/ReTTA
git clone https://github.com/Jhyun17/DeYO.git
cd DeYO
pip install -r requirements.txt 2>/dev/null || true
# Check DeYO README for exact run command
# Expected commands (verify with README):
python main.py --dataset cifar10 --method deyo \
  --ckpt ../checkpoints/resnet50_cifar10.pth --data_root ../datasets \
  2>&1 | tee ../logs/deyo_cifar10.log
```

---

## Step 6 — Run AEA

```bash
cd /u/student/2021/cs21resch15002/ReTTA
# Search GitHub for: "AEA test-time adaptation" or check paper reference in ReTTA_paper.pdf
# Clone and run per AEA README
git clone https://github.com/<aea-author>/AEA.git
cd AEA
pip install -r requirements.txt 2>/dev/null || true
python main.py --dataset cifar10 \
  --ckpt ../checkpoints/resnet50_cifar10.pth --data_root ../datasets \
  2>&1 | tee ../logs/aea_cifar10.log
```

---

## Step 7 — Extract Results from Logs

```bash
# After each run, extract accuracy numbers:
grep -i "acc\|accuracy\|corrupt" ../logs/retta_cifar10.log | tail -20
grep -i "acc\|accuracy\|corrupt" ../logs/memo_cifar10.log | tail -20
grep -i "acc\|accuracy\|corrupt" ../logs/deyo_cifar10.log | tail -20
grep -i "acc\|accuracy\|corrupt" ../logs/aea_cifar10.log | tail -20
```

Fill the numbers into `RESULTS_TABLE.md`.

---

## Checklist

| Task                              | Status |
|-----------------------------------|--------|
| Train resnet50_cifar10.pth        | 🔄 Running |
| Train resnet50_cifar100.pth       | ⬜ TODO |
| Train resnet50_tinyimagenet.pth   | ⬜ TODO |
| Download CIFAR-10-C               | ⬜ TODO |
| Download CIFAR-100-C              | ⬜ TODO |
| Download TinyImageNet-C           | ⬜ TODO |
| Run ReTTA on CIFAR-10             | ⬜ TODO |
| Run ReTTA on CIFAR-100            | ⬜ TODO |
| Run ReTTA on TinyImageNet         | ⬜ TODO |
| Run MEMO on all 3 datasets        | ⬜ TODO |
| Run DeYO on all 3 datasets        | ⬜ TODO |
| Run AEA on all 3 datasets         | ⬜ TODO |
| Fill TEA/TENT/EATA/SAR from paper | ⬜ TODO |
