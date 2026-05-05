# ReTTA — Complete Run Instructions on SLURM Cluster

---

## Your Cluster Info

| Item | Value |
|------|-------|
| Username | `cs21resch15002` |
| GPU Partition | `cse-gpu-all` or `cse-ai-gpu-all` |
| Best GPU Node | `dgx-a100-01` or `dgx-a100-02` (NVIDIA A100) |
| Other GPU Nodes | `dgx-v100-01` (V100), `dgx-p100-01` (P100) |

---

## Step 1 — Login to SLURM Login Node

From your local machine or terminal:

```bash
ssh cs21resch15002@192.168.50.160
# OR
ssh cs21resch15002@192.168.50.159
```

> Use your LDAP credentials (same as AIMS credentials).

---

## Step 2 — Check Available GPU Nodes

```bash
sinfo -s
```

Your actual partitions:
```
PARTITION        AVAIL  TIMELIMIT  NODES(A/I/O/T)  NODELIST
cse-cpu-all      up     infinite   4/3/1/8         cse-node[009-012],dgx-a100-[01-02],dgx-p100-01,dgx-v100-01
cse-gpu-all      up     infinite   4/3/1/8         cse-node[009-012],dgx-a100-[01-02],dgx-p100-01,dgx-v100-01
cse-ai-gpu-all*  up     infinite   2/0/0/2         dgx-p100-01,dgx-v100-01
```

Best node for ReTTA: **`dgx-a100-02`** (NVIDIA A100 — fastest GPU available to you)

---

## Step 3 — Start a tmux Session (Keeps Job Alive After Disconnect)

```bash
tmux new -s retta
```

> To reattach later: `tmux attach -t retta`
> To detach without killing: press `Ctrl+B` then `D`

---

## Step 4 — Request an Interactive GPU Node (A100)

```bash
srun -p cse-gpu-all --nodelist=dgx-a100-02 --oversubscribe --pty bash
```

Verify you are on the GPU node and GPU is visible:
```bash
hostname          # should print: dgx-a100-02
nvidia-smi        # should show A100 GPU
```

---

## Step 5 — Install Anaconda (First Time Only)

If conda is not available, install it:

```bash
bash /share/downloads/Anaconda3-2020.11-Linux-x86_64.sh
```

Follow the prompts:
- Accept the license: type `yes`
- Install location: press Enter (default `~/anaconda3`)
- Initialize conda: type `yes`

Then reload your shell:
```bash
source ~/.bashrc
```

Verify:
```bash
conda --version
```

---

## Step 6 — Create a Conda Virtual Environment

```bash
conda create -n retta python=3.9 -y
conda activate retta
```

> Every time you login, run `conda activate retta` to re-enter the environment.

---

## Step 7 — Install ReTTA Dependencies

```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
pip install -r requirements.txt
```

This installs:
- `torch` — deep learning framework
- `torchvision` — image datasets and models
- `timm` — ViT-Base pretrained model
- `numpy`, `Pillow` — data utilities

Verify GPU is accessible from PyTorch:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected output:
```
True
NVIDIA A100-SXM4-80GB
```

---

## Step 8 — Download Datasets

```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe

# CIFAR-10-C (auto download ~170MB)
python datasets/download_datasets.py --root ../datasets --dataset cifar10

# CIFAR-100-C (auto download ~170MB)
python datasets/download_datasets.py --root ../datasets --dataset cifar100

# TinyImageNet-200 (auto download ~236MB) + prints instructions for TinyImageNet-C
python datasets/download_datasets.py --root ../datasets --dataset tinyimagenet

# ImageNet-C and PACS — prints manual download instructions (too large to auto-download)
python datasets/download_datasets.py --root ../datasets --dataset imagenet_c
python datasets/download_datasets.py --root ../datasets --dataset pacs
```

After download, your datasets folder should look like:
```
datasets/
├── CIFAR-10-C/          ← 15 .npy files + labels.npy
├── CIFAR-100-C/         ← same structure
├── tiny-imagenet-200/   ← clean TinyImageNet
├── Tiny-ImageNet-C/     ← manual download needed
├── ImageNet-C/          ← manual download needed (~300GB)
└── pacs/                ← manual download needed
```

---

## Step 9 — Run ReTTA Experiments

Make sure you are in the correct directory and conda env is active:
```bash
cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
conda activate retta
```

### CIFAR-10-C with ResNet-50 BN
```bash
python main.py \
  --dataset cifar10 \
  --arch resnet50_bn \
  --method retta \
  --ckpt /path/to/resnet50_cifar10.pth \
  --num_classes 10 \
  --data_root ../datasets
```

### CIFAR-100-C with ResNet-50 BN
```bash
python main.py \
  --dataset cifar100 \
  --arch resnet50_bn \
  --method retta \
  --ckpt /path/to/resnet50_cifar100.pth \
  --num_classes 100 \
  --data_root ../datasets
```

### TinyImageNet-C with ResNet-50 BN
```bash
python main.py \
  --dataset tinyimagenet \
  --arch resnet50_bn \
  --method retta \
  --ckpt /path/to/resnet50_tinyimagenet.pth \
  --num_classes 200 \
  --data_root ../datasets
```

### ImageNet-C with ResNet-50 GN
```bash
python main.py \
  --dataset imagenet \
  --arch resnet50_gn \
  --method retta \
  --ckpt /path/to/resnet50_gn.pth \
  --num_classes 1000 \
  --data_root ../datasets \
  --severities 5
```

### ImageNet-C with ViT-Base (downloads pretrained weights automatically)
```bash
python main.py \
  --dataset imagenet \
  --arch vitbase \
  --method retta \
  --pretrained \
  --lr 0.001 \
  --num_classes 1000 \
  --data_root ../datasets \
  --severities 5
```

### PACS Domain Generalization with ResNet-50 BN
```bash
python main.py \
  --dataset pacs \
  --arch resnet50_bn \
  --method retta \
  --ckpt /path/to/resnet50_pacs.pth \
  --num_classes 7 \
  --data_root ../datasets
```

### TENT Baseline (for comparison)
```bash
python main.py \
  --dataset imagenet \
  --arch resnet50_gn \
  --method tent \
  --ckpt /path/to/resnet50_gn.pth \
  --data_root ../datasets
```

### Source Only — No Adaptation (lower bound)
```bash
python main.py \
  --dataset imagenet \
  --arch resnet50_gn \
  --method source \
  --ckpt /path/to/resnet50_gn.pth \
  --data_root ../datasets
```

---

## Step 10 — Run as a Background Batch Job (for Long Experiments)

Create the logs folder and the SLURM batch script:

```bash
mkdir -p /u/student/2021/cs21resch15002/ReTTA/logs
```

```bash
cat > /u/student/2021/cs21resch15002/ReTTA/run_retta.sh << 'EOF'
#!/bin/bash
#SBATCH --job-name=retta_experiment
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=/u/student/2021/cs21resch15002/ReTTA/logs/retta_%j.out
#SBATCH --partition=cse-gpu-all

echo "Job ID   = $SLURM_JOBID"
echo "Node     = $SLURM_JOB_NODELIST"
echo "Date     = $(date)"
echo "GPU      = $CUDA_VISIBLE_DEVICES"

source ~/.bashrc
conda activate retta

cd /u/student/2021/cs21resch15002/ReTTA/ReTTA_exe

python main.py \
  --dataset cifar10 \
  --arch resnet50_bn \
  --method retta \
  --ckpt /path/to/resnet50_cifar10.pth \
  --num_classes 10 \
  --data_root ../datasets

echo "Done at $(date)"
exit 0
EOF
```

Submit the job:
```bash
sbatch -p cse-gpu-all --nodelist=dgx-a100-02 --oversubscribe \
  /u/student/2021/cs21resch15002/ReTTA/run_retta.sh
```

Monitor the job:
```bash
squeue -u cs21resch15002                         # see job status
tail -f /u/student/2021/cs21resch15002/ReTTA/logs/retta_<job_id>.out   # watch live output
scancel <job_id>                                 # cancel if needed
```

---

## Quick Reference — SLURM Commands

| Command | What it does |
|---------|-------------|
| `sinfo -s` | List partitions and node availability |
| `squeue -u cs21resch15002` | See your running jobs |
| `sbatch <script.sh>` | Submit a background job |
| `scancel <job_id>` | Cancel a job |
| `sacct -j <job_id>` | Check completed job details |
| `sacctmgr list reservations` | List available reservations |

---

## Quick Reference — Conda Commands

| Command | What it does |
|---------|-------------|
| `conda activate retta` | Enter the ReTTA environment |
| `conda deactivate` | Exit the environment |
| `conda env list` | List all environments |
| `pip list` | See installed packages |

---

## Quick Reference — Your GPU Nodes

| Node | GPU | Best for |
|------|-----|---------|
| `dgx-a100-01` | NVIDIA A100 80GB | All experiments (fastest) |
| `dgx-a100-02` | NVIDIA A100 80GB | All experiments (fastest) |
| `dgx-v100-01` | NVIDIA V100 32GB | Medium experiments |
| `dgx-p100-01` | NVIDIA P100 16GB | Small experiments (CIFAR) |

---

## Expected Results (from paper — ImageNet-C Severity 5)

| Method | ResNet-50 GN | ViT-Base |
|--------|-------------|---------|
| Source (no adapt) | 30.6% | 47.7% |
| TENT | 46.4% | 58.1% |
| **ReTTA** | **50.2%** | **61.7%** |
