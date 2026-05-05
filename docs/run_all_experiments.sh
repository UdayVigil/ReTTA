#!/bin/bash
# Run all 4 methods x 3 datasets = 12 experiments
# Usage: bash run_all_experiments.sh
# Prerequisites:
#   - GPU node active (srun -p cse-gpu-all ...)
#   - conda activate retta
#   - All 3 checkpoints in $CKPT_DIR

CKPT_DIR=/u/student/2021/cs21resch15002/ReTTA/checkpoints
DATA_DIR=/u/student/2021/cs21resch15002/ReTTA/ReTTA_exe/datasets
EXE=/u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
LOG_DIR=/u/student/2021/cs21resch15002/ReTTA/logs

mkdir -p $LOG_DIR
cd $EXE

# ── Verify checkpoints ────────────────────────────────────────────────────────
for CKPT in resnet50_cifar10.pth resnet50_cifar100.pth resnet50_tinyimagenet.pth; do
  if [ ! -f "$CKPT_DIR/$CKPT" ]; then
    echo "ERROR: Missing checkpoint $CKPT_DIR/$CKPT"
    exit 1
  fi
done

# ── Verify datasets ────────────────────────────────────────────────────────────
for D in CIFAR-10-C CIFAR-100-C Tiny-ImageNet-C; do
  if [ ! -d "$DATA_DIR/$D" ]; then
    echo "ERROR: Missing dataset $DATA_DIR/$D"
    exit 1
  fi
done

echo "All checkpoints and datasets verified."
echo ""

# ── Run 12 experiments ────────────────────────────────────────────────────────
METHODS="retta"

for METHOD in $METHODS; do
  for DATASET in cifar10 cifar100 tinyimagenet; do

    if [ "$DATASET" == "cifar10" ]; then
      CLASSES=10; CKPT=$CKPT_DIR/resnet50_cifar10.pth
    elif [ "$DATASET" == "cifar100" ]; then
      CLASSES=100; CKPT=$CKPT_DIR/resnet50_cifar100.pth
    elif [ "$DATASET" == "tinyimagenet" ]; then
      CLASSES=200; CKPT=$CKPT_DIR/resnet50_tinyimagenet.pth
    fi

    LOG=$LOG_DIR/${METHOD}_${DATASET}.log
    echo "=============================="
    echo "Running: $METHOD on $DATASET"
    echo "Log: $LOG"
    echo "=============================="

    python main.py \
      --dataset $DATASET \
      --arch resnet50_bn \
      --method $METHOD \
      --ckpt $CKPT \
      --num_classes $CLASSES \
      --data_root $DATA_DIR \
      --severities 5 4 3 2 1 \
      --output_dir $EXE/outputs \
      2>&1 | tee $LOG

    echo "Done: $METHOD $DATASET"
    echo ""
  done
done

echo "All 12 experiments complete. Logs in $LOG_DIR"