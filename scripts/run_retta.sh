#!/bin/bash
# Run ReTTA on CIFAR-10, CIFAR-100, TinyImageNet
# Logs saved to logs_retta/ with clean acc, sev-5, sev-1-5, acc and mCE
# Usage: CUDA_VISIBLE_DEVICES=1 bash run_retta.sh

EXE=/u/student/2021/cs21resch15002/ReTTA/ReTTA_exe
CKPT_DIR=/u/student/2021/cs21resch15002/ReTTA/checkpoints
DATA_DIR=/u/student/2021/cs21resch15002/ReTTA/ReTTA_exe/datasets
LOG_DIR=/u/student/2021/cs21resch15002/ReTTA/logs_retta

mkdir -p $LOG_DIR/cifar10 $LOG_DIR/cifar100 $LOG_DIR/tinyimagenet
cd $EXE

echo "=============================="
echo "ReTTA on CIFAR-10-C"
echo "=============================="
python main.py \
  --dataset cifar10 --arch resnet50_bn --method retta \
  --ckpt $CKPT_DIR/resnet50_cifar10.pth \
  --num_classes 10 --data_root $DATA_DIR \
  --severities 5 4 3 2 1 \
  --output_dir $LOG_DIR/cifar10 \
  2>&1 | tee $LOG_DIR/cifar10/run.log

echo "=============================="
echo "ReTTA on CIFAR-100-C"
echo "=============================="
python main.py \
  --dataset cifar100 --arch resnet50_bn --method retta \
  --ckpt $CKPT_DIR/resnet50_cifar100.pth \
  --num_classes 100 --data_root $DATA_DIR \
  --severities 5 4 3 2 1 \
  --output_dir $LOG_DIR/cifar100 \
  2>&1 | tee $LOG_DIR/cifar100/run.log

echo "=============================="
echo "ReTTA on TinyImageNet-C"
echo "=============================="
python main.py \
  --dataset tinyimagenet --arch resnet50_bn --method retta \
  --ckpt $CKPT_DIR/resnet50_tinyimagenet.pth \
  --num_classes 200 --data_root $DATA_DIR \
  --severities 5 4 3 2 1 \
  --output_dir $LOG_DIR/tinyimagenet \
  2>&1 | tee $LOG_DIR/tinyimagenet/run.log

echo ""
echo "All done! Logs in $LOG_DIR"
echo "Results JSON in each subfolder."
