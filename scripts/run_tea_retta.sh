#!/bin/bash
# Run ReTTA in TEA setup on all 3 datasets
# Usage: CUDA_VISIBLE_DEVICES=1 bash run_tea_retta.sh
# Prerequisites:
#   - GPU node active
#   - conda activate retta

TEA=/u/student/2021/cs21resch15002/ReTTA/tea
LOG=/u/student/2021/cs21resch15002/ReTTA/logs_retta

mkdir -p $LOG/cifar10 $LOG/cifar100 $LOG/tinyimagenet

cd $TEA

echo "=============================="
echo " ReTTA — CIFAR-10-C"
echo "=============================="
python main.py --cfg cfgs/cifar10/retta.yaml 2>&1 | tee $LOG/cifar10/run.log
echo "Done: CIFAR-10"

echo "=============================="
echo " ReTTA — CIFAR-100-C"
echo "=============================="
python main.py --cfg cfgs/cifar100/retta.yaml 2>&1 | tee $LOG/cifar100/run.log
echo "Done: CIFAR-100"

echo "=============================="
echo " ReTTA — TinyImageNet-C"
echo "=============================="
python main.py --cfg cfgs/tinyimagenet/retta.yaml 2>&1 | tee $LOG/tinyimagenet/run.log
echo "Done: TinyImageNet"

echo ""
echo "All 3 done. Logs saved in $LOG"
