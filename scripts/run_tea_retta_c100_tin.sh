#!/bin/bash
# Re-run ReTTA for CIFAR-100 (higher LR) and TinyImageNet (smaller batch)

TEA=/u/student/2021/cs21resch15002/ReTTA/tea
LOG=/u/student/2021/cs21resch15002/ReTTA/logs_retta

mkdir -p $LOG/cifar100 $LOG/tinyimagenet

cd $TEA

echo "=============================="
echo " ReTTA — CIFAR-100-C (LR=0.001)"
echo "=============================="
python main.py --cfg cfgs/cifar100/retta.yaml 2>&1 | tee $LOG/cifar100/run_v2.log
echo "Done: CIFAR-100"

echo "=============================="
echo " ReTTA — TinyImageNet-C (batch=16)"
echo "=============================="
python main.py --cfg cfgs/tinyimagenet/retta.yaml 2>&1 | tee $LOG/tinyimagenet/run_v2.log
echo "Done: TinyImageNet"

echo ""
echo "All done. Logs saved in $LOG"
