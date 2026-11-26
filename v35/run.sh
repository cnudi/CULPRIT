#!/bin/bash
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
N=./itrust_data/wadi_npz/wadi_normal.npz; A=./itrust_data/wadi_npz/wadi_attack.npz; O=../results/v35
for L in 30 10 60; do
  CULPRIT_NO_T=0 python3 -I wadi_eval.py $N $A $O/wadi_L${L}_full.json $L test onset > $O/wadi_L${L}_full.log 2>&1 || echo FAILED full $L
  CULPRIT_NO_T=1 python3 -I wadi_eval.py $N $A $O/wadi_L${L}_noT.json $L test onset > $O/wadi_L${L}_noT.log 2>&1 || echo FAILED noT $L
done
echo DONE
