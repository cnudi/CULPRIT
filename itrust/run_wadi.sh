#!/bin/bash
# WADI with HAI's frozen settings. Usage: run_wadi.sh NORMAL.npz ATTACK.npz OUTDIR TAG "L list" CAL ALARM
N=$1; A=$2; O=$3; TAG=$4; LS=$5; CAL=$6; AL=$7
cd "$(dirname "$0")"
export CULPRIT_OFFICIAL=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p ../logs
for L in $LS; do
  python3 -I wadi_eval.py "$N" "$A" "$O/wadi_L${L}_${TAG}.json" $L $CAL $AL > "../logs/wadi_L${L}_${TAG}.log" 2>&1 || echo "FAILED L=$L $TAG"
done
echo "DONE $TAG"
