#!/bin/bash
# frozen calibration with the v20 miss diagnostics (CULPRIT_MISS=1) on every plant window
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CULPRIT_MISS=1
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz; HR=./icsdataset/hai
for L in 10 30 60; do for DS in swat wadi hai; do
  [ -f results/v20/miss/${DS}_L${L}.json ] && continue
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    hai)  DATA="$HR";;
  esac
  python3 -I v20/plant_buffer.py $PWD $DS results/v20/miss/${DS}_L${L}.json $L frozen 12 onset $DATA > logs/v20/miss_${DS}_L${L}.log 2>&1 || echo "FAILED $DS $L"
done; done
echo DONE
