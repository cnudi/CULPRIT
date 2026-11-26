#!/bin/bash
# frozen-calibration reruns through plant_buffer.py (MODE frozen) to record M on every plant window
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz; HR=./icsdataset/hai
while [ "$(grep -c DONE logs/v20/run_d.log)" -lt 3 ]; do sleep 20; done
for L in 10 30 60; do for DS in swat wadi hai; do
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    hai)  DATA="$HR";;
  esac
  python3 -I v20/plant_buffer.py $PWD $DS results/v20/${DS}_L${L}_frozen_M.json $L frozen 12 onset $DATA > logs/v20/${DS}_L${L}_frozen_M.log 2>&1 || echo "FAILED $DS $L"
done; done
echo DONE
