#!/bin/bash
# frozen calibration with signal-level sets (SWaT, WADI: the attack tables name the attacked points)
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz
for L in 10 30 60; do for DS in swat wadi; do
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
  esac
  python3 -I v20/plant_buffer.py $PWD $DS results/v20/sig/${DS}_L${L}_frozen.json $L frozen 12 onset $DATA > logs/v20/sig_${DS}_L${L}.log 2>&1 || echo "FAILED $DS $L"
  python3 -I /tmp/cmp_frozen.py results/v20/sig/${DS}_L${L}_frozen.json results/${DS}/${DS}_L${L}_v9.json
done; done
echo DONE
