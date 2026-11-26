#!/bin/bash
# v31: support-box variants on SWaT and WADI (frozen calibration, onset windows). Usage: bash v31_run_box.sh
cd .; mkdir -p results/v31/box logs/v31
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz
for B in q0.001 q0.01 q0.05 m0.5 m1.0; do for DS in swat wadi; do for L in 10 30 60; do
  case $DS in swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";; wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";; esac
  O=results/v31/box/${DS}_L${L}_$B.json
  [ -s $O ] || CULPRIT_BOX=$B python3 -I v20/plant_buffer.py $PWD $DS $O $L frozen 12 onset $DATA > logs/v31/${DS}_L${L}_$B.log 2>&1 || echo FAILED $DS $L $B
done; done; done; echo done
