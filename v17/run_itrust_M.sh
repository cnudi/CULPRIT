#!/bin/bash
# v17: SWaT and WADI with the M readout (frozen v9 settings: calibration "test", windows at onset)
cd .
export CULPRIT_OFFICIAL=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=./itrust_data
for L in 10 30 60; do
  python3 -I v17/itrust_M.py . swat $D/swat_npz/swat_normal.npz $D/swat_npz/swat_attack.npz results/v17/itrust/swat_L${L}_M.json $L test onset > logs/v17_swat_M_L$L.log 2>&1 || echo "FAILED swat $L"
  python3 -I v17/itrust_M.py . wadi $D/wadi_npz/wadi_normal.npz $D/wadi_npz/wadi_attack.npz results/v17/itrust/wadi_L${L}_M.json $L test onset > logs/v17_wadi_M_L$L.log 2>&1 || echo "FAILED wadi $L"
done
echo DONE
