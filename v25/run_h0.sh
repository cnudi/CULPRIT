#!/bin/bash
# v25: stage-1 statistics with H_j = 0 (the statistics of Theorem 2) on SWaT and WADI
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz
for DS in swat wadi; do for L in 10 30 60; do
  OUTF=results/v25/h0/${DS}_L${L}_h0.json
  [ -s $OUTF ] && continue
  case $DS in swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";; wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";; esac
  CULPRIT_H0=1 python3 -I v20/plant_buffer.py $PWD $DS $OUTF $L frozen 12 onset $DATA > logs/v25/${DS}_L${L}_h0.log 2>&1 || echo "FAILED $DS $L"
  echo "done $DS $L $(date +%T)"
done; done
echo ALLDONE
