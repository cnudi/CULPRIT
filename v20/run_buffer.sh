#!/bin/bash
# v20 deployment-time calibration runs. Usage: run_buffer.sh "B list" "ALARM list" "L list" "dataset list"
cd .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz; HR=./icsdataset/hai
for B in $1; do for AL in $2; do for L in $3; do for DS in $4; do
  TAG=${DS}_L${L}_b${B}_${AL}${CULPRIT_TAIL:+_$CULPRIT_TAIL}
  [ -f results/v20/$TAG.json ] && continue
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    hai)  DATA="$HR";;
  esac
  python3 -I v20/plant_buffer.py $PWD $DS results/v20/$TAG.json $L buffer $B $AL $DATA > logs/v20/$TAG.log 2>&1 || echo "FAILED $TAG"
done; done; done; done
echo "DONE $1 $2 $3 $4"
