#!/bin/bash
# v21: plants with a graph learned from normal training data only, and with no graph (own lags only)
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz; HR=./icsdataset/hai
for G in learned empty; do for DS in swat hai wadi; do for L in 10 30 60; do
  OUTF=results/v21/graph/${DS}_L${L}_${G}.json
  [ -s $OUTF ] && continue
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    hai)  DATA="$HR";;
  esac
  CULPRIT_GRAPH=$G python3 -I v20/plant_buffer.py $PWD $DS $OUTF $L frozen 12 onset $DATA > logs/v21/${DS}_L${L}_${G}.log 2>&1 || echo "FAILED $DS $L $G"
  echo "done $DS $L $G $(date +%T)"
done; done; done
echo ALLDONE
