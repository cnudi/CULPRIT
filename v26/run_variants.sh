#!/bin/bash
# v26: stage-1 variants on SWaT and WADI: mean test on kept steps; gradient-boosted trees in place of least squares
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz
run() { NAME=$1; shift
  for DS in swat wadi; do for L in 30 10 60; do
    OUTF=results/v26/${DS}_L${L}_${NAME}.json
    [ -s $OUTF ] && continue
    case $DS in swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";; wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";; esac
    env "$@" python3 -I v20/plant_buffer.py $PWD $DS $OUTF $L frozen 12 onset $DATA > logs/v26/${DS}_L${L}_${NAME}.log 2>&1 || echo "FAILED $DS $L $NAME"
    echo "done $DS $L $NAME $(date +%T)"
  done; done; }
run meankept CULPRIT_MEAN=kept
run gbm CULPRIT_MODEL=gbm
echo ALLDONE
