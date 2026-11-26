#!/bin/bash
# v24: scope of the support rule on SWaT and WADI (parents = frozen; anc2, anc, all)
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz
for S in anc all anc2; do for DS in swat wadi; do for L in 30 10 60; do
  OUTF=results/v24/support/${DS}_L${L}_${S}.json
  [ -s $OUTF ] && continue
  case $DS in swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";; wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";; esac
  CULPRIT_SUPPORT=$S python3 -I v20/plant_buffer.py $PWD $DS $OUTF $L frozen 12 onset $DATA > logs/v24/${DS}_L${L}_${S}.log 2>&1 || echo "FAILED $DS $L $S"
  echo "done $DS $L $S $(date +%T)"
done; done; done
echo ALLDONE
