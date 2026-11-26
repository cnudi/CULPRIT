#!/bin/bash
# v22: sensitivity of the plant results to the ridge, the clipping point and the learned graph's parent cap
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz
mkdir -p results/v22/sens logs/v22
run() { # name, env assignments...
  NAME=$1; shift
  for DS in swat wadi; do for L in 10 30 60; do
    OUTF=results/v22/sens/${DS}_L${L}_${NAME}.json
    [ -s $OUTF ] && continue
    case $DS in
      swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
      wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    esac
    env "$@" python3 -I v20/plant_buffer.py $PWD $DS $OUTF $L frozen 12 onset $DATA > logs/v22/${DS}_L${L}_${NAME}.log 2>&1 || echo "FAILED $DS $L $NAME"
    echo "done $DS $L $NAME $(date +%T)"
  done; done
}
run base CULPRIT_RIDGE=1e-3 CULPRIT_CLIP=2.5
run ridge1e-4 CULPRIT_RIDGE=1e-4
run ridge1e-2 CULPRIT_RIDGE=1e-2
run clip2.0 CULPRIT_CLIP=2.0
run clip3.0 CULPRIT_CLIP=3.0
run kmax2 CULPRIT_GRAPH=learned CULPRIT_KMAX=2
run kmax8 CULPRIT_GRAPH=learned CULPRIT_KMAX=8
echo ALLDONE
