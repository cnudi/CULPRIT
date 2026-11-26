#!/bin/bash
# v21: plants with the documented graph plus parents learned from normal training data (after run_graph.sh)
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz; HR=./icsdataset/hai
until grep -q ALLDONE logs/v21/run_graph.log; do sleep 15; done
for DS in swat hai wadi; do for L in 10 30 60; do
  OUTF=results/v21/graph/${DS}_L${L}_union.json
  [ -s $OUTF ] && continue
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    hai)  DATA="$HR";;
  esac
  CULPRIT_GRAPH=union python3 -I v20/plant_buffer.py $PWD $DS $OUTF $L frozen 12 onset $DATA > logs/v21/${DS}_L${L}_union.log 2>&1 || echo "FAILED $DS $L union"
  echo "done $DS $L union $(date +%T)"
done; done
echo UNIONDONE
