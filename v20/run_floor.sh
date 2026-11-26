#!/bin/bash
# rerun the registered 12 h onset runs with the rank-floor share logged; sets must equal results/v20/*_b12_onset.json
cd .
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
SN=./itrust_data/swat_npz; WN=./itrust_data/wadi_npz; HR=./icsdataset/hai
for L in 10 30 60; do for DS in swat wadi hai; do
  case $DS in
    swat) DATA="$SN/swat_normal.npz $SN/swat_attack.npz";;
    wadi) DATA="$WN/wadi_normal.npz $WN/wadi_attack.npz";;
    hai)  DATA="$HR";;
  esac
  python3 -I v20/plant_buffer.py $PWD $DS results/v20/floor/${DS}_L${L}_b12_onset.json $L buffer 12 onset $DATA > logs/v20/floor_${DS}_L${L}.log 2>&1 || echo "FAILED $DS $L"
done; done
echo DONE
