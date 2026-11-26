#!/bin/bash
# v18b: SWaT and WADI with per-unit p-values stored (frozen v9 settings: calibration "test", windows at onset), with and
# without the support rule
cd .
export CULPRIT_OFFICIAL=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CULPRIT_DUMP_UNITS=1
D=./itrust_data
for L in 10 30 60; do
  for ds in swat wadi; do
    for sup in ${SUPS:-on off}; do
      tag=$([ $sup = on ] && echo base || echo nosupport)
      CULPRIT_SUPPORT=$sup python3 -I v17/itrust_abl.py . $ds $D/${ds}_npz/${ds}_normal.npz \
        $D/${ds}_npz/${ds}_attack.npz results/v18b/itrust/${ds}_L${L}_${tag}.json $L test onset \
        > logs/v18b_${ds}_${tag}_L$L.log 2>&1 || echo "FAILED $ds $tag $L"
    done
  done
done
echo DONE
