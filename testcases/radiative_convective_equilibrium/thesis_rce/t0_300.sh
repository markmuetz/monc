#!/bin/bash
# Host run (CPU node) of the RCEMIP 300 K analytic initial state, 16x16, 4 ranks, 10 steps, to read the reference
# pressure prefn, thref and the initial theta at the model levels (snapshot at step 0+).
# Environment: MONC_ENV (script setting SIF, NVP, MR, CS, MB: container, its prefix, run, case-tool and build dirs),
# MONC_SRC (this source tree), BIND (singularity -B dirs).
source ${MONC_ENV:?set MONC_ENV}
export MONC_SRC=${MONC_SRC:?set MONC_SRC}
R=$MR/thesis/t0_300; rm -rf $R
python3 $CS/mkcase.py $R rcemip ref x_size=16 y_size=16 rcemip_sst=300 surface_temperatures=300. socrates_couple_enabled=.false. \
  nn_timesteps=10 snapshot_interval=1. time_basis=.false. randomnoise_enabled=.false. > /dev/null
singularity exec -B ${BIND:-$PWD} $SIF bash -c "
  export OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$NVP/lib:\$LD_LIBRARY_PATH OMPI_MCA_plm=rsh UCX_WARN_UNUSED_ENV_VARS=n
  cd $R && timeout 300 mpirun -np 4 --bind-to none $MB/casim-r1cpu/monc --config=case.mcf" 2>&1 | tr -d "\000" | grep -a -v "^\s*$" > $R/out.log
tail -3 $R/out.log; ls $R/snap | head
