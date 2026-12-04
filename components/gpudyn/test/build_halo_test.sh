#!/bin/bash
# Build the standalone halo test against a MONC GPU build dir (made with misc/gen_makefile_nv.py and the same flags).
# Environment: NVHPC_SIF (nvhpc container image), NVHPC_PREFIX (netCDF/HDF5 prefix), FFTW_DIR, BIND (singularity -B dirs).
# HT_OPT/HT_ACC override the optimisation and accelerator flags (HT_ACC="-cuda -gpu=cc80" for a host-only debug build
# against a host build dir; objects missing from a make -k build are skipped).
# Usage: build_halo_test.sh <srcdir> <monc builddir> <outdir>
S=$1; B=$2; O=$3
mkdir -p $O
FFL="${HT_OPT:--O2 -g} -Mpreprocess -Mrecursive -tp=zen2 -DU_ACTIVE -DV_ACTIVE -DW_ACTIVE -Mnofma -Kieee ${HT_ACC--acc=gpu -cuda -gpu=cc80,mem:managed,nofma,math_uniform} -I$B -module $O"
OBJS=$(sed -n "s/^OBJS = //p" $B/Makefile | tr " " "\n" | grep -v "^monc_driver.o$" | sed "s|^|$B/|" | while read f; do [ -e "$f" ] && echo "$f"; done | tr "\n" " ")
P=${NVHPC_PREFIX:?set NVHPC_PREFIX}
F=${FFTW_DIR:?set FFTW_DIR}
singularity exec -B ${BIND:-$PWD} ${NVHPC_SIF:?set NVHPC_SIF} bash -c "
mpif90 $FFL -c $S/components/gpudyn/test/halo_test.F90 -o $O/halo_test.o && \
mpif90 $FFL -o $O/halo_test $O/halo_test.o $OBJS -L$P/lib -L$F/lib -Wl,-rpath,$P/lib -Wl,-rpath,$F/lib -lnetcdff -lnetcdf -lhdf5 -lhdf5_hl -lz -lfftw3 -lpthread -cudalib=cufft -cuda"
