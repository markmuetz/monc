# Building and running MONC (GPU port) on JASMIN

How this branch was built and run on JASMIN: a gfortran CPU build, and nvfortran builds (host and GPU) in the NVIDIA
HPC SDK container. Runs were done interactively on sci nodes, on LOTUS CPU nodes, and on ORCHID A100 GPUs. Every
command below was run as shown, or is copied from a script that was run. Only the paths have been replaced by
placeholders:

| placeholder | meaning |
|---|---|
| `<SCRATCH>` | your scratch area (bind-mounted into the container) |
| `<MONC_SRC>` | a checkout (or `git archive`) of this branch |
| `<BUILD_DIR>` | an empty build directory, one per build |
| `<RUN_DIR>` | a run directory (holds the `.mcf`, `global_config`, and links to `io` and `testcases`) |
| `<PIXI_DIR>` | directory holding the pixi manifest for the gfortran build |
| `<NVHPC_SIF>` | the NVIDIA HPC SDK Singularity image |
| `<NETCDF_PREFIX>` | netCDF/HDF5 built with the container's compilers |
| `<FFTW_PREFIX>` | FFTW built with the container's compilers |
| `<SCRIPTS>` | directory holding your helper scripts (`gpu_bind.sh`, run scripts) |

Neither build needs CASIM from outside the tree. The gfortran build uses the CASIM stub. The nvfortran build compiles
the vendored CASIM source (`components/casim/casim_src`) when `MONC_CASIM=1`.

## 1. gfortran CPU build

**Toolchain:** a pixi environment (conda-forge) with GNU Fortran 16.2.0, OpenMPI 5.0.11, FFTW 3.3, and MPI-parallel
HDF5 1.14.6 / netCDF-C 4.10.1 / netCDF-Fortran 4.6.4. The IO server writes with collective parallel netCDF, so the
non-MPI conda builds of netCDF do not work. The manifest `<PIXI_DIR>/pixi.toml` is:

```toml
[workspace]
name = "monc-cpu"
channels = ["conda-forge"]
platforms = ["linux-64"]
[dependencies]
gfortran = "*"
gcc = "*"
gxx = "*"
make = "*"
openmpi = "*"
fftw = "*"
netcdf-fortran = { version = "*", build = "*mpi_openmpi*" }
hdf5 = { version = "*", build = "*mpi_openmpi*" }
libnetcdf = { version = "*", build = "*mpi_openmpi*" }
zlib = "*"
```

The environment is used through a small `env.sh`, which is sourced before building or running:

```sh
# source this: MONC CPU build/run environment (pixi env under <PIXI_DIR>)
export PATH=$HOME/.pixi/bin:$PATH
E=<PIXI_DIR>/.pixi/envs/default
export PATH=$E/bin:$PATH
export CONDA_PREFIX=$E
export NETCDF_DIR=$E HDF5_DIR=$E FFTW_DIR=$E CASIM_DIR= PETSC_DIR=
export LD_LIBRARY_PATH=$E/lib:$LD_LIBRARY_PATH
export OMPI_MCA_plm_rsh_agent=
```

**Build.** The repository's plain `makefile` does not build from a clean tree because its module order is wrong.
`misc/build_cpu_gnu.py` scans the `use`/`module` statements and compiles in dependency order with `mpif90`. It
selects the same sources as `fab/fab_monc.py`: stubs for PETSc, CASIM and SOCRATES, without XIOS, the vendored CASIM
source, or the GPU test drivers. Each commit of this branch was built with this command, except the EPCC
procedure-pointer commit, which does not build with gfortran (the next commit fixes it):

```sh
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}; source <PIXI_DIR>/env.sh
python3 <MONC_SRC>/misc/build_cpu_gnu.py <MONC_SRC> <BUILD_DIR> -j 8 --fflags="-O3 -march=znver3"
# -> <BUILD_DIR>/monc
```

`-march=znver3` code runs on the LOTUS AMD EPYC nodes and on the sci nodes. To check the compiler: `gfortran
--version` shows the system GCC 11.5. The build does not use it, because it compiles and links with `mpif90` from
the pixi environment:

```text
which mpif90: <PIXI_DIR>/.pixi/envs/default/bin/mpif90
mpif90 --version: GNU Fortran (conda-forge gcc 16.2.0-7) 16.2.0
mpif90 --showme:command: x86_64-conda-linux-gnu-gfortran
```

The only objects that GCC 16.2.0 does not compile are the three C files of `io/src/forthread`. The script compiles
these with `gcc -O2`, which is the system gcc.

## 2. nvfortran builds in the NVIDIA HPC SDK container

### 2.1 The container

The NVIDIA HPC SDK 25.7 development image comes from NGC and was pulled with Singularity. Put the caches on scratch,
because the image is large:

```sh
export SINGULARITY_CACHEDIR=<SCRATCH>/cache/singularity APPTAINER_CACHEDIR=<SCRATCH>/cache/singularity SINGULARITY_TMPDIR=<SCRATCH>/cache/singularity/tmp
mkdir -p $SINGULARITY_TMPDIR
singularity pull --force nvhpc.sif docker://nvcr.io/nvidia/nvhpc:25.7-devel-cuda12.9-ubuntu22.04
```

The resulting `nvhpc.sif` is `<NVHPC_SIF>`. The image's MPI is HPC-X (Open MPI) with hcoll and UCC.

### 2.2 netCDF and FFTW for the container

zlib 1.3.1, HDF5 1.14.6 (C, HL), netCDF-C 4.9.2 and netCDF-Fortran 4.6.1 were built with the container's compilers
into `<NETCDF_PREFIX>`. They were built **without parallel I/O** (`nc-config --has-parallel4` gives `no`). These are
the steps of the build script, which runs inside `<NVHPC_SIF>` with the four source tarballs unpacked under `src/`:

```sh
P=<NETCDF_PREFIX>
export CC=nvc FC=nvfortran F77=nvfortran CXX=nvc++
export CFLAGS="-O2 -fPIC -tp=zen2" FCFLAGS="-O2 -fPIC -tp=zen2" FFLAGS="-O2 -fPIC -tp=zen2"
export CPPFLAGS="-I$P/include" LDFLAGS="-L$P/lib -Wl,-rpath,$P/lib"
(cd zlib-1.3.1 && ./configure --prefix=$P && make -j8 && make install)
(cd hdf5-1.14.6 && ./configure --prefix=$P --with-zlib=$P --disable-fortran --disable-cxx --enable-hl --disable-tests --disable-tools && make -j8 && make install)
(cd netcdf-c-4.9.2 && ./configure --prefix=$P --disable-dap --disable-byterange --disable-libxml2 --disable-nczarr --disable-testsets --enable-netcdf-4 && make -j8 && make install)
(cd netcdf-fortran-4.6.1 && ./configure --prefix=$P && make -j8 && make install)
```

FFTW 3.3.10 (double, with the Fortran include files) was built the same way into `<FFTW_PREFIX>`:

```sh
curl -sSLO https://www.fftw.org/fftw-3.3.10.tar.gz
tar xzf fftw-3.3.10.tar.gz; cd fftw-3.3.10
CC=nvc F77=nvfortran CFLAGS="-O2 -fPIC -tp=zen2" ./configure --prefix=<FFTW_PREFIX> --enable-shared
make -j8; make install
```

Because the container's netCDF is serial, MONC's checkpointer needs `checkpoint_sequential_write=.true.` (see
section 4).

### 2.3 Building MONC

`misc/gen_makefile_nv.py` writes a dependency-ordered `Makefile` into the build directory. `make` then runs inside
the container. The container needs no GPU to build, so builds run on a sci node:

```sh
MONC_CASIM=1 python3 <MONC_SRC>/misc/gen_makefile_nv.py <MONC_SRC> <BUILD_DIR>
singularity exec -B <SCRATCH> <NVHPC_SIF> env NETCDF_DIR=<NETCDF_PREFIX> FFTW_DIR=<FFTW_PREFIX> \
  make -C <BUILD_DIR> -j8 NVOPT="-O2 -g" FFLAGS_EXTRA="..." [LDFLAGS_EXTRA="..."]
```

Set `MONC_CASIM=1` to compile the vendored CASIM source, or `MONC_CASIM=0` (the default) to use the stub. The
generator always adds `-Mpreprocess -Mrecursive -tp=zen2 -DU_ACTIVE -DV_ACTIVE -DW_ACTIVE -DENFORCE_THREAD_SAFETY`.
If you change the flags, use a fresh build directory or run `make clean`.

These are the build variants that were used:

| build | `FFLAGS_EXTRA` | `LDFLAGS_EXTRA` |
|---|---|---|
| host, no FMA (CPU reference) | `-Mnofma -Kieee` | |
| GPU, no FMA (bit-comparison builds) | `-Mnofma -Kieee -acc=gpu -cuda -gpu=cc80,mem:managed,nofma,math_uniform -DMONC_GPU_FFT -DMONC_CUDA_MEMCPY` | `-cudalib=cufft -cuda` |
| GPU, FMA (production/timing) | `-acc=gpu -cuda -gpu=cc80,mem:managed -DMONC_GPU_FFT -DMONC_CUDA_MEMCPY` | `-cudalib=cufft -cuda` |
| host, OpenACC multicore (race check) | `-Mnofma -Kieee -acc=multicore` | |

Other notes on these builds:

- `cc80` targets the ORCHID A100s.
- The GPU builds were also given `-gpu=ptxinfo -Minfo=accel`, which report register and spill use per kernel and do
  not change the code.
- The mixed-precision build adds `-DMONC_MIXED` to the GPU flags.
- With `MONC_CASIM=1`, each commit of the branch from the CASIM GPU wrapper onwards was built in the host and GPU
  no-FMA variants. The final commit was also built with `-DMONC_MIXED`.

## 3. cpp options

The main ones are listed here. See `GPU_PORT.md` for what each one changes and for the full list. A `-D` that no
`#if` tests is silently ignored, so check the spelling.

| option | effect |
|---|---|
| `MONC_GPU_FFT` | cuFFT pressure solver on the GPU (needs `-cuda`, link `-cudalib=cufft`) |
| `MONC_CUDA_MEMCPY` | asynchronous device-to-host copies for `diag_async` (needs `-cuda` at link). Without it the copy falls back to an assignment, which page-faults the managed fields to the host |
| `MONC_MIXED` | mixed-precision build (single-precision FFT work arrays, among others) |
| `MONC_TVD_DOUBLE` | in a mixed build, keep the TVD fluxes in double precision |
| `CASIM_GPU_NO_COMPACT`, `CASIM_GPU_NO_DGPT` | restore the older CASIM GPU loop forms (compaction off; one thread per column for the diagnostics copy) |
| `CASIM_GPU_FUSED`, `CASIM_GPU_KI3RT` | alternative CASIM kernel variants (off by default) |
| `CASIM_GPU_COUNT`, `CASIM_GPU_DEBUG`, `CASIM_GPU_DGCK` | counters, debug prints, diagnostic checks (test builds) |
| `CASIM_GPU_FAULT_*`, `GPU_FAULT_HALO_KIND` | deliberate-fault builds, used only to prove that the checks catch errors |

## 4. Running

### Run settings that matter

- **Checkpoints from container builds:** the container's netCDF has no parallel I/O, and upstream's checkpointer
  creates the file with MPI-IO. Container builds therefore need these settings to write restarts:
  ```
  checkpointer_enabled=.true. checkpoint_sequential_write=.true. checkpoint_internal_write=always
  checkpoint_frequency=<steps> checkpoint_unique_per_dump=.true. checkpoint_file="checkpoint_files/dump.nc"
  ```
  Continue a run with `monc --checkpoint=<dump>`.
- **Diagnostics on the GPU path:** use `diag_writer` (direct netCDF from the MONC ranks) instead of the IO server:
  ```
  enable_io_server=.false. iobridge_enabled=.false.
  scalar_diagnostics_enabled=.true. profile_diagnostics_enabled=.true. subgrid_profile_diagnostics_enabled=.true.
  diag_writer_enabled=.true. diag_writer_file="diag/diag" diag_writer_interval=150 time_basis=.false.
  ```
  In the container builds, the IO server path aborts in `MPI_Probe`, upstream MONC included. In the gfortran build
  the IO server works (`enable_io_server=.true.`, `iobridge_enabled=.true.`). It needs at least 2 ranks: rank 0 and
  every (`moncs_per_io_server`+1)-th rank are IO servers. The CPU production runs also set
  `MONC_THREAD_MULTIPLE=true`, which selects `MPI_THREAD_MULTIPLE` (the default is `SERIALIZED`).
- **GPU path on:** these are the settings used for GPU runs:
  ```
  gpu_dyn_enabled=.true. gpu_components=all
  subgrid_group_type=interchange dynamics_group_type=interchange pressure-terms_group_type=interchange
  ```
  The CASIM GPU runs also set `NVCOMPILER_ACC_CUDA_HEAPSIZE=2GB` in the environment, for device automatic arrays.

### 4.1 Sci nodes (interactive, small tests)

**gfortran build, multi-rank** (the bit-comparison runs against upstream used this):

```sh
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}; source <PIXI_DIR>/env.sh
export UCX_TLS=sm,self OMPI_MCA_coll_hcoll_enable=0
cd <RUN_DIR> && timeout 1800 mpirun -np 3 --bind-to none --mca pml ob1 --mca btl self,vader <BUILD_DIR>/monc --config=bomex.mcf > out.log 2>&1
```

**Container host build (CPU, no GPU needed):**

```sh
singularity exec -B <SCRATCH> <NVHPC_SIF> bash -c "
for v in \$(env | grep -o '^SLURM[^=]*'); do unset \$v; done
export OMP_NUM_THREADS=1 NVCOMPILER_TERM=trace UCX_WARN_UNUSED_ENV_VARS=n OMPI_MCA_plm=rsh LD_LIBRARY_PATH=<NETCDF_PREFIX>/lib:\$LD_LIBRARY_PATH
cd <RUN_DIR> && timeout 600 mpirun -np 4 --bind-to none <BUILD_DIR>/monc --config=case.mcf" 2>&1 | tr -d "\000"
```

For multi-rank host runs on a sci node, also export `UCX_TLS=sm,self`. Without it, 4-rank runs die at MPI start
(UCX's InfiniBand transport against the node's 8 MB memlock limit). Slurm jobs do not need it, as long as they are
submitted with `--propagate=NONE` (section 5).

### 4.2 LOTUS CPU nodes

**gfortran build, one node.** This is the job script written and submitted by the CPU scaling runs (32 ranks here):

```sh
#!/bin/bash
#SBATCH -p standard
#SBATCH -A <ACCOUNT>
#SBATCH -q <QOS>
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=320G
#SBATCH -t 01:30:00
#SBATCH -o slurm-%j.out
source <PIXI_DIR>/env.sh
export MONC_THREAD_MULTIPLE=true
cd $SLURM_SUBMIT_DIR
hostname
time mpirun -np 32 --bind-to core --mca pml ob1 --mca btl self,vader ./monc --config=bomex.mcf
```

Ask only for the memory and time the run needs. The default memory of a job can be too small, and a too-small
request ends with `OUT_OF_MEMORY` after a few seconds.

**Container host build.** The host-pair and host-check jobs ran a script that calls `mpirun` inside the container,
as in 4.1:

```sh
#!/bin/bash
#SBATCH -p standard
#SBATCH -A <ACCOUNT>
#SBATCH -q <QOS>
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -o cmd_%x_%j.out
# runs one script on CPU builds: sbatch --propagate=NONE -n <ranks> --export=ALL,S=<script>,A="<args>" cmd.sbatch
echo "== $S $A"; bash <SCRIPTS>/$S $A; echo "EXIT $?"
```

`sbatch --export=ALL,A="a,b"` splits at commas, so do not pass comma-separated arguments that way.

### 4.3 ORCHID A100 GPUs

**Running MONC inside the container with the GPU(s).** This is the `monc_mpirun` function that every GPU run used:

```sh
# monc_mpirun <nranks> <exe> <rundir> [monc args]: run MONC inside the container with the GPU(s)
monc_mpirun() {
  local n=$1 exe=$2 wd=$3; shift 3
  singularity exec --nv -B <SCRATCH> <NVHPC_SIF> bash -c "
    for v in \$(env | grep -o '^SLURM[^=]*'); do unset \$v; done
    export LD_LIBRARY_PATH=<NETCDF_PREFIX>/lib:\$LD_LIBRARY_PATH OMPI_MCA_plm=rsh UCX_WARN_UNUSED_ENV_VARS=n NVCOMPILER_TERM=trace OMPI_MCA_coll_ucc_enable=0 OMPI_MCA_coll_hcoll_enable=0
    cd $wd && mpirun -np $n --bind-to none <SCRIPTS>/gpu_bind.sh $exe $*" 2>&1 | tr -d '\000'
}
# e.g.  monc_mpirun 1 <BUILD_DIR>/monc <RUN_DIR> --config=case.mcf > <RUN_DIR>/out.log
```

The function unsets the `SLURM_*` variables so that the container's Open MPI starts the ranks itself on the
allocated node. `OMPI_MCA_coll_ucc_enable=0` turns UCC off: under HPC-X it makes the device `alltoallv` of the FFT
transposes 25-28 times faster. `OMPI_MCA_coll_hcoll_enable=0` is explained in section 5.

**Per-rank GPU binding** (`gpu_bind.sh`). The rank must be bound before the process starts, because the OpenACC
runtime and every managed allocation select a device long before MONC's own device selection:

```sh
#!/bin/bash
# ACC_DEVICE_NUM = node-local rank mod number of GPUs. All GPUs stay visible (CUDA IPC for CUDA-aware MPI keeps working).
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  n=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
else
  n=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
[ "$n" -gt 0 ] && export ACC_DEVICE_NUM=$(( ${OMPI_COMM_WORLD_LOCAL_RANK:-0} % n ))
exec "$@"
```

**Slurm request, 1 GPU** (the header of the job that ran the GPU runs):

```sh
#!/bin/bash
#SBATCH --partition=orchid
#SBATCH --qos=<QOS>
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=gpu-%j.out
```

Submit it with `sbatch --propagate=NONE <job script>`. For 4 GPUs (whole node), the same script was submitted with
`--gres=gpu:4 --cpus-per-task=16 --time=03:00:00`. The whole-node job asked for
`--gres=gpu:4 --cpus-per-task=24 --mem=240G` on a 4-GPU node and
`--gres=gpu:8 --cpus-per-task=48 --mem=480G` on an 8-GPU node.

## 5. Gotchas

- **`sbatch --propagate=NONE`.** Slurm copies the submit host's resource limits into the job. A login or sci node
  with a hard memlock limit of 8192 kB passes that limit on, and UCX's InfiniBand memory registration then fails. CPU
  jobs abort at MPI start. GPU jobs loop on `ud_tx_skb` errors without making progress. Always submit with
  `sbatch --propagate=NONE ...`.
- **hcoll off for reproducible multi-rank runs: `OMPI_MCA_coll_hcoll_enable=0`.** With HPC-X's hcoll active (the
  container default on nodes with InfiniBand), repeated identical multi-rank runs occasionally take a different
  trajectory. In one batch, 2 of 14 replicates diverged at the same step, which traces to the `MPI_Allreduce` of the
  mean profiles. With hcoll off, 10 of 10 replicates were identical over 300 steps. Note that hcoll-on and hcoll-off
  results differ from each other, because the reduction order is different. Single-rank runs are unaffected.
- **`UCX_TLS=sm,self` for interactive multi-rank tests on sci nodes** (section 4.1). Slurm jobs do not need it if
  they were submitted with `--propagate=NONE`. Setting it there anyway makes collectives on many ranks slow.
- **ORCHID queue: prefer 1-GPU jobs.** A 1-GPU job usually starts within minutes, because single GPUs are often free
  on partly used nodes. A 4- or 8-GPU job waits for a whole free node, often for many hours (8-20 h was typical in
  December 2026). Keep multi-GPU jobs for multi-GPU runs and scaling. Ask only for the host memory and time the job
  needs, because a smaller request fits more nodes.
- **Known limit: gfortran 2-rank runs without the IO server hang** at the final checkpoint write in this pixi
  netCDF/MPI environment. Upstream MONC behaves the same. The 1-rank runs and the 3-rank runs with the IO server
  complete.
- **Container output:** pipe the output through `tr -d '\000'`, because the container's output contains NUL bytes.
- **Container builds and checkpoints:** set `checkpoint_sequential_write=.true.` (section 4) whenever the
  checkpointer writes. Otherwise netCDF fails with "Parallel operation on file opened for non-parallel access".
