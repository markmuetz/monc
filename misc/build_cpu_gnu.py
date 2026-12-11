#!/usr/bin/env python3
"""Dependency-ordered gfortran build of MONC (no CASIM/SOCRATES/PETSc/XIOS), out of tree.

The repository's plain `makefile` no longer builds from scratch (module compile order is wrong in core, io and
components), so this script scans `use`/`module` statements and compiles in dependency order. It selects the same
sources as fab/fab_monc.py (stubs for petsc, casim, casim_profile_dgs, socrates; the vendored CASIM source and the
GPU test drivers are left out), uses the *.static component
registration headers, and writes objects and .mod files to BUILD (default ./build).

Usage: build_cpu_gnu.py SRC BUILD [-j N] [--fflags "..."]   (needs mpif90, gcc, NETCDF_DIR in the environment)
With a conda compiler environment (CONDA_PREFIX set), its sysroot is added to the link path only to find the shared
libpthread and libdl.
"""
import argparse, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("build")
ap.add_argument("-j", type=int, default=8)
ap.add_argument("--fflags", default="-O3")
a = ap.parse_args()
src, build = Path(a.src).resolve(), Path(a.build).resolve()
build.mkdir(parents=True, exist_ok=True)
nc = os.environ["NETCDF_DIR"]

EXCL_NAMES = {"petsc_solver.F90", "casim.F90", "casim_profile_dgs.F90", "socrates_couple.F90", "xiosbridge.F90", "iodriver.F90"}
EXCL_DIRS = {"test", "test_gpu", "casim_src", "socrates_monc_interface", "casim_monc_diagnostics", "um_modules_core", "build"}
files = []
for top in ["model_core", "io", "components", "testcases"]:
    for p in sorted((src / top).rglob("*.F90")):
        rel = p.relative_to(src)
        if EXCL_DIRS & set(rel.parts) or p.name in EXCL_NAMES or p.name.startswith("test_"):
            continue
        files.append(p)
files += sorted((src / "components/fftsolver/src/fftpack").glob("*.f90"))  # fftnorth needs fftpack
# profile_diagnostics / conditional_diagnostics_whole use these modules from the (excluded) socrates/casim trees
files += [src / "components/socrates_couple/src/socrates_monc_interface/def_merge_atm.F90",
          src / "components/socrates_couple/src/socrates_monc_interface/def_mcc_profiles.F90",
          src / "components/casim/src/um_modules_core/missing_data_mod.F90"]
files.append(src / "monc_driver.F90")
# components/tests that are not part of the build
files = [p for p in files if "docs" not in p.parts]

INTRINSIC = {"netcdf", "mpi", "iso_c_binding", "iso_fortran_env", "ieee_arithmetic", "ieee_exceptions", "omp_lib",
             "ieee_features", "mpi_f08", "intrinsic"}
defs, uses = {}, {}
re_mod = re.compile(r"^\s*module\s+(\w+)\s*$", re.I)
re_use = re.compile(r"^\s*use(?:\s+|\s*,)(?:,\s*(?:non_)?intrinsic\s*)?(?:::)?\s*(\w+)", re.I)
for p in files:
    uses[p] = set()
    for line in p.read_text(errors="replace").splitlines():
        line = line.split("!")[0]
        m = re_mod.match(line)
        if m and m.group(1).lower() != "procedure":
            defs[m.group(1).lower()] = p
        m = re_use.match(line)
        if m:
            uses[p].add(m.group(1).lower())
deps = {p: {defs[u] for u in us if u in defs and defs[u] != p} for p, us in uses.items()}
missing = {u for us in uses.values() for u in us if u not in defs and u not in INTRINSIC}
if missing:
    print("WARNING modules with no source (assumed external):", sorted(missing))

objname = lambda p: build / (str(p.relative_to(src)).replace("/", "__")[:-4] + ".o")
fflags = a.fflags.split() + ["-cpp", "-frecursive", "-fallow-argument-mismatch", "-ffree-line-length-none",
          "-DU_ACTIVE", "-DV_ACTIVE", "-DW_ACTIVE", "-DENFORCE_THREAD_SAFETY", "-D__DARWIN", "-D_XOPEN_SOURCE=700",
          "-I", str(src / "components"), "-I", str(src / "testcases"), "-I", str(build), "-J", str(build),
          "-I", f"{nc}/include"]

def compile_f(p):
    r = subprocess.run(["mpif90"] + fflags + ["-c", str(p), "-o", str(objname(p))], capture_output=True, text=True)
    if r.returncode:
        print("FAILED", p, "\n", r.stderr[-3000:], flush=True); sys.exit(1)

# C sources (forthread)
cobjs = []
for c in sorted((src / "io/src/forthread").glob("*.c")):
    o = build / (c.stem + ".o"); cobjs.append(o)
    r = subprocess.run(["gcc", "-O2", "-D_XOPEN_SOURCE=700", "-D__DARWIN", "-include", "string.h",
                        "-Wno-implicit-function-declaration", "-Wno-int-conversion", "-Wno-incompatible-pointer-types",
                        "-c", str(c), "-o", str(o)], capture_output=True, text=True)
    if r.returncode: print(r.stderr); sys.exit(1)

done, pending = set(), set(files)
with ThreadPoolExecutor(a.j) as ex:
    while pending:
        ready = [p for p in pending if deps[p] <= done]
        if not ready:
            print("dependency cycle among", sorted(map(str, pending))[:10]); sys.exit(1)
        list(ex.map(compile_f, ready))
        done |= set(ready); pending -= set(ready)
        print(f"compiled {len(done)}/{len(files)}", flush=True)

objs = [str(objname(p)) for p in files] + [str(o) for o in cobjs]
# Shared libpthread and libdl named explicitly (diag_async's pthread_create, the memory probe's dlsym): with a conda
# compiler, -lpthread/-ldl otherwise resolve to the sysroot's static stubs and the link fails; -no-pie as with them.
sysroot = [f"-L{os.environ['CONDA_PREFIX']}/x86_64-conda-linux-gnu/sysroot/lib64"] if os.environ.get("CONDA_PREFIX") else []
link = ["mpif90", "-no-pie"] + sysroot + ["-o", str(build / "monc")] + objs + [f"-L{nc}/lib", "-lnetcdff", "-lnetcdf",
        "-lhdf5", "-lhdf5_hl", "-lz", "-lfftw3", "-l:libpthread.so.0", "-l:libdl.so.2", "-pthread"]
r = subprocess.run(link, capture_output=True, text=True)
print(r.stderr[-3000:]); sys.exit(r.returncode)
