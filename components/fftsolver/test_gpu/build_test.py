#!/usr/bin/env python3
"""Build the GPU FFT solver test driver: compile the module closure of the driver (model_core + fftsolver) in
dependency order with mpif90 (nvfortran in the NVHPC container), then link.

Usage: [FC_CMD="sx.sh mpif90"] build_test.py SRC BUILD [-j N] [--fflags "..."] [--accflags "..."] [--cpu-only]
  fftsolver.F90 and pencilfft.F90 get -DTEST_MODE (all module entities public).
  Files with OpenACC (fftsolver_gpu.F90, the driver) get --accflags; everything links with them.
"""
import argparse, os, re, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("build")
ap.add_argument("-j", type=int, default=8)
ap.add_argument("--fflags", default="-O2 -Mnofma -Kieee -tp=zen2")
ap.add_argument("--accflags", default="-acc -cuda -gpu=cc80,nofma -cudalib=cufft -Minfo=accel")
ap.add_argument("--cpu-only", action="store_true")
ap.add_argument("--gnu", action="store_true", help="gfortran flags (implies --cpu-only); set --fflags, e.g. -O3")
a = ap.parse_args()
if a.gnu:
    a.cpu_only = True
FC = shlex.split(os.environ.get("FC_CMD", "mpif90"))   # e.g. "sx.sh mpif90" to run inside the container
src, build = Path(a.src).resolve(), Path(a.build).resolve()
build.mkdir(parents=True, exist_ok=True)

fft = src / "components/fftsolver"
driver = fft / "test_gpu/fft_gpu_test.F90"
pool = sorted((src / "model_core").rglob("*.F90"))
pool = [p for p in pool if "test" not in p.parts and not p.name.startswith("test_")]
pool = [p for p in pool if p.name != "registry.F90"] + [fft / "test_gpu/registry_stub.F90"]
pool += sorted((fft / "src").glob("*.F90")) + sorted((fft / "src/fftpack").glob("*.f90"))
if a.cpu_only:
    pool = [p for p in pool if not p.name.startswith("fftsolver_gpu")]
pool.append(driver)

re_mod = re.compile(r"^\s*module\s+(\w+)\s*$", re.I)
re_use = re.compile(r"^\s*use(?:\s*,\s*(?:non_)?intrinsic\s*::|\s+|\s*::)\s*(\w+)", re.I)
defs, uses = {}, {}
for p in pool:
    uses[p] = set()
    for line in p.read_text(errors="replace").splitlines():
        line = line.split("!")[0]
        m = re_mod.match(line)
        if m and m.group(1).lower() != "procedure":
            defs[m.group(1).lower()] = p
        m = re.match(r"^\s*submodule\s*\((\w+)", line, re.I)
        if m:
            uses[p].add(m.group(1).lower())
        m = re_use.match(line)
        if m:
            uses[p].add(m.group(1).lower())
if a.cpu_only:
    uses[driver].discard("fftsolver_gpu_mod")
# fftsolver.F90 uses fftsolver_gpu_mod only under MONC_GPU_FFT
if a.cpu_only:
    uses[fft / "src/fftsolver.F90"].discard("fftsolver_gpu_mod")
deps = {p: {defs[u] for u in us if u in defs and defs[u] != p} for p, us in uses.items()}

# closure from the driver
need, stack = set(), [driver] + sorted((fft / "src/fftpack").glob("*.f90"))   # submodules: no use edge
while stack:
    p = stack.pop()
    if p in need:
        continue
    need.add(p); stack += list(deps[p])
print(f"{len(need)} files in the closure", flush=True)

ACC = {"fftsolver_gpu.F90", "fftsolver_gpu_transpose.F90", "fft_gpu_test.F90", "fftsolver.F90"}
base = a.fflags.split() + ["-DU_ACTIVE", "-DV_ACTIVE", "-DW_ACTIVE", "-I", str(build)]
base += (["-cpp", "-ffree-line-length-none", "-fallow-argument-mismatch", "-J", str(build)] if a.gnu
         else ["-module", str(build)])
objname = lambda p: build / (str(p.relative_to(src)).replace("/", "__").rsplit(".", 1)[0] + ".o")

def compile_f(p):
    fl = list(base)
    if p.name in ("fftsolver.F90", "pencilfft.F90"):
        fl.append("-DTEST_MODE")
    if p.name in ACC and not a.cpu_only:
        fl += a.accflags.split()
        if p.name == "fftsolver.F90":
            fl.append("-DMONC_GPU_FFT")
    r = subprocess.run(FC + fl + ["-c", str(p), "-o", str(objname(p))], capture_output=True, text=True)
    if r.returncode:
        print("FAILED", p, "\n", r.stdout[-3000:], r.stderr[-5000:], flush=True); sys.exit(1)
    if "-Minfo=accel" in fl and (r.stdout or r.stderr):
        (build / (p.name + ".minfo")).write_text(r.stdout + r.stderr)

done, pending = set(), set(need)
with ThreadPoolExecutor(a.j) as ex:
    while pending:
        ready = [p for p in pending if deps[p] & need <= done]
        if not ready:
            print("dependency cycle among", sorted(map(str, pending))[:10]); sys.exit(1)
        list(ex.map(compile_f, ready))
        done |= set(ready); pending -= set(ready)
print(f"compiled {len(done)}", flush=True)

exe = build / ("fft_cpu_test" if a.cpu_only else "fft_gpu_test")
link = FC + a.fflags.split() + ([] if a.cpu_only else a.accflags.split()) + ["-o", str(exe)] + \
       [str(objname(p)) for p in need]
r = subprocess.run(link, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
sys.exit(r.returncode)
