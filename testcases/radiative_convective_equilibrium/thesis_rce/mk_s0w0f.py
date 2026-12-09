#!/usr/bin/env python3
"""mk_s0w0f.py <monc src> <init_profiles_300.txt> [S0W0|S0W5]: write
testcases/radiative_convective_equilibrium/RCE_<profile>F.mcf, the MONC version of the forcing experiment S0W0F (or
S0W5F) of a PhD thesis (Ch. 4, Sects. 4.2.1-4.2.3). Built on RCE295_pcool: the same
prescribed cooling and upper theta relaxation, on a 256 x 256 km domain at 300 K SST.

Settings and where they come from (thesis = Ch. 4 text; deviations are listed in the mcf header too):
- grid: 256 x 256 columns at 1 km (thesis), 99 levels to 40 km: the UM level set of RCEMIP_small_295 (thesis: 63.22 m
  at the surface, 99 theta levels to 40 km).
- SST 300 K (thesis). Initial state: MONC's RCEMIP analytic profile for 300 K (l_rcemip_initial, rcemip_sst=300),
  consistent with the SST. The thesis does not state its initial profile in Ch. 4 (unknown).
- cooling: dT/dt = -1.5 K/day for p >= 200 hPa, magnitude linear in p to 0 at 100 hPa, 0 above (thesis 4.2.3.1).
  Pressure of each level = MONC's reference pressure prefn of the 300 K initial state (init_profiles_300.txt, from a
  host run, t0_300.sh), fixed in time; converted to theta with prefrcp (convert_input_theta_from_temperature).
- upper relaxation: mean theta relaxed above 12.5 km (thesis) to the initial (RCEMIP 300 K) profile, not the thesis's
  LEM reference profile (not available); timescale 1 day (not stated in the thesis; as RCE295_pcool).
- wind: mean u and v relaxed to the reference profile with tau = 6 h (thesis 4.2.2): S0W0 u = v = 0 at all heights;
  S0W5 u = 5 m/s at all heights (no shear, 5 m/s surface wind; inferred from the text), v = 0. S4 profiles have gaps
  (thesis_wind_profiles.txt) and are refused here.
- damping: MONC's damping (u, v, w, theta, q relaxed to their horizontal means at rate dmptim*(exp((z-zdmp)/hdmp)-1))
  from 30 km, with hdmp = 100 km so the rate is near-linear in height, reaching 0.05 s-1 at 40 km. Thesis/UM: w-only
  damping (Klemp et al. 2008, Melvin et al. 2010) from 30 km, sin^2 profile, 0.05 s-1. Same layer and peak rate; the
  shape (near-linear vs sin^2) and the damped fields differ.
- 20 days (termination_time 1728000 s); checkpoint every 43200 steps (1 day at the 2 s maximum time step).
"""
import sys, re
import numpy as np

src, prof = sys.argv[1], sys.argv[2]
name = sys.argv[3] if len(sys.argv) > 3 else "S0W0"
uref = {"S0W0": 0.0, "S0W5": 5.0}
if name not in uref:
    sys.exit(f"{name}: only S0W0 and S0W5 are fully specified by the thesis text (S4: gaps, thesis_wind_profiles.txt)")
zn, p = np.loadtxt(prof, usecols=(0, 1), unpack=True)
zn, p = zn[1:], p[1:]   # row 0 is the level below the surface (zn < 0)
dT = np.where(p >= 20000.0, -1.5, np.where(p > 10000.0, -1.5 * (p - 10000.0) / 10000.0, 0.0))
zf = np.r_[0.0, zn, 40000.0]
fT = np.r_[dT[0], dT, dT[-1]]   # nodes span 0 m to the top (forcing bounds check)
base = open(f"{src}/testcases/radiative_convective_equilibrium/RCEMIP_small_295.mcf").read()
hdmp = 100000.0
dmptim = 0.05 / (np.exp(10000.0 / hdmp) - 1.0)
u0 = uref[name]
kv = {"x_size": "256", "y_size": "256", "surface_temperatures": "300.", "rcemip_sst": "300",
      "socrates_couple_enabled": ".false.", "forcing_enabled": ".true.",
      "l_constant_forcing_theta": ".true.", "l_constant_forcing_q": ".false.",
      "l_subs_pl_theta": ".false.", "l_subs_pl_q": ".false.",
      "constant_forcing_type_theta": "0", "l_constant_forcing_theta_height": ".true.",
      "convert_input_theta_from_temperature": ".true.", "units_theta_force": "K/day",
      "z_force_pl_theta": ", ".join(f"{z:.3f}" for z in zf), "f_force_pl_theta": ", ".join(f"{v:.6f}" for v in fT),
      "l_theta_relax_upper": ".true.", "theta_relax_upper_z": "12500.", "theta_relax_upper_timescale": "86400.",
      "l_constant_forcing_u": ".true.", "constant_forcing_type_u": "1", "forcing_timescale_u": "21600.",
      "relax_to_initial_u_profile": ".false.", "z_force_pl_u": "0., 40000.", "f_force_pl_u": f"{u0}, {u0}",
      "l_constant_forcing_v": ".true.", "constant_forcing_type_v": "1", "forcing_timescale_v": "21600.",
      "relax_to_initial_v_profile": ".false.", "z_force_pl_v": "0., 40000.", "f_force_pl_v": "0., 0.",
      "zdmp": "30000.0", "hdmp": f"{hdmp:.1f}", "dmptim": f"{dmptim:.6f}",
      "termination_time": "1728000.", "time_basis": ".false.",
      "checkpoint_frequency": "43200", "checkpoint_file": f"\"checkpoint_files/RCE_{name}F_dump.nc\"",
      "diagnostic_file": f"\"diagnostic_files/RCE_{name}F_diagnostic.nc\"",
      "walltime_limit": "none"}
if u0:   # start from the reference wind
    kv.update({"l_init_pl_u": ".true.", "z_init_pl_u": "0., 40000.", "f_init_pl_u": f"{u0}, {u0}"})
hdr = (f"# RCE_{name}F: MONC version of forcing experiment {name}F of a PhD thesis (Ch. 4), from\n"
       "# RCEMIP_small_295 via RCE295_pcool (generator mk_s0w0f.py). Same experiment in a different model, not a\n"
       "# reproduction: MONC is anelastic; the thesis used the compressible SISL UM 11.0, 30 s step, conservation schemes.\n"
       "# As the thesis: 256x256 columns at 1 km; 99 levels to 40 km (UM level set); SST 300 K; f = 0; z0 = z0th = 2e-4 m;\n"
       "#   dT/dt = -1.5 K/day for p >= 200 hPa, linear in p to 0 at 100 hPa (p = initial reference pressure, fixed);\n"
       "#   mean theta relaxed above 12.5 km; mean u, v relaxed to the reference profile with tau = 6 h; 20 days.\n"
       "# Deviations and unknowns:\n"
       "#   initial state: RCEMIP analytic 300 K profile (thesis: not stated in Ch. 4);\n"
       "#   upper relaxation target = that initial profile (thesis: an LEM RCE profile, unavailable); tau 1 day (thesis:\n"
       "#     not stated);\n"
       f"#   damping: MONC form, all fields to their means, 30-40 km, rate dmptim*(exp((z-30km)/{hdmp/1000:.0f}km)-1),\n"
       "#     0.05 s-1 at 40 km (thesis: UM w damping 30-40 km, sin^2 profile, 0.05 s-1);\n"
       "#   CASIM 22222 with fixed cloud number (iopt_act=0, aerosol_option=0, iopt_inuc=0) (thesis: CASIM \"standard\n"
       "#     configuration\", double-moment, five classes incl. graupel; aerosol and activation settings unknown);\n"
       "#   RCEMIP surface option kept: l_rcemip_lowerbc (1 m/s minimum wind in the surface fluxes; UM: unknown);\n"
       "#   Smagorinsky constants smag-subb = smag-subc = 1.43 from RCEMIP_small_295 (UM: unknown); dt <= 2 s (CFL).\n")
for k, v in kv.items():
    pat = re.compile(rf"^\s*{re.escape(k)}\s*=.*$", re.M)
    base = pat.sub(lambda m: f"{k}={v}", base, count=1) if pat.search(base) else base + f"\n{k}={v}"
out = f"{src}/testcases/radiative_convective_equilibrium/RCE_{name}F.mcf"
open(out, "w").write(hdr + base + "\n")
kap = 287.05 / 1005.0
print(out)
print(f"damping: dmptim={dmptim:.6f} hdmp={hdmp:.0f}; rate at zn 30.5/35.5/39.5 km:",
      " ".join(f"{dmptim * (np.exp((z - 30000) / hdmp) - 1):.4f}" for z in (30500, 35500, 39500)))
print(" k     zn[m]    p[hPa]   dT/dt[K/day]  dth/dt[K/day]")
for k in list(range(0, len(zn), 8)) + [57, 58, 59, 60, 64, 68, 70, 72, 74, len(zn) - 1]:
    print(f"{k + 2:3d} {zn[k]:9.1f} {p[k] / 100:9.2f} {dT[k]:12.3f} {dT[k] * (1e5 / p[k]) ** kap:12.3f}")
