#!/usr/bin/env python3
"""
Synthetic H-alpha and H-beta wings WITHOUT any metal or molecular lines: the only line list is Hlinedata, so what is
plotted is the bare hydrogen profile (plus the continuous opacity of the model atmosphere). Same as balmer_wings.py
otherwise; compare the two to see how much the blends of the line lists change the outline of the wings. The observed
spectrum still has all its metal lines, so they show up as absorption below the synthetic profile and in the
residuals; the quasi-continuum between them is what should follow the synthetic wing.

Run it as a plain script: edit the settings below, then `python balmer_wings_hlines_only.py`.

Takes a find_stellar_parameters run (default: the newest one of the star), synthesises the two lines for its
atmosphere and parameters (same line lists, abundances and broadening as its Fe fits) and for the same star with
Teff +/- DTEFF (SHOW_DTEFF) and for CUSTOM parameters (e.g. from a paper), and plots them over the normalised spectrum together with the residuals (observed - synthetic).
Nothing is fitted or masked. Output: runs/<star>/balmer_wings_hlines_only/<time>_<run>/H-alpha.png and H-beta.png

H is in NLTE (H_NLTE): for every atmosphere the departure coefficients of the H grid (data/original/NLTE/dc/H, model atom
atom.h20, A(H) = 12) are interpolated with interp_nlte_4.py at its Teff, logg and [Fe/H] and put on its tau scale
(atm/<model>/). There are no other lines, so H is the only NLTE element.
"""

from __future__ import annotations

import dataclasses
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))     # find fe_line_fit.py next to this script
from fe_line_fit import (C_KMS, CONFIG_DIR, RUNS_DIR, SOLAR_FE, TS_DATA, AtmosphereSpec, LineSynth, NLTESpecies,
                         _load_yaml, load_spectrum, load_star_config, parse_atm_name, trim_linelists)
from element_line_fit import make_atmosphere as interpolate_element

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

SELECTED_STAR = "HE22081239"
RUN = None                    # run directory (or name) in runs/<star>/fe_abundance/; None: the newest one
SHOW_DTEFF = True            # False: leave out the Teff - DTEFF and Teff + DTEFF syntheses
DTEFF = 100                   # the two extra syntheses are Teff - DTEFF and Teff + DTEFF [K]
H_NLTE = True                 # True: H in NLTE (H grid, A(H) = 12); False: H in LTE

# One more synthesis with any parameters, e.g. the ones of a paper: a dict, or None to leave it out.
# teff, logg, feh are required; vmic is optional (default: the Fe run's), so is mass (default: the Fe run's; 0.0 =
# plane-parallel, the spherical MARCS grid stops at logg 3.5). The atmosphere is interpolated like the others. The
# abundances are those of the Fe run shifted by feh - [Fe/H] of the run (the same [X/Fe]), A(Fe) = 7.45 + feh.

SHOW_CUSTOM = True
# CUSTOM = dict(label="Riano", teff=4667, logg=1.28, feh=-2.97, vmic=1.4) if SHOW_CUSTOM else None # HD115444
# CUSTOM = dict(label="Riano", teff=5539, logg=2.44, feh=-1.95, vmic=1.2) if SHOW_CUSTOM else None # HD196944
# CUSTOM = dict(label="Riano", teff=6565, logg=4.11, feh=-0.21, vmic=1.6) if SHOW_CUSTOM else None # HD2454
# CUSTOM = dict(label="Riano", teff=4859, logg=1.51, feh=-2.05, vmic=0.98) if SHOW_CUSTOM else None # TIC396792499
CUSTOM = dict(label="Riano", teff=5200, logg=2.14, feh=-2.40, vmic=0.85) if SHOW_CUSTOM else None # HE22081239

LINES = {"H-alpha": 6562.80, "H-beta": 4861.30}    # centres [A]
HALF_WIDTH = 10.0             # plotted and synthesised range around each line: centre +/- this [A]
YLIM = (0.60, 1.03)           # flux range of the spectrum panels (the core is cut off to show the wings)
RESID_YLIM = 0.04             # residual panels: +/- this

_FSP = Path(__file__).with_name("find_stellar_parameters")
HLINEDATA = "Hlinedata"       # the only line list: the entry of this name in the master line lists of line_lists.yaml
A_H = 12.0                    # abundance of the H departure coefficients (the only one of the grid)


def h_departure_coefficients(atm: AtmosphereSpec, mass: float, outdir: Path, fsp) -> Path:
    """H departure coefficients for the atmosphere `atm`: interpolated with interp_nlte_4.py in outdir/H_interp/ at its
    Teff, logg and [Fe/H] (that of its structure, from the file name), then written to outdir with the log tau500 column
    of `atm`, which bsyn requires (the DCs are per depth point, on the log tauRoss grid shared by all MARCS models)."""
    z = parse_atm_name(atm.atm.name)["feoh"]
    h_atm, _ = interpolate_element(atm.teff, atm.logg, z, "H", A_H, mass, atm.vmic, outdir / "H_interp")
    dc = outdir / f"{atm.atm.stem}_H_{A_H:.2f}_dc.dat"
    nd = fsp._swap_dc_tau(h_atm.dc, atm.atm, dc, h_atm.atm)
    dt = np.abs(np.loadtxt(h_atm.atm, skiprows=1, max_rows=nd, usecols=1)
                - np.loadtxt(atm.atm, skiprows=1, max_rows=nd, usecols=1)).max()
    print(f"  {outdir.name:8s} Teff={atm.teff:.0f} logg={atm.logg:.2f} [Fe/H]={z:+.2f} mass={mass:.1f}   "
          f"atmosphere of the H interpolation vs the model's: max |dT| = {dt:.0f} K")
    return dc


def synth_one(job: dict):
    """Worker: one line, one atmosphere -> (wavelength, flux) after the instrumental and extra broadening."""
    cfg, atm, lo, hi = job["cfg"], job["atm"], job["lo"], job["hi"]
    workdir = Path(tempfile.mkdtemp(prefix="bw_"))
    try:
        cfg = dataclasses.replace(cfg, linelists=trim_linelists(cfg.linelists, lo - 10, hi + 10, workdir))
        synth = LineSynth(cfg, atm, lo, hi, workdir, workdir / "log.txt", nlte_species=job["nlte_species"])
        return synth.broadened(job["abu"], job["nlte"], job["broad"], job["profile"])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    # --- the Fe run ---
    base = RUNS_DIR / SELECTED_STAR / "fe_abundance"
    if RUN:
        run_dir = Path(RUN) if Path(RUN).is_absolute() or Path(RUN).exists() else base / RUN
    else:
        run_dir = sorted(base.glob("*/summary.yaml"), key=lambda f: f.stat().st_mtime)[-1].parent
    summary = yaml.safe_load((run_dir / "summary.yaml").read_text())
    teff, logg, vmic, feh = summary["teff"], summary["logg"], summary["vmic"], summary["feh_atmosphere"]
    mass = float(summary.get("mass", 1.0))
    fs = summary["fit_settings"]

    cfg = load_star_config(SELECTED_STAR)
    cfg.reference_abundances, cfg.reference_notes, cfg.reference_scaling = {}, {}, "absolute"
    cfg.abundance_overrides = dict(summary["individual_abundances"])         # the abundances of the Fe run
    cfg.c12_c13 = summary.get("c12_c13")                                     # and its 12C/13C (older runs: solar)
    cfg.linelists = [p for p in cfg.linelists if Path(p).name == HLINEDATA] or [TS_DATA / HLINEDATA]
    print(f"line lists: {[str(p) for p in cfg.linelists]}")
    nlte = "T" if H_NLTE else "F"                                            # no other lines: H is the only NLTE element

    # RV: median shift of the Fe lines used in the run (observed wavelengths / (1 + dv/c), as in the line fits)
    import csv
    with (run_dir / "lines.csv").open() as f:
        dvs = [float(r["dv_kms"]) for r in csv.DictReader(f) if r["selection"] == "used"]
    rv = float(np.median(dvs)) if dvs else 0.0
    print(f"{SELECTED_STAR}: {run_dir.name}  (RV shift {rv:+.2f} km/s)")

    outdir = RUNS_DIR / SELECTED_STAR / "balmer_wings_hlines_only" / f"{time.strftime('%Y%m%d_%H%M%S')}_{run_dir.name}"
    outdir.mkdir(parents=True)
    shutil.copy2(Path(__file__), outdir / Path(__file__).name)

    # --- atmospheres: the run's, Teff -/+ DTEFF, and CUSTOM ---
    loader = SourceFileLoader("find_stellar_parameters", str(_FSP))
    fsp = module_from_spec(spec_from_loader("find_stellar_parameters", loader))
    loader.exec_module(fsp)                                    # for make_atmosphere (the interpolator)
    # every model: key, legend label, colour, line width, linestyle, atmosphere, config (abundances), A(Fe),
    # MARCS mass, directory in atm/ (H departure coefficients)
    run_abu = float(summary["results"]["A1"])
    models = [dict(key=0, label=f"Teff = {teff:.0f} K (Fe run)", colour="black", lw=1.3, ls="-", cfg=cfg, abu=run_abu,
                   atm=AtmosphereSpec(atm=run_dir / "atm" / summary["atmosphere"],
                                      dc=run_dir / "atm" / summary["departure_coefficients"], feoh=feh,
                                      alpha_fe=parse_atm_name(summary["atmosphere"])["alpha_fe"], vmic=vmic,
                                      teff=teff, logg=logg), mass=mass, dir="run")]
    if SHOW_DTEFF:
        for d, colour in ((-DTEFF, "#2a78d6"), (+DTEFF, "#e34948")):
            atm = fsp.make_atmosphere(teff + d, logg, feh, round(SOLAR_FE + feh, 2), mass, cfg.element, vmic,
                                      outdir / "atm" / f"T{teff + d:.0f}")
            models.append(dict(key=d, label=f"Teff {'+' if d > 0 else '−'} {abs(d)} K", colour=colour, lw=1.2,
                               ls="-", cfg=cfg, abu=run_abu, atm=atm, mass=mass, dir=f"T{teff + d:.0f}"))
    if CUSTOM:
        t, g, z = CUSTOM["teff"], CUSTOM["logg"], CUSTOM["feh"]
        v, m = CUSTOM.get("vmic", vmic), CUSTOM.get("mass", mass)
        atm = fsp.make_atmosphere(t, g, z, round(SOLAR_FE + z, 2), m, cfg.element, v, outdir / "atm" / "custom")
        ccfg = dataclasses.replace(cfg, abundance_overrides={el: a + (z - feh) for el, a in
                                                             summary["individual_abundances"].items()})
        models.append(dict(key="custom", colour="#1baf7a", lw=1.5, ls="--", cfg=ccfg, abu=SOLAR_FE + z, atm=atm,
                           mass=m, dir="custom",
                           label=f"{CUSTOM.get('label', 'custom')}: Teff={t:.0f} logg={g:.2f} [Fe/H]={z:+.2f} "
                                 f"vmic={v:.2f}"))

    # --- NLTE: H alone in nlte_infofile.dat ---
    for m in models:
        m["nlte_species"] = None                       # H_NLTE False: all LTE (nlte = "F", the file is not read)
    if H_NLTE:
        h = _load_yaml(CONFIG_DIR / "nlte.yaml")["element"]["H"]
        print(f"H departure coefficients (interp_nlte_4.py, A(H) = {A_H:.2f}):")
        for m in models:
            dc = h_departure_coefficients(m["atm"], m["mass"], outdir / "atm" / m["dir"], fsp)
            m["nlte_species"] = [NLTESpecies(1, "H", Path(h["model_atom_path"]) / h["model_atom"], dc)]
    nlte_label = f"H {'NLTE' if H_NLTE else 'LTE'}"
    print(f"bsyn: {nlte_label}")

    # --- syntheses ---
    jobs = [dict(cfg=m["cfg"], atm=m["atm"], lo=c - HALF_WIDTH - 5, hi=c + HALF_WIDTH + 5, abu=m["abu"],
                 nlte=nlte, nlte_species=m["nlte_species"], broad=float(fs["broadening"]), profile=fs["broad_profile"],
                 key=(name, m["key"]))
            for name, c in LINES.items() for m in models]
    with ProcessPoolExecutor(max_workers=min(len(jobs), 12)) as ex:
        synth = dict(zip([j["key"] for j in jobs], ex.map(synth_one, jobs)))

    # --- plot ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs_wl, obs_fl = load_spectrum(cfg.spectrum_file, 0.0)
    obs_wl = obs_wl / (1.0 + rv / C_KMS)

    for name, c in LINES.items():
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(20, 9), sharex=True,
                                      gridspec_kw=dict(height_ratios=[3, 1.3], hspace=0.05))
        sel = np.abs(obs_wl - c) <= HALF_WIDTH
        ax.plot(obs_wl[sel] - c, obs_fl[sel], "-", ms=2, color="grey", label="observed")
        rax.axhline(0, color="0.3", lw=0.8)
        for m in models:
            wl, fl = synth[(name, m["key"])]
            ax.plot(wl - c, fl, color=m["colour"], lw=m["lw"], ls=m["ls"], label=m["label"], alpha=1.0 if m["key"] == 0 else 0.7)
            rax.plot(obs_wl[sel] - c, obs_fl[sel] - np.interp(obs_wl[sel], wl, fl), color=m["colour"], ls=m["ls"],
                     lw=0.9 if m["key"] == 0 else 0.7, alpha=1.0 if m["key"] == 0 else 0.6)
        ax.set_title(f"{SELECTED_STAR}  {name}  ({c:.1f} Å)  [Hlinedata only, {nlte_label}]     Fe run: Teff={teff:.0f} "
                     f"logg={logg:.2f} vmic={vmic:.2f} [Fe/H]={feh:+.2f}", loc="left")
        ax.set_ylim(*YLIM)
        ax.set_xlim(-HALF_WIDTH, HALF_WIDTH)
        ax.set_ylabel("normalised flux")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
        rax.set_ylim(-RESID_YLIM, RESID_YLIM)
        rax.set_xlabel("λ − λ$_0$ [Å]")
        rax.set_ylabel("observed − synthetic")
        rax.grid(alpha=0.3)
        fig.savefig(outdir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Plot: {outdir / (name + '.png')}")


if __name__ == "__main__":
    main()
