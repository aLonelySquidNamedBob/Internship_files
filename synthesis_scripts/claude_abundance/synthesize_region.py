#!/usr/bin/env python3
"""
Synthesis of a free wavelength range with chosen inputs, drawn over the observed spectrum, and optionally a chi^2 fit of
it (MODE = "fit"). Meant for molecular bands (CH G band, C2 Swan, CN) and A(C), 12C/13C, but works for any element and range.

Run it as a plain script: pick REGION (or add one to REGIONS) and edit the other settings below, then
`python synthesize_region.py`.

The stellar parameters and broadening come from `synthesis:` of the star in config/stars.yaml (teff, logg, feoh, vmic,
vmac, vmac_profile), as in find_element_abundance.py; a setting here overrides them. The other elements come from
config/reference_abundance.yaml and ABUNDANCE_OVERRIDES, Fe follows FEH (A(Fe) = 7.45 + FEH). Only ELEMENT is set
explicitly (A_X or X_FE). Everything is LTE unless NLTE = "T" and ELEMENT has a departure-coefficient grid (there is none
for C, N, O: molecular bands are LTE anyway).

Drawn (each one bsyn run, in parallel):
    nominal          A(ELEMENT), 12C/13C = C12_C13
    band             A(ELEMENT) -/+ BAND_OFFSET, shaded               (BAND_OFFSET = None or 0: off)
    without          ELEMENT removed (A = -20): where it absorbs      (SHOW_WITHOUT)
    extra ratios     the nominal A at other 12C/13C                   (EXTRA_RATIOS)
    extra abundances the nominal model at other A(ELEMENT)            (EXTRA_ABUNDANCES)
babsma runs at the nominal A(ELEMENT) for all of them (continuous opacity and equation of state). The residual panel shows
observed - model; chi^2_red and rms of each model over the chi^2 pixels (RANGE, or INCLUDE, minus EXCLUDE) are printed and
written to summary.yaml, to compare models by number, not only by eye. chi^2 uses sigma = 1/SNR of stars.yaml.

MODE = "fit": the same pixels are fitted with LineFitter of fe_line_fit.py (the fit of the Fe lines, over the whole range
here). FIT chooses what is free:
    abundance   A(ELEMENT): 1-D search from the nominal value, parabola at the minimum; sigma from its curvature, scaled by
                sqrt(chi2_red) when chi2_red > 1. Over a band chi2_red is dominated by line-list errors, so sigma is a fit
                error only: rerun at Teff, logg, O +/- their errors and over sub-ranges for the real uncertainty
    c12_c13     12C/13C: one full fit per value of RATIO_GRID (in parallel), a parabola in chi^2 against log10(12C/13C)
                through the best grid point and its neighbours, then a final fit at the best ratio. chi^2 is not a
                parabola in log(ratio) over a coarse grid: for the final value rerun with a finer RATIO_GRID around it
                (in a mock test, 3..60 gave 9.0 +/- 0.35 for a true 8)
    f_odd       the Ba isotope mixture, f_odd = N(135Ba + 137Ba) / N(Ba) (ELEMENT = "Ba"): one fit per value of F_ODD_GRID
                (ba_mix: Turbospectrum's ratios within the odd and within the even isotopes), a parabola in chi^2 against
                f_odd, then a final fit at the best value, as for c12_c13 (one of the two at a time). With abundance=False
                every point is at the fixed A_X: the classical test is A(Ba) from the subordinate lines (5853, 6141, 6496,
                hardly sensitive to f_odd), then f_odd from 4554 / 4934 at that A. Its error is then conditional on A(Ba):
                rerun at A_X +/- its error. The hfs of the odd isotopes widens the line, so keep broadening fixed (VMAC
                from the Fe lines), and preferably rv too (RV_SHIFT), or a free parameter absorbs part of the signal
    rv          an RV shift within +/- RV_MAX km/s on top of RV_SHIFT
    broadening  the extra broadening within 0..BROAD_MAX (else VMAC). Better fixed from the Fe lines
    continuum   continuum scale (CONT_ORDER 0) or scale + slope (1) with a Gaussian prior CONT_PRIOR around CONT_SCALE...
                In a CEMP G band there is hardly any continuum and a free continuum trades against A(C): keep it fixed
                unless the normalisation is clearly off
The drawn models are then the best fit (as "nominal"), its -/+ BAND_OFFSET band, without ELEMENT and EXTRA_ABUNDANCES, all
with the fitted RV, broadening and continuum (EXTRA_RATIOS are synth mode only), plus the fits at the grid values of
SHOW_GRID_FITS (c12_c13 or f_odd free), each with its own A but the RV, broadening and continuum of the best fit (so the
profiles are directly comparable; one extra bsyn run each), dashed, coloured along the grid, with residuals and chi^2_red
in the models table and summary.yaml (the legend also gives chi^2_red of each grid point's own fit, as in chi2_*.csv). babsma stays at the starting A(ELEMENT):
when the fit ends more than BABSMA_WARN dex away the script says so; rerun with A_X = the result.

Output: runs/<star>/synthesis/<ELEMENT>/<REGION>/<time>_<lo>-<hi>[_fit][_<LABEL>]/   (REGION: a key of REGIONS, which sets
ELEMENT, the range and the chi^2 pixels together; runs/<star>/synthesis/<ELEMENT>/INDEX.csv lists every run of the element,
rewritten after each run and by organise_synthesis.py)
    region.png      observed, models, band, residuals (the range split into rows of PANEL_WIDTH)
    synth.csv       observed and every model on the observed pixels (after RV shift, broadening, CONT_SCALE)
    summary.yaml    inputs, abundances given to Turbospectrum, chi^2_red / rms per model, fit results
    chi2_curve.csv  fit mode: chi^2, RV, broadening, continuum at every trial A(ELEMENT) of the final fit
    chi2_ratio.csv, chi2_ratio.png   fit mode with c12_c13 free: the fit at each RATIO_GRID value
    chi2_fodd.csv, chi2_fodd.png     fit mode with f_odd free: the fit at each F_ODD_GRID value
    atm/           the interpolated atmosphere; copies of the scripts used
"""

from __future__ import annotations

import dataclasses
import math
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))     # find fe_line_fit.py next to this script
from fe_line_fit import (C_KMS, CONFIG_DIR, FALTBON_PROFILE, RUNS_DIR, SCRATCH_DIR, Data, FitSettings, LineFitter,
                         LineSynth, plot_cont_pixels, individual_abundances, load_spectrum, parse_atm_name, resolve_path, trim_linelists,
                         write_csv)
from element_line_fit import (SOLAR_TS, ba_mix, default_isotope_fractions, eu_mix, isotope_fractions, load_element_config,
                              make_atmosphere, start_abundance)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

SELECTED_STAR = "HD196944"

# The features: name -> element (set by A_X / X_FE, removed in the "without" model), range (synthesised and plotted, [A],
# rest frame of the star) and optionally include / exclude: [(lo, hi), ...] of chi^2 pixels (include None: all of the range;
# exclude: left out of chi^2 / rms and of the fit, shaded; the plot always shows the whole range). The name is the output
# folder, runs/<star>/synthesis/<element>/<name>/, and organise_synthesis.py sorts old runs by these ranges: a new feature
# goes here, and renaming one leaves its old runs where they are.
REGIONS = {
    "CH_4233": dict(element="C", range=(4228.0, 4238.0)),
    "CH_4300": dict(element="C", range=(4295.0, 4330.0)),             # G band
    "CC_5160": dict(element="C", range=(5155.0, 5164.0)),             # C2 Swan
    "CC_5630": dict(element="C", range=(5626.0, 5634.0)),             # C2 Swan
    "CN_4215": dict(element="N", range=(4212.0, 4223.0)),             # CN violet band head
    "Sr_4215": dict(element="Sr", range=(4214.0, 4217.0)),            # Sr II 4215.5, in the CN band
    "Mg_5167": dict(element="Mg", range=(5165.0, 5169.0)),
    "Mg_6162": dict(element="Mg", range=(6160.0, 6164.0)),
    "Ba_4554": dict(element="Ba", range=(4554 - 1.2, 4554 + 1.5),    # Ba II resonance
                    include=None, exclude=[]),
                    # include=[(4553.6, 4554.3)]),
    "Ba_4934": dict(element="Ba", range=(4934 - 1.2, 4934 + 1.5),    # Ba II resonance
                    include=None, exclude=[]),
                    # include=[(4933.7, 4934.4)], exclude=[(4934.70, 4934.98), (4935.30, 4935.50)]),
}
REGION = "Ba_4554"            # the feature of this run (a key of REGIONS)
CUSTOM_RANGE = None           # None: the range of REGION; (lo, hi): another range around the same feature, e.g.
                              # (4554 - 20, 4554 + 20) for an overview. The run still goes to REGION's folder
LABEL = ""                    # appended to the run folder name, e.g. "old_ll" (instead of renaming the folder)

# A(ELEMENT): A_X (absolute, log eps with H = 12), else X_FE ([X/Fe] on Turbospectrum's solar scale with FEH as [Fe/H]),
# else the reference file / ABUNDANCE_OVERRIDES, else scaled solar.
A_X = 1.33
X_FE = None
C12_C13 = None                # None: the reference file (isotope_ratios: C12_C13), else Turbospectrum's solar mix (~89)
ISOTOPE_FRACTIONS = {         # fixed isotopic mixtures for bsyn, as in find_element_abundance.py (empty: Turbospectrum's)
    # "Ba": ba_mix(f_odd=0.11),     # f_odd = N(135Ba + 137Ba) / N(Ba); a fit with f_odd free replaces this Ba entry
    # "Eu": eu_mix(f151=0.50),      # f151 = N(151Eu) / N(Eu)
}
MOLECULES = None              # None: `molecular_line_lists` of stars.yaml; else groups of line_lists.yaml, e.g. ["CH"]
                              # or ["CH", "CC", "CN"]. [] = no molecules at all
ABUNDANCE_OVERRIDES = {       # other elements, A(X); beats the reference file. O sets how much C is locked in CO, N the CN
    # "C": 8.08,
    # "O": 8.51,
    # "N": 6.49,
    # "Fe": 0,
    # "Nd": 0.10,
    # "La": -1.7
}
USE_REFERENCE_ABUNDANCES = True    # config/reference_abundance.yaml for SELECTED_STAR
REFERENCE_SCALING = "absolute"     # "absolute", "fe" or "xfe", see find_stellar_parameters

# None = stars.yaml (`synthesis:` teff, logg, vmic, feoh, vmac, vmac_profile); a value here overrides it.
TEFF = None
LOGG = None
VMIC = None
FEH =  None
VMAC = None                   # extra broadening, faltbon's argument in km/s (gauss: FWHM; radtan: zeta_RT / 1.433)
# VMAC = 4.2                   # extra broadening, faltbon's argument in km/s (gauss: FWHM; radtan: zeta_RT / 1.433)
VMAC_PROFILE = None           # "gauss" or "radtan"
MASS = None                   # None: from `model_atmosphere` in stars.yaml (1.0 spherical, 0.0 plane-parallel)
NLTE = "T"                    # "T": ELEMENT in NLTE (needs its grid in data/original/NLTE/dc/), the rest LTE

RV_SHIFT = 0.87                # km/s, on top of `rv` in stars.yaml (the Fe fits give the residual shift: dv_kms)
CONT_SCALE = 1.000              # every model is multiplied by this (a continuum placement check; 1 = trust the normalisation)

BAND_OFFSET = 0.1             # dex; None or 0: no band
SHOW_WITHOUT = True           # also the model without ELEMENT
EXTRA_RATIOS = []             # e.g. [4, 20]: more 12C/13C at the nominal A(ELEMENT)
EXTRA_ABUNDANCES = []         # e.g. [7.0, 7.8]: more A(ELEMENT) at the nominal 12C/13C

MODE = "fit"                # "synth": the models above, nothing fitted; "fit": fit the chi^2 pixels (see the top)
FIT = dict(abundance=False, c12_c13=False, f_odd=True, rv=True, broadening=False, continuum=True)   # what the fit varies
RATIO_GRID = (3, 5, 8, 12, 20, 35, 60, 90, 150)   # 12C/13C values when c12_c13 is free
F_ODD_GRID = (0.01, 0.03, 0.05, 0.08, 0.10, 0.13, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 0.99)   # f_odd values when f_odd is free (s-process ~0.11, solar 0.18,
                                                          # r-process ~0.46)
A_HALF_RANGE = 1.5            # A(ELEMENT) is confined to the starting value +/- this
RV_MAX = 3.0                  # km/s, limit of the fitted RV shift
BROAD_MAX = 20.0              # km/s, upper limit of the fitted broadening
CONT_ORDER = 0                # fitted continuum: 0 scale, 1 scale + slope over RANGE
CONT_PRIOR = 0.02             # sigma of the Gaussian prior on the fitted continuum (<= 0: free)
CONT_DEPTH_MAX = 0.01         # threshold for selecting continuum pixels
SHOW_GRID_FITS = [0.05, 0.20, 0.50]           # fit mode with c12_c13 or f_odd free: values of RATIO_GRID / F_ODD_GRID whose fits are also
# SHOW_GRID_FITS = [3, 12, 60]           # fit mode with c12_c13 or f_odd free: values of RATIO_GRID / F_ODD_GRID whose fits are also
                              # drawn in region.png, each with its own A but the best fit's RV, broadening and
                              # continuum (one extra bsyn run each), e.g. [0.05, 0.46, 0.99]; "all" = every grid point
MAX_SYNTH = 20                # cap on bsyn runs per abundance search (per ratio)
BABSMA_WARN = 0.3             # dex: warn when the fitted A(ELEMENT) is this far from the babsma value

N_JOBS = 8                    # parallel syntheses (each runs babsma + bsyn over the whole range)
SYNTH_PAD = 2.0               # synthesis extends this far beyond RANGE [A] (RV shift, broadening kernel)
PANEL_WIDTH = 12.0            # A per row of region.png
XTICKS = 24                   # about this many major x-ticks per row (minor ticks every 1/5)
YLIM = (None, 1.05)           # flux axis of the spectrum panels (None: automatic)
RESID_YLIM = 0.10             # residual panels: +/- this

WITHOUT = -20.0               # abundance that removes ELEMENT's lines and molecules


# ELEMENT, RANGE, INCLUDE, EXCLUDE follow from REGION. Done at import, so that the worker processes see the same values.
if REGION not in REGIONS:
    raise SystemExit(f"REGION {REGION!r} is not in REGIONS (have {list(REGIONS)})")
_REG = REGIONS[REGION]
ELEMENT = _REG["element"]
RANGE = tuple(CUSTOM_RANGE if CUSTOM_RANGE is not None else _REG["range"])
INCLUDE = _REG.get("include")
EXCLUDE = list(_REG.get("exclude") or [])


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def ba_f_odd(fractions: dict[str, float]) -> float:
    """f_odd = N(135Ba + 137Ba) / N(Ba) of a mixture in bsyn codes ("56.135": f, ...); Turbospectrum's fraction for an isotope
    that is not in it."""
    d = default_isotope_fractions("Ba")
    return round(fractions.get("56.135", d[135]) + fractions.get("56.137", d[137]), 5)


def job_cfg(job: dict):
    """The StarConfig of one job: 12C/13C = job["ratio"]; job["f_odd_set"], when given, replaces the Ba mixture by
    ba_mix(f_odd) (the other elements of ISOTOPE_FRACTIONS stay)."""
    cfg = dataclasses.replace(job["cfg"], c12_c13=job["ratio"])
    if job.get("f_odd_set") is not None:
        cfg = dataclasses.replace(cfg, isotope_fractions=cfg.isotope_fractions
                                  | isotope_fractions({"Ba": ba_mix(job["f_odd_set"])}))
    return cfg


def synth_one(job: dict) -> tuple[np.ndarray, np.ndarray]:
    """Worker: one model -> (wavelength, flux) after the instrumental and extra broadening."""
    workdir = Path(tempfile.mkdtemp(prefix="reg_", dir=SCRATCH_DIR))
    try:
        cfg = job_cfg(job)
        synth = LineSynth(cfg, job["atm"], job["wmin"], job["wmax"], workdir, workdir / "log.txt")
        wl, fl = synth.broadened(job["abu"], job["nlte"], job["broad"], job["profile"])
        if len(wl) < 2:
            raise RuntimeError(f"empty synthetic spectrum for {job['key']}")
        return wl, fl
    except Exception as exc:                              # keep the log tail: Turbospectrum errors are in it
        log = workdir / "log.txt"
        tail = "".join(log.read_text(errors="replace").splitlines(True)[-40:]) if log.exists() else ""
        raise RuntimeError(f"{job['key']}: {exc}\n--- Turbospectrum log (tail) ---\n{tail}") from None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def grid_model_one(job: dict) -> np.ndarray:
    """Worker, fit mode: the model of one SHOW_GRID_FITS grid point (its ratio / Ba mixture and its A = job["A"]) on the
    observed pixels with the RV shift, broadening and continuum of the best fit (job["ev"]), so that every drawn profile
    differs only in the grid parameter (and A when it is free)."""
    workdir = Path(tempfile.mkdtemp(prefix="reggrid_", dir=SCRATCH_DIR))
    try:
        synth = LineSynth(job_cfg(job), job["atm"], job["wmin"], job["wmax"], workdir, workdir / "log.txt")
        fitter = LineFitter(synth, job["data"], job["nlte"], job["settings"], job["fixed_broad"], job["region"])
        return fitter.model_full(round(float(job["A"]), 4), job["ev"])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def fit_one(job: dict) -> dict:
    """Worker, fit mode: the fit at one 12C/13C (job["ratio"]) and Ba mixture (job["f_odd_set"], None: ISOTOPE_FRACTIONS).
    With job["extras"] also the models for the plot, all on the observed pixels with the fitted RV shift, broadening and
    continuum."""
    workdir = Path(tempfile.mkdtemp(prefix="regfit_", dir=SCRATCH_DIR))
    try:
        cfg = job_cfg(job)
        synth = LineSynth(cfg, job["atm"], job["wmin"], job["wmax"], workdir, workdir / "log.txt")
        s, region = job["settings"], job["region"]
        fitter = LineFitter(synth, job["data"], job["nlte"], s, job["fixed_broad"], region)
        if not s.fit_continuum:
            fitter.scale = job["cont_scale"]               # the fixed continuum
        a0 = job["a0"]
        if job["fit_abundance"]:
            out = fitter.run(a0, warm=False)
            a_best, sigma, stop, at_boundary = float(out["A"]), float(out["sigma"]), out["stop_reason"], bool(out["at_boundary"])
        else:
            if s.fit_continuum and s.cont_method == "median_clip":   # what fitter.run does before its search: c from
                fitter.set_median_clip_continuum(a0)                  # the continuum pixels, then fixed
            a_best, sigma, stop, at_boundary = a0, float("nan"), "fixed", False
        a_best = round(a_best, 4)
        ev = fitter.at(a_best)                              # chi^2 and nuisance parameters at the result itself
        n_free = int(job["fit_abundance"]) + fitter.n_free + (s.cont_order + 1 if s.fit_continuum else 0)
        dof = max(int(region.sum()) - n_free, 1)
        res = dict(ratio=job["ratio"], f_odd=ba_f_odd(cfg.isotope_fractions) if ELEMENT == "Ba" else None, A=a_best, sigma=round(sigma, 4), chi2=float(ev["chi2"]),
                   chi2_red=float(ev["chi2"]) / dof, dof=dof, dv_kms=round(float(ev["dv"]), 3),
                   broad_kms=round(float(ev["broad"]), 3), cont=[round(float(c), 5) for c in ev["coef"]],
                   stop_reason=stop, at_boundary=at_boundary, n_synth=synth.n_runs,
                   cont_method=fitter.cont_method,
                   evals=[dict(A=a, chi2=e["chi2"], dv_kms=e["dv"], broad_kms=e["broad"], cont=e["cont"])
                          for a, e in sorted(fitter.evals.items())])
        if job["extras"]:
            res["ev"] = dict(dv=float(ev["dv"]), broad=float(ev["broad"]), coef=np.asarray(ev["coef"], float))
            flux = {"nominal": fitter.model_full(a_best, ev)}
            off = job["band_offset"]
            if off:
                flux["band-"] = fitter.model_full(round(a_best - off, 4), ev)
                flux["band+"] = fitter.model_full(round(a_best + off, 4), ev)
            if job["show_without"]:
                flux["without"] = fitter.model_full(WITHOUT, ev)
            for a in job["extra_abundances"]:
                flux[f"A {a:.2f}"] = fitter.model_full(round(float(a), 4), ev)
            res["flux"] = flux
            ci = fitter.cont_info
            if ci and fitter.cont_method == "median_clip":      # 1 used for c, 2 clipped candidate
                cp = np.zeros(len(fitter.d_full.wl), int)
                cp[ci["used"]], cp[ci["clipped"]] = 1, 2
                res["cont_pixel"] = cp
        return res
    except Exception as exc:
        log = workdir / "log.txt"
        tail = "".join(log.read_text(errors="replace").splitlines(True)[-40:]) if log.exists() else ""
        what = f"12C/13C = {job['ratio']}" + (f", f_odd = {job['f_odd_set']}" if job.get("f_odd_set") is not None else "")
        raise RuntimeError(f"fit at {what}: {exc}\n--- Turbospectrum log (tail) ---\n{tail}") from None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# The parameters that are fitted on a grid (one full fit per value) rather than inside LineFitter: FIT key -> result key
# (in fit_one's result and summary.yaml), job key that sets it, labels, log axis, grid setting, output file stem, format
GRIDS = {
    "c12_c13": dict(key="ratio", job_key="ratio", label="12C/13C", tex="¹²C/¹³C", log=True, grid="RATIO_GRID",
                    file="chi2_ratio", fmt=".1f", digits=3),
    "f_odd": dict(key="f_odd", job_key="f_odd_set", label="f_odd", tex="f_odd = N(¹³⁵Ba + ¹³⁷Ba) / N(Ba)", log=False,
                  grid="F_ODD_GRID", file="chi2_fodd", fmt=".3f", digits=4),
}


def grid_param() -> str | None:
    """The FIT key of the grid parameter that is free (at most one), or None."""
    return next((k for k in GRIDS if FIT.get(k)), None)


def grid_values(name: str) -> tuple:
    return RATIO_GRID if name == "c12_c13" else F_ODD_GRID


def shown_grid_values(name: str) -> list[float]:
    """The values of the grid of `name` whose fits are drawn in region.png (SHOW_GRID_FITS); SystemExit for a value that is
    not on the grid."""
    grid = [float(v) for v in grid_values(name)]
    if SHOW_GRID_FITS == "all":
        return grid
    off_grid = [v for v in SHOW_GRID_FITS if not any(math.isclose(float(v), g, abs_tol=1e-9) for g in grid)]
    if off_grid:
        raise SystemExit(f"SHOW_GRID_FITS {off_grid} are not in {GRIDS[name]['grid']} = {list(grid_values(name))}")
    return [float(v) for v in SHOW_GRID_FITS]


def _level_crossing(xs: np.ndarray, ys: np.ndarray, level: float) -> float:
    """x between xs[0] (chi^2 >= level) and xs[1] (chi^2 < level) where the parabola through the three points (xs[2]: the
    next grid point towards the minimum) reaches `level`; a straight line between xs[0] and xs[1] when that parabola does not
    cross `level` exactly once in between (collinear or wiggly points)."""
    a, b, c = np.polyfit(xs, ys, 2)
    c -= level
    lo, hi = sorted(xs[:2])
    disc = b * b - 4 * a * c
    roots = ([r for r in ((-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)) if lo <= r <= hi]
             if a != 0 and disc >= 0 else [])
    if len(roots) == 1:
        return float(roots[0])
    return float(xs[1] + (xs[0] - xs[1]) * (level - ys[1]) / (ys[0] - ys[1]))


def best_on_grid(fits: list[dict], name: str) -> dict:
    """The grid parameter `name` (GRIDS) from the fits on its grid, in x = log10(12C/13C) or f_odd itself.
    Best value: vertex of the parabola in chi^2 through the best grid point and its neighbours.
    Error, asymmetric: on each side, where chi^2 reaches parabola minimum + max(chi2_red, 1) (the same scaling as sigma(A)).
    Up to the neighbours that is the parabola; beyond them, the parabola through the two grid points that bracket the level and
    the next one inwards (straight line if that fails). A side where chi^2 never gets there before the grid end has no error.
    At an end of the grid, or when the three points are not convex, the best grid point is returned with a note and no error.
    Keys: <key>, <key>_err_lo, <key>_err_hi (both >= 0), <key>_lo, <key>_hi (the 1-sigma bounds), <key>_chi2_1sigma (the
    level), <key>_note."""
    g = GRIDS[name]
    key = g["key"]
    fits = sorted(fits, key=lambda f: f[key])
    v = np.array([f[key] for f in fits], float)
    x = np.log10(v) if g["log"] else v
    y = np.array([f["chi2"] for f in fits])
    i = int(np.argmin(y))
    out = {key: float(fits[i][key]), f"{key}_err_lo": None, f"{key}_err_hi": None, f"{key}_lo": None, f"{key}_hi": None,
           f"{key}_chi2_1sigma": None, f"{key}_note": "best grid point"}
    if i in (0, len(fits) - 1):
        out[f"{key}_note"] = f"at the {'lower' if i == 0 else 'upper'} end of {g['grid']}: extend the grid"
        return out
    c2, c1, c0 = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    if c2 <= 0:
        out[f"{key}_note"] = "chi^2 not convex around the best grid point"
        return out
    xb = -c1 / (2 * c2)
    dchi2 = max(fits[i]["chi2_red"], 1.0)
    level = c0 - c1 ** 2 / (4 * c2) + dchi2
    sx = math.sqrt(dchi2 / c2)

    def bound(d: int) -> float | None:
        """x where chi^2 reaches `level` below (d = -1) or above (d = +1) the minimum; None if not before the grid end."""
        if d * (xb + d * sx - x[i + d]) <= 0:              # before the neighbour: on the central parabola
            return xb + d * sx
        j = i + d                                          # chi^2 < level here
        while 0 <= j + d < len(x):
            if y[j + d] >= level:
                idx = [j + d, j, j - d]
                return _level_crossing(x[idx], y[idx], level)
            j += d
        return None

    back = (lambda t: 10 ** t) if g["log"] else (lambda t: t)
    best = float(back(xb))
    notes = [f"parabola in {'log10(' + g['label'] + ')' if g['log'] else g['label']}, 1 sigma at chi^2_min + {dchi2:.3g}"]
    out.update({key: round(best, g["digits"]), f"{key}_chi2_1sigma": round(float(level), 3)})
    for d, side in ((-1, "lo"), (1, "hi")):
        xx = bound(d)
        if xx is None:
            notes.append(f"chi^2 stays below that up to the {'lower' if d < 0 else 'upper'} end of {g['grid']}")
            continue
        b = float(back(xx))
        out[f"{key}_{side}"] = round(b, g["digits"])
        out[f"{key}_err_{side}"] = round(abs(b - best), g["digits"])
    out[f"{key}_note"] = "; ".join(notes)
    return out


def grid_error_text(res: dict, key: str, fmt: str) -> str:
    """' +err_hi -err_lo' of a grid parameter ('?' for a side without an error), or '' when it has no error at all."""
    lo, hi = res.get(f"{key}_err_lo"), res.get(f"{key}_err_hi")
    if lo is None and hi is None:
        return ""
    return f" +{'?' if hi is None else format(hi, fmt)} -{'?' if lo is None else format(lo, fmt)}"


def plot_grid_curve(path: Path, fits: list[dict], best: dict, name: str, title: str) -> None:
    """chi^2 / chi^2_min against the grid parameter (red: best value, its 1-sigma interval and, dotted, the chi^2 level that
    defines it); below it the best A(ELEMENT) when it is fitted, else the RV shift."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = GRIDS[name]
    key = g["key"]
    fits = sorted(fits, key=lambda f: f[key])
    r = np.array([f[key] for f in fits], float)
    c = np.array([f["chi2"] for f in fits], float)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    ax.plot(r, c / c.min(), "o-", color="black")
    if FIT["abundance"]:
        bx.plot(r, [f["A"] for f in fits], "o-", color="tab:blue")
        bx.set_ylabel(f"best A({ELEMENT})")
    else:
        bx.plot(r, [RV_SHIFT + f["dv_kms"] for f in fits], "o-", color="tab:blue")
        bx.set_ylabel("RV shift [km/s]" + ("" if FIT["rv"] else " (fixed)"))
    has_err = best[f"{key}_lo"] is not None or best[f"{key}_hi"] is not None
    span = (best[f"{key}_lo"] if best[f"{key}_lo"] is not None else r.min(),
            best[f"{key}_hi"] if best[f"{key}_hi"] is not None else r.max())
    for axx in (ax, bx):
        axx.axvline(best[key], color="tab:red", lw=1,
                    label=f"{g['label']} = {best[key]:{g['fmt']}}{grid_error_text(best, key, g['fmt'])}")
        if has_err:
            axx.axvspan(*span, color="tab:red", alpha=0.12, lw=0)
        axx.grid(alpha=0.3)
    if best.get(f"{key}_chi2_1sigma") is not None:
        ax.axhline(best[f"{key}_chi2_1sigma"] / c.min(), color="tab:red", lw=0.8, ls=":")
    ax.legend(fontsize=8, loc="upper center")
    if g["log"]:
        ax.set_xscale("log")
    ax.set_ylabel("χ² / χ²_min")
    bx.set_xlabel(g["tex"])
    ax.set_title(title, fontsize=9, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index pairs of the True runs of a boolean array."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def plot_region(path: Path, wl: np.ndarray, obs: np.ndarray, curves: list[dict], band: np.ndarray | None,
                band_label: str, used: np.ndarray, title: str,
                cont_pixel: np.ndarray | None = None, cont_scale: float = 1.0) -> None:
    """curves[0] is the nominal model (bold residuals); the others get thin residuals unless resid=False."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    lo, hi = RANGE
    n = max(1, math.ceil((hi - lo) / PANEL_WIDTH - 1e-9))
    edges = np.linspace(lo, hi, n + 1)
    fig, axes = plt.subplots(2 * n, 1, figsize=(20, 4.6 * n), squeeze=False,
                             gridspec_kw=dict(height_ratios=[3, 1.1] * n, hspace=0.25))
    axes = axes[:, 0]
    for k in range(n):
        ax, rax = axes[2 * k], axes[2 * k + 1]
        a, b = edges[k], edges[k + 1]
        sel = (wl >= a - 0.5) & (wl <= b + 0.5)
        for i0, i1 in _runs(~used & sel):
            for axx in (ax, rax):
                axx.axvspan(wl[i0], wl[i1 - 1], color="tab:red", alpha=0.08, lw=0)
        if band is not None:
            ax.fill_between(wl[sel], band[0][sel], band[1][sel], color="tab:blue", alpha=0.25, lw=0,
                            label=band_label if k == 0 else None)
        ax.plot(wl[sel], obs[sel], "-", color="0.45", lw=0.9, label="observed" if k == 0 else None)
        ax.axhline(cont_scale, color="tab:green", lw=1.0, ls=":", zorder=2,   # the continuum the models are scaled by,
                   label=f"continuum {cont_scale:.4f}" if k == 0 else None)  # on every row (also rows without continuum pixels)
        rax.axhline(0, color="0.3", lw=0.8)
        if cont_pixel is not None:                       # median_clip continuum pixels (green rings), clipped (orange x)
            plot_cont_pixels(ax, wl[sel], obs[sel], cont_pixel[sel], c=None, label=k == 0)   # rings only; line drawn above
        for j, c in enumerate(curves):
            ax.plot(wl[sel], c["flux"][sel], color=c["colour"], ls=c.get("ls", "-"), lw=c.get("lw", 1.0),
                    label=c["label"] if k == 0 else None, zorder=3 if j == 0 else 2)
            if c.get("resid", True):
                rax.plot(wl[sel], (obs - c["flux"])[sel], color=c["colour"], ls=c.get("ls", "-"),
                         lw=0.9 if j == 0 else 0.6, alpha=1.0 if j == 0 else 0.7)
        for axx in (ax, rax):
            axx.set_xlim(a, b)
            axx.xaxis.set_major_locator(MaxNLocator(nbins=XTICKS, steps=[1, 2, 5, 10]))
            axx.xaxis.set_minor_locator(AutoMinorLocator(5))
            axx.grid(alpha=0.3)
        ax.set_ylim(*YLIM)
        ax.set_ylabel("normalised flux")
        ax.tick_params(labelbottom=False)
        rax.set_ylim(-RESID_YLIM, RESID_YLIM)
        rax.set_ylabel("obs − model")
        if k == 0:
            ax.set_title(title, loc="left", fontsize=10)
            ax.legend(loc="lower right", fontsize=8, ncol=2)
    axes[-1].set_xlabel("wavelength [Å]")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_fit(common: dict, wl: np.ndarray, fl: np.ndarray, used: np.ndarray, a0: float, broad: float, profile: str,
            snr: float, ratio0: float | None, off: float) -> tuple[dict, list[dict], dict]:
    """MODE = "fit": (result of the final fit, the fits on the grid of the free grid parameter (RATIO_GRID or F_ODD_GRID;
    empty when neither is free), the drawn models)."""
    lo, hi = RANGE
    s = FitSettings(n_jobs=1, fit_rv=FIT["rv"], rv_max=RV_MAX, rv_fixed=0.0, broad_profile=profile,
                    fit_broadening=FIT["broadening"], broadening=broad, broad_max=BROAD_MAX,
                    fit_continuum=FIT["continuum"], cont_order=CONT_ORDER, cont_prior=CONT_PRIOR, cont_method="median_clip", cont_depth_max=CONT_DEPTH_MAX,
                    no_fe_profile=False, abund_band=False, trim_linelists=False, keep_synth=False, make_plots=False,
                    a_half_range=A_HALF_RANGE, max_synth=MAX_SYNTH, a_tol=0.005, a_local=0.05)
    if CONT_SCALE != 1.0 and FIT["continuum"]:
        print("note: CONT_SCALE is ignored when the continuum is fitted (its prior is centred on 1)")
    data = Data((lo + hi) / 2, (hi - lo) / 2, wl, fl, np.full(len(wl), 1.0 / snr))
    job = dict(common, settings=s, data=data, region=used, fixed_broad=None if FIT["broadening"] else broad, a0=a0,
               fit_abundance=FIT["abundance"], cont_scale=CONT_SCALE, band_offset=off, show_without=SHOW_WITHOUT,
               extra_abundances=list(EXTRA_ABUNDANCES), ratio=ratio0, f_odd_set=None)
    grid_fits, info, name = [], {}, grid_param()
    if name:
        g = GRIDS[name]
        shown = shown_grid_values(name)
        jobs = [dict(job, extras=False, **{g["job_key"]: float(v)}) for v in grid_values(name)]
        print(f"fitting at {len(jobs)} values of {g['label']} over {hi - lo + 2 * SYNTH_PAD:.1f} A"
              + ("" if FIT["abundance"] else f", A({ELEMENT}) fixed at {a0:.3f}") + " ...")
        with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), N_JOBS))) as ex:
            grid_fits = list(ex.map(fit_one, jobs))
        for f in sorted(grid_fits, key=lambda f: f[g["key"]]):
            print(f"  {g['label']} = {f[g['key']]:6g}:  A({ELEMENT}) = {f['A']:.3f}  chi2 = {f['chi2']:.2f}  "
                  f"chi2_red = {f['chi2_red']:.3f}  RV {RV_SHIFT + f['dv_kms']:+.2f} km/s  [{f['stop_reason']}]")
            f.pop("evals")
        info = best_on_grid(grid_fits, name)
        job[g["job_key"]] = info[g["key"]]
        job["a0"] = min(grid_fits, key=lambda f: f["chi2"])["A"]    # start from the best grid point's A
        print(f"final fit at {g['label']} = {info[g['key']]:g} ...")
    else:
        print("fit ...")
    fit = fit_one(dict(job, extras=True))
    flux = fit.pop("flux")
    ev = fit.pop("ev")
    fit |= info
    if name:                                  # SHOW_GRID_FITS: redrawn at the best fit's RV, broadening and continuum
        g = GRIDS[name]
        shown = [f for f in grid_fits
                 if any(math.isclose(float(f[g["key"]]), w, abs_tol=1e-9) for w in shown_grid_values(name))]
        if shown:
            jobs = [dict(job, extras=False, A=f["A"], ev=ev, **{g["job_key"]: float(f[g["key"]])}) for f in shown]
            with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), N_JOBS))) as ex:
                for f, model in zip(shown, ex.map(grid_model_one, jobs)):
                    f["model"] = model
    return fit, grid_fits, flux


def stellar_parameters(cfg) -> dict:
    """TEFF, LOGG, VMIC, FEH, VMAC, VMAC_PROFILE: the setting here if given, else `synthesis:` in stars.yaml."""
    syn = cfg.raw["synthesis"]
    wanted = {"TEFF": ("teff", TEFF), "LOGG": ("logg", LOGG), "VMIC": ("vmic", VMIC), "FEH": ("feoh", FEH),
              "VMAC": ("vmac", VMAC), "VMAC_PROFILE": ("vmac_profile", VMAC_PROFILE)}
    found, missing = {}, []
    for name, (key, override) in wanted.items():
        value = syn.get(key) if override is None else override
        if value is None:
            missing.append(f"{key} ({name})")
        else:
            found[name] = value if name == "VMAC_PROFILE" else float(value)
    if missing:
        raise SystemExit(f"{cfg.star}: no value for {', '.join(missing)}: add it under `synthesis:` in config/stars.yaml, "
                         "or set it at the top of this script")
    if found["VMAC_PROFILE"] not in FALTBON_PROFILE:
        raise SystemExit(f"vmac_profile must be one of {list(FALTBON_PROFILE)}, not {found['VMAC_PROFILE']!r}")
    return found


def main() -> None:
    lo, hi = map(float, RANGE)
    if hi <= lo:
        raise SystemExit(f"RANGE must be (lo, hi) with lo < hi, not {RANGE}")
    if MODE not in ("synth", "fit"):
        raise SystemExit(f"MODE must be 'synth' or 'fit', not {MODE!r}")
    if set(FIT) != {"abundance", "c12_c13", "f_odd", "rv", "broadening", "continuum"}:
        raise SystemExit(f"FIT needs exactly the keys abundance, c12_c13, f_odd, rv, broadening, continuum (has {list(FIT)})")
    if MODE == "fit" and not any(FIT.values()):
        raise SystemExit("MODE = 'fit' but nothing in FIT is free")
    if MODE == "fit" and EXTRA_RATIOS:
        print("note: EXTRA_RATIOS are only drawn in synth mode (in fit mode: SHOW_GRID_FITS)")
    if SHOW_GRID_FITS != "all" and not isinstance(SHOW_GRID_FITS, (list, tuple)):
        raise SystemExit(f'SHOW_GRID_FITS must be a list of grid values or "all", not {SHOW_GRID_FITS!r}')
    if SHOW_GRID_FITS and not (MODE == "fit" and grid_param()):
        print("note: SHOW_GRID_FITS is only drawn in fit mode with c12_c13 or f_odd free")
    if MODE == "fit" and FIT["c12_c13"] and FIT["f_odd"]:
        raise SystemExit("FIT: c12_c13 and f_odd are each fitted on a grid; free only one of them per run")
    if MODE == "fit" and FIT["c12_c13"] and (len(RATIO_GRID) < 3 or min(RATIO_GRID) <= 0):
        raise SystemExit("RATIO_GRID needs at least 3 positive values")
    if MODE == "fit" and FIT["f_odd"]:
        if ELEMENT != "Ba":
            raise SystemExit(f"f_odd is the Ba isotope mixture: FIT f_odd=True needs ELEMENT = 'Ba', not {ELEMENT!r}")
        if len(set(F_ODD_GRID)) < 3:
            raise SystemExit("F_ODD_GRID needs at least 3 different values")
        for v in F_ODD_GRID:
            try:
                ba_mix(float(v))
            except ValueError as exc:
                raise SystemExit(f"F_ODD_GRID: {exc}") from None
        if FIT["broadening"]:
            print("note: the broadening is free: it absorbs part of the hfs width of the odd isotopes (fix it from the Fe lines)")
    if MODE == "fit" and grid_param():
        shown_grid_values(grid_param())                   # stops here on a value that is not on the grid
    cfg = load_element_config(SELECTED_STAR, ELEMENT, nlte=NLTE == "T")
    if cfg.spectrum_file is None:
        raise SystemExit(f"{SELECTED_STAR}: no normalized spectrum listed in stars.yaml")
    p = stellar_parameters(cfg)
    teff, logg, vmic, feh, broad, profile = p["TEFF"], p["LOGG"], p["VMIC"], p["FEH"], p["VMAC"], p["VMAC_PROFILE"]
    mass = MASS if MASS is not None else (parse_atm_name(cfg.yaml_atm.name).get("mass", 1.0) if cfg.yaml_atm else 1.0)

    # line lists: master + the chosen molecules
    if MOLECULES is not None:
        ll_cfg = yaml.safe_load((CONFIG_DIR / "line_lists.yaml").read_text())
        unknown = [m for m in MOLECULES if m not in ll_cfg["molecular"]]
        if unknown:
            raise SystemExit(f"MOLECULES {unknown} not in line_lists.yaml (have {list(ll_cfg['molecular'])})")
        cfg.linelists = ([resolve_path(x) for x in ll_cfg["master"]]
                         + [resolve_path(x) for m in MOLECULES for x in ll_cfg["molecular"][m]])
    molecules = list(MOLECULES) if MOLECULES is not None else list(cfg.raw["synthesis"].get("molecular_line_lists") or [])

    # abundances
    if not USE_REFERENCE_ABUNDANCES:
        cfg.reference_abundances, cfg.reference_notes, cfg.relative_abundances = {}, {}, {}
        cfg.c12_c13 = None
    cfg.reference_scaling = REFERENCE_SCALING
    cfg.abundance_overrides = dict(ABUNDANCE_OVERRIDES)
    if C12_C13 is not None:
        if C12_C13 <= 0:
            raise SystemExit(f"C12_C13 must be positive, not {C12_C13}")
        cfg.c12_c13 = float(C12_C13)
    try:
        cfg.isotope_fractions = isotope_fractions(ISOTOPE_FRACTIONS)
    except ValueError as exc:
        raise SystemExit(f"ISOTOPE_FRACTIONS: {exc}") from None
    fodd0 = ba_f_odd(cfg.isotope_fractions) if ELEMENT == "Ba" else None     # f_odd of the nominal models
    if A_X is not None:
        a0 = float(A_X)
    elif X_FE is not None:
        a0 = SOLAR_TS[ELEMENT] + feh + float(X_FE)
    else:
        a0 = start_abundance(cfg, feh)
    a0 = round(a0, 3)
    cfg.babsma_abundance = a0
    others = individual_abundances(cfg, feh)                 # everything but ELEMENT (Fe follows FEH)

    def xfe(a: float) -> float:
        return a - SOLAR_TS[ELEMENT] - feh

    mode = "NLTE" if NLTE == "T" else "LTE"
    tag = (f"{time.strftime('%Y%m%d_%H%M%S')}_{lo:.0f}-{hi:.0f}" + ("_fit" if MODE == "fit" else "")
           + (f"_{LABEL.strip().replace(' ', '_')}" if LABEL.strip() else ""))
    outdir = RUNS_DIR / SELECTED_STAR / "synthesis" / ELEMENT / REGION / tag
    outdir.mkdir(parents=True)
    here = Path(__file__)
    for f in (here, here.with_name("element_line_fit.py"), here.with_name("fe_line_fit.py"), here.with_name("interp_nlte_4.py"),
              here.with_name("find_stellar_parameters")):
        shutil.copy2(f, outdir / f.name)

    ratio_txt = f"{cfg.c12_c13:g}" if cfg.c12_c13 is not None else "solar"

    def fodd_txt(f: float | None, sep: str = ";  ") -> str:
        return "" if f is None else f"{sep}f_odd = {f:.3f}"

    print(f"{SELECTED_STAR}: Teff={teff:.0f} logg={logg:.2f} vmic={vmic:.2f} [Fe/H]={feh:+.2f}  {mode} {ELEMENT}  "
          f"broadening {broad:g} km/s ({profile})")
    print(f"  A({ELEMENT}) = {a0:.3f}  [{ELEMENT}/Fe] = {xfe(a0):+.2f};  12C/13C = {ratio_txt}{fodd_txt(fodd0)};  "
          f"molecules {molecules}")
    if cfg.isotope_fractions:
        print("  isotopic fractions: " + "  ".join(f"{k} {v:.4f}" for k, v in cfg.isotope_fractions.items()))
    print("  other abundances (the rest scaled solar): " + "  ".join(f"{el} {a:.2f}" for el, a in others.items()))
    print(f"-> {outdir}")

    print("Building atmosphere...", end="\r", flush=True)
    atm, _ = make_atmosphere(teff, logg, feh, ELEMENT, a0, mass, vmic, outdir / "atm", nlte=NLTE == "T")
    print("Building atmosphere...  DONE")

    # observed spectrum (rest frame: stars.yaml rv + RV_SHIFT)
    obs_wl, obs_fl = load_spectrum(cfg.spectrum_file, cfg.rv)
    obs_wl = obs_wl / (1.0 + RV_SHIFT / C_KMS)
    sel = (obs_wl >= lo) & (obs_wl <= hi)
    if sel.sum() < 10:
        raise SystemExit(f"only {sel.sum()} observed pixels in {lo}-{hi} A: check RANGE against the spectrum "
                         f"({obs_wl.min():.1f}-{obs_wl.max():.1f} A)")
    wl, fl = obs_wl[sel], obs_fl[sel]
    used = np.ones(len(wl), bool)
    if INCLUDE:
        used[:] = False
        for a, b in INCLUDE:
            used |= (wl >= a) & (wl <= b)
    for a, b in EXCLUDE:
        used &= ~((wl >= a) & (wl <= b))
    if used.sum() < 10:
        raise SystemExit(f"only {used.sum()} pixels left for chi^2: check INCLUDE / EXCLUDE")

    # the models
    off = float(BAND_OFFSET or 0.0)
    models = [dict(key="nominal", abu=a0, ratio=cfg.c12_c13)]
    if off:
        models += [dict(key="band-", abu=a0 - off, ratio=cfg.c12_c13), dict(key="band+", abu=a0 + off, ratio=cfg.c12_c13)]
    if SHOW_WITHOUT:
        models.append(dict(key="without", abu=WITHOUT, ratio=cfg.c12_c13))
    models += [dict(key=f"ratio {r:g}", abu=a0, ratio=float(r)) for r in EXTRA_RATIOS]
    models += [dict(key=f"A {a:.2f}", abu=float(a), ratio=cfg.c12_c13) for a in EXTRA_ABUNDANCES]
    models = [dict(m, f_odd=fodd0) for m in models]          # all at ISOTOPE_FRACTIONS (f_odd: reported only)

    t0 = time.time()
    trim_dir = Path(tempfile.mkdtemp(prefix="reg_ll_", dir=SCRATCH_DIR))
    try:
        cfg = dataclasses.replace(cfg, linelists=trim_linelists(cfg.linelists, lo - SYNTH_PAD - 10, hi + SYNTH_PAD + 10,
                                                                trim_dir))
        common = dict(cfg=cfg, atm=atm, wmin=lo - SYNTH_PAD, wmax=hi + SYNTH_PAD, nlte=NLTE)
        if MODE == "synth":
            jobs = [dict(common, broad=broad, profile=profile, **m) for m in models]
            print(f"{len(jobs)} synthes{'is' if len(jobs) == 1 else 'es'} over {hi - lo + 2 * SYNTH_PAD:.1f} A ...")
            with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), N_JOBS))) as ex:
                spectra = dict(zip([m["key"] for m in models], ex.map(synth_one, jobs)))
            flux = {k: CONT_SCALE * np.interp(wl, *spectra[k]) for k in spectra}
        else:
            fit, grid_fits, flux = run_fit(common, wl, fl, used, a0, broad, profile, cfg.snr, cfg.c12_c13, off)
    finally:
        shutil.rmtree(trim_dir, ignore_errors=True)
    cont_pixel = fit.pop("cont_pixel", None) if MODE == "fit" else None
    cont_scale = CONT_SCALE
    if MODE == "fit":                                    # fit["cont"] is a coefficient list; [0] is the level c
        cont_scale = float(fit["cont"][0]) if FIT["continuum"] else CONT_SCALE
    if MODE == "fit":                                    # the drawn models are those of the best fit
        abu_of = {"nominal": fit["A"], "band-": fit["A"] - off, "band+": fit["A"] + off, "without": WITHOUT}
        models = [dict(m, abu=abu_of.get(m["key"], m["abu"]), ratio=fit["ratio"], f_odd=fit["f_odd"])
                  for m in models if m["key"] in flux]
        a0, ratio_txt, fodd0 = fit["A"], (f"{fit['ratio']:g}" if fit["ratio"] is not None else "solar"), fit["f_odd"]
        write_csv(outdir / "chi2_curve.csv", fit.pop("evals"))
        name = grid_param()
        grid_shown = []                                  # SHOW_GRID_FITS: (model key, the grid fit), in grid order
        if grid_fits:
            g = GRIDS[name]
            for f in sorted(grid_fits, key=lambda f: f[g["key"]]):
                if "model" in f:
                    k = f"{g['key']} {f[g['key']]:g}"
                    flux[k] = f.pop("model")
                    models.append(dict(key=k, abu=f["A"], ratio=f["ratio"], f_odd=f["f_odd"]))
                    grid_shown.append((k, f))
            write_csv(outdir / f"{g['file']}.csv", [{k: f[k] for k in (g["key"], "A", "sigma", "chi2", "chi2_red", "dv_kms",
                                                                      "broad_kms")} for f in grid_fits])
            how = "refitted at each" if FIT["abundance"] else f"fixed at {fit['A']:.3f}"
            plot_grid_curve(outdir / f"{g['file']}.png", grid_fits, fit, name,
                            f"{SELECTED_STAR}  {lo:.0f}–{hi:.0f} Å: χ² against {g['label']} (A({ELEMENT}) {how})")

        def interval(key: str, fmt: str) -> str:
            """' +err_hi -err_lo (note)' of a grid parameter, or ' (note)', or ''."""
            return f"{grid_error_text(fit, key, fmt)} ({fit[f'{key}_note']})" if f"{key}_note" in fit else ""

        print(f"A({ELEMENT}) = {fit['A']:.3f} +/- {fit['sigma']:.3f}  [{ELEMENT}/Fe] = {xfe(fit['A']):+.3f}   "
              f"12C/13C = {ratio_txt}{interval('ratio', '.1f')}"
              + (f"   f_odd = {fit['f_odd']:.3f}{interval('f_odd', '.3f')}" if fit["f_odd"] is not None else ""))
        if FIT["continuum"] and fit.get("cont_method") != "median_clip":
            print(f"WARNING: cont_method = 'median_clip' fell back to the 'lsq' continuum: "
                  f"{str(fit.get('cont_method')).replace('lsq (median_clip failed: ', '').rstrip(')')}")
        print(f"  chi2_red {fit['chi2_red']:.2f}, RV {fit['dv_kms']:+.2f} km/s, broadening {fit['broad_kms']:.2f} km/s, "
              f"continuum {fit['cont']}  [{fit['stop_reason']}]")
        if FIT["abundance"] and abs(fit["A"] - cfg.babsma_abundance) > BABSMA_WARN:
            print(f"WARNING: A({ELEMENT}) moved {fit['A'] - cfg.babsma_abundance:+.2f} dex from the babsma value "
                  f"{cfg.babsma_abundance:.2f}: rerun with A_X = {fit['A']:.2f}")
        if fit["at_boundary"]:
            print("WARNING: the chi^2 minimum in A is not bracketed (search limit or MAX_SYNTH): see chi2_curve.csv")

    # chi^2 / rms per model
    stats = {}
    for k, f in flux.items():
        r = (fl - f)[used]
        stats[k] = dict(chi2_red=round(float(np.sum((r * cfg.snr) ** 2) / max(len(r), 1)), 3),
                        rms=round(float(np.sqrt(np.mean(r ** 2))), 5))
    for m in models:
        k = m["key"]
        print(f"  {k:12s} A({ELEMENT}) = {m['abu']:7.3f}  12C/13C = {m['ratio'] if m['ratio'] is not None else 'solar'!s:>6}"
              f"{fodd_txt(m['f_odd'], '  ')}  chi2_red = {stats[k]['chi2_red']:8.2f}  rms = {stats[k]['rms']:.4f}")

    # plot
    curves = [dict(flux=flux["nominal"], colour="black", lw=1.2,
                   label=f"A({ELEMENT}) = {a0:.2f} ([{ELEMENT}/Fe] = {xfe(a0):+.2f}), ¹²C/¹³C = {ratio_txt}"
                         f"{fodd_txt(fodd0, ', ')}")]
    if SHOW_WITHOUT:
        curves.append(dict(flux=flux["without"], colour="tab:orange", lw=0.9, ls="--", label=f"without {ELEMENT}",
                           resid=False))
    colours = iter(["tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"] * 3)
    for r in (EXTRA_RATIOS if MODE == "synth" else []):
        curves.append(dict(flux=flux[f"ratio {r:g}"], colour=next(colours), lw=0.9, label=f"¹²C/¹³C = {r:g}"))
    for a in EXTRA_ABUNDANCES:
        curves.append(dict(flux=flux[f"A {a:.2f}"], colour=next(colours), lw=0.9, ls="-.",
                           label=f"A({ELEMENT}) = {a:.2f} ([{ELEMENT}/Fe] = {xfe(a):+.2f})"))
    if MODE == "fit" and grid_shown:                     # the grid fits of SHOW_GRID_FITS, coloured along the grid
        import matplotlib
        cmap = matplotlib.colormaps["viridis"]
        g = GRIDS[grid_param()]
        for j, (k, f) in enumerate(grid_shown):
            curves.append(dict(flux=flux[k], colour=cmap(0.85 * j / max(len(grid_shown) - 1, 1)), lw=0.9, ls=(0, (4, 1.5)),
                               label=f"{g['label']} = {f[g['key']]:g}"
                                     + (f", A = {f['A']:.2f}" if FIT["abundance"] else "")
                                     + f"  (χ²_red {stats[k]['chi2_red']:.2f}; own fit {f['chi2_red']:.2f})"))
    band = np.vstack([flux["band-"], flux["band+"]]) if off else None
    if MODE == "synth":
        title = (f"{SELECTED_STAR}  {lo:.1f}–{hi:.1f} Å   Teff={teff:.0f} logg={logg:.2f} vmic={vmic:.2f} "
                 f"[Fe/H]={feh:+.2f}  {mode}   broad {broad:g} km/s {profile}   RV {RV_SHIFT:+.2f} km/s   "
                 f"cont ×{CONT_SCALE:g}   χ²_red {stats['nominal']['chi2_red']:.2f}")
    else:
        free = ", ".join(k for k, v in FIT.items() if v)
        title = (f"{SELECTED_STAR}  {lo:.1f}–{hi:.1f} Å  FIT ({free})   Teff={teff:.0f} logg={logg:.2f} vmic={vmic:.2f} "
                 f"[Fe/H]={feh:+.2f}  {mode}\nA({ELEMENT}) = {fit['A']:.3f} ± {fit['sigma']:.3f}   "
                 f"[{ELEMENT}/Fe] = {xfe(fit['A']):+.2f}   ¹²C/¹³C = {ratio_txt}{fodd_txt(fodd0, '   ')}   "
                 f"broad {fit['broad_kms']:.2f} km/s "
                 f"{profile}   RV {RV_SHIFT + fit['dv_kms']:+.2f} km/s   cont {fit['cont']}   χ²_red {fit['chi2_red']:.2f}")
    plot_region(outdir / "region.png", wl, fl, curves, band, f"A({ELEMENT}) ∓ {off:g} dex", used, title, cont_pixel, cont_scale)

    cols = {"wavelength": wl, "flux_obs": fl, "used": used.astype(int)}
    cols |= {f"flux_{k.replace(' ', '_')}": f for k, f in flux.items()}
    np.savetxt(outdir / "synth.csv", np.column_stack(list(cols.values())), delimiter=",", comments="",
               header=",".join(cols), fmt=["%.4f", "%.6f", "%d"] + ["%.6f"] * len(flux))
    summary = dict(
        star=SELECTED_STAR, region=REGION, label=LABEL.strip() or None, range=[lo, hi], element=ELEMENT, nlte=NLTE == "T", teff=teff, logg=logg, vmic=vmic,
        feh_atmosphere=feh, mass=mass, atmosphere=atm.atm.name, broadening=broad, broad_profile=profile,
        mode=MODE, rv_shift=RV_SHIFT, cont_scale=CONT_SCALE, A_nominal=a0, xfe_nominal=round(xfe(a0), 3),
        solar_abundance_scale="asp2007 (Turbospectrum default)", c12_c13=cfg.c12_c13,
        isotope_fractions=dict(cfg.isotope_fractions), f_odd=fodd0, molecules=molecules,
        abundance_overrides=dict(ABUNDANCE_OVERRIDES), other_abundances=others, exclude=[list(x) for x in EXCLUDE],
        include=[list(x) for x in INCLUDE] if INCLUDE else None,
        spectrum=str(cfg.spectrum_file), snr=cfg.snr, n_pixels=int(used.sum()),
        models={m["key"]: dict(A=m["abu"], c12_c13=m["ratio"], f_odd=m["f_odd"], **stats[m["key"]]) for m in models},
        runtime_s=round(time.time() - t0),
    )
    if MODE == "fit":
        summary["fit_free"] = dict(FIT)
        summary["fit_settings"] = dict(RATIO_GRID=list(RATIO_GRID) if FIT["c12_c13"] else None,
                                       F_ODD_GRID=list(F_ODD_GRID) if FIT["f_odd"] else None,
                                       SHOW_GRID_FITS=SHOW_GRID_FITS if SHOW_GRID_FITS == "all" else list(SHOW_GRID_FITS),
                                       A_HALF_RANGE=A_HALF_RANGE,
                                       RV_MAX=RV_MAX, BROAD_MAX=BROAD_MAX, CONT_ORDER=CONT_ORDER, CONT_PRIOR=CONT_PRIOR,
                                       MAX_SYNTH=MAX_SYNTH, A_babsma=cfg.babsma_abundance)
        summary["fit"] = dict(fit, xfe=round(xfe(fit["A"]), 4), rv_total_kms=round(RV_SHIFT + fit["dv_kms"], 3))
    (outdir / "summary.yaml").write_text(yaml.dump(summary, sort_keys=False))
    print(f"Plot: {outdir / 'region.png'}")
    from organise_synthesis import write_index           # the element's INDEX.csv, with this run in it
    print(f"Index: {write_index(outdir.parent.parent)}")


if __name__ == "__main__":
    main()
