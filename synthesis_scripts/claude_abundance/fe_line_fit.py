#!/usr/bin/env python3
"""
Library: fit every Fe line of a line list (NLTE Turbospectrum) for ONE model atmosphere.
The script to run is find_stellar_parameters (next to this file).

Needs numpy, scipy and pyyaml (matplotlib is optional and only used for plots). No pandas.
This one file also holds everything that used to be in ts_common.py: paths, yaml loading and
the babsma/bsyn/faltbon wrappers.

Usage:

    from fe_line_fit import fit_lines, analyze
    rows = fit_lines(lines, atm, cfg, spectrum, outdir)   # list of dicts, one per line
    info = analyze(rows)                                   # mean A(Fe I/II), slopes, ...

Per line:
  * the fit region is the line centre +/- FitSettings.half_window (0.4 A at 5000 A, scaled with the
    wavelength: window_ref_wavelength), so it contains continuum on
    both sides, or the bounds chi2_left / chi2_right given for that line in the line CSV (blank = default);
    all its pixels are fitted, neighbouring features included (fit_left/fit_right from the CSV are only
    drawn in the plots),
  * A(Fe) is found by a few bsyn runs + parabolic chi^2 minimisation (4-6 syntheses
    when warm-started from a previous result, ~6-8 from scratch),
  * at every trial abundance a small RV shift (fit_rv, else rv_fixed) and an extra broadening are refitted on the stored
    synthetic spectrum. The broadening is done by faltbon (Gaussian = profile 2 or radial-tangential =
    profile 3; free per line within broad_min..broad_max, or fixed for all lines with fit_broadening=False
    and FitSettings.broadening), the
    instrumental profile by faltbon too. The continuum is fixed at 1 unless
    FitSettings.fit_continuum is set; then it is either a least-squares scale refitted with the line
    (cont_method "lsq") or the clipped median of obs/synth over the continuum pixels, fixed before the
    abundance fit (cont_method "median_clip"),
  * the pixel noise is 1/SNR, with the SNR from `spectra: snr:` in stars.yaml (default 100),
  * sigma(A) comes from the chi^2 curvature (delta chi^2 = 1, rescaled by
    sqrt(reduced chi^2) if the fit is poor).

Lines are processed in parallel; each one works in its own scratch directory.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker process

import csv
import dataclasses
import multiprocessing
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize_scalar
from scipy.stats import linregress
from scipy.stats import sem

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

HOME = Path("~/NICO").expanduser()              # project root
CONFIG_DIR = HOME / "config"
RUNS_DIR = HOME / "runs"
SCRATCH_DIR = Path(tempfile.gettempdir())       # short paths: Fortran dislikes very long file names

TS_DIR = HOME / "Turbospectrum_NLTE_20.1"
TS_DATA = TS_DIR / "DATA"                       # symlinked as ./DATA in every scratch directory
BABSMA = TS_DIR / "exec-gf" / "babsma_lu"
BSYN = TS_DIR / "exec-gf" / "bsyn_lu"
FALTBON = TS_DIR / "Utilities" / "faltbon"

SOLAR_FE = 7.45          # A(Fe) of the Sun on the scale of the MARCS models and of Turbospectrum (abund_source
                         # 'asp2007' = Grevesse, Asplund & Sauval 2007): the atmosphere's [Fe/H] is relative to it.
                         # Used for A(Fe) <-> [Fe/H], the A(Fe) of the departure coefficients and the 'fe'
                         # reference scaling (where it cancels: the shift is A(Fe)_model - A(Fe)_reference)
DW = 0.01                # synthesis wavelength step [A]
SPHERICAL_RT = False     # bsyn 'SPHERICAL:' flag. Your old scripts use F, even with spherical MARCS models.
DEFAULT_VMIC = 1.0
C_KMS = 299792.458
FALTBON_PROFILE = {"gauss": 2, "radtan": 3}   # faltbon profile types of the extra broadening
MIN_BROAD_KMS = 0.1      # below this the extra broadening is skipped (kernel narrower than a pixel)
REFERENCE_ABUNDANCE_FILE = CONFIG_DIR / "reference_abundance.yaml"   # published A(X) per star (keys as stars.yaml)
SOLAR_GAS07 = {          # Grevesse, Asplund & Sauval (2007) solar A(X): the scale of the published [X/Fe] (checked: A(X) -
    "C": 8.39, "N": 7.78, "O": 8.66, "Mg": 7.53, "Si": 7.51, "Fe": 7.45,      # [X/Fe] - [Fe/H] of the reference file
    "Sr": 2.92, "Y": 2.21, "Zr": 2.58, "Ba": 2.17, "La": 1.13, "Ce": 1.70,     # gives these back) and of Turbospectrum's
    "Pr": 0.58, "Nd": 1.45, "Sm": 1.00, "Eu": 0.52, "Gd": 1.11, "Dy": 1.14,    # 'asp2007'
    "Er": 0.93, "Hf": 0.88, "Pb": 2.00,
}

ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
            "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
            "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()
ATOMIC_NUMBER = {el: z for z, el in enumerate(ELEMENTS, 1)}


def resolve_path(p) -> Path:
    """Absolute paths pass through; relative ones are taken relative to ~/NICO."""
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else HOME / p


def parse_atm_name(name: str) -> dict:
    """teff, logg, mass, geometry, feoh, alpha_fe from a MARCS file name."""
    out: dict = {}
    m = re.match(r"([sp])(\d+)_g([+-]\d+\.\d+)_m(\d+\.\d+)", name)
    if m:
        out.update(geometry=m[1], teff=float(m[2]), logg=float(m[3]), mass=float(m[4]))
    for key, tag in (("feoh", "z"), ("alpha_fe", "a")):
        m = re.search(rf"_{tag}([+-]\d+\.\d+)", name)
        if m:
            out[key] = float(m[1])
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class StarConfig:
    star: str
    raw: dict
    element: str
    Z: int
    model_atom: str
    atom_path: Path
    linelists: list
    no_fe_linelists: list | None   # `linelists` with the master atomic list(s) swapped for line_lists.yaml `no_Fe`
                                   # (hydrogen and molecular lists kept); None when line_lists.yaml has no `no_Fe`
    spectrum_file: Path | None
    line_file: Path
    rv: float
    snr: float
    inst_fwhm: float
    yaml_atm: Path | None
    yaml_dc: Path | None
    feoh: float | None
    alpha_fe: float | None
    vmic: float
    nlte_abundance: float | None
    # abundances of the other elements, see individual_abundances()
    reference_abundances: dict = field(default_factory=dict)  # element -> A(X) from reference_abundance.yaml
    reference_notes: dict = field(default_factory=dict)       # element -> `note` of that entry
    relative_abundances: dict = field(default_factory=dict)   # element -> [X/Fe] (relative_abundances in that file)
    reference_scaling: str = "absolute"                       # "absolute", "fe" or "xfe"
    c12_c13: float | None = None                              # 12C/13C (isotope_ratios: C12_C13); None: solar mix
    abundance_overrides: dict = field(default_factory=dict)   # element -> A(X), or None = scaled solar
    # set by element_line_fit.py (fits of other elements); the defaults leave the Fe pipeline exactly as it is
    isotope_fractions: dict = field(default_factory=dict)     # "Z.AAA" (e.g. "56.135") -> isotopic fraction, see isotope_block()
    babsma_abundance: float | None = None                     # A(fitted element) given to babsma (continuous opacity, electrons);
                                                              # None: scaled solar, from METALLICITY and ALPHA/Fe
    strip_fitted_lines: bool = False                          # the no-element profile uses the (trimmed) line lists with every
                                                              # line of the fitted element removed, see strip_element()


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def load_reference_abundances(star: str, path: Path = REFERENCE_ABUNDANCE_FILE) -> tuple[dict, dict]:
    """(element -> A(X), element -> note) of one star from the reference-abundance file. Entries that are null,
    or have a null value, are not measured and left out; a missing file or star gives empty dicts."""
    path = Path(path)
    if not path.exists():
        return {}, {}
    entry = (_load_yaml(path) or {}).get(star) or {}
    values, notes = {}, {}
    for el, v in (entry.get("abundances") or {}).items():
        if el not in ATOMIC_NUMBER:
            raise ValueError(f"{path}: unknown element {el!r} for {star}")
        if v is None or v.get("value") is None:
            continue
        values[el] = float(v["value"])
        if v.get("note"):
            notes[el] = str(v["note"])
    return values, notes


def load_relative_abundances(star: str, path: Path = REFERENCE_ABUNDANCE_FILE) -> dict:
    """element -> published [X/Fe] of one star (`relative_abundances` in the reference-abundance file). Null entries
    are left out; a missing file, star or block gives {}."""
    path = Path(path)
    if not path.exists():
        return {}
    entry = (_load_yaml(path) or {}).get(star) or {}
    values = {}
    for el, v in (entry.get("relative_abundances") or {}).items():
        if el not in SOLAR_GAS07:
            raise ValueError(f"{path}: no solar A({el}) in SOLAR_GAS07 for [{el}/Fe] of {star}")
        if v is None or v.get("value") is None:
            continue
        values[el] = float(v["value"])
    return values


def load_c12_c13(star: str, path: Path = REFERENCE_ABUNDANCE_FILE) -> float | None:
    """12C/13C of one star (`isotope_ratios: C12_C13` in the reference-abundance file), or None if not given."""
    path = Path(path)
    if not path.exists():
        return None
    entry = (_load_yaml(path) or {}).get(star) or {}
    ratio = (entry.get("isotope_ratios") or {}).get("C12_C13")
    if ratio is None:
        return None
    if float(ratio) <= 0:
        raise ValueError(f"{path}: C12_C13 must be positive for {star}, not {ratio!r}")
    return float(ratio)


def isotope_block(c12_c13: float | None, fractions: dict[str, float] | None = None) -> str:
    """bsyn 'ISOTOPES' block, or '' for Turbospectrum's default mixtures (makeabund.f).
    c12_c13 sets the carbon isotopes (fractions of 12C and 13C; default 12C/13C ~ 89): the 12CH/13CH,
    12C12C/12C13C/13C13C, 12CN/13CN ... strengths of the molecular line lists; atomic C lines are not affected.
    `fractions` ("Z.AAA": fraction, e.g. "56.135": 0.0659) sets any other isotope: it scales the lines of the species
    blocks with that isotope code (e.g. '56.135' in the line list)."""
    entries = []
    if c12_c13 is not None:
        f13 = 1.0 / (1.0 + c12_c13)
        entries += [f"6.012 {1.0 - f13:.5f}", f"6.013 {f13:.5f}"]
    entries += [f"{iso} {f:.5f}" for iso, f in (fractions or {}).items()]
    if not entries:
        return ""
    return f"'ISOTOPES : ' '{len(entries)}'\n" + "\n".join(entries) + "\n"


def individual_abundances(cfg: StarConfig, feoh: float) -> dict[str, float]:
    """A(X) (log eps, H = 12) given to Turbospectrum for the elements other than the fitted one, ordered by Z.
    Elements not listed stay at the scaled-solar value of the model (METALLICITY = feoh, ALPHA/Fe on top).
    Lowest to highest priority:
      1. cfg.reference_abundances (reference_abundance.yaml), with cfg.reference_scaling
           "absolute": A(X) as published,
           "fe":       A(X) shifted by feoh - [Fe/H]_reference, i.e. the published [X/Fe] is kept;
           "xfe":      A(X) = A(X)_sun (SOLAR_GAS07) + feoh + [X/Fe], from the published [X/Fe] themselves
                       (cfg.relative_abundances); an element with an A(X) but no [X/Fe] (Ba) is taken as in "fe";
         Fe itself is never taken from there: it follows the model metallicity. C is treated like every other
         element (there is no separate C setting in stars.yaml),
      2. cfg.abundance_overrides: a value, or None to put the element back to scaled solar.
    The fitted element (cfg.element) is always left out: LineSynth adds its trial value."""
    ref = dict(cfg.reference_abundances)
    if cfg.reference_scaling in ("fe", "xfe") and ref:
        if "Fe" not in ref:
            raise ValueError(f"{cfg.star}: reference_scaling {cfg.reference_scaling!r} needs a reference A(Fe)")
        shift = feoh - (ref["Fe"] - SOLAR_FE)
        ref = {el: a + shift for el, a in ref.items()}
    elif cfg.reference_scaling not in ("absolute", "fe", "xfe"):
        raise ValueError(f"reference_scaling must be 'absolute', 'fe' or 'xfe', not {cfg.reference_scaling!r}")
    if cfg.reference_scaling == "xfe":
        if ref and not cfg.relative_abundances:
            raise ValueError(f"{cfg.star}: reference_scaling 'xfe' needs relative_abundances in the reference file")
        ref |= {el: SOLAR_GAS07[el] + feoh + xfe for el, xfe in cfg.relative_abundances.items()}
    ref.pop("Fe", None)
    for el, a in cfg.abundance_overrides.items():
        if el not in ATOMIC_NUMBER:
            raise ValueError(f"abundance override for unknown element {el!r}")
        if a is None:
            ref.pop(el, None)
        else:
            ref[el] = float(a)
    ref.pop(cfg.element, None)
    return dict(sorted(ref.items(), key=lambda kv: ATOMIC_NUMBER[kv[0]]))


def load_star_config(star: str) -> StarConfig:
    stars = _load_yaml(CONFIG_DIR / "stars.yaml")
    stars = stars.get("stars", stars)
    if star not in stars:
        raise SystemExit(f"{star!r} not in stars.yaml. Available: {list(stars)}")
    s = stars[star]
    syn = s["synthesis"]
    spectra = s.get("spectra") or {}
    if syn.get("abu_c") is not None:
        raise ValueError(f"{star}: `abu_c` in stars.yaml is no longer read; put C in reference_abundance.yaml "
                         "(or use ABUNDANCE_OVERRIDES) and remove abu_c")

    nlte_cfg = _load_yaml(CONFIG_DIR / "nlte.yaml")
    ll_cfg = _load_yaml(CONFIG_DIR / "line_lists.yaml")
    elt = syn["NLTE_element"]
    el = nlte_cfg["element"][elt]

    master = [resolve_path(p) for p in ll_cfg["master"]]
    molecular = [resolve_path(p) for mol in syn.get("molecular_line_lists") or [] for p in ll_cfg["molecular"][mol]]
    linelists = master + molecular
    no_fe_linelists = None
    if ll_cfg.get("no_Fe"):            # Fe-free atomic list: replaces every non-hydrogen master list
        no_fe_linelists = ([p for p in master if is_hydrogen_linelist(p)]
                           + [resolve_path(p) for p in ll_cfg["no_Fe"]] + molecular)

    normalized = [p for p in (spectra.get("normalized") or []) if p]
    dc_dir = syn.get("departure_coefficients_path")
    dc = syn.get("departure_coefficients")
    atm = syn.get("model_atmosphere")
    parsed = parse_atm_name(Path(atm).name) if atm else {}
    ref_values, ref_notes = load_reference_abundances(star)

    return StarConfig(
        star=star,
        raw=s,
        element=elt,
        Z=int(el["atomic_number"]),
        model_atom=el["model_atom"],
        atom_path=Path(el["model_atom_path"]),
        linelists=linelists,
        no_fe_linelists=no_fe_linelists,
        spectrum_file=HOME / normalized[0] if normalized else None,
        line_file=(HOME / s["selected_lines"] if s.get("selected_lines")
                   else HOME / "data" / "selected_lines" / star / "fe_kept_lines.csv"),
        rv=float(spectra.get("rv") or 0.0),
        snr=float(spectra.get("snr") or 100.0),
        inst_fwhm=float(spectra.get("instrument_fwhm") or -3.0),   # faltbon convention: <0 means km/s
        yaml_atm=HOME / atm if atm else None,
        yaml_dc=(HOME / dc_dir / dc if dc_dir else HOME / dc) if dc else None,
        feoh=float(syn["feoh"]) if syn.get("feoh") is not None else parsed.get("feoh"),
        alpha_fe=float(syn["alpha_fe"]) if syn.get("alpha_fe") is not None else parsed.get("alpha_fe"),
        vmic=float(syn.get("vmic") or DEFAULT_VMIC),
        nlte_abundance=float(syn["NLTE_abundance"]) if syn.get("NLTE_abundance") is not None else None,
        reference_abundances=ref_values,
        reference_notes=ref_notes,
        relative_abundances=load_relative_abundances(star),
        c12_c13=load_c12_c13(star),
    )


@dataclass(frozen=True)
class AtmosphereSpec:
    atm: Path
    dc: Path
    feoh: float
    alpha_fe: float
    vmic: float
    teff: float | None = None      # informational only
    logg: float | None = None


@dataclass(frozen=True)
class NLTESpecies:
    """One NLTE element of nlte_infofile.dat when LineSynth gets a list instead of the fitted element (e.g. H for the
    Balmer lines); bsyn computes the elements that are not listed in LTE."""
    Z: int
    element: str
    model_atom: Path               # the model atom file
    dc: Path                       # its departure coefficients (ascii), on the log tau500 scale of the atmosphere


# ---------------------------------------------------------------------------
# Turbospectrum wrappers
# ---------------------------------------------------------------------------

def run_program(program: Path, input_text: str, log_file: Path, cwd: Path) -> None:
    with log_file.open("a") as fh:
        try:
            subprocess.run([str(program)], input=input_text, text=True, stdout=fh,
                           stderr=subprocess.STDOUT, check=True, cwd=cwd)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{program.name} exited with {exc.returncode} (log: {log_file})") from exc


class LineSynth:
    """babsma once for [wmin, wmax], then bsyn + faltbon per abundance (cached)."""

    def __init__(self, cfg: StarConfig, atm: AtmosphereSpec, wmin: float, wmax: float,
                 workdir: Path, log: Path, nlte_species: list[NLTESpecies] | None = None):
        """nlte_species: the elements of nlte_infofile.dat; None = the fitted element alone (cfg, atm.dc)."""
        self.cfg, self.atm = cfg, atm
        self.wmin, self.wmax = round(wmin, 3), round(wmax, 3)
        self.workdir, self.log = workdir, log
        self.n_runs = 0
        self.abundances = individual_abundances(cfg, atm.feoh)
        self._cache: dict = {}
        self._bcache: dict = {}

        workdir.mkdir(parents=True, exist_ok=True)
        if not (workdir / "DATA").exists():
            (workdir / "DATA").symlink_to(TS_DATA)
        self.opac = workdir / "cont.opac"
        self.nlte_info = workdir / "nlte_infofile.dat"
        if nlte_species is None:
            self.nlte_info.write_text(
                "#\n# path for model atom files\n"
                f"{cfg.atom_path}/\n"
                "# path for departure files\n"
                f"{atm.dc.parent}/\n"
                f"{cfg.Z} '{cfg.element}' 'nlte' '{cfg.model_atom}' '{atm.dc.name}' 'ascii'\n"
            )
        else:
            # bsyn reads every model atom from one directory and every DC file from one directory: link them into nlte/
            ndir = workdir / "nlte"
            ndir.mkdir(exist_ok=True)
            entries = []
            for s in nlte_species:
                atom, dc = ndir / f"{s.element}.atom", ndir / f"{s.element}_dc.dat"
                for link, target in ((atom, s.model_atom), (dc, s.dc)):
                    if not Path(target).exists():
                        raise FileNotFoundError(target)
                    link.unlink(missing_ok=True)
                    link.symlink_to(Path(target).resolve())
                entries.append(f"{s.Z} '{s.element}' 'nlte' '{atom.name}' '{dc.name}' 'ascii'\n")
            self.nlte_info.write_text("#\n# path for model atom files\n" f"{ndir}/\n"
                                      "# path for departure files\n" f"{ndir}/\n" + "".join(entries))
        run_program(BABSMA, self._babsma_input(), log, workdir)

    def _individual_abundances(self, fe: float | None = None) -> str:
        """The 'INDIVIDUAL ABUNDANCES' block (absolute log eps, H = 12) shared by babsma and bsyn: the fitted
        element (the trial value, bsyn only) and every element of individual_abundances() (reference file,
        overrides; both, so that the continuous opacity and molecular equilibrium of babsma agree with the
        line synthesis). Elements that are not listed are left at the scaled-solar value."""
        pairs = [(ATOMIC_NUMBER[el], a) for el, a in self.abundances.items()]
        if fe is not None:
            pairs = sorted(pairs + [(self.cfg.Z, fe)])
        if not pairs:
            return ""
        return f"'INDIVIDUAL ABUNDANCES:'   '{len(pairs)}'\n" + "".join(f"{z}  {v:.4f}\n" for z, v in pairs)

    def _babsma_input(self) -> str:
        a = self.atm
        return f"""\
'LAMBDA_MIN:'  '{self.wmin}'
'LAMBDA_MAX:'  '{self.wmax}'
'LAMBDA_STEP:' '{DW}'
'MODELINPUT:' '{a.atm}'
'MARCS-FILE:' '.false.'
'MODELOPAC:' '{self.opac}'
'METALLICITY:'    '{a.feoh}'
'ALPHA/Fe   :'    '{a.alpha_fe}'
'HELIUM     :'    '0.00'
'R-PROCESS  :'    '0.00'
'S-PROCESS  :'    '0.00'
{self._individual_abundances(self.cfg.babsma_abundance)}'XIFIX:' 'T'
{a.vmic}
"""

    def _bsyn_input(self, abu: float, nlte: str, result: Path, linelists: list | None = None) -> str:
        a, c = self.atm, self.cfg
        linelists = c.linelists if linelists is None else linelists
        return f"""\
'NLTE :'          {nlte}
'NLTEINFOFILE:'   '{self.nlte_info}'
'LAMBDA_MIN:'     '{self.wmin}'
'LAMBDA_MAX:'     '{self.wmax}'
'LAMBDA_STEP:'    '{DW}'
'INTENSITY/FLUX:' 'Flux'
'MODELOPAC:' '{self.opac}'
'RESULTFILE :' '{result}'
'METALLICITY:'    '{a.feoh}'
'ALPHA/Fe   :'    '{a.alpha_fe}'
'HELIUM     :'    '0.00'
'R-PROCESS  :'    '0.00'
'S-PROCESS  :'    '0.00'
{self._individual_abundances(abu)}{isotope_block(c.c12_c13, c.isotope_fractions)}'NFILES   :' '{len(linelists)}'
""" + "\n".join(str(p) for p in linelists) + f"""
'SPHERICAL:'  '{"T" if SPHERICAL_RT else "F"}'
  30
  300.00
  15
  1.30
"""

    @staticmethod
    def _faltbon_input(spec: Path, out: Path, fwhm: float, profile: int) -> str:
        """fwhm < 0: km/s, > 0: mA. profile 2 = Gaussian (FWHM), 3 = radial-tangential (zeta_RT = 1.433 x FWHM)."""
        return f"""\
{spec}
{out}
{fwhm}  FWHM OF CONVOLU.PROFILE=  MILLIANGSTROM, OR KM/S IF < 0.
{profile} PROFILE TYPE=                (1=EXP, 2=GAUSS, 3=RAD-TAN, 4=ROT)
2 FLUX-SCALE = (1=REL.FLUX,  2=ABS.FLUX))
1 NBIN = (1 = NO IN BIN )
"""

    def __call__(self, abu: float, nlte: str = "T", variant: str = ""):
        """Synthetic spectrum at A(Fe) = abu after the instrumental profile. variant "noFe": with
        cfg.no_fe_linelists (no Fe lines, same babsma opacities and the same A(Fe) in bsyn's equilibrium)."""
        key = (round(float(abu), 4), nlte, variant)
        if key not in self._cache:
            stem = f"A{key[0]:.4f}_{nlte}" + (f"_{variant}" if variant else "")
            spec, cvl = self.workdir / f"{stem}.spec", self.workdir / f"{stem}.cvl"
            if variant not in ("", "noFe"):
                raise ValueError(f"unknown synthesis variant {variant!r}")
            if variant == "noFe" and not self.cfg.no_fe_linelists:
                raise ValueError("no `no_Fe` line list in line_lists.yaml")
            lls = self.cfg.no_fe_linelists if variant == "noFe" else None
            run_program(BSYN, self._bsyn_input(key[0], nlte, spec, lls), self.log, self.workdir)
            run_program(FALTBON, self._faltbon_input(spec, cvl, self.cfg.inst_fwhm, 2), self.log, self.workdir)
            self._cache[key] = np.loadtxt(cvl, usecols=(0, 1), unpack=True)
            self.n_runs += 1
        return self._cache[key]

    def broadened(self, abu: float, nlte: str, broad: float, profile: str, variant: str = ""):
        """The synthetic spectrum (after the instrumental profile) with the extra broadening on top, done by
        faltbon: `broad` is its FWHM argument in km/s (Gaussian FWHM, or 1/1.433 of zeta_RT for "radtan")."""
        wl, fl = self(abu, nlte, variant)
        if broad < MIN_BROAD_KMS:
            return wl, fl
        key = (round(float(abu), 4), nlte, profile, round(float(broad), 3), variant)
        if key not in self._bcache:
            stem = f"A{key[0]:.4f}_{nlte}" + (f"_{variant}" if variant else "")
            out = self.workdir / f"{stem}_{profile}_{key[3]:.3f}.bro"
            run_program(FALTBON, self._faltbon_input(self.workdir / f"{stem}.cvl", out, -key[3],
                                                     FALTBON_PROFILE[profile]), self.log, self.workdir)
            self._bcache[key] = np.loadtxt(out, usecols=(0, 1), unpack=True)
            out.unlink()
        return self._bcache[key]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least squares y = a + b x. Returns slope, intercept, standard error of the slope."""
    r = linregress(x, y)
    return float(r.slope), float(r.intercept), float(r.stderr)


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], float)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class FitSettings:
    n_jobs: int = 8                # parallel lines (you have 8 physical cores)
    window_ref_wavelength: float | None = 5000.0  # half_window applies at this wavelength and scales with lambda
                                   # (constant in velocity, like the line widths: 0.4 A at 5000 A = +/-24 km/s ->
                                   # 0.52 A at 6500 A, 0.71 A at 8800 A); None: half_window in A everywhere
    half_window: float = 0.4       # default fit region = line centre +/- this [A] (per line overridden by the
                                   # chi2_left / chi2_right columns of the line CSV)
    synth_pad: float = 1.0         # synthesis range extends this far [A] beyond the fit window (RV shift and
                                   # broadening kernel need margin)
    a_step_first: float = 0.30     # initial A(Fe) bracket half-width, no previous result [dex]
    a_step_warm: float = 0.15      # ... when warm-started from a previous result
    a_tol: float = 0.004           # stop when the parabola minimum moves less than this [dex] ...
    a_local: float = 0.05          # ... and both neighbours of the best point are within this [dex]: the final
                                   # parabola (A and sigma) must come from points close to the minimum. chi2(A) is
                                   # not a parabola over 0.3-0.6 dex; without this the vertex could land on the
                                   # best point by chance (Fe1 4802.88 in HD2454: 6.871 reported, 6.94 true)
    a_half_range: float = 1.5      # A(Fe) is confined to a_guess +/- this
    max_synth: int = 20            # hard cap on bsyn runs per line; lines that reach it are reported
                                   # (stop_reason = max_synth in lines.csv, a note in the printout and overview)
    fit_rv: bool = True            # True: fit a small RV shift per line (absorbs line-list wavelength errors)
    rv_max: float = 3.0            # km/s, search limit when fitted
    rv_fixed: float = 0.0          # km/s, the shift applied to every line when fit_rv is False (on top of the
                                   # star's `rv` from stars.yaml)
    # which pixels enter chi^2 (the plots and bestfit.csv always show the whole +/- half_window window);
    # all pixels of the region are used, nothing is masked
    fit_region: str = "window"     # "window": +/- half_window around the line centre
                                   # "line":   fit_left..fit_right from the line CSV
                                   # "core":   +/- core_half_width around the line centre
    core_half_width: float = 0.04  # [A]
    # extra broadening (macroturbulence etc.) on top of the instrumental profile, done by faltbon; the number
    # is faltbon's FWHM argument in km/s
    broad_profile: str = "radtan"  # "radtan": radial-tangential macroturbulence (faltbon profile 3, zeta_RT =
                                   # 1.433 x the number); "gauss": Gaussian (faltbon profile 2, the number is
                                   # the FWHM). With a Gaussian the observed cores of HD196944 come out
                                   # deeper than the model and the shoulders higher (a W in the residuals);
                                   # rad-tan removes that.
    fit_broadening: bool = True    # True: fitted per line within [broad_min, broad_max]
    broadening: float = 5.5        # km/s, the value used for every line when fit_broadening is False (same
                                   # meaning as the fitted number; median of the HD196944 fits is about 5.7)
    broad_min: float = 0.0
    broad_max: float = 12.0        # values at the limit mean the fit is trying to absorb something else (look
                                   # at the line). Lower it if you use a broader instrumental profile.
    # continuum
    fit_continuum: bool = False    # False: continuum fixed at 1 (trust the normalisation)
    cont_scale: float = 1.0        # continuum scale to take if the continuum is not fitted.
    cont_order: int = 0            # if fitted - 0: scale only, 1: scale + slope
    cont_prior: float = 0.01       # if fitted - sigma of a Gaussian prior on the local continuum (scale 1,
                                   # slope 0); <= 0 leaves it free. A free scale absorbs profile mismatches
                                   # when a window has little continuum.
    cont_method: str = "lsq"       # if fitted - how the local continuum scale c is found:
                                   # "lsq": least-squares scale (cont_order, cont_prior) on the fit-region
                                   #        pixels, line core included, refitted at every trial A(Fe) (the
                                   #        continuum-abundance correlation then sits in sigma(A))
                                   # "median_clip": c from continuum pixels only, then FIXED for the A(Fe) fit:
                                   #        candidates = pixels of the whole window where the synthetic depth
                                   #        1 - model < cont_depth_max (model at a_guess with its fitted RV and
                                   #        broadening); c = median(obs / model) over them, iteratively clipping
                                   #        obs/model - c < -cont_clip_low*noise (unmodelled absorption: tellurics,
                                   #        missing lines) and > +cont_clip_high*noise (cosmics), noise = robust MAD
                                   #        of the candidates. Its error, sigma_c = 1.2533 noise / sqrt(n), is
                                   #        propagated into sigma(A) (column sigma_cont). Falls back to "lsq" (and
                                   #        says so in cont_method of lines.csv) when fewer than cont_min_pixels
                                   #        survive or more than cont_max_clip_frac of the candidates are clipped.
                                   #        Continuum pixels are drawn in fit.png, overview.png and review_fits.py.
    cont_depth_max: float = 0.005  # median_clip: candidate continuum pixel if the synthetic depth is below this
    cont_clip_low: float = 3.0     # median_clip: clip pixels this many noise sigma below the continuum ...
    cont_clip_high: float = 4.0    # ... and this many above it
    cont_clip_iter: int = 3        # median_clip: maximum clipping iterations (stops earlier when nothing changes)
    cont_clip_grow: int = 1        # median_clip: also drop this many pixels on each side of a run of >= 2
                                   # clipped pixels (the shallow wings of a telluric / unmodelled line are below
                                   # the clip threshold; single noise outliers are not grown)
    cont_noise_floor: float = 0.002  # median_clip: lower limit of the clipping noise (a MAD from few pixels can be
                                   # tiny; normalisation is not better than this anyway)
    cont_mask_clipped: bool = True # median_clip: also leave the clipped pixels out of chi^2 (the synthesis says
                                   # continuum, the data say absorption: telluric or a missing line)
    cont_min_pixels: int = 10      # median_clip: fall back to "lsq" with fewer surviving pixels ...
    cont_max_clip_frac: float = 0.5  # ... or when more than this fraction of the candidates was clipped (the median
                                   # breaks down at 0.5)
    assign_nlte_levels: bool = True  # NLTE: give the selected lines missing model-atom level numbers (all Fe II
                                   # lines, a few Fe I) by energy, see "NLTE level identification" below
    no_fe_profile: bool = True     # also synthesise every line region with A(Fe) = no_fe_abundance (one extra bsyn run
                                   # per line) and show it, with the same broadening / RV shift / continuum as the
                                   # best fit, as the "no Fe" profile: whatever absorbs there is not iron (blends)
    no_fe_method: str = "auto"     # how that profile removes the iron lines:
                                   # "linelist":  bsyn with line_lists.yaml `no_Fe` (an atomic list without Fe lines)
                                   #              in place of the master atomic list, at the best-fit A(Fe): the
                                   #              ionisation / molecular balance and electron pressure stay those
                                   #              of the fit, so the blends are shown at their true strength
                                   # "abundance": the old trick, A(Fe) = no_fe_abundance with the full line lists
                                   # "auto":      "linelist" if line_lists.yaml has `no_Fe`, else "abundance"
    no_fe_abundance: float = -20.0 # log eps(Fe) of the "abundance" method. Note that bsyn recomputes the gas
                                   # pressure with Fe removed, so other lines change slightly (see lines.csv: nofe_*)
    abund_band: bool = True        # also synthesise every line at the best-fit A(Fe) -/+ abund_band_offset (two extra
                                   # bsyn runs per line), with the same broadening / RV shift / continuum as the best
                                   # fit, and shade the region between them in fit.png, overview.png and review_fits.py
    abund_band_offset: float = 0.2   # [dex]
    trim_linelists: bool = True    # give bsyn per-line copies of the line lists that only contain lines within
                                   # trim_margin of the synthesis range: ~3x faster per synthesis, identical
                                   # spectra (tested next to Mg b and the Ca II triplet). Hydrogen list untouched.
    trim_margin: float = 10.0      # [A]
    keep_synth: bool = True        # keep the synthetic spectra of every trial abundance in lines/<line>/synth/
                                   # (A<abund>_<T|F>.spec: bsyn output; .cvl: after the instrumental profile)
                                   # and the chi^2 at each of them in lines/<line>/chi2_curve.csv
    keep_files: bool = False       # keep all Turbospectrum scratch files of every line (incl. ~100 MB of log)
    make_plots: bool = True
    # line selection used by analyze()
    min_ep: float | None = 1.4     # drop lines with excitation potential < this [eV] (Fe I and Fe II; None or 0 = no
                                   # cut). Low-EP Fe I lines carry the largest 1D LTE (3D/NLTE) errors in metal-poor
                                   # giants, and with their lever arm in the A-EP slope they bias Teff. Applied after
                                   # the fit, so the lines are still fitted and shown (as rejected) in the plots
    max_misfit: float | None = 0.07  # drop lines whose misfit > this (None = no cut). misfit = sqrt(rms_resid^2 -
                                   # noise^2) / line_depth: the systematic rms residual in the fit region, beyond
                                   # the noise, as a fraction of the line depth. Unlike chi2 it does not punish
                                   # deep lines for the same relative error. noise is measured per line from its
                                   # continuum pixels (model > 0.99, robust MAD), else taken from nearby lines.
    chi2_factor: float | None = None  # optional old cut: drop lines with chi2_red > max(chi2_factor * median, 1).
                                   # chi2 grows with the line depth for the same relative error; off by default
    sigma_clip: bool = True        # False: no sigma clipping of the Fe I lines (all lines that pass the quality
                                   # cuts are used; Fe II is never clipped)
    clip_sigma: float = 2.5        # clipping threshold (sigma of the residuals of the A = c + a*EP + b*REW fit)


# ---------------------------------------------------------------------------
# Input files
# ---------------------------------------------------------------------------

_NUMERIC = ("wavelength", "min_flux", "voigt_fit_depth", "voigt_fit_sigma", "voigt_fit_gamma",
            "voigt_fit_shift", "voigt_fit_area", "fit_left", "fit_right", "excitation_potential")


def load_lines(path: Path, required: tuple[str, ...] = _NUMERIC) -> list[dict]:
    """The selected-lines CSV as a list of dicts (numbers converted, plus `ion` and `line_id`, e.g. Fe1_4891.4921).
    The optional columns chi2_left / chi2_right (absolute wavelengths, A) set the fit region of a line by hand; both
    blank or missing = None = the default region. Numeric columns that are not in `required` are nan when missing
    or blank."""
    rows = []
    with Path(path).open(newline="") as f:
        for raw in csv.DictReader(f):
            r = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
            for k in _NUMERIC:
                r[k] = float(r[k]) if (k in required or r.get(k)) else np.nan
            r["ion"] = int(r["species"].split()[1])
            r["line_id"] = f"{r['species'].split()[0]}{r['ion']}_{r['wavelength']:.4f}"
            lo, hi = r.get("chi2_left", ""), r.get("chi2_right", "")
            if bool(lo) != bool(hi):
                raise ValueError(f"{r['line_id']}: give both chi2_left and chi2_right, or neither ({path})")
            r["chi2_left"], r["chi2_right"] = (float(lo), float(hi)) if lo else (None, None)
            if lo and not float(lo) < r["wavelength"] < float(hi):
                raise ValueError(f"{r['line_id']}: chi2_left < line wavelength < chi2_right is required ({path})")
            rows.append(r)
    return rows


def half_window_at(wavelength: float, s: "FitSettings") -> float:
    """The default half-width of the window at this wavelength: half_window scaled by lambda / window_ref_wavelength
    (constant in velocity), or half_window itself when window_ref_wavelength is None."""
    if s.window_ref_wavelength:
        return s.half_window * wavelength / s.window_ref_wavelength
    return s.half_window


def set_line_region(path: Path, line_id: str, lo: float | None, hi: float | None) -> None:
    """Write the manual fit region (chi2_left / chi2_right) of one line into the selected-lines CSV; lo = hi = None
    clears it (blank cells = default region). Every other cell, the column order and the line endings (CRLF or
    LF) are kept; the two columns are appended if the file does not have them yet."""
    path = Path(path)
    raw = path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw[:4096] else "\n"
    rows = list(csv.reader(raw.decode().splitlines()))
    head = [h.strip() for h in rows[0]]
    for col in ("chi2_left", "chi2_right"):
        if col not in head:
            head.append(col)
            rows[0].append(col)
            for r in rows[1:]:
                r.append("")
    iw, isp, il, ir = head.index("wavelength"), head.index("species"), head.index("chi2_left"), head.index("chi2_right")
    hits = [r for r in rows[1:] if r and f"{r[isp].split()[0]}{int(r[isp].split()[1])}_{float(r[iw]):.4f}" == line_id]
    if len(hits) != 1:
        raise ValueError(f"{line_id}: found {len(hits)} rows in {path}")
    row = hits[0]
    while len(row) < len(head):
        row.append("")
    if lo is None:
        row[il] = row[ir] = ""
    else:
        if not lo < float(row[iw]) < hi:
            raise ValueError(f"{line_id}: the region {lo}..{hi} must contain the line ({float(row[iw])})")
        row[il], row[ir] = f"{lo:.3f}", f"{hi:.3f}"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        csv.writer(f, lineterminator=eol).writerows(rows)
    tmp.replace(path)


def line_region(row: dict, s: "FitSettings") -> tuple[float, float, float, float, str]:
    """(window_lo, window_hi, fit_lo, fit_hi, source) of a line. The window is what is observed, plotted and
    synthesised (centre +/- half_window_at(), widened if a manual region reaches further); the fit bounds are the
    pixels that enter chi^2: the manual chi2_left / chi2_right if set, else per settings.fit_region."""
    w = row["wavelength"]
    half = half_window_at(w, s)
    lo, hi = w - half, w + half
    if row.get("chi2_left") is not None:
        return min(lo, row["chi2_left"]), max(hi, row["chi2_right"]), row["chi2_left"], row["chi2_right"], "manual"
    if s.fit_region == "line":
        return lo, hi, row["fit_left"], row["fit_right"], "fit_region=line"
    if s.fit_region == "core":
        return lo, hi, w - s.core_half_width, w + s.core_half_width, "fit_region=core"
    return lo, hi, lo, hi, "default"


def line_flags_path(cfg: StarConfig) -> Path:
    """The star's manual line flags (line_id: reason), next to its selected-lines CSV."""
    return cfg.line_file.with_name(f"{cfg.element.lower()}_line_flags.yaml")


def is_reject(reason: str) -> bool:
    """A flag whose reason starts with "reject" removes the line from the means and slopes; any other reason is
    only a note (the line is marked, but used like any other line)."""
    return str(reason).strip().lower().startswith("reject")


def load_line_flags(path: Path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        return {}
    return {str(k): str(v) for k, v in (yaml.safe_load(path.read_text()) or {}).items()}


def save_line_flags(path: Path, flags: dict[str, str]) -> None:
    header = ("# Manual notes on lines, line_id: reason. Written by review_fits.py; can also be edited by hand.\n"
              "#   any reason              -> flagged: marked with an orange square / note, but used like any other line\n"
              "#   reason starting 'reject' -> rejected by hand: left out of the means and slopes\n"
              "#   e.g.  Fe1_6518.3657: 'reject: bad atomic data'     Fe1_5079.7397: 'strong blend'\n")
    body = yaml.safe_dump(dict(sorted(flags.items())), sort_keys=False, allow_unicode=True) if flags else ""
    Path(path).write_text(header + body)


def _is_number(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


def load_spectrum(path: Path, rv: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Normalised spectrum from a text/CSV file: a wavelength and a flux column, header optional.
    Columns are picked by header name (wave/lambda/wl; a normalised-flux column such as `normed_flux` is
    preferred over a plain `flux` column, which may hold raw counts), otherwise the first two."""
    head, head_idx = "", 0
    with Path(path).open() as f:
        for i, line in enumerate(f):
            s = line.strip()
            if s and not s.startswith("#"):
                head, head_idx = s, i
                break
    delim = "," if "," in head else (";" if ";" in head else None)     # None: any whitespace
    toks = [t.strip() for t in (head.split(delim) if delim else head.split())]
    has_header = not (len(toks) >= 2 and _is_number(toks[0]) and _is_number(toks[1]))
    names = [t.lower() for t in toks] if has_header else []

    def pick(keys, default):
        return next((i for i, n in enumerate(names) if any(k in n for k in keys)), default)

    wl_i, fl_i = pick(("wave", "lambda", "wl"), 0), pick(("norm",), pick(("flux",), 1))
    wl, fl = np.loadtxt(path, delimiter=delim, comments="#", skiprows=head_idx + (1 if has_header else 0),
                        usecols=(wl_i, fl_i), unpack=True)
    print(f"spectrum {Path(path).name}: {len(wl)} pixels, using columns "
          f"{names[wl_i] if names else wl_i} (wavelength) and {names[fl_i] if names else fl_i} (flux)")
    order = np.argsort(wl)
    return wl[order] / (1.0 + rv / C_KMS), fl[order]


# ---------------------------------------------------------------------------
# Fitting one line
# ---------------------------------------------------------------------------

@dataclass
class Data:
    mid: float
    half: float
    wl: np.ndarray
    fl: np.ndarray
    sig: np.ndarray


def model_and_chi2(wl_syn, fl_syn, d: Data, dv: float, order: int | None, prior: float, scale: float = 1.0):
    """Synthetic (already broadened) -> RV shift -> best continuum scale -> chi^2.
    order None: continuum fixed at `scale` (1 unless cont_method = "median_clip"). `prior` > 0 adds a Gaussian
    prior (scale = 1 +/- prior, higher terms = 0 +/- prior) to the continuum."""
    m = np.interp(d.wl / (1.0 + dv / C_KMS), wl_syn, fl_syn)
    if order is None:
        m = m * scale
        return float(np.sum(((d.fl - m) / d.sig) ** 2)), m, np.array([float(scale)])
    x = (d.wl - d.mid) / d.half
    basis = np.vstack([m * x**k for k in range(order + 1)]).T
    lhs, rhs = basis / d.sig[:, None], d.fl / d.sig
    target = np.eye(order + 1)[0]
    if prior > 0:
        lhs, rhs = np.vstack([lhs, np.eye(order + 1) / prior]), np.concatenate([rhs, target / prior])
    coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    model = basis @ coef
    chi2 = np.sum(((d.fl - model) / d.sig) ** 2)
    if prior > 0:
        chi2 += np.sum(((coef - target) / prior) ** 2)
    return float(chi2), model, coef


def continuum(d: Data, coef: np.ndarray) -> np.ndarray:
    """The continuum polynomial of model_and_chi2 on d's pixels."""
    x = (d.wl - d.mid) / d.half
    return sum(c * x**k for k, c in enumerate(coef))


def _grow_runs(bad: np.ndarray, grow: int) -> np.ndarray:
    """`bad` plus `grow` pixels on each side of every run of >= 2 adjacent bad pixels (a real feature spans
    several pixels; single noise outliers are not grown, which would eat the few continuum pixels)."""
    if grow <= 0 or not bad.any():
        return bad
    n = len(bad)
    run2 = bad & (np.r_[False, bad[:-1]] | np.r_[bad[1:], False])        # bad pixels with a bad neighbour
    out = bad.copy()
    for i in np.flatnonzero(run2):
        out[max(i - grow, 0):min(i + grow + 1, n)] = True
    return out


def median_clip_continuum(obs: np.ndarray, model: np.ndarray, s: "FitSettings", noise_default: float) -> dict:
    """The continuum scale from continuum pixels (cont_method = "median_clip"). `model` is the unscaled
    synthetic on the observed pixels. Candidates: 1 - model < cont_depth_max. c = median(obs / model), then
    pixels with obs/model - c < -cont_clip_low*noise or > +cont_clip_high*noise are dropped and c, noise
    recomputed (cont_clip_grow pixels next to a run of clipped ones are dropped too), until nothing changes (at most cont_clip_iter times). noise = 1.4826 MAD of the kept ratios
    (noise_default, i.e. 1/SNR, while fewer than 5 pixels are kept).
    Returns c, its error, the noise, the masks of kept (`used`) and clipped candidates, and `ok` = False with a
    `reason` when the estimate should not be trusted (too few pixels left, too many clipped)."""
    cand = (1.0 - model) < s.cont_depth_max
    ratio = np.where(cand, obs / np.where(model > 0, model, np.nan), np.nan)
    keep = cand & np.isfinite(ratio)
    c, noise = 1.0, noise_default
    for _ in range(max(int(s.cont_clip_iter), 0) + 1):
        if not keep.any():
            break
        c = float(np.median(ratio[keep]))
        if keep.sum() >= 5:
            noise = max(1.4826 * float(np.median(np.abs(ratio[keep] - c))), s.cont_noise_floor)
        bad = cand & np.isfinite(ratio) & ((ratio - c < -s.cont_clip_low * noise) |
                                           (ratio - c > s.cont_clip_high * noise))
        bad = _grow_runs(bad, int(s.cont_clip_grow))
        new = cand & np.isfinite(ratio) & ~bad
        if np.array_equal(new, keep):
            break
        keep = new
    n_cand, n_used = int(cand.sum()), int(keep.sum())
    clipped = cand & ~keep
    frac = clipped.sum() / n_cand if n_cand else 1.0
    reason = ""
    if n_used < s.cont_min_pixels:
        reason = f"{n_used} continuum pixels < {s.cont_min_pixels}"
    elif frac > s.cont_max_clip_frac:
        reason = f"{frac:.0%} of {n_cand} candidates clipped"
    return dict(c=c, sigma_c=1.2533 * noise / np.sqrt(max(n_used, 1)), noise=noise, used=keep, clipped=clipped,
                ok=not reason, reason=reason)


class LineFitter:
    """chi^2(A(Fe)) with the nuisance parameters (broadening, RV shift, optionally continuum) profiled out at
    each abundance: an outer 1-D search over the broadening (one faltbon call per value) around an inner 1-D
    search over the RV shift (cheap, on the broadened spectrum)."""

    def __init__(self, synth, data: Data, nlte: str, s: FitSettings, fixed_broad: float | None,
                 region: np.ndarray | None = None):
        if s.broad_profile not in FALTBON_PROFILE:
            raise ValueError(f"broad_profile must be one of {list(FALTBON_PROFILE)}, not {s.broad_profile!r}")
        self.synth, self.nlte, self.s = synth, nlte, s
        self.d_full = data                                  # all pixels; self.d holds the ones in the chi^2
        self.region = np.ones(len(data.wl), bool) if region is None else region
        self.d = Data(data.mid, data.half, data.wl[self.region], data.fl[self.region], data.sig[self.region])
        self.fixed_broad = fixed_broad
        if s.cont_method not in ("lsq", "median_clip"):
            raise ValueError(f"cont_method must be 'lsq' or 'median_clip', not {s.cont_method!r}")
        self.order = s.cont_order if s.fit_continuum else None
        self.scale = s.cont_scale if not s.fit_continuum else 1.0     # the fixed continuum when self.order is None
        self.cont_info: dict | None = None                  # median_clip result (None: not used)
        self.cont_method = "fixed" if not s.fit_continuum else "lsq"
        self.n_free = int(s.fit_rv) + int(fixed_broad is None)
        self.evals: dict[float, dict] = {}

    def _best_dv(self, abu: float, broad: float):
        """(dv, chi2, continuum coefficients) at this abundance and broadening."""
        wl_syn, fl_syn = self.synth.broadened(abu, self.nlte, broad, self.s.broad_profile)

        def chi2(dv):
            return model_and_chi2(wl_syn, fl_syn, self.d, dv, self.order, self.s.cont_prior, self.scale)

        dv = self.s.rv_fixed
        if self.s.fit_rv:
            dv = float(minimize_scalar(lambda v: chi2(v)[0], bounds=(-self.s.rv_max, self.s.rv_max),
                                       method="bounded", options={"xatol": 1e-3}).x)
        c, _, coef = chi2(dv)
        return dv, c, coef

    def at(self, abu: float) -> dict:
        abu = round(float(abu), 4)
        if abu in self.evals:
            return self.evals[abu]
        if self.fixed_broad is None:
            broad = float(minimize_scalar(lambda b: self._best_dv(abu, round(float(b), 3))[1],
                                          bounds=(self.s.broad_min, self.s.broad_max), method="bounded",
                                          options={"xatol": 0.02}).x)
            broad = round(broad, 3)
        else:
            broad = float(self.fixed_broad)
        dv, chi2, coef = self._best_dv(abu, broad)
        self.evals[abu] = {"chi2": chi2, "dv": dv, "broad": broad, "cont": float(coef[0]), "coef": coef}
        return self.evals[abu]

    def unscaled_full(self, abu: float, ev: dict) -> np.ndarray:
        """The broadened, RV-shifted synthetic at this abundance on all pixels of the window, continuum 1."""
        wl_syn, fl_syn = self.synth.broadened(abu, self.nlte, ev["broad"], self.s.broad_profile)
        return model_and_chi2(wl_syn, fl_syn, self.d_full, ev["dv"], None, 0.0)[1]

    def set_median_clip_continuum(self, a_guess: float) -> None:
        """cont_method = "median_clip": RV and broadening at a_guess with the "lsq" continuum, the continuum
        pixels and c from that model, then c fixed for the abundance fit (the evaluations so far are dropped:
        they used a different continuum). On failure the "lsq" continuum stays and the reason is kept."""
        ev = self.at(a_guess)
        model = self.unscaled_full(round(float(a_guess), 4), ev)
        info = median_clip_continuum(self.d_full.fl, model, self.s, float(np.median(self.d_full.sig)))
        self.cont_info = info
        if not info["ok"]:
            self.cont_method = f"lsq (median_clip failed: {info['reason']})"
            return
        self.evals.clear()
        self.order, self.scale, self.cont_method = None, info["c"], "median_clip"
        if self.s.cont_mask_clipped and info["clipped"].any():
            region = self.region & ~info["clipped"]
            if region.sum() >= 5:
                d = self.d_full
                self.region = region
                self.d = Data(d.mid, d.half, d.wl[region], d.fl[region], d.sig[region])

    def model_full(self, abu: float, ev: dict, variant: str = "") -> np.ndarray:
        """The model at this abundance on all pixels of the window, for plots and bestfit.csv."""
        wl_syn, fl_syn = self.synth.broadened(abu, self.nlte, ev["broad"], self.s.broad_profile, variant)
        m = model_and_chi2(wl_syn, fl_syn, self.d_full, ev["dv"], None, 0.0)[1]
        return m * continuum(self.d_full, ev["coef"])

    def run(self, a_guess: float, warm: bool) -> dict:
        s = self.s
        lo, hi = a_guess - s.a_half_range, a_guess + s.a_half_range
        step = s.a_step_warm if warm else s.a_step_first

        if len(self.d.wl) < 5:
            raise RuntimeError(f"only {len(self.d.wl)} pixels in the fit region")
        if s.fit_continuum and s.cont_method == "median_clip":
            self.set_median_clip_continuum(float(np.clip(a_guess, lo, hi)))
        for a in (a_guess - step, a_guess, a_guess + step):
            self.at(np.clip(a, lo, hi))

        def local_probe(xs, i):
            """A point a_local/2 from the best one on the side whose neighbour is farther than a_local (the
            farther side first), or None when both neighbours are close."""
            dl, dr = xs[i] - xs[i - 1], xs[i + 1] - xs[i]
            if max(dl, dr) <= s.a_local + 1e-9:
                return None
            return xs[i] - s.a_local / 2 if dl >= dr else xs[i] + s.a_local / 2

        stop = "max_synth"                        # unless one of the breaks below happens
        while len(self.evals) < s.max_synth:
            xs = np.array(sorted(self.evals))
            ys = np.array([self.evals[x]["chi2"] for x in xs])
            i = int(np.argmin(ys))
            if i == 0:
                a_new = xs[0] - 2 * step
            elif i == len(xs) - 1:
                a_new = xs[-1] + 2 * step
            else:
                c2, c1, _ = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
                if c2 <= 0:                       # not convex: keep walking downhill
                    a_new = xs[i - 1] - step if ys[i - 1] < ys[i + 1] else xs[i + 1] + step
                else:
                    a_new = -c1 / (2 * c2)
                    if abs(a_new - xs[i]) < s.a_tol:          # minimum found - but on close points?
                        a_new = local_probe(xs, i)
                        if a_new is None:
                            stop = "converged"
                            break
            clipped = float(np.clip(a_new, lo, hi))
            a_new = round(clipped, 4)
            if a_new in self.evals and 0 < i < len(xs) - 1 and clipped not in (lo, hi):
                a_new = local_probe(xs, i)        # the vertex fell on an existing point: refine locally
                a_new = None if a_new is None else round(float(np.clip(a_new, lo, hi)), 4)
                if a_new is None or a_new in self.evals:
                    stop = "converged"
                    break
            elif a_new in self.evals:             # nothing new to evaluate
                stop = "search_limit" if clipped in (lo, hi) else "converged"
                break
            self.at(a_new)

        xs = np.array(sorted(self.evals))
        ys = np.array([self.evals[x]["chi2"] for x in xs])
        i = int(np.argmin(ys))
        bracketed = 0 < i < len(xs) - 1
        curvature = np.nan
        a_best = float(xs[i])
        bracket = float(max(xs[i] - xs[i - 1], xs[i + 1] - xs[i])) if bracketed else np.nan
        if bracketed:
            c2, c1, _ = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
            if c2 > 0:
                a_best, curvature = float(-c1 / (2 * c2)), float(c2)
            else:
                bracketed = False

        n = len(self.d.wl)
        n_cont = s.cont_order + 1 if self.order is not None else 0     # median_clip: c comes from other pixels
        dof = max(n - n_cont - self.n_free - 1, 1)
        a_near = float(xs[np.argmin(np.abs(xs - a_best))])
        nearest = self.evals[a_near]
        chi2_red = float(nearest["chi2"] / dof)
        sigma = (1.0 / np.sqrt(curvature)) * np.sqrt(max(chi2_red, 1.0)) if bracketed else np.nan
        sigma_cont = 0.0
        if self.cont_method == "median_clip" and bracketed:
            # c is fixed in the fit, so its error is added by hand: dA/dc from the change of the model with A
            # (the two evaluated points around the best one), sigma_cont = |dA/dc| sigma_c
            x1, x2 = xs[i - 1], xs[i + 1]
            m1, m2 = (self.unscaled_full(x, nearest)[self.region] for x in (x1, x2))
            g = (m2 - m1) / (x2 - x1)                                   # d model / dA, continuum 1
            m0 = self.unscaled_full(a_near, nearest)[self.region]
            if np.sum(g ** 2) > 0:
                sigma_cont = abs(float(np.sum(m0 * g) / (self.scale * np.sum(g ** 2)))) * self.cont_info["sigma_c"]
        sigma_fit = sigma
        sigma = float(np.hypot(sigma, sigma_cont)) if np.isfinite(sigma) else sigma
        ci = self.cont_info
        cont_pixel = np.zeros(len(self.d_full.wl), int)                 # 1 used for c, 2 clipped candidate
        if ci is not None:
            cont_pixel[ci["used"]], cont_pixel[ci["clipped"]] = 1, 2
        at_broad_limit = self.fixed_broad is None and (nearest["broad"] >= s.broad_max - 0.05 or
                                                       nearest["broad"] <= s.broad_min + 0.05)
        model_nofe, nofe_status = np.full(len(self.d_full.wl), np.nan), "off"
        if s.no_fe_profile:
            try:
                if no_fe_method(s, self.synth.cfg) == "linelist":
                    model_nofe, nofe_status = self.model_full(a_near, nearest, "noFe"), "ok (linelist)"
                else:
                    model_nofe, nofe_status = self.model_full(s.no_fe_abundance, nearest), "ok (abundance)"
            except Exception as exc:                          # noqa: BLE001 - the fit itself is fine
                nofe_status = f"failed: {type(exc).__name__}: {exc}"[:120]
        model_band, band_status = np.full((2, len(self.d_full.wl)), np.nan), "off"
        if s.abund_band:                                      # A(Fe) -/+ offset around the best fit
            try:
                model_band = np.vstack([self.model_full(round(a_best + d, 4), nearest)
                                        for d in (-s.abund_band_offset, s.abund_band_offset)])
                band_status = "ok"
            except Exception as exc:                          # noqa: BLE001 - the fit itself is fine
                band_status = f"failed: {type(exc).__name__}: {exc}"[:120]
        return dict(A=a_best, sigma=float(sigma), chi2_red=chi2_red, dv_kms=nearest["dv"],
                    model_nofe=model_nofe, no_fe_status=nofe_status, model_band=model_band, band_status=band_status,
                    broad_kms=nearest["broad"], broad_at_limit=bool(at_broad_limit), cont=nearest["cont"],
                    n_synth=len(self.evals), stop_reason=stop, bracket_dex=round(bracket, 4), at_boundary=not bracketed,
                    sigma_fit=float(sigma_fit), sigma_cont=round(float(sigma_cont), 5), cont_method=self.cont_method,
                    cont_npix=int(ci["used"].sum()) if ci else 0, cont_nclip=int(ci["clipped"].sum()) if ci else 0,
                    cont_noise=round(float(ci["noise"]), 5) if ci else np.nan,
                    cont_median=round(float(ci["c"]), 5) if ci else np.nan, cont_pixel=cont_pixel,
                    model=self.model_full(a_near, nearest), used=self.region.copy())


def _plot_fit(path: Path, res: dict, data: Data, model: np.ndarray, row: dict, used: np.ndarray,
              nofe: np.ndarray | None = None, band: np.ndarray | None = None, band_offset: float = 0.0,
              cont_pixel: np.ndarray | None = None) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    el = str(row["species"]).split()[0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    if np.isfinite(row["fit_left"]) and np.isfinite(row["fit_right"]):       # line window from the CSV
        ax.axvspan(row["fit_left"], row["fit_right"], color="0.9", zorder=0)
    ax.axvline(data.mid, color="0.6", lw=0.8, zorder=0)
    for b in (res["chi2_left"], res["chi2_right"]):                          # the fit region
        ax.axvline(b, color="tab:blue", lw=0.8, ls="--", zorder=0)
    ax.plot(data.wl[used], data.fl[used], "k.", ms=3)
    ax.plot(data.wl[~used], data.fl[~used], ".", color="0.7", ms=3, label="not in the fit")
    has_cont = plot_cont_pixels(ax, data.wl, data.fl, cont_pixel, res.get("cont"), ms=5)
    has_band = band is not None and np.isfinite(band).any()
    if has_band:
        ax.fill_between(data.wl, band[0], band[1], color="tab:red", alpha=0.2, lw=0, zorder=1,
                        label=f"A({el}) +/- {band_offset:g}")
    ax.plot(data.wl, model, "r-")
    if nofe is not None and np.isfinite(nofe).any():
        ax.plot(data.wl, nofe, "-", color="tab:cyan", lw=1.1, label=f"no {el}")
    if (~used).any() or (nofe is not None and np.isfinite(nofe).any()) or has_band or has_cont:
        ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"{res['line_id']}  A({el})={res['A']:.2f}+/-{res['sigma']:.2f}  chi2r={res['chi2_red']:.1f}  "
                 f"broad={res['broad_kms']:.1f} km/s" + cont_text(res, "\n"), fontsize=9)
    ax.set_xlabel("Wavelength [A]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_cont_pixels(ax, wl: np.ndarray, obs: np.ndarray, cont_pixel: np.ndarray | None, c=None,
                     ms: float = 5.0, label: bool = True) -> bool:
    """Mark the continuum pixels of cont_method = "median_clip" (cont_pixel 1: used for c, green ring; 2: candidate
    clipped as an outlier, orange cross) and the continuum level c (green dotted). False if there are none."""
    if cont_pixel is None or not np.any(cont_pixel):
        return False
    u, k = cont_pixel == 1, cont_pixel == 2
    ax.plot(wl[u], obs[u], "o", mfc="none", mec="limegreen", mew=0.9, ms=ms, zorder=0,
            label=f"continuum pixels ({u.sum()})" if label else None)
    if k.any():
        ax.plot(wl[k], obs[k], "x", color="tab:orange", mew=1.0, ms=ms, zorder=0,
                label=f"clipped ({k.sum()})" if label else None)
    try:
        c = float(c)
    except (TypeError, ValueError):
        c = np.nan
    if np.isfinite(c):
        ax.axhline(c, color="tab:green", lw=0.8, ls=":", zorder=2)
    return True


def cont_text(r: dict, sep: str = "  ") -> str:
    """'c = ... (median of n px, k clipped, noise ...)' for a median_clip line, else ''."""
    method = str(r.get("cont_method", "") or "")
    if "median_clip" not in method:
        return ""

    def num(k):
        try:
            return float(r.get(k, "nan"))
        except (TypeError, ValueError):
            return float("nan")
    head = "c median" if method == "median_clip" else "c LSQ fallback"
    return (f"{sep}{head} {num('cont_median'):.4f}: {num('cont_npix'):.0f} px, {num('cont_nclip'):.0f} clipped, "
            f"noise {num('cont_noise'):.4f}, sigma_cont {num('sigma_cont'):.3f}")


def fit_quality(wl: np.ndarray, obs: np.ndarray, model: np.ndarray, used: np.ndarray, centre: float) -> dict:
    """Ingredients of the misfit (see FitSettings.max_misfit): the noise from the continuum pixels of the window
    (model > 0.99; 1.4826 x MAD of obs - model, needs >= 10 pixels, else nan), the rms residual over the fit
    region and the line depth within +/- 0.05 A of the line centre."""
    res = obs - model
    cont = model > 0.99
    noise = 1.4826 * float(np.median(np.abs(res[cont] - np.median(res[cont])))) if cont.sum() >= 10 else np.nan
    near = np.abs(wl - centre) <= 0.05
    depth = float((1.0 - model[near]).max()) if near.any() else float((1.0 - model[used]).max())
    return dict(noise=round(noise, 5) if np.isfinite(noise) else np.nan, n_cont=int(cont.sum()),
                rms_resid=round(float(np.sqrt(np.mean(res[used] ** 2))), 5), line_depth=round(depth, 4))


def misfit_of(rms: float, noise: float, depth: float) -> float:
    """Systematic rms residual beyond the noise, as a fraction of the line depth."""
    if not (np.isfinite(rms) and np.isfinite(noise) and np.isfinite(depth)) or depth <= 0:
        return np.nan
    return float(np.sqrt(max(rms ** 2 - noise ** 2, 0.0)) / depth)


def is_hydrogen_linelist(path: Path) -> bool:
    """True if the first species block of a Turbospectrum line list is hydrogen (e.g. DATA/Hlinedata)."""
    with Path(path).open(errors="replace") as f:
        for line in f:
            if line.startswith("'"):
                h = _LL_HEADER.match(line)
                return h is not None and float(h[1]) < 1.5
    return False


def no_fe_method(s: "FitSettings", cfg: StarConfig) -> str:
    """The no-Fe profile method actually used: "linelist" or "abundance" (resolves "auto"). With
    cfg.strip_fitted_lines the "line list without the element" is built per line (strip_element), for any element."""
    if s.no_fe_method not in ("auto", "linelist", "abundance"):
        raise ValueError(f"no_fe_method must be auto, linelist or abundance, not {s.no_fe_method!r}")
    if cfg.strip_fitted_lines and s.no_fe_method != "abundance":
        return "linelist"
    if s.no_fe_method == "linelist" and not cfg.no_fe_linelists:
        raise ValueError("no_fe_method='linelist' but line_lists.yaml has no `no_Fe` entry")
    if s.no_fe_method == "auto":
        return "linelist" if cfg.no_fe_linelists else "abundance"
    return s.no_fe_method
 
def read_linelist_blocks(path: Path) -> list[tuple[str, str, list[str]]]:
    """(header, name line, data lines) of every species block of a Turbospectrum line list, read the way bsyn
    reads it: a header 'species' ion n, a name line, then exactly n lines, each starting with a wavelength.
    Blank lines are skipped. Anything else (a header that is not recognised, a block with fewer lines than its
    header says, a line where a header should be) raises ValueError with the file and line number, instead of
    silently attaching lines to the previous species."""
    text = [(k + 1, t) for k, t in enumerate(Path(path).read_text(errors="replace").splitlines(keepends=True))
            if t.strip()]
    blocks, i = [], 0
    while i < len(text):
        num, t = text[i]
        h = _LL_HEADER.match(t)
        if h is None:
            raise ValueError(f"{path}:{num}: expected a species header 'species' ion n, got {t.strip()!r}"
                             + (" (or the line count of the header above is too small)" if blocks else ""))
        n = int(h[3])
        if len(text) < i + 2 + n:
            raise ValueError(f"{path}:{num}: header says {n} lines, but the file ends after {max(len(text) - i - 2, 0)}")
        data = text[i + 2:i + 2 + n]
        for k, (dnum, d) in enumerate(data):
            try:
                float(d.split(None, 1)[0])
            except ValueError:
                raise ValueError(f"{path}:{dnum}: line {k + 1} of the block at line {num} (header says {n}) does not "
                                 f"start with a wavelength: {d.strip()!r}") from None
        blocks.append((t, text[i + 1][1], [d for _, d in data]))
        i += 2 + n
    return blocks


def is_metal_linelist(path: Path) -> bool:
    """False for hydrogen lists (special profiles, own format) and files that are not Turbospectrum line lists."""
    with Path(path).open(errors="replace") as f:
        first = next((_LL_HEADER.match(t) for t in f if t.startswith("'")), None)
    return first is not None and float(first[1]) >= 1.5


def trim_linelists(paths: list[Path], lo: float, hi: float, outdir: Path) -> list[Path]:
    """Copies of Turbospectrum line lists with only the lines in [lo, hi]; species blocks are recounted and empty
    ones dropped (a file left empty is dropped). Lists that start with hydrogen are passed through untouched.
    Malformed lists raise ValueError (see read_linelist_blocks)."""
    out_paths = []
    for path in paths:
        if not is_metal_linelist(path):                      # hydrogen (special profiles) or unknown format
            out_paths.append(Path(path))
            continue
        out = []
        for header, name, data in read_linelist_blocks(path):
            kept = [d for d in data if lo <= float(d.split(None, 1)[0]) <= hi]
            if kept:
                h = _LL_HEADER.match(header)
                out.append(f"'{h[1]}' {h[2]} {len(kept)}\n")
                out.append(name)
                out.extend(kept)
        if out:
            dst = outdir / f"ll_{len(out_paths):02d}_{Path(path).name}"
            dst.write_text("".join(out))
            out_paths.append(dst)
    return out_paths


def strip_element(paths: list[Path], z: int, outdir: Path) -> list[Path]:
    """Copies of Turbospectrum line lists without any atomic line of the element with atomic number z: all its ions
    and isotopes (species z.000, z.135, ...). Molecules are kept, a file left empty is dropped and lists that start
    with hydrogen are passed through untouched."""
    out_paths = []
    for path in paths:
        if not is_metal_linelist(path):
            out_paths.append(Path(path))
            continue
        out = []
        for header, name, data in read_linelist_blocks(path):
            if int(float(_LL_HEADER.match(header)[1])) != z:
                out += [header, name, *data]
        if out:
            dst = outdir / f"ll_{len(out_paths):02d}_{Path(path).name}"
            dst.write_text("".join(out))
            out_paths.append(dst)
    return out_paths


def fit_one_line(job: dict) -> dict:
    """Worker: one line, own scratch directory. Never raises; failures go into `status`."""
    row, s = job["line"], job["settings"]
    w = float(row["wavelength"])
    res = dict(line_id=job["line_id"], species=row["species"], ion=int(row["ion"]), wavelength=w,
               ep=float(row["excitation_potential"]), ew_mA=float(row["voigt_fit_area"]),
               rew=float(np.log10(row["voigt_fit_area"] / 1000.0 / w)),
               A=np.nan, sigma=np.nan, chi2_red=np.nan, dv_kms=np.nan, broad_kms=np.nan, broad_at_limit=False,
               cont=np.nan, cont_method="", cont_npix=0, cont_nclip=0, cont_noise=np.nan, cont_median=np.nan,
               sigma_fit=np.nan, sigma_cont=np.nan, npts=int(len(job["wl"])), n_synth=0, stop_reason="", bracket_dex=np.nan, at_boundary=False,
               chi2_left=round(job["fit_lo"], 4), chi2_right=round(job["fit_hi"], 4), region_source=job["region_source"],
               nofe_depth_centre=np.nan, nofe_depth_max=np.nan, no_fe_status="off", band_status="off",
               noise=np.nan, n_cont=0, rms_resid=np.nan, line_depth=np.nan, misfit=np.nan, noise_source="",
               other_lines_in_window=job["neighbours"], nlte_levels=job["nlte_levels"], status="ok")
    outdir = Path(job["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="ts_", dir=SCRATCH_DIR))
    fitter = None
    try:
        if len(job["wl"]) < 8:
            res["status"] = "no_data"
            return res
        win_lo, win_hi = job["win_lo"], job["win_hi"]
        data = Data(w, max(w - win_lo, win_hi - w), job["wl"], job["fl"], np.full(len(job["wl"]), 1.0 / job["snr"]))
        cfg = job["cfg"]
        if s.trim_linelists:
            t_lo, t_hi = win_lo - s.synth_pad - s.trim_margin, win_hi + s.synth_pad + s.trim_margin
            cfg = dataclasses.replace(cfg, linelists=trim_linelists(cfg.linelists, t_lo, t_hi, workdir))
            if cfg.no_fe_linelists and no_fe_method(s, cfg) == "linelist":
                nofe_dir = workdir / "ll_noFe"
                nofe_dir.mkdir()
                cfg = dataclasses.replace(cfg, no_fe_linelists=trim_linelists(cfg.no_fe_linelists, t_lo, t_hi,
                                                                              nofe_dir))
        if cfg.strip_fitted_lines and s.no_fe_profile and no_fe_method(s, cfg) == "linelist":
            strip_dir = workdir / "ll_no_element"
            strip_dir.mkdir()
            cfg = dataclasses.replace(cfg, no_fe_linelists=strip_element(cfg.linelists, cfg.Z, strip_dir))
        synth = LineSynth(cfg, job["atm"], win_lo - s.synth_pad, win_hi + s.synth_pad, workdir, workdir / "log.txt")
        region = (data.wl >= job["fit_lo"]) & (data.wl <= job["fit_hi"])
        fitter = LineFitter(synth, data, job["nlte"], s, job["fixed_broad"], region)
        out = fitter.run(job["a_guess"], job["warm"])
        model, used, nofe, band = out.pop("model"), out.pop("used"), out.pop("model_nofe"), out.pop("model_band")
        cont_pixel = out.pop("cont_pixel")
        res.update(out)
        res.update(fit_quality(data.wl, data.fl, model, used, w))
        if np.isfinite(nofe).any():                           # absorption of everything that is not iron
            res["nofe_depth_centre"] = round(float(1.0 - nofe[np.abs(data.wl - w) <= 0.03].min()), 4)
            res["nofe_depth_max"] = round(float(1.0 - nofe[used].min()), 4)
        off = s.abund_band_offset
        np.savetxt(outdir / "bestfit.csv",
                   np.column_stack([data.wl, data.fl, model, used.astype(int), nofe, *band, cont_pixel]),
                   delimiter=",", comments="",
                   header=f"wavelength,flux_obs,flux_model,used_in_fit,flux_no{str(row['species']).split()[0]},"
                          f"flux_A-{off:.3f},flux_A+{off:.3f},cont_pixel",
                   fmt=["%.4f", "%.6f", "%.6f", "%d", "%.6f", "%.6f", "%.6f", "%d"])
        if s.make_plots:
            _plot_fit(outdir / "fit.png", res, data, model, row, used, nofe, band, off, cont_pixel)
    except Exception as exc:                              # noqa: BLE001 - keep the batch going
        res["status"] = f"failed: {type(exc).__name__}: {exc}"
        # The full Turbospectrum log is ~15 MB per line (bsyn warns about every Fe line of the whole line
        # list that has no level in the model atom), so only the tail is kept, and only when the fit fails.
        if (workdir / "log.txt").exists():
            with (workdir / "log.txt").open(errors="replace") as f:
                tail = deque(f, maxlen=300)
            (outdir / "log_tail.txt").write_text("".join(tail))
    finally:
        if s.keep_synth:
            if fitter is not None and fitter.evals:
                write_csv(outdir / "chi2_curve.csv",
                          [dict(A=a, chi2=e["chi2"], dv_kms=e["dv"], broad_kms=e["broad"], cont=e["cont"],
                                synth=f"synth/A{a:.4f}_{job['nlte']}.cvl")
                           for a, e in sorted(fitter.evals.items())])
            spectra = sorted(workdir.glob("A*.spec")) + sorted(workdir.glob("A*.cvl"))
            if spectra:
                (outdir / "synth").mkdir(exist_ok=True)
                for f in spectra:
                    shutil.copy2(f, outdir / "synth" / f.name)
        if s.keep_files:
            shutil.copytree(workdir, outdir / "work", symlinks=True, dirs_exist_ok=True)
        shutil.rmtree(workdir, ignore_errors=True)
    return res


# ---------------------------------------------------------------------------
# NLTE level identification of the selected lines
# ---------------------------------------------------------------------------
#
# bsyn applies departure coefficients to a line only if the line list gives both of its levels as model-atom
# level numbers; if either is 0 the whole line is computed in LTE. In the GES NLTE line list every Fe II line
# has "0 0" (the Fe II levels of atom.fe607a are unlabelled, energy-binned super-levels, so label matching
# found nothing), and a few Fe I lines miss one level (e.g. 5225.53: its a5D1 lower level). For the SELECTED
# lines the missing numbers are filled in by energy, in a temporary copy of the line list:
#   Fe I : the model-atom Fe I level closest in energy (fine structure is resolved), if within FE1_MAX_DE
#          and no second level lies within FE1_AMBIGUOUS_DE of it (a few levels are near-degenerate),
#   Fe II: the closest Fe II super-level (energies in the model atom count from the Fe I ground state).
# The result for every selected line is written to nlte_levels.csv and to the `nlte_levels` column.

CM_PER_EV = 8065.544
FE1_IONISATION_CM = 63737.704          # NIST
FE1_MAX_DE = 50.0                      # cm^-1
FE1_AMBIGUOUS_DE = 10.0                # cm^-1: two Fe I levels this close cannot be told apart by energy

# species header 'species' ion n; bsyn reads it list-directed, so anything after n is ignored
_LL_HEADER = re.compile(r"^'\s*([\d.]+)\s*'\s+(\d+)\s+(\d+)(?:\s.*)?$", re.S)
_LL_LEVELS = re.compile(r"^(?P<head>.*'\s+)(?P<lo>\d+)(?P<mid>\s+)(?P<up>\d+)(?P<tail>\s+'[^']*'\s+'[^']*'.*)$", re.S)


def air_to_vac(wl_air: float) -> float:
    """Air -> vacuum wavelength [A] (IAU standard, Morton 2000)."""
    s2 = (1e4 / wl_air) ** 2
    return wl_air * (1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2))


def read_model_atom(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Energies [cm^-1 above the Fe I ground state], statistical weights and ionisation stages of the
    model-atom levels; level number n is at index n-1."""
    with Path(path).open(errors="replace") as f:
        rows = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("*")]
    nlev = int(rows[2].split()[0])
    t = [ln.split() for ln in rows[3:3 + nlev]]
    return (np.array([float(x[0]) for x in t]), np.array([float(x[1]) for x in t]),
            np.array([int(x[-1]) for x in t]))


def _match_level(e_target: float, ion: int, atom) -> tuple[int, float, bool]:
    """(level number, E_atom - E_target, ambiguous) of the closest model-atom level of this ionisation stage."""
    E, _, stage = atom
    idx = np.flatnonzero(stage == ion)
    e_rel = E[idx] - (FE1_IONISATION_CM if ion == 2 else 0.0)
    d = np.abs(e_rel - e_target)
    order = np.argsort(d)
    j = int(order[0])
    ambiguous = len(order) > 1 and d[order[1]] - d[j] < FE1_AMBIGUOUS_DE
    return int(idx[j] + 1), float(e_rel[j] - e_target), bool(ambiguous)


def assign_nlte_levels(cfg: StarConfig, lines: list[dict], workdir: Path) -> tuple[list[Path], dict[str, dict]]:
    """Line lists to use (patched copies in workdir where something changed) and, per selected line_id,
    what was found and assigned."""
    atom = read_model_atom(cfg.atom_path / cfg.model_atom)
    wanted = {1: [r for r in lines if r["ion"] == 1], 2: [r for r in lines if r["ion"] == 2]}
    report: dict[str, dict] = {}
    paths = []
    for path in cfg.linelists:
        if not is_metal_linelist(path):
            paths.append(Path(path))
            continue
        out, changed = [], False
        for header, name, data in read_linelist_blocks(path):
            h = _LL_HEADER.match(header)
            block = int(h[2]) if abs(float(h[1]) - cfg.Z) < 1e-6 else None
            out += [header, name]
            for ln in data:
                if block in wanted:
                    t = ln.split(None, 2)
                    wl, ep = float(t[0]), float(t[1])
                    hit = next((r for r in wanted[block] if abs(r["wavelength"] - wl) < 0.002
                                and abs(r["excitation_potential"] - ep) < 0.01 and r["line_id"] not in report), None)
                    m = _LL_LEVELS.match(ln) if hit else None
                    if m:
                        lo, up = int(m["lo"]), int(m["up"])
                        e_lo = ep * CM_PER_EV
                        e_up = e_lo + 1e8 / air_to_vac(wl)
                        (n_lo, d_lo, a_lo), (n_up, d_up, a_up) = (_match_level(e_lo, block, atom),
                                                                  _match_level(e_up, block, atom))
                        rep = dict(line_id=hit["line_id"], levels_in_linelist=f"{lo} {up}",
                                   closest_lower=n_lo, dE_lower=round(d_lo, 1),
                                   closest_upper=n_up, dE_upper=round(d_up, 1))
                        new_lo, new_up = lo, up
                        if lo == 0 or up == 0:
                            ok = block == 2 or ((lo or (abs(d_lo) < FE1_MAX_DE and not a_lo)) and
                                                (up or (abs(d_up) < FE1_MAX_DE and not a_up)))
                            if ok:
                                new_lo, new_up = lo or n_lo, up or n_up
                                ln = f"{m['head']}{new_lo}{m['mid']}{new_up}{m['tail']}"
                                changed = True
                        how = ("line list" if lo and up else
                               ("assigned by energy" + (" (Fe II super-levels)" if block == 2 else ""))
                               if new_lo and new_up else "LTE: no unambiguous model-atom level within tolerance")
                        rep.update(levels_used=f"{new_lo} {new_up}" if new_lo and new_up else "LTE", how=how)
                        report[hit["line_id"]] = rep
                out.append(ln)
        if changed:
            dst = workdir / Path(path).name
            dst.write_text("".join(out))
            paths.append(dst)
        else:
            paths.append(Path(path))
    for r in lines:
        report.setdefault(r["line_id"], dict(line_id=r["line_id"], levels_used="LTE", how="not found in the line lists"))
    return paths, report


def fit_lines(lines: list[dict], atm: AtmosphereSpec, cfg: StarConfig,
              spectrum: tuple[np.ndarray, np.ndarray], outdir: Path, *,
              a_guess: dict[str, float] | None = None, broadening: float | None = None,
              settings: FitSettings | None = None, nlte: str = "T", default_abundance: float | None = None,
              levels: dict[str, dict] | None = None) -> list[dict]:
    """Fit all lines in parallel; returns one dict per line, sorted by wavelength (also written to
    lines.csv). `a_guess` maps line_id -> starting A(Fe) (warm start); `broadening` (km/s) fixes the
    extra broadening for every line and overrides the settings; None follows settings.fit_broadening /
    settings.broadening. `default_abundance`: first guess for the lines not in a_guess (None: 7.45 + [Fe/H] of the
    atmosphere). `levels`: line_id -> {levels_used, how}, what goes into the `nlte_levels` column of an NLTE run
    (replaced by the assignment when settings.assign_nlte_levels is on)."""
    s = settings or FitSettings()
    if broadening is None and not s.fit_broadening:
        broadening = s.broadening                 # fixed for every line
    if broadening is not None and not broadening >= 0:
        raise ValueError(f"broadening must be a value in km/s >= 0, not {broadening!r}")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    obs_wl, obs_fl = spectrum
    a_default = SOLAR_FE + atm.feoh if default_abundance is None else default_abundance
    a_guess = a_guess or {}
    if s.no_fe_profile:                           # fail here, not in every worker, on a bad setting
        method, el = no_fe_method(s, cfg), cfg.element
        if method == "linelist" and cfg.strip_fitted_lines:
            print(f"no-{el} profile: line lists with every atomic {el} line removed (all ions and isotopes)")
        else:
            print(f"no-{el} profile: " + (f"line list without {el} ({', '.join(Path(p).name for p in cfg.no_fe_linelists)})"
                                          if method == "linelist"
                                          else f"A({el}) = {s.no_fe_abundance} with the full line lists"))

    ll_dir = Path(tempfile.mkdtemp(prefix="ll_", dir=SCRATCH_DIR))
    levels = dict(levels or {})
    if nlte == "T" and s.assign_nlte_levels:
        paths, levels = assign_nlte_levels(cfg, lines, ll_dir)
        cfg = dataclasses.replace(cfg, linelists=paths)
        write_csv(outdir / "nlte_levels.csv", [levels[r["line_id"]] for r in lines])

    jobs = []
    for row in lines:
        win_lo, win_hi, fit_lo, fit_hi, source = line_region(row, s)
        m = (obs_wl >= win_lo) & (obs_wl <= win_hi)
        # other selected lines inside the fit region: they respond to A(Fe) too, so these fits are coupled
        neighbours = " ".join(r["line_id"] for r in lines
                              if r is not row and fit_lo <= r["wavelength"] <= fit_hi)
        lev = levels.get(row["line_id"])
        nlte_levels = ("LTE run" if nlte != "T" else
                       f"{lev['levels_used']} ({lev['how']})" if lev else "not checked (line list as is)")
        jobs.append(dict(line=row, line_id=row["line_id"], neighbours=neighbours, nlte_levels=nlte_levels,
                         atm=atm, cfg=cfg,
                         wl=obs_wl[m], fl=obs_fl[m], win_lo=win_lo, win_hi=win_hi, fit_lo=fit_lo, fit_hi=fit_hi,
                         region_source=source, snr=cfg.snr, a_guess=a_guess.get(row["line_id"], a_default),
                         warm=row["line_id"] in a_guess, fixed_broad=broadening, nlte=nlte,
                         outdir=outdir / "lines" / row["line_id"], settings=s))

    t0 = time.time()
    results = []
    # fork: workers inherit everything, so the calling script is not re-imported (Python >= 3.14
    # defaults to forkserver on Linux)
    try:
        with ProcessPoolExecutor(max_workers=s.n_jobs, mp_context=multiprocessing.get_context("fork")) as ex:
            futures = [ex.submit(fit_one_line, j) for j in jobs]
            print(f"    [0/{len(jobs)}] lines done ({time.time() - t0:.0f} s)", flush=True)
            for i, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                results.append(r)
                if r["status"] != "ok":
                    print(f"    [{i}/{len(jobs)}] {r['line_id']}: {r['status']}", flush=True)
                elif i % 10 == 0 or i == len(jobs):
                    print(f"    [{i}/{len(jobs)}] lines done ({time.time() - t0:.0f} s)", flush=True)
    finally:
        shutil.rmtree(ll_dir, ignore_errors=True)

    results.sort(key=lambda r: r["wavelength"])
    capped = [r["line_id"] for r in results if r.get("stop_reason") == "max_synth"]
    if capped:
        print(f"    NOTE: {len(capped)} line(s) reached max_synth = {s.max_synth} syntheses without converging to "
              f"a_tol = {s.a_tol}: {', '.join(capped)}", flush=True)
    if s.fit_continuum and s.cont_method == "median_clip":
        fell_back = [(r["line_id"], str(r.get("cont_method", ""))) for r in results
                     if r.get("status") == "ok" and str(r.get("cont_method", "")) != "median_clip"]
        if fell_back:
            print(f"    WARNING: cont_method = 'median_clip', but {len(fell_back)} of {len(results)} line(s) fell back to "
                  f"the 'lsq' continuum:", flush=True)
            for lid, why in fell_back:
                print(f"      {lid}: {why.replace('lsq (median_clip failed: ', '').rstrip(')')}", flush=True)
    write_csv(outdir / "lines.csv", results)
    return results


# ---------------------------------------------------------------------------
# Diagnostics: excitation / ionisation balance and microturbulence
# ---------------------------------------------------------------------------

def fill_misfit(rows: list[dict]) -> None:
    """Set `misfit` (and `noise_source`) for every fitted line. A line without enough continuum pixels gets the
    median noise of the lines within +/- 300 A (else of all lines); the noise varies with wavelength."""
    wl = col(rows, "wavelength")
    noise = np.array([r.get("noise", np.nan) for r in rows], float)
    have = np.isfinite(noise)
    for k, r in enumerate(rows):
        n, src = noise[k], "window"
        if not np.isfinite(n) and have.any():
            near = have & (np.abs(wl - wl[k]) <= 300)
            n, src = (float(np.median(noise[near])), "lines within 300 A") if near.any() else \
                     (float(np.median(noise[have])), "all lines")
        r["noise_source"] = src if np.isfinite(n) else "none"
        r["misfit"] = round(misfit_of(r.get("rms_resid", np.nan), n, r.get("line_depth", np.nan)), 4)


def quality_reasons(rows: list[dict], s: FitSettings, flags: dict[str, str] | None = None) -> list[str]:
    """Why each line is left out of the summary before sigma clipping ("" = candidate).
    A manual reject (flag reason starting with "reject") wins over everything else; then the excitation potential
    cut (min_ep), failed fits, unbracketed chi^2 minima, the misfit cut and (if set) the old chi^2 cut. Other flags
    are notes only."""
    rejects = {k: v for k, v in (flags or {}).items() if is_reject(v)}
    fill_misfit(rows)
    chi = col(rows, "chi2_red")
    fitted = np.array([r["status"] == "ok" and not r["at_boundary"] and np.isfinite(r["A"]) and np.isfinite(r["sigma"])
                       for r in rows])
    low_ep = np.array([bool(s.min_ep) and r["ep"] < s.min_ep for r in rows])
    not_rejected = np.array([r["line_id"] not in rejects for r in rows]) & ~low_ep
    base = fitted & not_rejected
    cut = max(s.chi2_factor * np.median(chi[base]), 1.0) if (s.chi2_factor and base.any()) else np.inf
    out = []
    for r, c, low in zip(rows, chi, low_ep):
        if r["line_id"] in rejects:
            why = re.sub(r"^\s*reject(ed)?\s*[:\-]?\s*", "", rejects[r["line_id"]], flags=re.I) or "no reason given"
            out.append(f"rejected: by hand ({why})")
        elif low:
            out.append(f"rejected: EP {r['ep']:.2f} eV < min_ep {s.min_ep:g} eV")
        elif r["status"] != "ok":
            out.append(f"rejected: {r['status']}")
        elif r["at_boundary"] or not (np.isfinite(r["A"]) and np.isfinite(r["sigma"])):
            out.append("rejected: chi2 minimum not bracketed (A at the search limit)")
        elif s.max_misfit is not None and np.isfinite(r["misfit"]) and r["misfit"] > s.max_misfit:
            out.append(f"rejected: misfit {r['misfit']:.3f} > {s.max_misfit:g}")
        elif c > cut:
            out.append(f"rejected: chi2_red {c:.2f} > cut {cut:.2f}")
        else:
            out.append("")
    return out


def analyze(rows: list[dict], s: FitSettings | None = None, flags: dict[str, str] | None = None) -> dict:
    """Mean abundances and slopes. Fe I lines are sigma-clipped on the residuals of a joint
    A = c + a*EP + b*REW fit; Fe II lines are not clipped (there are too few). `flags` maps line_id -> reason
    (fe_line_flags.yaml): reasons starting with "reject" remove the line, all others are notes. info["selection"]
    holds, aligned with rows, "used", "sigma-clipped (...)" or "rejected: ..." for every line, info["flag"] the
    note ("" if none)."""
    s = s or FitSettings()
    selection = quality_reasons(rows, s, flags)
    ok = np.array([sel == "" for sel in selection])
    ion, ep, rew, A = col(rows, "ion"), col(rows, "ep"), col(rows, "rew"), col(rows, "A")
    m1, m2 = ok & (ion == 1), ok & (ion == 2)
    idx1 = np.flatnonzero(m1)
    ep1, rew1, A1 = ep[m1], rew[m1], A[m1]

    keep = np.ones(len(A1), bool)
    res, sd = np.zeros(len(A1)), np.inf
    if s.sigma_clip and len(A1) >= 6:
        X = np.column_stack([np.ones(len(A1)), ep1, rew1])
        for _ in range(5):
            coef = np.linalg.lstsq(X[keep], A1[keep], rcond=None)[0]
            res = A1 - X @ coef
            sd = res[keep].std(ddof=3) if keep.sum() > 3 else np.inf
            new = np.abs(res) < s.clip_sigma * sd
            if new.sum() < 5 or (new == keep).all():
                break
            keep = new
    for j, i in enumerate(idx1):
        selection[i] = "used" if keep[j] else f"sigma-clipped ({res[j] / sd:+.1f} sigma from the A-EP-REW fit)"
    for i in np.flatnonzero(m2):
        selection[i] = "used"
    ep1, rew1, A1k = ep1[keep], rew1[keep], A1[keep]
    A2 = A[m2]

    ids = [r["line_id"] for r in rows]
    flag = [(flags or {}).get(i, "") for i in ids]
    by_hand = [sel.startswith("rejected: by hand") for sel in selection]
    info: dict = dict(n_fe1=len(A1k), n_fe1_clipped=int(len(A1) - len(A1k)), n_fe2=len(A2),
                      n_flagged=sum(bool(f) and not is_reject(f) for f in flag),
                      n_rejected_by_hand=sum(by_hand),
                      n_rejected=sum(sel.startswith("rejected") and not h for sel, h in zip(selection, by_hand)),
                      used_ids=[i for i, sel in zip(ids, selection) if sel == "used"],
                      clipped_ids=[i for i, sel in zip(ids, selection) if sel.startswith("sigma-clipped")],
                      flagged_ids=[i for i, f in zip(ids, flag) if f and not is_reject(f)],
                      rejected_by_hand_ids=[i for i, h in zip(ids, by_hand) if h],
                      max_synth_ids=[r["line_id"] for r in rows if r.get("stop_reason") == "max_synth"],
                      selection=selection, flag=flag, n_total=len(rows))
    nan = float("nan")
    if len(A1k) >= 4:
        sl_ep, ic_ep, er_ep = linfit(ep1, A1k)
        sl_rew, ic_rew, er_rew = linfit(rew1, A1k)
        info.update(slope_ep=sl_ep, slope_ep_err=er_ep, icpt_ep=ic_ep,
                    slope_rew=sl_rew, slope_rew_err=er_rew, icpt_rew=ic_rew,
                    # A1=float(A1k.mean()), s1=float(A1k.std(ddof=1)), e1=float(A1k.std(ddof=1) / np.sqrt(len(A1k))))
                    A1=float(A1k.mean()), s1=float(A1k.std(ddof=1)), e1=sem(A1k))
    else:
        info.update(slope_ep=nan, slope_ep_err=nan, icpt_ep=nan, slope_rew=nan, slope_rew_err=nan,
                    icpt_rew=nan, A1=nan, s1=nan, e1=nan)
    # A vs REW for the Fe II lines alone and for Fe I + Fe II together (plain fit, no offset between the ions)
    rew2 = rew[m2]
    rew_all, A_all = np.concatenate([rew1, rew2]), np.concatenate([A1k, A2])
    for key, xs, ys, n_min in (("rew_fe2", rew2, A2, 3), ("rew_all", rew_all, A_all, 4)):
        good = np.isfinite(xs) & np.isfinite(ys)
        fit = linfit(xs[good], ys[good]) if good.sum() >= n_min and np.ptp(xs[good]) > 0 else (nan, nan, nan)
        info.update({f"slope_{key}": fit[0], f"icpt_{key}": fit[1], f"slope_{key}_err": fit[2]})
    if len(A2) >= 2:
        info.update(A2=float(A2.mean()), s2=float(A2.std(ddof=1)), e2=sem(A2))
        # info.update(A2=float(A2.mean()), s2=float(A2.std(ddof=1)), e2=float(A2.std(ddof=1) / np.sqrt(len(A2))))
    else:
        info.update(A2=nan, s2=nan, e2=nan)
    info["dA"] = info["A2"] - info["A1"]
    info["dA_err"] = float(np.hypot(info["e1"], info["e2"]))
    info["feh"] = info["A1"] - SOLAR_FE
    return info


def print_summary(info: dict) -> None:
    print(f"  Fe I : A =           {info['A1']:.3f} +/- {info['e1']:.3f} (scatter {info['s1']:.3f}, "
          f"{info['n_fe1']} lines, {info['n_fe1_clipped']} sigma-clipped)")
    print(f"  Fe II: A =           {info['A2']:.3f} +/- {info['e2']:.3f} (scatter {info['s2']:.3f}, "
          f"{info['n_fe2']} lines, 0 sigma-clipped)")
    print(f"  A(Fe II) - A(Fe I) = {info['dA']:+.3f} +/- {info['dA_err']:.3f}")
    print(f"  slope vs EP  =       {info['slope_ep']:+.4f} +/- {info['slope_ep_err']:.4f} dex/eV")
    print(f"  slope vs REW =       {info['slope_rew']:+.4f} +/- {info['slope_rew_err']:.4f} dex/dex")
    print(f"  slope vs REW (Fe II) = {info['slope_rew_fe2']:+.4f} +/- {info['slope_rew_fe2_err']:.4f} dex/dex")
    print(f"  slope vs REW (Fe I+II) = {info['slope_rew_all']:+.4f} +/- {info['slope_rew_all_err']:.4f} dex/dex")
    print(f"  selection of lines (see `selection` in lines.csv):")
    print(f"  used lines:                           {info['n_fe1'] + info['n_fe2']} / {info['n_total']}")
    print(f"  sigma-clipped:                        {len(info['clipped_ids'])}")
    print(f"  flagged by hand (marked, still used): {info['n_flagged']}")
    print(f"  rejected by hand:                     {info['n_rejected_by_hand']}")
    print(f"  rejected by quality cuts:             {info['n_rejected']}")
    if info.get("max_synth_ids"):
        print(f"  NOTE: maximum number of syntheses reached (not converged to a_tol): {', '.join(info['max_synth_ids'])}")


def totals_text(info: dict) -> str:
    """The Fe I / Fe II totals of a run on one line (info from analyze(), or `results` of summary.yaml). Means of
    the lines marked "used"; +/- is scatter / sqrt(N), (sd) the line-to-line scatter."""
    def one(name, k, n):
        a, e, sd, num = info.get(f"A{k}"), info.get(f"e{k}"), info.get(f"s{k}"), info.get(f"n_fe{k}")
        if a is None or not np.isfinite(a):
            return f"A({name}) = n/a"
        return f"A({name}) = {a:.3f} +/- {e:.3f} (sd {sd:.3f}, N = {num})"
    t = f"{one('Fe I', 1, 1)}     {one('Fe II', 2, 2)}"
    if np.isfinite(info.get("dA", np.nan)):
        t += f"     Fe II - Fe I = {info['dA']:+.3f} +/- {info['dA_err']:.3f}     [Fe/H] = {info['feh']:+.3f}"
    return t


def plot_diagnostics(rows: list[dict], info: dict, path: Path, title: str = "", clean: bool = False) -> None:
    """A(Fe) against EP, REW and wavelength. Filled = used, x = sigma-clipped, open circle = rejected by the quality
    cuts, red diamond = rejected by hand; an orange square around a point = flagged by hand (a note, the point is
    treated like the others). The y range follows the used lines; points beyond it are
    drawn on the edge as triangles."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ion, A, sig = col(rows, "ion"), col(rows, "A"), col(rows, "sigma")
    kind = np.array(["rejected-hand" if sel.startswith("rejected: by hand") else sel.split(" ")[0].rstrip(":")
                     for sel in info["selection"]])                              # used/sigma-clipped/rejected/...
    flagged = np.array([bool(f) and not is_reject(f) for f in info.get("flag", [""] * len(rows))])
    used = kind == "used"
    if used.any():
        lo, hi = A[used].min() - 0.25, A[used].max() + 0.25
    else:
        lo, hi = np.nanmin(A) - 0.1, np.nanmax(A) + 0.1
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panels = [("ep", "Excitation potential [eV]", "ep"), ("rew", "log(EW/lambda)", "rew"),
              ("wavelength", "Wavelength [A]", None)]
    styles = {"sigma-clipped": dict(marker="x", color="0.35", ls="none", ms=6, label="sigma-clipped"),
              "flagged": dict(marker="s", mfc="none", mec="tab:orange", ls="none", ms=7, label="flagged (older run)"),
              "rejected": dict(marker="o", mfc="none", mec="0.6", ls="none", ms=6, label="rejected (quality)"),
              "rejected-hand": dict(marker="D", mfc="none", mec="tab:red", ls="none", ms=6, label="rejected by hand")}
    for ax, (name, label, key) in zip(axes, panels):
        x = col(rows, name)
        for k, color in ((1, "tab:blue"), (2, "tab:red")):
            sel = used & (ion == k)
            ax.errorbar(x[sel], A[sel], yerr=sig[sel], fmt="o", color=color, ms=4, lw=0.8,
                        label=f"Fe {'I' * k} used")
        if not clean:
            for kd, st in styles.items():
                sel = (kind == kd) & np.isfinite(A)
                if not sel.any():                                               # no empty legend entries
                    continue
                inside = sel & (A >= lo) & (A <= hi)
                ax.plot(x[inside], A[inside], **st)
                for edge, below in ((lo, True), (hi, False)):
                    off = sel & ((A < lo) if below else (A > hi))
                    ax.plot(x[off], np.full(off.sum(), edge), marker="v" if below else "^", ls="none",
                            color=st.get("color", st.get("mec")), ms=6)
        sel = flagged & np.isfinite(A)                                      # orange square around flagged points
        if sel.any():
            ax.plot(x[sel], np.clip(A[sel], lo, hi), marker="s", mfc="none", mec="tab:orange", mew=1.3, ls="none",
                    ms=10, label="flagged by hand")
        if key == "ep" and np.isfinite(info["slope_ep"]):
            xx = np.array([x[used & (ion == 1)].min(), x[used & (ion == 1)].max()])
            ax.plot(xx, info["icpt_ep"] + info["slope_ep"] * xx, "b-", lw=0.8)
            ax.set_title(f"slope {info['slope_ep']:+.4f} +/- {info['slope_ep_err']:.4f}", fontsize=9)
        elif key == "rew":                                                      # Fe I, Fe II and Fe I + II slopes
            parts = []
            for tag, name, color, ls, sel in (("rew", "Fe I", "tab:blue", "-", used & (ion == 1)),
                                              ("rew_fe2", "Fe II", "tab:red", "-", used & (ion == 2)),
                                              ("rew_all", "Fe I+II", "k", "--", used)):
                sl = info.get(f"slope_{tag}", np.nan)
                if np.isfinite(sl) and sel.any():
                    xx = np.array([x[sel].min(), x[sel].max()])
                    ax.plot(xx, info[f"icpt_{tag}"] + sl * xx, color=color, ls=ls, lw=1.0)
                    parts.append(f"{name} {sl:+.3f}+/-{info[f'slope_{tag}_err']:.3f}")
            ax.set_title("slope: " + ", ".join(parts), fontsize=8)
        for k, color in ((1, "tab:blue"), (2, "tab:red")):                      # the totals
            m, e = info.get(f"A{k}"), info.get(f"e{k}")
            if m is not None and np.isfinite(m):
                ax.axhspan(m - e, m + e, color=color, alpha=0.10, lw=0)
                ax.axhline(m, color=color, ls=":", lw=1.0, label=f"mean Fe {'I' * k}: {m:.3f} +/- {e:.3f}")
        ax.set_ylim(lo - 0.02, hi + 0.02)
        ax.set_xlabel(label)
        ax.set_ylabel("A(Fe)")
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(f"{title}\n{totals_text(info)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


_SELECTION_COLORS = {"used": "black", "sigma-clipped": "0.45", "flagged": "tab:orange", "rejected": "tab:red"}


def selection_kind(selection: str) -> str:
    """"used", "sigma-clipped", "flagged" or "rejected" from a `selection` string ("" if unknown)."""
    return selection.split(" ")[0].rstrip(":") if selection else ""


def read_bestfit(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """wavelength, observed, model, used-in-fit mask, no-Fe model, the A(Fe) -/+ offset models (2 x n) and that
    offset [dex] from a bestfit.csv (older files lack the last columns: all pixels used, no-Fe and band models =
    nan, offset = nan)."""
    with Path(path).open() as f:
        head = f.readline().strip().split(",")
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    used = a[:, 3].astype(bool) if a.shape[1] > 3 else np.ones(len(a), bool)
    nofe = a[:, 4] if a.shape[1] > 4 else np.full(len(a), np.nan)
    if a.shape[1] > 6:
        band, offset = a[:, 5:7].T, float(head[6].split("+")[-1])
    else:
        band, offset = np.full((2, len(a)), np.nan), np.nan
    return a[:, 0], a[:, 1], a[:, 2], used, nofe, band, offset


def read_cont_pixels(path: Path) -> np.ndarray | None:
    """The cont_pixel column of a bestfit.csv (0 not a continuum pixel, 1 used for c, 2 clipped), None for older
    files and runs that did not use cont_method = "median_clip"."""
    with Path(path).open() as f:
        head = f.readline().strip().split(",")
    if "cont_pixel" not in head:
        return None
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, usecols=head.index("cont_pixel")).ravel().astype(int)
    return a if a.any() else None


def plot_overview(rows: list[dict], run_dir: Path, path: Path, windows: dict[str, tuple] | None = None,
                  title: str = "", marks: dict[str, str] | None = None, ncols: int = 8, width: float = 3.1,
                  totals: str = "", fit_settings: dict | None = None) -> None:
    """All line fits of a run in one image (from lines/<line_id>/bestfit.csv), sorted by wavelength and
    numbered. Panel colour = selection (black used, grey sigma-clipped, orange flagged, red rejected); the grey
    trace at the bottom of each panel is obs - fit around a zero line. `windows` (line_id -> (left, right))
    shades fit_left..fit_right; `marks` (line_id -> text) adds a line of text to a panel."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = sorted(rows, key=lambda r: float(r["wavelength"]))
    el = str(rows[0].get("species", "Fe")).split()[0] if rows else "Fe"
    windows, marks = windows or {}, marks or {}
    nrows = -(-len(rows) // ncols)
    head = 1.75                                           # inches for the figure title above the first row
    row_h = 2.35                                          # inches per row (three-line panel titles)
    fs = fit_settings or {}
    fitted = dict(rv=fs.get("fit_rv", True),              # older runs: these were always fitted / never
                  broad=fs.get("fit_broadening", fs.get("broadening") is None),
                  cont=fs.get("fit_continuum", False))
    profile = fs.get("broad_profile", "")
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, row_h * nrows + head), squeeze=False)

    def f(r, k):
        if k == "broad_kms" and k not in r:                  # runs made before the rename
            k = "fwhm_kms"
        try:
            return float(r.get(k, "nan"))
        except (TypeError, ValueError):
            return float("nan")

    for n, (ax, r) in enumerate(zip(axes.flat, rows), 1):
        lid = r["line_id"]
        sel = str(r.get("selection", ""))
        color = _SELECTION_COLORS.get(selection_kind(sel), "black")
        fit = Path(run_dir) / "lines" / lid / "bestfit.csv"
        if fit.exists():
            wl, obs, mod, used, nofe, band, _ = read_bestfit(fit)
            cpix = read_cont_pixels(fit)
            lo, hi = min(obs.min(), mod.min(), np.nanmin(band, initial=np.inf)), max(obs.max(), mod.max())
            base = lo - 0.12 * (hi - lo) - 0.02
            if lid in windows and np.isfinite(windows[lid]).all():
                ax.axvspan(*windows[lid], color="0.92", zorder=0)
            ax.axvline(f(r, "wavelength"), color="0.7", lw=0.6, zorder=0)
            for b in (f(r, "chi2_left"), f(r, "chi2_right")):
                if np.isfinite(b):
                    ax.axvline(b, color="tab:blue", lw=0.6, ls="--", zorder=0)
            ax.axhline(base, color="0.7", lw=0.5)
            ax.plot(wl, base + (obs - mod), color="0.5", lw=0.6)
            ax.plot(wl[used], obs[used], "k.", ms=1.5)
            ax.plot(wl[~used], obs[~used], ".", color="0.75", ms=1.5)
            ax.axhline(f(r, 'cont'), color="k", lw=0.6)
            if np.isfinite(band).any():
                ax.fill_between(wl, band[0], band[1], color="tab:red", alpha=0.2, lw=0, zorder=1)
            ax.plot(wl, mod, "r-", lw=0.8)
            if np.isfinite(nofe).any():
                ax.plot(wl, nofe, "-", color="tab:cyan", lw=0.8)
            plot_cont_pixels(ax, wl, obs, cpix, None, ms=2.8, label=False)   # c: the black line above
            ax.set_xlim(wl.min(), wl.max())
            ax.set_ylim(base - 0.04 * (hi - lo) - 0.01, hi + 0.04 * (hi - lo) + 0.005)
        else:
            ax.text(0.5, 0.5, f"no fit\n{r.get('status', '')}", ha="center", va="center", fontsize=7,
                    transform=ax.transAxes)
        if str(r.get("broad_at_limit", "")) == "True":
            color_b = "tab:purple"
            ax.text(0.98, 0.04, "broadening at limit", transform=ax.transAxes, fontsize=6.5, color=color_b,
                    ha="right", va="bottom")
        if str(r.get("stop_reason", "")) == "max_synth":
            ax.text(0.98, 0.14, "max syntheses reached", transform=ax.transAxes, fontsize=6.5, color="tab:purple",
                    ha="right", va="bottom")
        note = str(r.get("flag", "") or "")
        if note and not is_reject(note):
            ax.text(0.02, 0.96, f"flag: {note}"[:45], transform=ax.transAxes, fontsize=6.5, color="tab:orange",
                    va="top", weight="bold")
        short = {"used": "used", "sigma-clipped": "sigma-clipped", "flagged": "flagged",
                 "rejected": sel.replace("rejected: ", "rej: ")[:34]}.get(selection_kind(sel), sel[:34])
        fix = lambda k: "" if fitted[k] else " (fixed)"
        ax.set_title(f"{n}. {lid}  A={f(r, 'A'):.2f}+/-{f(r, 'sigma'):.2f}  {short}\n"
                     f"misfit {f(r, 'misfit'):.3f}  chi2r {f(r, 'chi2_red'):.2f}\n"
                     f"RV {f(r, 'dv_kms'):+.2f}{fix('rv')}  b {f(r, 'broad_kms'):.2f}{fix('broad')}  "
                     f"c {f(r, 'cont'):.3f}{fix('cont')}"
                     + ({"median_clip": f" med {f(r, 'cont_npix'):.0f}px/{f(r, 'cont_nclip'):.0f}clip"}
                        .get(str(r.get("cont_method", "")), " LSQ fallback" if "median_clip" in
                             str(r.get("cont_method", "")) else "")),
                     fontsize=6.5, color=color, loc="left")
        if lid in marks:
            ax.text(0.02, 0.04, marks[lid], transform=ax.transAxes, fontsize=6.5, color="tab:blue",
                    va="bottom")
        for side in ax.spines.values():
            side.set_edgecolor(color)
            side.set_linewidth(1.6 if color != "black" else 0.8)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
        ax.ticklabel_format(useOffset=False, axis="x")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    fig.suptitle(f"{title}\n{totals}\npanel colour: black used, grey sigma-clipped, red rejected "
                 f"(quality cuts or by hand); orange text: flagged by hand (still used);  \ngrey band: fit_left..fit_right;  dashed: fit region;  light grey points: outside it;  cyan: no-{el} profile;  "
                 + (f"red band: A({el}) +/- {fs['abund_band_offset']:g} dex;  " if fs.get("abund_band") else "") +
                 "\nbottom trace: obs - fit;  green rings: continuum pixels (median_clip), orange crosses: clipped;  "
                 "black line: c\n"
                 f"per panel: RV shift [km/s], b = extra broadening [km/s, faltbon {profile or 'FWHM'} argument], c = continuum "
                 "factor; (fixed) = not fitted in this run", fontsize=10,
                 y=1 - 0.25 / (row_h * nrows + head), va="top")
    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.02, top=1 - head / (row_h * nrows + head),
                        wspace=0.1, hspace=0.3)
    fig.savefig(path, dpi=120)
    plt.close(fig)
