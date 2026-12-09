#!/usr/bin/env python3
"""
Statistical errors and covariance of the spectroscopic stellar parameters (Teff, logg, vmic, [Fe/H]) of one star.

Run it as a plain script: edit the settings below, then `python parameter_errors.py`.

The parameters are the point where the four conditions of AUTO_TUNE (find_stellar_parameters) vanish:
    c_teff = slope of A(Fe I) against EP                        (excitation balance)
    c_logg = A(Fe II) - A(Fe I)                                 (ionisation balance)
    c_vmic = slope of A against REW, Fe I + Fe II or Fe I only  (VMIC_SLOPE)
    c_feh  = A(Fe I) - 7.45 - [Fe/H]                            (atmosphere metallicity = iron abundance)
Measured on a finite set of lines, the conditions have a covariance C_s. Around the solution dc = J dp (J = dc/dp,
4 x 4), and the solution moves by dp = -J^-1 dc, so the parameter covariance is
    C_p = J^-1 C_s J^-T.

What it does:
  1. one fe_abundance run at the base point (parameters and fit settings of SETTINGS_FROM, normally the converged
     run) and one run per parameter, moved by STEP (one-sided finite differences). They are ordinary run directories
     in runs/<star>/fe_abundance/ (name ends in _err_<base|teff|logg|vmic|feh>); REUSE_RUNS skips any of them;
  2. J from the conditions of these five runs. FIXED_SELECTION = True computes the conditions of every run on the same
     lines (those used in the base run), so a line moving in or out of the sigma clipping does not enter J;
  3. C_s. Every condition is a linear combination of the line abundances (plain means and least-squares slopes, as
     analyze() in fe_line_fit.py): c = L A. With independent line errors of the size of the line-to-line scatter
     (s1 for every Fe I line, s2 for every Fe II line): C_s = L diag(s^2) L^T. The diagonal is (to <1 %) the error
     analyze() gives each condition (slope errors, dA_err, e1); the off-diagonal terms are the correlations of
     conditions that share lines (A(Fe I) is in c_logg and c_feh, EP and REW of the Fe I lines are correlated, ...).
     A bootstrap over the lines (Fe I and Fe II resampled separately) is the check;
  4. C_p, the errors and correlations, and for comparison: C_s without its correlations, and the "one condition per
     parameter" errors sigma(c_q) / |dc_q/dq|; the other VMIC_SLOPE definition; the line-scatter error of A(Fe) and the
     total one (= sigma([Fe/H]) from C_p, because c_feh = 0 ties [Fe/H] to A(Fe I));
  5. COMPARE_RUNS (optional): a Jacobian from earlier finite-difference runs (e.g. those of the AUTO_TUNE that found
     the parameters; best with steps of the opposite sign): linearity check, and a central-difference C_p.

These are internal (statistical) errors given the line list, the atmospheres and the NLTE model. Nothing here covers
1D/LTE-vs-NLTE/model-atom systematics, a zero-point error of all log gf values or the choice of conditions.

Everything goes to ~/NICO/runs/<star>/fe_errors/<time>_T.._g.._v.._z.._<NLTE|LTE>/ :
    errors.yaml      base point, steps, run directories, conditions per run, J, C_s, C_p (and the variants), errors,
                     correlation matrices, A(Fe I) / A(Fe II) sensitivities
    report.txt       the printed summary
    ellipses.png     1 sigma error ellipses of every pair of parameters
    runs.yaml        the run directories, written as the runs finish (put them in REUSE_RUNS after an interruption)
    parameter_errors.py   copy of this script
"""

from __future__ import annotations

import csv
import dataclasses
import shutil
import sys
import time
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                 # find fe_line_fit.py next to this script
from fe_line_fit import (RUNS_DIR, SOLAR_FE, FitSettings, individual_abundances, line_flags_path, load_line_flags,
                         load_lines, load_spectrum, load_star_config, resolve_path)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

SELECTED_STAR = "TIC396792499"
# fe_abundance run whose parameters (Teff, logg, vmic, [Fe/H], NLTE, mass), fit settings, line file, reference
# scaling and abundance overrides (its summary.yaml) define the base point. Star config, reference abundances, 12C/13C
# and line flags are the current ones (differences to that run are printed).
SETTINGS_FROM = "runs/TIC396792499/fe_abundance/20261117_174641_T4681_g1.17_v1.35_z-2.21_NLTE_tune04"
BASE = {}                                  # overrides of the base parameters, e.g. dict(teff=5210)
STEP = dict(teff=-100.0, logg=-0.20, vmic=-0.20, feh=-0.20)   # finite-difference steps (sign = direction). Here:
                                           # downwards, so Teff/logg/[Fe/H] stay inside the same MARCS / DC grid cell
                                           # (5000-5250 K, 1.5-2.0, -2.5..-2.0) and the AUTO_TUNE runs (+ steps) are
                                           # the other side
VMIC_SLOPE = "all"                         # condition for vmic: "all" = REW slope of Fe I + Fe II (AUTO_TUNE after the
                                           # switch), "fe1" = Fe I only. The other one is reported as a variant
FIXED_SELECTION = True                     # conditions of every run on the lines used in the base run
REUSE_RUNS = dict(
    base="runs/TIC396792499/fe_abundance/20261118_174019_T4681_g1.17_v1.35_z-2.21_NLTE_err_base",
    teff="runs/TIC396792499/fe_abundance/20261118_174227_T4581_g1.17_v1.35_z-2.21_NLTE_err_teff",
    logg="runs/TIC396792499/fe_abundance/20261118_174434_T4681_g0.97_v1.35_z-2.21_NLTE_err_logg",
    vmic="runs/TIC396792499/fe_abundance/20261118_174632_T4681_g1.17_v1.15_z-2.21_NLTE_err_vmic",
    feh="runs/TIC396792499/fe_abundance/20261118_174823_T4681_g1.17_v1.35_z-2.41_NLTE_err_feh",
)                                            # key (base, teff, logg, vmic, feh) -> run directory to use instead of a fit
# COMPARE_RUNS = dict(                       # optional second Jacobian (keys base + any of teff/logg/vmic/feh); {} = none
#     base="runs/HD196944/fe_abundance/20261117_112304_T5200_g1.81_v1.23_z-2.29_NLTE_tune00",
#     teff="runs/HD196944/fe_abundance/20261117_112457_T5300_g1.81_v1.23_z-2.29_NLTE_tune01",
#     logg="runs/HD196944/fe_abundance/20261117_112645_T5200_g2.01_v1.23_z-2.29_NLTE_tune02",
#     vmic="runs/HD196944/fe_abundance/20261117_112821_T5200_g1.81_v1.43_z-2.29_NLTE_tune03",
# )
COMPARE_RUNS = {}                       # optional second Jacobian (keys base + any of teff/logg/vmic/feh); {} = none
N_BOOT = 5000                              # bootstrap resamples of the lines (check of C_s)
SEED = 1
KEEP_LINE_FILES = False                    # keep lines/<line>/ in the run directories

# ---------------------------------------------------------------------------

PARAMS = ("teff", "logg", "vmic", "feh")
UNIT = dict(teff="K", logg="dex", vmic="km/s", feh="dex")
FMT = dict(teff="12.1f", logg="12.3f", vmic="12.3f", feh="12.3f")
ROUND = dict(teff=0, logg=2, vmic=2, feh=2)
QUANT = ("slope_ep", "dA", "slope_rew_all", "slope_rew", "c_feh", "A1", "A2")    # computed for every run
QUNIT = dict(slope_ep="dex/eV", dA="dex", slope_rew_all="dex/dex", slope_rew="dex/dex", c_feh="dex", A1="dex",
             A2="dex")
QLABEL = dict(slope_ep="slope EP", dA="FeII-FeI", slope_rew_all="slope REW I+II", slope_rew="slope REW I",
              c_feh="A1-7.45-[Fe/H]", A1="A(Fe I)", A2="A(Fe II)")

_report: list[str] = []


def say(s: str = "") -> None:
    print(s)
    _report.append(s)


def cond_names(vmic_slope: str) -> list[str]:
    return ["slope_ep", "dA", "slope_rew_all" if vmic_slope == "all" else "slope_rew", "c_feh"]


def fnum(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def listify(a) -> list:
    return np.asarray(a, float).round(10).tolist()


# ---------------------------------------------------------------------------
# Runs and their conditions
# ---------------------------------------------------------------------------

def read_run(d: Path) -> dict:
    """Parameters, summary and per-line A / EP / REW / status of an fe_abundance run directory."""
    summary = yaml.safe_load((d / "summary.yaml").read_text())
    with (d / "lines.csv").open() as f:
        rows = list(csv.DictReader(f))
    lines = {}
    for r in rows:
        A = fnum(r["A"])
        ok = (r["status"] == "ok" and r["at_boundary"] != "True" and np.isfinite(A) and np.isfinite(fnum(r["sigma"])))
        lines[r["line_id"]] = dict(ion=int(r["ion"]), ep=fnum(r["ep"]), rew=fnum(r["rew"]), A=A, ok=ok,
                                   used=r["selection"] == "used")
    p = dict(teff=float(summary["teff"]), logg=float(summary["logg"]), vmic=float(summary["vmic"]),
             feh=float(summary["feh_atmosphere"]))
    return dict(dir=d, summary=summary, lines=lines, p=p)


def own_selection(run: dict) -> tuple[list[str], list[str]]:
    used = [i for i, l in run["lines"].items() if l["used"]]
    return ([i for i in used if run["lines"][i]["ion"] == 1], [i for i in used if run["lines"][i]["ion"] == 2])


def slope(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - x.mean()
    return float(dx @ (y - y.mean()) / (dx @ dx))


def arrays(run: dict, ids1: list[str], ids2: list[str]):
    L = run["lines"]
    g = lambda ids, k: np.array([L[i][k] for i in ids], float)
    return g(ids1, "A"), g(ids1, "ep"), g(ids1, "rew"), g(ids2, "A"), g(ids2, "rew")


def _quant(a1, e1, r1, a2, r2, feh) -> list[float]:
    return [slope(e1, a1), a2.mean() - a1.mean(), slope(np.r_[r1, r2], np.r_[a1, a2]), slope(r1, a1),
            a1.mean() - SOLAR_FE - feh, a1.mean(), a2.mean()]


def quantities(run: dict, ids1: list[str], ids2: list[str]) -> dict[str, float]:
    """QUANT of a run on the given Fe I / Fe II lines (same formulas as analyze(): means, plain LSQ slopes)."""
    return dict(zip(QUANT, map(float, _quant(*arrays(run, ids1, ids2), run["p"]["feh"]))))


def operator(run: dict, ids1: list[str], ids2: list[str]) -> np.ndarray:
    """L (QUANT x lines, Fe I lines then Fe II lines): quantity = L @ A (+ a constant for c_feh)."""
    _, ep1, rew1, _, rew2 = arrays(run, ids1, ids2)
    n1, n2 = len(ids1), len(ids2)
    z1, z2 = np.zeros(n1), np.zeros(n2)

    def sw(x):
        d = x - x.mean()
        return d / (d @ d)
    mean1, mean2 = np.r_[np.full(n1, 1 / n1), z2], np.r_[z1, np.full(n2, 1 / n2)]
    rows = dict(slope_ep=np.r_[sw(ep1), z2], dA=mean2 - mean1, slope_rew_all=sw(np.r_[rew1, rew2]),
                slope_rew=np.r_[sw(rew1), z2], c_feh=mean1, A1=mean1, A2=mean2)
    return np.array([rows[k] for k in QUANT])


def bootstrap_cov(run: dict, ids1: list[str], ids2: list[str], n: int, seed: int) -> np.ndarray:
    """Covariance of QUANT from resampling the Fe I and the Fe II lines (separately, with replacement)."""
    a1, e1, r1, a2, r2 = arrays(run, ids1, ids2)
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(QUANT)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for b in range(n):
            i1, i2 = rng.integers(0, len(a1), len(a1)), rng.integers(0, len(a2), len(a2))
            out[b] = _quant(a1[i1], e1[i1], r1[i1], a2[i2], r2[i2], run["p"]["feh"])
    out = out[np.isfinite(out).all(axis=1)]
    return np.cov(out, rowvar=False)


def jacobian(runs: dict, select) -> np.ndarray:
    """d(QUANT)/d(PARAMS) per unit (K, dex, km/s, dex) from one-sided differences to runs["base"]; NaN columns for
    parameters without a run. `select(run)` -> (Fe I ids, Fe II ids)."""
    base = runs["base"]
    qb = quantities(base, *select(base))
    J = np.full((len(QUANT), len(PARAMS)), np.nan)
    for j, q in enumerate(PARAMS):
        if q not in runs:
            continue
        r = runs[q]
        h = r["p"][q] - base["p"][q]
        moved = [o for o in PARAMS if o != q and abs(r["p"][o] - base["p"][o]) > 1e-9]
        if moved or h == 0:
            raise SystemExit(f"{r['dir']}: not a step in {q} alone from {base['dir']} (also {moved}, h = {h})")
        qr = quantities(r, *select(r))
        J[:, j] = [(qr[k] - qb[k]) / h for k in QUANT]
    return J


def param_cov(Jc: np.ndarray, Cs: np.ndarray) -> np.ndarray:
    Ji = np.linalg.inv(Jc)
    return Ji @ Cs @ Ji.T


def corr(C: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def rows_of(names: list[str]) -> list[int]:
    return [QUANT.index(k) for k in names]


# ---------------------------------------------------------------------------
# Printing and plotting
# ---------------------------------------------------------------------------

def print_matrix(M: np.ndarray, rows: list[str], cols: list[str], fmt: str = "10.4f", width: int = 16) -> None:
    say(" " * width + "".join(f"{c:>{int(fmt.split('.')[0])}s}" for c in cols))
    for r, v in zip(rows, M):
        say(f"{r:<{width}s}" + "".join(format(x, fmt) for x in v))


def sigma_line(label: str, C: np.ndarray | None = None, sig: np.ndarray | None = None) -> str:
    s = np.sqrt(np.diag(C)) if sig is None else sig
    return f"  {label:<44s}" + "".join(f"{format(x, FMT[q])}" for q, x in zip(PARAMS, s))


def plot_ellipses(p0: dict, covs: list[tuple[str, np.ndarray, dict]], path: Path, title: str, text: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t = np.linspace(0, 2 * np.pi, 200)
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.5), sharex="col", sharey="row")
    for i in range(1, 4):
        for j in range(3):
            ax = axes[i - 1, j]
            if j >= i:
                ax.axis("off")
                continue
            x, y = PARAMS[j], PARAMS[i]
            for label, C, style in covs:
                sub = C[np.ix_([j, i], [j, i])]
                w, V = np.linalg.eigh(sub)
                pts = V @ (np.sqrt(np.clip(w, 0, None))[:, None] * np.vstack([np.cos(t), np.sin(t)]))
                ax.plot(p0[x] + pts[0], p0[y] + pts[1], label=label, **style)
            ax.plot(p0[x], p0[y], "k+", ms=8)
            if i == 3:
                ax.set_xlabel(f"{x} [{UNIT[x]}]")
            if j == 0:
                ax.set_ylabel(f"{y} [{UNIT[y]}]")
            ax.ticklabel_format(useOffset=False)
            ax.grid(True)
    axes[0, 0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.05, 1.0)).set_in_layout(False)
    axes[0, 2].text(0.0, -0.25, text, family="monospace", fontsize=9, va="top", transform=axes[0, 2].transAxes).set_in_layout(False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if VMIC_SLOPE not in ("all", "fe1"):
        raise SystemExit(f"VMIC_SLOPE must be 'all' or 'fe1', not {VMIC_SLOPE!r}")
    loader = SourceFileLoader("find_stellar_parameters", str(HERE / "find_stellar_parameters"))
    fsp = module_from_spec(spec_from_loader("find_stellar_parameters", loader))
    loader.exec_module(fsp)                                   # run_point / new_run_dir / the interpolation
    fsp.KEEP_LINE_FILES = KEEP_LINE_FILES

    # --- base point and settings
    src = resolve_path(SETTINGS_FROM)
    ssum = yaml.safe_load((src / "summary.yaml").read_text())
    if ssum["star"] != SELECTED_STAR:
        raise SystemExit(f"SETTINGS_FROM is a run of {ssum['star']}, not {SELECTED_STAR}")
    p0 = {q: float(BASE.get(q, ssum["feh_atmosphere" if q == "feh" else q])) for q in PARAMS}
    nlte, mass = ("T" if ssum["nlte"] else "F"), float(ssum["mass"])
    mode = "NLTE" if nlte == "T" else "LTE"
    fields = {f.name for f in dataclasses.fields(FitSettings)}
    settings = FitSettings(**{k: v for k, v in ssum["fit_settings"].items() if k in fields})

    cfg = load_star_config(SELECTED_STAR)
    cfg.line_file = Path(ssum["line_file"])
    if ssum.get("reference_scaling") is None:
        cfg.reference_abundances, cfg.reference_notes, cfg.relative_abundances = {}, {}, {}
    else:
        cfg.reference_scaling = ssum["reference_scaling"]
    cfg.abundance_overrides = dict(ssum.get("abundance_overrides") or {})
    if ssum.get("c12_c13") is None:
        cfg.c12_c13 = None

    edir = (RUNS_DIR / SELECTED_STAR / "fe_errors" /
            f"{time.strftime('%Y%m%d_%H%M%S')}_T{p0['teff']:.0f}_g{p0['logg']:.2f}_v{p0['vmic']:.2f}"
            f"_z{p0['feh']:+.2f}_{mode}")
    edir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), edir / Path(__file__).name)

    say(f"{SELECTED_STAR} {mode}: parameter errors at Teff = {p0['teff']:.0f}  logg = {p0['logg']:.2f}  "
        f"vmic = {p0['vmic']:.2f}  [Fe/H] = {p0['feh']:+.2f}  (settings from {src.name})")
    say(f"-> {edir}")
    notes = []
    if cfg.c12_c13 != ssum.get("c12_c13"):
        notes.append(f"12C/13C {cfg.c12_c13} (SETTINGS_FROM run: {ssum.get('c12_c13')})")
    ia_now, ia_src = individual_abundances(cfg, p0["feh"]), ssum.get("individual_abundances") or {}
    diff = {el: (ia_src.get(el), ia_now.get(el)) for el in set(ia_now) | set(ia_src)
            if ia_now.get(el) != ia_src.get(el)}
    if diff:
        notes.append("individual abundances differ: " + ", ".join(f"{el} {a} -> {b}" for el, (a, b) in diff.items()))
    flags = load_line_flags(line_flags_path(cfg))
    if (src / "fe_line_flags.yaml").exists() and load_line_flags(src / "fe_line_flags.yaml") != flags:
        notes.append(f"line flags differ from the SETTINGS_FROM run ({line_flags_path(cfg)})")
    if str(cfg.spectrum_file) != ssum.get("spectrum"):
        notes.append(f"spectrum {cfg.spectrum_file} (SETTINGS_FROM run: {ssum.get('spectrum')})")
    for n in notes:
        say(f"note: {n}")
    lines = load_lines(cfg.line_file)
    spectrum = load_spectrum(cfg.spectrum_file, cfg.rv)

    # --- the five runs
    points = {"base": p0} | {q: dict(p0, **{q: round(p0[q] + STEP[q], ROUND[q])}) for q in PARAMS}
    run_dirs: dict[str, str] = {}
    guess = None
    for k, p in points.items():
        ptxt = f"Teff={p['teff']:.0f} logg={p['logg']:.2f} vmic={p['vmic']:.2f} [Fe/H]={p['feh']:+.2f}"
        if k in REUSE_RUNS:
            d = resolve_path(REUSE_RUNS[k])
            say(f"\n=== {k}: {ptxt}: reusing {d}")
        else:
            d = fsp.new_run_dir(cfg, flags, p["teff"], p["logg"], p["vmic"], p["feh"], nlte, suffix=f"_err_{k}")
            say(f"\n=== {k}: {ptxt}\n-> {d}")
            _, info = fsp.run_point(cfg, lines, spectrum, p["teff"], p["logg"], p["vmic"], p["feh"], nlte, mass, d,
                                    settings, flags, note=f"parameter_errors {edir.name}: {k}", a_guess=guess)
            say(f"  A(Fe I) = {info['A1']:.4f} ({info['n_fe1']})  A(Fe II) = {info['A2']:.4f} ({info['n_fe2']})  "
                f"slope EP {info['slope_ep']:+.4f}  REW I+II {info['slope_rew_all']:+.4f}  "
                f"REW I {info['slope_rew']:+.4f}")
        r = read_run(d)
        if any(abs(r["p"][q] - p[q]) > 1e-6 for q in PARAMS):
            raise SystemExit(f"{d} is at {r['p']}, not at the {k} point {p}")
        run_dirs[k] = str(d)
        (edir / "runs.yaml").write_text(yaml.dump(run_dirs, sort_keys=False))
        if k == "base":
            guess = {i: l["A"] for i, l in r["lines"].items() if np.isfinite(l["A"])}

    # --- lines common to every run
    runs = {k: read_run(Path(v)) for k, v in run_dirs.items()}
    cmp = {k: read_run(resolve_path(v)) for k, v in COMPARE_RUNS.items()} if COMPARE_RUNS else {}
    if cmp and "base" not in cmp:
        raise SystemExit("COMPARE_RUNS needs a 'base' entry")
    base = runs["base"]
    used = [i for i, l in base["lines"].items() if l["used"]]
    every = list(runs.values()) + list(cmp.values())
    common = [i for i in used if all(i in r["lines"] and r["lines"][i]["ok"] for r in every)]
    ids1 = [i for i in common if base["lines"][i]["ion"] == 1]
    ids2 = [i for i in common if base["lines"][i]["ion"] == 2]
    dropped = sorted(set(used) - set(common))
    fixed = lambda run: (ids1, ids2)
    select = fixed if FIXED_SELECTION else own_selection
    a1, *_ = arrays(base, ids1, ids2)
    a2 = arrays(base, ids1, ids2)[3]
    s1, s2 = float(a1.std(ddof=1)), float(a2.std(ddof=1))
    say(f"\nlines: {len(ids1)} Fe I (scatter s1 = {s1:.4f}), {len(ids2)} Fe II (s2 = {s2:.4f}): those used in the "
        f"base run" + (f"; left out because not fitted in every run: {', '.join(dropped)}" if dropped else ""))
    say("conditions per run" + (" (fixed selection = the base run's lines)" if FIXED_SELECTION else
                                " (each run's own selection)") + ":")
    qrun = {k: quantities(r, *select(r)) for k, r in runs.items()}
    say(f"  {'run':<6s}" + "".join(f"{QLABEL[k]:>16s}" for k in QUANT))
    for k, qq in qrun.items():
        say(f"  {k:<6s}" + "".join(f"{qq[x]:16.5f}" for x in QUANT))
    own = {k: own_selection(r) for k, r in runs.items()}
    moved = {k: (len(o[0]), len(o[1])) for k, o in own.items() if (set(o[0]), set(o[1])) != (set(ids1), set(ids2))}
    if moved:
        say("  own selections differ (Fe I, Fe II used): " + ", ".join(f"{k} {n}" for k, n in moved.items()))

    # --- Jacobian
    J = jacobian(runs, select)
    J_alt = jacobian(runs, own_selection if FIXED_SELECTION else fixed)
    names = cond_names(VMIC_SLOPE)
    ci = rows_of(names)
    Jc = J[ci]
    say(f"\nJacobian d(condition)/d(parameter), per {', '.join(UNIT[q] for q in PARAMS)}; steps "
        + ", ".join(f"{q} {STEP[q]:+g}" for q in PARAMS) + ":")
    print_matrix(J, [QLABEL[k] for k in QUANT], list(PARAMS), fmt="12.6f")
    say(f"  rows used: {', '.join(QLABEL[k] for k in names)}   cond(J scaled to 100 K / 0.2 / 0.2 / 0.1) = "
        f"{np.linalg.cond(Jc * np.array([100, 0.2, 0.2, 0.1])):.1f}")

    # --- C_s
    Lop = operator(base, ids1, ids2)
    A_vec = np.r_[arrays(base, ids1, ids2)[0], arrays(base, ids1, ids2)[3]]
    qb = quantities(base, ids1, ids2)
    chk = Lop @ A_vec - np.array([qb[k] for k in QUANT])
    chk[QUANT.index("c_feh")] -= SOLAR_FE + base["p"]["feh"]
    assert np.allclose(chk, 0, atol=1e-9), f"linear operator does not reproduce the conditions: {chk}"
    var = np.r_[np.full(len(ids1), s1 ** 2), np.full(len(ids2), s2 ** 2)]
    Cq = Lop @ np.diag(var) @ Lop.T
    Cq_boot = bootstrap_cov(base, ids1, ids2, N_BOOT, SEED)
    Cs, Cs_boot = Cq[np.ix_(ci, ci)], Cq_boot[np.ix_(ci, ci)]
    res = base["summary"]["results"]
    pipe = dict(slope_ep=res["slope_ep_err"], dA=res["dA_err"], slope_rew_all=res["slope_rew_all_err"],
                slope_rew=res["slope_rew_err"], c_feh=res["e1"])
    say("\nC_s, condition errors (analytic | bootstrap | analyze() of the base run) and correlations (analytic):")
    for k, i in zip(names, range(len(names))):
        say(f"  {QLABEL[k]:<16s} {np.sqrt(Cs[i, i]):.5f} | {np.sqrt(Cs_boot[i, i]):.5f} | {pipe[k]:.5f}  "
            f"{QUNIT[k]}")
    print_matrix(corr(Cs), [QLABEL[k] for k in names], [QLABEL[k][:9] for k in names], fmt="10.3f")
    say("  bootstrap correlations:")
    print_matrix(corr(Cs_boot), [QLABEL[k] for k in names], [QLABEL[k][:9] for k in names], fmt="10.3f")

    # --- C_p and variants
    Cp = param_cov(Jc, Cs)
    variants = {"analytic C_s (adopted)": Cp,
                "bootstrap C_s": param_cov(Jc, Cs_boot),
                "C_s without correlations": param_cov(Jc, np.diag(np.diag(Cs))),
                ("J from each run's own selection" if FIXED_SELECTION else "J on the base run's lines"):
                    param_cov(J_alt[ci], Cs)}
    other = "fe1" if VMIC_SLOPE == "all" else "all"
    co = rows_of(cond_names(other))
    variants[f"vmic from the {'Fe I' if other == 'fe1' else 'Fe I+II'} REW slope"] = \
        param_cov(J[co], Cq[np.ix_(co, co)])
    naive = np.array([np.sqrt(Cs[i, i]) / abs(Jc[i, i]) for i in range(4)])
    J_cmp = J_cen = None
    if cmp:
        J_cmp = jacobian(cmp, select)
        for j in range(4):                                     # parameters the compare runs do not step: ours
            if not np.isfinite(J_cmp[:, j]).all():
                J_cmp[:, j] = J[:, j]
        J_cen = 0.5 * (J + J_cmp)
        variants["J from COMPARE_RUNS"] = param_cov(J_cmp[ci], Cs)
        variants["central J (mean of both)"] = param_cov(J_cen[ci], Cs)

    sig = np.sqrt(np.diag(Cp))
    say(f"\nC_p = J^-1 C_s J^-T  (vmic from the {'Fe I+II' if VMIC_SLOPE == 'all' else 'Fe I'} REW slope)")
    say(f"  {'1 sigma':<44s}" + "".join(f"{q + ' [' + UNIT[q] + ']':>12s}" for q in PARAMS))
    for label, C in variants.items():
        say(sigma_line(label, C))
    say(sigma_line("one condition per parameter: s(c_q)/|dc_q/dq|", sig=naive))
    say("  correlation matrix (adopted):")
    print_matrix(corr(Cp), list(PARAMS), list(PARAMS), fmt="9.3f", width=8)
    say("  covariance matrix (adopted; K, dex, km/s, dex):")
    print_matrix(Cp, list(PARAMS), list(PARAMS), fmt="12.5f", width=8)

    if J_cmp is not None:
        say("\nlinearity: J columns from our runs vs COMPARE_RUNS (per unit):")
        for j, q in enumerate(PARAMS):
            if q not in cmp:
                continue
            say(f"  d/d{q:<5s}" + "".join(f"  {QLABEL[k]} {J[i, j]:+.5f}/{J_cmp[i, j]:+.5f}"
                                          for i, k in zip(ci, names)))

    # --- A(Fe): line scatter alone and with the parameter errors
    ia1, ia2 = QUANT.index("A1"), QUANT.index("A2")
    g1, g2 = J[ia1], J[ia2]
    say("\nsensitivity of the mean abundances (per 1 sigma of each parameter, others fixed):")
    say(f"  {'':10s}" + "".join(f"{q:>10s}" for q in PARAMS))
    say(f"  {'A(Fe I)':10s}" + "".join(f"{x:+10.4f}" for x in g1 * sig))
    say(f"  {'A(Fe II)':10s}" + "".join(f"{x:+10.4f}" for x in g2 * sig))
    quad1 = float(np.sqrt(res["e1"] ** 2 + np.sum((g1 * sig) ** 2)))
    quad2 = float(np.sqrt(res["e2"] ** 2 + np.sum((g2 * sig) ** 2)))
    full1 = float(np.sqrt(g1 @ Cp @ g1))
    say(f"  A(Fe I)  = {qb['A1']:.3f}: line scatter {res['e1']:.3f}; total (= sigma [Fe/H] of C_p, everything "
        f"correlated) {sig[3]:.3f}")
    say(f"            for comparison: params alone with covariance {full1:.3f}; scatter (+) each parameter in "
        f"quadrature {quad1:.3f}")
    say(f"  A(Fe II) = {qb['A2']:.3f}: line scatter {res['e2']:.3f}; quadrature sum {quad2:.3f}")

    # --- output
    plot_ellipses(
        p0, [("analytic C_s (adopted)", Cp, dict(color="k", lw=1.4)),
             ("bootstrap C_s", variants["bootstrap C_s"], dict(color="tab:blue", ls="--", lw=1.0)),
             ("C_s without correlations", variants["C_s without correlations"], dict(color="tab:orange", ls=":",
                                                                                      lw=1.2))]
        + ([("central J", variants["central J (mean of both)"], dict(color="tab:green", ls="-.", lw=1.0))]
           if J_cen is not None else []),
        edir / "ellipses.png",
        f"{SELECTED_STAR} {mode}: 1 sigma ellipses around Teff {p0['teff']:.0f}, logg {p0['logg']:.2f}, "
        f"vmic {p0['vmic']:.2f}, [Fe/H] {p0['feh']:+.2f}",
        "\n".join([f"{q:5s} +/- {format(s, FMT[q].replace('12', ''))} {UNIT[q]}" for q, s in zip(PARAMS, sig)]
                  + ["", "correlations:"]
                  + [f"{PARAMS[i]}-{PARAMS[j]}: {corr(Cp)[i, j]:+.2f}" for i in range(4) for j in range(i + 1, 4)]))

    def mat(M, rows, cols):
        return {r: {c: float(round(M[i, j], 10)) for j, c in enumerate(cols)} for i, r in enumerate(rows)}
    out = dict(
        star=SELECTED_STAR, mode=mode, base=p0, step=dict(STEP), settings_from=str(src), vmic_slope=VMIC_SLOPE,
        fixed_selection=FIXED_SELECTION, notes=notes, run_dirs=run_dirs,
        compare_runs={k: str(v["dir"]) for k, v in cmp.items()},
        lines=dict(n_fe1=len(ids1), n_fe2=len(ids2), s1=s1, s2=s2, left_out=dropped, fe1=ids1, fe2=ids2),
        conditions_per_run={k: {x: float(v) for x, v in qq.items()} for k, qq in qrun.items()},
        conditions=names,
        jacobian_per_unit=mat(J, QUANT, PARAMS),
        jacobian_other_selection=mat(J_alt, QUANT, PARAMS),
        jacobian_compare=mat(J_cmp, QUANT, PARAMS) if J_cmp is not None else None,
        C_s=dict(analytic=mat(Cs, names, names), bootstrap=mat(Cs_boot, names, names),
                 errors_analytic={k: float(np.sqrt(Cs[i, i])) for i, k in enumerate(names)},
                 errors_bootstrap={k: float(np.sqrt(Cs_boot[i, i])) for i, k in enumerate(names)},
                 errors_analyze={k: float(pipe[k]) for k in names},
                 correlation=mat(corr(Cs), names, names)),
        C_p=mat(Cp, PARAMS, PARAMS),
        sigma=dict(zip(PARAMS, map(float, sig))),
        correlation=mat(corr(Cp), PARAMS, PARAMS),
        sigma_variants={label: dict(zip(PARAMS, map(float, np.sqrt(np.diag(C))))) for label, C in variants.items()}
        | {"one condition per parameter": dict(zip(PARAMS, map(float, naive)))},
        A_FeI=dict(value=qb["A1"], line_scatter=float(res["e1"]), total=float(sig[3]), quadrature_sum=quad1,
                   per_sigma=dict(zip(PARAMS, map(float, g1 * sig)))),
        A_FeII=dict(value=qb["A2"], line_scatter=float(res["e2"]), quadrature_sum=quad2,
                    per_sigma=dict(zip(PARAMS, map(float, g2 * sig)))),
    )
    (edir / "errors.yaml").write_text(yaml.dump(out, sort_keys=False))
    (edir / "report.txt").write_text("\n".join(_report) + "\n")
    print(f"\nResults in {edir}")


if __name__ == "__main__":
    main()
