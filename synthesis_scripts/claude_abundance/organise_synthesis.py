#!/usr/bin/env python3
"""
Sorts the runs of synthesize_region.py into runs/<star>/synthesis/<element>/<feature>/ and writes one INDEX.csv per element.

Old layout:  runs/<star>/synthesis/<time>_<El>_<lo>-<hi>[_fit][_<label>]/
New layout:  runs/<star>/synthesis/<El>/<feature>/<time>_<lo>-<hi>[_fit][_<label>]/

The features are REGIONS of synthesize_region.py (the one list for both scripts). A run goes to the feature of its element
whose range, widened by MATCH_PAD on each side, contains the centre of the run's range (the closest feature centre when
several do); a run that matches none goes to <El>/misc/. Element, range and label come from the folder name, whose
hand-added suffixes (_old_ll, _1.70, ...) are kept as the label.

Runs without summary.yaml (crashed) are deleted when DELETE_WITHOUT_SUMMARY, unless younger than MIN_AGE_HOURS (they may
still be running). Nothing else is deleted, and folders already in the new layout are not touched.

APPLY = False (default) only prints what would happen. With APPLY = True the moves are made and appended, old -> new, to
runs/<star>/synthesis/moves.log (undo: move them back). The folders are moved whole: no file in them changes.

INDEX.csv (rewritten on every call, and by synthesize_region.py after each run): one row per run of the element, sorted
by feature and time: the folder, range, mode, what was free, A(X), [X/Fe], 12C/13C, f_odd, chi^2_red, RV, broadening, ...
"""

from __future__ import annotations

import csv
import re
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fe_line_fit import RUNS_DIR
from synthesize_region import REGIONS

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

STARS = None                  # None: every star with runs/<star>/synthesis/; else e.g. ["HD196944"]
APPLY = False                 # False: print the plan only; True: move / delete and write the indexes
MATCH_PAD = 5.0               # A: a feature's range is widened by this when matching an old run's centre
DELETE_WITHOUT_SUMMARY = True # delete old-layout runs without summary.yaml (crashed runs)
MIN_AGE_HOURS = 2.0           # ... but only when older than this

# ---------------------------------------------------------------------------

OLD_NAME = re.compile(r"^(?P<time>\d{8}_\d{6})_(?P<el>[A-Z][a-z]?)_(?P<lo>\d+)-(?P<hi>\d+)(?P<fit>_fit)?(?:_(?P<label>.+))?$")
NEW_NAME = re.compile(r"^(?P<time>\d{8}_\d{6})_(?P<lo>\d+)-(?P<hi>\d+)(?P<fit>_fit)?(?:_(?P<label>.+))?$")
MISC = "misc"


def classify(element: str, lo: float, hi: float) -> str:
    """The REGIONS key for a run of `element` over lo-hi, or MISC."""
    centre = (lo + hi) / 2
    hits = []
    for name, reg in REGIONS.items():
        a, b = reg["range"]
        if reg["element"] == element and a - MATCH_PAD <= centre <= b + MATCH_PAD:
            hits.append((abs(centre - (a + b) / 2), name))
    return min(hits)[1] if hits else MISC


def plan_star(syn: Path) -> tuple[list[tuple[Path, Path]], list[Path], list[str]]:
    """(moves (old, new), deletions, notes) for the old-layout runs in runs/<star>/synthesis/."""
    moves, deletions, notes = [], [], []
    for d in sorted(p for p in syn.iterdir() if p.is_dir()):
        m = OLD_NAME.match(d.name)
        if not m:
            continue                                     # an element folder (new layout) or something else
        if not (d / "summary.yaml").exists():
            age_h = (time.time() - d.stat().st_mtime) / 3600
            if not DELETE_WITHOUT_SUMMARY:
                notes.append(f"no summary.yaml, kept in place: {d.name}")
            elif age_h < MIN_AGE_HOURS:
                notes.append(f"no summary.yaml but only {age_h:.1f} h old (still running?), kept: {d.name}")
            else:
                deletions.append(d)
            continue
        el, lo, hi = m["el"], float(m["lo"]), float(m["hi"])
        feature = classify(el, lo, hi)
        new = f"{m['time']}_{m['lo']}-{m['hi']}{m['fit'] or ''}" + (f"_{m['label']}" if m["label"] else "")
        target = syn / el / feature / new
        if target.exists():
            notes.append(f"target exists, skipped: {d.name} -> {target.relative_to(syn)}")
            continue
        moves.append((d, target))
    return moves, deletions, notes


def _num(x, digits: int = 3):
    return None if x is None else round(float(x), digits)


def index_row(feature: str, run: Path) -> dict:
    """One INDEX.csv row from a run's summary.yaml (fit results in fit mode, the nominal model in synth mode)."""
    s = yaml.safe_load((run / "summary.yaml").read_text()) or {}
    m = NEW_NAME.match(run.name)
    fit = s.get("fit") or {}
    nominal = (s.get("models") or {}).get("nominal") or {}
    is_fit = s.get("mode") == "fit" and bool(fit)
    free = [k for k, v in (s.get("fit_free") or {}).items() if v] if is_fit else []
    lo, hi = (s.get("range") or [None, None])[:2]
    return dict(
        feature=feature, run=run.name,
        time=(f"{m['time'][:4]}-{m['time'][4:6]}-{m['time'][6:8]} {m['time'][9:11]}:{m['time'][11:13]}" if m else ""),
        label=s.get("label") or (m["label"] if m else None),
        lo=_num(lo, 2), hi=_num(hi, 2), mode=s.get("mode"), nlte=s.get("nlte"), free=" ".join(free),
        A=_num(fit.get("A") if is_fit else s.get("A_nominal")),
        sigma_A=_num(fit.get("sigma")) if "abundance" in free else None,
        xfe=_num(fit.get("xfe") if is_fit else s.get("xfe_nominal")),
        c12_c13=_num(fit.get("ratio") if is_fit else s.get("c12_c13"), 2),
        c12_c13_err=(f"+{fit.get('ratio_err_hi')}/-{fit.get('ratio_err_lo')}" if fit.get("ratio_note") else None),
        f_odd=_num(fit.get("f_odd") if is_fit else s.get("f_odd"), 4),
        f_odd_err=(f"+{fit.get('f_odd_err_hi')}/-{fit.get('f_odd_err_lo')}" if fit.get("f_odd_note") else None),
        chi2_red=_num(nominal.get("chi2_red"), 3), rms=_num(nominal.get("rms"), 5),
        rv_kms=_num(fit.get("rv_total_kms") if is_fit else s.get("rv_shift"), 3),
        broad_kms=_num(fit.get("broad_kms") if is_fit else s.get("broadening"), 2),
        cont=(fit.get("cont") or [None])[0] if is_fit else s.get("cont_scale"),
        teff=s.get("teff"), logg=s.get("logg"), feh=s.get("feh_atmosphere"), vmic=s.get("vmic"),
        include=s.get("include"), exclude=s.get("exclude") or None,
        molecules=" ".join(s.get("molecules") or []),
    )


def write_index(element_dir: Path) -> Path:
    """Rewrite <element_dir>/INDEX.csv from every <feature>/<run>/summary.yaml below it."""
    rows = []
    for fdir in sorted(p for p in element_dir.iterdir() if p.is_dir()):
        for run in sorted(p for p in fdir.iterdir() if p.is_dir()):
            if (run / "summary.yaml").exists():
                try:
                    rows.append(index_row(fdir.name, run))
                except Exception as exc:                  # an odd summary must not stop the index
                    print(f"  index: skipped {run.relative_to(element_dir)}: {exc}")
    out = element_dir / "INDEX.csv"
    if rows:
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return out


def main() -> None:
    syns = ([RUNS_DIR / s / "synthesis" for s in STARS] if STARS else sorted(RUNS_DIR.glob("*/synthesis")))
    for syn in syns:
        if not syn.is_dir():
            print(f"{syn}: not found")
            continue
        star = syn.parent.name
        moves, deletions, notes = plan_star(syn)
        print(f"\n=== {star}: {len(moves)} to move, {len(deletions)} to delete ===")
        counts: dict[str, int] = {}
        for old, new in moves:
            key = str(new.parent.relative_to(syn))
            counts[key] = counts.get(key, 0) + 1
            print(f"  {old.name:45s} -> {new.relative_to(syn)}")
        for d in deletions:
            print(f"  DELETE (no summary.yaml)  {d.name}")
        for n in notes:
            print(f"  note: {n}")
        if counts:
            print("  per feature: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        if not APPLY:
            continue
        with (syn / "moves.log").open("a") as log:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for old, new in moves:
                new.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old), str(new))
                log.write(f"{stamp}  {old.relative_to(syn)} -> {new.relative_to(syn)}\n")
            for d in deletions:
                shutil.rmtree(d)
                log.write(f"{stamp}  deleted {d.relative_to(syn)} (no summary.yaml)\n")
        for el_dir in sorted(p for p in syn.iterdir() if p.is_dir() and not OLD_NAME.match(p.name)):
            print(f"  index: {write_index(el_dir)}")
    if not APPLY:
        print("\nDry run: nothing changed. Set APPLY = True to do it.")


if __name__ == "__main__":
    main()
