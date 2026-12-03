"""Emission lines and their emissivity tables.

A line's emissivity coefficient eps(T, n_e) [erg cm^3 s^-1] is defined so that the power emitted per volume is
eps n_e n_ion, where n_ion is the density of the emitting ion for a collisionally excited line and of the recombining
ion for a recombination line. Tables are computed with PyNeb once per line and cached; the common lines ship with
the package, so PyNeb is only needed for new ones.

Collisional lines count excitation by electrons only: lines excited mainly by H or H2 in neutral gas ([C II] 158 um,
[O I] 63 um) are underestimated there.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from numba import njit, prange

LOG_T = np.linspace(1.0, 7.0, 121)
LOG_NE = np.linspace(-3.0, 12.0, 61)
LOG_FLOOR = -300.0
SHIPPED = Path(__file__).parent / "data" / "lines"
ALIASES = {"halpha": "H1 6563", "ha": "H1 6563", "hbeta": "H1 4861", "hb": "H1 4861"}
RECOMBINATION_SPECTRA = {("H", 1), ("He", 1), ("He", 2)}
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}
WAVELENGTH_TOLERANCE = 3e-3
_SPEC = re.compile(r"^\[?\s*([A-Z][a-z]?)\s*([IVX]+|\d+)\s*\]?[\s_]*([\d.+\s]+)$")


@dataclass(frozen=True)
class Line:
    """An emission line, or a blend of lines of one ion.

    element: symbol; spectrum: spectroscopic number (1 for neutral: "O", 3 is [O III]); waves: wavelengths in
    Angstrom; kind: "collisional" or "recombination".
    """

    element: str
    spectrum: int
    waves: tuple
    kind: str

    @classmethod
    def parse(cls, spec, kind=None):
        """Line from e.g. "O3 5007", "[O III] 5007", "S2 6716+6731", "H1 6563" or "Halpha" """
        if isinstance(spec, cls):
            return spec
        match = _SPEC.match(ALIASES.get(spec.strip().lower(), spec.strip()))
        if not match:
            raise ValueError(f"cannot parse emission line {spec!r}; expected e.g. 'O3 5007' or 'S2 6716+6731'")
        element, spectrum, waves = match.groups()
        spectrum = ROMAN[spectrum] if spectrum in ROMAN else int(spectrum)
        if kind is None:
            kind = "recombination" if (element, spectrum) in RECOMBINATION_SPECTRA else "collisional"
        return cls(element, spectrum, tuple(float(w) for w in waves.split("+")), kind)

    @property
    def key(self):
        waves = "+".join(f"{w:g}" for w in self.waves)
        return f"{self.element}{self.spectrum}_{waves}" + ("_rec" if self.kind == "recombination" else "")

    @property
    def wavelength(self):
        """Mean wavelength [Angstrom]"""
        return float(np.mean(self.waves))

    @property
    def ion_charge(self):
        """Charge of the ion whose density multiplies eps n_e"""
        return self.spectrum if self.kind == "recombination" else self.spectrum - 1


def cache_dir():
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "starforge_tools" / "lines"


def _pyneb_emissivity(line, T, n_e):
    """eps(T, n_e) on the grid T x n_e from PyNeb, summed over the blend, and the atomic data files used."""
    try:
        import pyneb
    except ImportError as err:
        raise ImportError(f"no emissivity table for {line.key}: building one needs PyNeb (pip install pyneb)") from err
    pyneb.log_.level = 1  # errors only

    def check(found, wave):
        if abs(found / wave - 1) > WAVELENGTH_TOLERANCE:
            raise ValueError(f"{line.element} {line.spectrum} has no line at {wave:g} A (nearest: {found:.1f} A)")

    eps = np.zeros((T.size, n_e.size))
    if line.kind == "recombination":
        atom = pyneb.RecAtom(line.element, line.spectrum)
        sources = [atom.recFitsFile] if hasattr(atom, "recFitsFile") else []
        for wave in line.waves:
            if atom.label_type == "wavelengths":
                label = min(atom.labels, key=lambda s: abs(float(s) - wave))
                check(float(label), wave)
                eps += atom.getEmissivity(T, n_e, label=label)
            else:
                upper, lower = atom.getTransition(wave)
                check(atom.getWave(upper, lower), wave)
                eps += atom.getEmissivity(T, n_e, lev_i=upper, lev_j=lower)
    else:
        atom = pyneb.Atom(line.element, line.spectrum)
        sources = [atom.atomFile, atom.collFile]
        for wave in line.waves:
            upper, lower = atom.getTransition(wave)
            check(atom.wave_Ang[upper - 1, lower - 1], wave)
            eps += atom.getEmissivity(T, n_e, lev_i=upper, lev_j=lower)
    return eps, f"PyNeb {pyneb.__version__}: " + ", ".join(sources)


def _extrapolate_in_T(log_eps):
    """Fill the temperatures a table does not cover (NaN) by extending its edge slope in log T."""
    for j in range(log_eps.shape[1]):
        good = np.flatnonzero(np.isfinite(log_eps[:, j]))
        if good.size < 2:
            raise ValueError("emissivity table has no valid temperatures")
        lo, hi = good[0], good[-1]
        slope = lambda a, b: (log_eps[b, j] - log_eps[a, j]) / (LOG_T[b] - LOG_T[a])
        log_eps[:lo, j] = log_eps[lo, j] + slope(lo, lo + 1) * (LOG_T[:lo] - LOG_T[lo])
        log_eps[hi + 1:, j] = log_eps[hi, j] + slope(hi - 1, hi) * (LOG_T[hi + 1:] - LOG_T[hi])
    return log_eps


def build_table(line):
    """(log10 eps on LOG_T x LOG_NE, description of the atomic data)"""
    with np.errstate(all="ignore"):  # PyNeb divides by zero internally for some atoms
        eps, source = _pyneb_emissivity(line, 10.0**LOG_T, 10.0**LOG_NE)
        log_eps = np.where(eps > 0, np.log10(eps), LOG_FLOOR)
    log_eps[np.isnan(eps)] = np.nan
    return np.maximum(_extrapolate_in_T(log_eps), LOG_FLOOR).astype(np.float32), source


_tables = {}


def emissivity_table(line, directory=None):
    """log10 eps of a line on LOG_T x LOG_NE, from memory, the shipped tables, the user cache, or else PyNeb.
    New tables are saved to `directory` (default: the user cache)."""
    line = Line.parse(line)
    if line.key in _tables:
        return _tables[line.key]
    for folder in (SHIPPED, cache_dir()):
        path = folder / f"{line.key}.npz"
        if path.exists():
            with np.load(path) as f:
                if f["log_T"].shape == LOG_T.shape and f["log_ne"].shape == LOG_NE.shape:
                    _tables[line.key] = f["log_eps"]
                    return _tables[line.key]
    log_eps, source = build_table(line)
    folder = Path(directory) if directory else cache_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f".{line.key}.{os.getpid()}.npz"
        np.savez(tmp, log_T=LOG_T, log_ne=LOG_NE, log_eps=log_eps, meta=json.dumps({"line": line.key, "source": source}))
        os.replace(tmp, folder / f"{line.key}.npz")  # atomic: parallel renders may build the same table
    except OSError:
        pass
    _tables[line.key] = log_eps
    return log_eps


@njit(parallel=True, cache=True)
def _interpolate(table, t0, inv_dt, n0, inv_dn, log_T, log_ne):
    """Bilinear in (log T, log n_e): clamped in T, extended linearly in log n_e (eps ~ 1/n_e above the critical density)."""
    nT, nn = table.shape
    out = np.empty(log_T.size)
    for c in prange(log_T.size):
        if np.isnan(log_T[c] + log_ne[c]):
            out[c] = np.nan
            continue
        t = min(max((log_T[c] - t0) * inv_dt, 0.0), nT - 1.0)
        i = min(int(t), nT - 2)
        u = t - i
        d = min((log_ne[c] - n0) * inv_dn, 1e6)
        j = min(max(int(np.floor(d)), 0), nn - 2)
        v = d - j
        lo = table[i, j] * (1 - u) + table[i + 1, j] * u
        hi = table[i, j + 1] * (1 - u) + table[i + 1, j + 1] * u
        out[c] = 10.0 ** (lo * (1 - v) + hi * v)
    return out


def emissivity(line, T, n_e):
    """Emissivity coefficient eps(T, n_e) [erg cm^3 s^-1] of a line (see module docstring) for arrays T [K], n_e [cm^-3]"""
    table = emissivity_table(line).astype(np.float64)
    T, n_e = np.broadcast_arrays(np.asarray(T, dtype=np.float64), np.asarray(n_e, dtype=np.float64))
    with np.errstate(divide="ignore"):
        log_T, log_ne = np.log10(T.ravel()), np.maximum(np.log10(n_e.ravel()), LOG_NE[0])
    eps = _interpolate(table, LOG_T[0], 1 / (LOG_T[1] - LOG_T[0]), LOG_NE[0], 1 / (LOG_NE[1] - LOG_NE[0]), log_T, log_ne)
    return eps.reshape(T.shape)
