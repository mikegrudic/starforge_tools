"""Ionization balance of the elements heavier than H, from the local gas state and radiation field.

Each pair of adjacent stages is taken to be in equilibrium,

    n_(i+1) / n_i = (Gamma_i + n_e C_i + n_H+ k_ion,i) / (n_e alpha_(i+1) + n_H0 k_rec,(i+1)),

with photoionization Gamma, collisional ionization C, radiative + dielectronic recombination alpha, and charge
transfer with H (k_ion, k_rec). The electron density and the ionization of H are inputs, so a simulation's
non-equilibrium H chemistry carries over to the species tied to it by charge transfer (O, N). In the absence of
radiation this reduces to coronal equilibrium. Rate tables: data/ion_balance.hdf5 (see build_ion_data.py).

Photoionization rates come from the energy density in each radiation band and a spectral shape assumed within the
band, a luminosity-weighted sum of blackbodies. A single ionizing band therefore carries no information on how
the spectrum hardens with depth, nor on the He+ edge: the He+, O++ and Ne++ zones follow the assumed shape alone.
"""

from collections import namedtuple
from functools import lru_cache
from pathlib import Path
import h5py
import numpy as np
from numba import njit, prange

DATA = Path(__file__).parent / "data" / "ion_balance.hdf5"
EV = 1.602176634e-12  # erg
C_LIGHT = 2.99792458e10
K_BOLTZMANN_EV = 8.617333262e-5
LN10 = np.log(10.0)
trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2

Band = namedtuple("Band", "column E_min E_max")
Band.__doc__ = "A radiation band: its column in the snapshot's PhotonEnergy and its photon energy range [eV]"
# GIZMO's bands in a STARFORGE run: H-ionizing, photoelectric FUV, near UV. The optical and IR bands ionize nothing.
STARFORGE_BANDS = (Band(0, 13.6, 500.0), Band(1, 8.0, 13.6), Band(2, 3.444, 8.0))


@lru_cache(maxsize=None)
def element_data(symbol):
    """Rate tables of an element: dict of log_T, x, IP [eV], sigma [cm^2] and natural logs of the rate coefficients"""
    with h5py.File(DATA, "r") as F:
        if symbol not in F:
            raise KeyError(f"no ionization data for {symbol!r}; available: {sorted(k for k in F if 'Z' in F[k].attrs)}")
        g = F[symbol]
        data = {name: g[name][:].astype(np.float64) * LN10 for name in ("alpha", "coll", "ct_rec", "ct_ion")}
        data.update(Z=int(g.attrs["Z"]), IP=g["IP"][:], sigma=g["sigma"][:].astype(np.float64), log_T=F["log_T"][:],
                    x=F["x"][:])
    return data


def blackbody_spectrum(E, T_eff, weights=1.0):
    """Energy spectrum dL/dE (arbitrary units) at photon energies E [eV] of blackbodies T_eff [K] with luminosities
    `weights`"""
    T_eff, weights = np.broadcast_arrays(np.atleast_1d(np.asarray(T_eff, dtype=float)), weights)
    keep = (weights > 0) & (T_eff > 0)
    kT = K_BOLTZMANN_EV * T_eff[keep, None]
    x = np.minimum(np.asarray(E, dtype=float)[None, :] / kT, 700.0)
    return ((weights[keep, None] / kT) * x**3 / np.expm1(x)).sum(axis=0)


def photoionization_coefficients(symbol, bands=STARFORGE_BANDS, T_eff=4e4, weights=1.0, n_quad=256):
    """Photoionization rate of each stage per unit energy density in each band [s^-1 / (erg cm^-3)], shape
    (Z, len(bands)), for the spectrum of blackbody_spectrum(T_eff, weights)."""
    data = element_data(symbol)
    coefficients = np.zeros((data["Z"], len(bands)))
    log_x, sigma = np.log(data["x"]), data["sigma"]
    for b, band in enumerate(bands):
        E_band = np.geomspace(band.E_min, band.E_max, n_quad)
        band_energy = trapezoid(blackbody_spectrum(E_band, T_eff, weights), E_band)
        if not band_energy > 0:
            continue
        for i, ip in enumerate(data["IP"]):
            if ip >= band.E_max:
                continue
            E = np.geomspace(max(band.E_min, ip), band.E_max, n_quad)
            photon_spectrum = blackbody_spectrum(E, T_eff, weights) / (E * EV)
            cross_section = np.interp(np.log(E / ip), log_x, sigma[i])
            coefficients[i, b] = C_LIGHT * trapezoid(cross_section * photon_spectrum, E) / band_energy
    return coefficients


@njit(parallel=True, cache=True)
def _stage_fraction(stage, log_T, n_e, n_H0, n_Hp, u, g, t0, inv_dt, alpha, coll, ct_rec, ct_ion):
    n_transitions, n_T = alpha.shape
    n_bands = g.shape[1]
    out = np.empty(log_T.size)
    for c in prange(log_T.size):
        if np.isnan(log_T[c]):
            out[c] = np.nan
            continue
        t = min(max((log_T[c] - t0) * inv_dt, 0.0), n_T - 1.0)
        k = min(int(t), n_T - 2)
        w = t - k
        # populations relative to the neutral, as logs, summed relative to the largest so far
        log_pop, peak, total = 0.0, 0.0, 1.0
        target = 0.0 if stage == 0 else -np.inf
        for i in range(n_transitions):
            up = n_e[c] * np.exp(coll[i, k] * (1 - w) + coll[i, k + 1] * w)
            up += n_Hp[c] * np.exp(ct_ion[i, k] * (1 - w) + ct_ion[i, k + 1] * w)
            for b in range(n_bands):
                up += u[c, b] * g[i, b]
            down = n_e[c] * np.exp(alpha[i, k] * (1 - w) + alpha[i, k + 1] * w)
            down += n_H0[c] * np.exp(ct_rec[i, k] * (1 - w) + ct_rec[i, k + 1] * w)
            if not up > 0.0:
                break
            log_pop += np.log(up / max(down, 1e-300))
            if i + 1 == stage:
                target = log_pop
            if log_pop > peak:
                total = total * np.exp(peak - log_pop) + 1.0
                peak = log_pop
            else:
                total += np.exp(log_pop - peak)
                if log_pop < peak - 80.0 and up < down:  # nothing above this stage is populated
                    break
        out[c] = np.exp(target - peak) / total
    return out


def ion_fraction(symbol, charge, T, n_e, n_H0, n_Hp, u_bands=None, coefficients=None):
    """Fraction of an element in ionization stage `charge` (0 = neutral).

    Parameters
    ----------
    symbol: element symbol, e.g. "O"
    T, n_e, n_H0, n_Hp: arrays of temperature [K] and electron, atomic H and H+ densities [cm^-3]
    u_bands: shape (N, n_bands) radiation energy density in each band [erg cm^-3], or None for no radiation
    coefficients: photoionization_coefficients() for the same bands
    """
    data = element_data(symbol)
    if not 0 <= charge <= data["Z"]:
        raise ValueError(f"{symbol} has no ionization stage {charge}")
    T, n_e, n_H0, n_Hp = (np.ascontiguousarray(np.atleast_1d(a), dtype=np.float64) for a in (T, n_e, n_H0, n_Hp))
    if u_bands is None:
        u_bands, coefficients = np.zeros((T.size, 0)), np.zeros((data["Z"], 0))
    u_bands = np.ascontiguousarray(u_bands, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log_T = np.log10(T)
    log_T_grid = data["log_T"]
    return _stage_fraction(charge, log_T, n_e, n_H0, n_Hp, u_bands, np.ascontiguousarray(coefficients),
                           log_T_grid[0], 1 / (log_T_grid[1] - log_T_grid[0]), data["alpha"], data["coll"],
                           data["ct_rec"], data["ct_ion"])
