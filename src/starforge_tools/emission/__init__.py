"""Approximate emission-line luminosities of the gas cells of a snapshot.

    from starforge_tools.emission import line_luminosity
    L = line_luminosity(snapdata, ["S2 6716+6731", "Halpha", "O3 5007"])  # erg/s, shape (N_gas, 3)

L = eps(T, n_e) n_e n_ion V per cell, for optically thin recombination lines and electron-excited collisional lines
of H, He and the metals: eps from PyNeb tables (lines.py), n_ion from the snapshot for H and from an equilibrium
ionization balance for everything else (ionization.py, which states its limits). Lines that need radiative transfer
or chemistry of their own (Ly-alpha, CO, H2) are out of scope, as are dust depletion of the gas-phase abundances
and the unresolved structure of ionization fronts.

`snapdata` is anything indexable by "PartType0/<Field>" and "Header": an open h5py snapshot or a dict of arrays.
"""

from dataclasses import dataclass
import numpy as np
from .lines import Line, emissivity
from .ionization import STARFORGE_BANDS, Band, EV, ion_fraction, photoionization_coefficients

__all__ = ["Band", "GasState", "Line", "STARFORGE_BANDS", "emissivity", "gas_state", "ion_fraction",
           "line_luminosity", "photoionization_coefficients", "stellar_sources"]

PROTON_MASS = 1.67262192e-24
SOLAR_Z = 0.0142
PRIMORDIAL_HELIUM_MASSFRAC = 0.24  # assumed when the snapshot does not track He
DEFAULT_T_EFF = 4e4  # spectral shape of the bands when the snapshot has no stars [K]
ATOMIC_NUMBER = {"H": 1, "He": 2, "C": 6, "N": 7, "O": 8, "Ne": 10, "Mg": 12, "Si": 14, "S": 16, "Cl": 17, "Ar": 18,
                 "Ca": 20, "Fe": 26}
ATOMIC_WEIGHT = {"H": 1.008, "He": 4.0026, "C": 12.011, "N": 14.007, "O": 15.999, "Ne": 20.180, "Mg": 24.305,
                 "Si": 28.086, "S": 32.06, "Cl": 35.45, "Ar": 39.948, "Ca": 40.078, "Fe": 55.845}
# solar number abundances per H (Asplund+ 2009), scaled with metallicity for elements a snapshot does not track
SOLAR_ABUNDANCE = {"He": 8.51e-2, "C": 2.69e-4, "N": 6.76e-5, "O": 4.90e-4, "Ne": 8.51e-5, "Mg": 3.98e-5,
                   "Si": 3.24e-5, "S": 1.32e-5, "Cl": 3.16e-7, "Ar": 2.51e-6, "Ca": 2.19e-6, "Fe": 3.16e-5}
GIZMO_METAL_KEYS = (0, 2, 6, 7, 8, 10, 12, 14, 16, 20, 26)  # Metallicity columns, unless the header lists them
# cells whose luminosity with every atom in the emitting stage is below this fraction of the brightest cell's
# skip the ionization balance
NEGLIGIBLE = 1e-20


@dataclass
class GasState:
    """Gas cell properties in cgs: T [K], densities [cm^-3], volume [cm^3], radiation energy density per band
    [erg cm^-3] (or None), and the mass fractions of the tracked elements by atomic number (0: all metals)."""

    T: np.ndarray
    n_H: np.ndarray
    n_e: np.ndarray
    n_H0: np.ndarray
    n_Hp: np.ndarray
    volume: np.ndarray
    hydrogen_massfrac: np.ndarray
    mass_fractions: dict
    u_bands: np.ndarray = None
    bands: tuple = ()
    sources: tuple = (DEFAULT_T_EFF, 1.0)

    def abundance(self, symbol):
        """Number of nuclei of an element per H nucleus"""
        if symbol == "H":
            return 1.0
        Z = ATOMIC_NUMBER[symbol]
        if Z in self.mass_fractions:
            return (self.mass_fractions[Z] / ATOMIC_WEIGHT[symbol]) / (self.hydrogen_massfrac / ATOMIC_WEIGHT["H"])
        return SOLAR_ABUNDANCE[symbol] * self.mass_fractions[0] / SOLAR_Z

    def ion_fraction(self, symbol, charge, cells=slice(None)):
        """Fraction of an element in ionization stage `charge` (0 = neutral) in the given cells"""
        if symbol == "H":
            return ((self.n_Hp if charge == 1 else self.n_H0) / self.n_H)[cells]
        u, coefficients = None, None
        if self.u_bands is not None:
            u, coefficients = self.u_bands[cells], photoionization_coefficients(symbol, self.bands, *self.sources)
        return ion_fraction(symbol, charge, self.T[cells], self.n_e[cells], self.n_H0[cells], self.n_Hp[cells], u,
                            coefficients)


def _get(snapdata, key):
    """snapdata[key], or None if the snapshot does not have it"""
    return snapdata[key] if key in snapdata else None


def stellar_sources(snapdata):
    """(T_eff [K], luminosity) of the snapshot's stars, or None if it has none"""
    L, R = (_get(snapdata, "PartType5/" + name) for name in ("StarLuminosity_Solar", "ProtoStellarRadius_inSolar"))
    if L is None or R is None:
        return None
    L, R = np.asarray(L, dtype=float), np.asarray(R, dtype=float)
    shining = (L > 0) & (R > 0)
    if not shining.any():
        return None
    return 5772.0 * (L[shining] / R[shining] ** 2) ** 0.25, L[shining]


def gas_state(snapdata, bands=STARFORGE_BANDS, T_eff=None, mask=None, elements=None):
    """GasState of a snapshot's gas cells (those selected by `mask`, if given).

    bands: the radiation bands that photoionize (ionization.Band); () ignores radiation. Bands whose column the
        snapshot's PhotonEnergy does not have are dropped.
    T_eff: blackbody temperature [K] setting the spectral shape within the bands; default: the luminosity-weighted
        blackbodies of the snapshot's stars
    elements: symbols of the elements whose abundances to load; default: all the snapshot tracks
    """
    header = snapdata["Header"]
    header = dict(header.attrs) if hasattr(header, "attrs") else header
    unit_mass = float(header.get("UnitMass_In_CGS", 1.989e33))
    unit_length = float(header.get("UnitLength_In_CGS", 3.085678e18))
    unit_velocity = float(header.get("UnitVelocity_In_CGS", 1e5))

    def field(name, default=None, columns=None):
        a = _get(snapdata, "PartType0/" + name)
        if a is None:
            if default is None:
                raise KeyError(f"snapshot has no PartType0/{name}")
            return default
        if columns is not None:
            a = a[:, columns] if a.ndim > 1 else np.asarray(a)[:, None][:, columns]
        a = np.asarray(a)
        return (a if mask is None else a[mask]).astype(np.float64)

    rho, mass = field("Density") * unit_mass / unit_length**3, field("Masses") * unit_mass
    # mass fractions of all metals, He and the elements asked for, where the snapshot tracks them
    metallicity = _get(snapdata, "PartType0/Metallicity")
    n_tracked = 0 if metallicity is None else (metallicity.shape[1] if metallicity.ndim > 1 else 1)
    keys = [int(k) for k in header.get("Metals_Atomic_Number_Or_Key", GIZMO_METAL_KEYS)][:n_tracked]
    wanted = {0, 2} | {ATOMIC_NUMBER[e] for e in (elements if elements is not None else ATOMIC_NUMBER)}
    mass_fractions = {Z: field("Metallicity", columns=keys.index(Z)) for Z in sorted(wanted) if Z in keys}
    mass_fractions.setdefault(0, np.full(rho.size, SOLAR_Z))
    X_H = 1 - mass_fractions[0] - mass_fractions.get(2, PRIMORDIAL_HELIUM_MASSFRAC)
    n_H = rho * X_H / PROTON_MASS

    if _get(snapdata, "PartType0/HII") is not None:
        x_Hp = field("HII")
        x_H0 = field("NeutralHydrogenAbundance", 1 - x_Hp)
    else:
        x_H0 = field("NeutralHydrogenAbundance")
        x_Hp = 1 - x_H0
    # GIZMO's neutral H includes the molecular part, which does not charge-exchange
    x_H0 = np.clip(x_H0 * (1 - field("MolecularMassFraction", 0.0)), 0, 1)

    u_bands = None
    photon_energy = _get(snapdata, "PartType0/PhotonEnergy")
    if photon_energy is not None:
        # runs with fewer bands (e.g. ionizing radiation only) store fewer columns, or a 1-D array for one band
        n_columns = photon_energy.shape[1] if photon_energy.ndim > 1 else 1
        bands = tuple(b for b in bands if b.column < n_columns)
    if bands and photon_energy is not None:
        energy = field("PhotonEnergy", columns=[b.column for b in bands]) * unit_mass * unit_velocity**2
        u_bands = np.maximum(energy, 0) * (rho / mass)[:, None]
    else:
        bands = ()
    sources = (T_eff, 1.0) if T_eff is not None else (stellar_sources(snapdata) or (DEFAULT_T_EFF, 1.0))
    return GasState(T=field("Temperature"), n_H=n_H, n_e=n_H * field("ElectronAbundance"), n_H0=n_H * x_H0,
                    n_Hp=n_H * np.clip(x_Hp, 0, 1), volume=mass / rho, hydrogen_massfrac=X_H,
                    mass_fractions=mass_fractions, u_bands=u_bands, bands=tuple(bands), sources=sources)


def line_luminosity(snapdata, lines, bands=STARFORGE_BANDS, T_eff=None, mask=None):
    """Luminosity [erg/s] of each gas cell in one or more emission lines.

    lines: a line or list of lines, as lines.Line or strings like "O3 5007", "S2 6716+6731", "Halpha"
    snapdata, bands, T_eff, mask: as for gas_state(); snapdata may also be a GasState
    Returns shape (N,) for a single line, else (N, len(lines)).
    """
    single = isinstance(lines, (str, Line))
    lines = [Line.parse(line) for line in ([lines] if single else lines)]
    if isinstance(snapdata, GasState):
        state = snapdata
    else:
        state = gas_state(snapdata, bands, T_eff, mask, elements={line.element for line in lines} - {"H"})
    luminosity = np.zeros((state.T.size, len(lines)))
    for j, line in enumerate(lines):
        # luminosity if every atom of the element were in the emitting stage
        bound = emissivity(line, state.T, state.n_e) * state.n_e * state.n_H * state.abundance(line.element)
        bound *= state.volume
        if not np.nanmax(bound, initial=0.0) > 0:
            continue
        cells = np.flatnonzero(bound > NEGLIGIBLE * np.nanmax(bound))
        luminosity[cells, j] = bound[cells] * state.ion_fraction(line.element, line.ion_charge, cells)
    return luminosity[:, 0] if single else luminosity
