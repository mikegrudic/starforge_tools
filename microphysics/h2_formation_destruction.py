"""Given starforge snapshots, computes the formation and destruction rates of H2 and outputs an HDF5 file with corresponding values
for each gas cell.

The microphysics (rates, clumping factor, dust survival, constants and abundance conventions) is jaco's; this script
only converts the snapshot to jaco's inputs."""

import h5py
from importlib.metadata import version
from os import makedirs, replace
from os.path import abspath, dirname
from joblib import delayed, Parallel
from sys import argv
from jaco.data import SolarAbundances
from jaco.models.starforge.h2_chemistry.grain_formation import grain_formation
from jaco.models.starforge.h2_chemistry.photochemistry import photodissociation
from jaco.models.starforge.h2_chemistry.cosmic_ray_dissociation import cosmic_ray_dissociation
from jaco.models.starforge.symbols import MASS_NUMBER, PROTONMASS_CGS, T_dust, clumping_factor
from jaco.models.starforge.dust_opacity import dust_survival
from jaco.models.starforge.radiation import U_HABING
import sympy as sp
import numpy as np
from numba import get_num_threads
from meshoid import Meshoid
from astropy import units as u

HE_ATOMIC_NUMBER, FE_ATOMIC_NUMBER = 2, 26  # keys of the Metallicity columns in the snapshot header


def rates_file_path(snapshot_path: str) -> str:
    """Default output file for a snapshot, in the directory H2_formation_destruction next to it"""
    snapnum = snapshot_path.split(".hdf5")[0].split("_")[-1]
    return dirname(abspath(snapshot_path)) + f"/H2_formation_destruction/H2_formation_destruction_{snapnum}.hdf5"


def evaluate(expression, inputs: dict):
    """Evaluates a jaco expression on the arrays in inputs, which are keyed by symbol name and in the cgs units jaco
    assumes"""
    symbols = sorted(expression.free_symbols, key=str)
    missing = [str(s) for s in symbols if str(s) not in inputs]
    if missing:
        raise KeyError(f"jaco expression needs symbols that were not provided: {missing}")
    return sp.lambdify(symbols, expression, "numpy")(*(inputs[str(s)] for s in symbols))


def H2_formation_rate(inputs: dict, clumping=True):
    """Returns the rate of H2 formation on dust grains in cm^-3 s^-1, with or without GIZMO's clumping factor"""
    reaction = grain_formation()
    if clumping:
        return evaluate(reaction.rate.subs(reaction.clumping, clumping_factor), inputs)
    return evaluate(reaction.unclumped().rate, inputs)


def H2_destruction_rate(inputs: dict):
    """Returns the rate of H2 photodissociation plus cosmic-ray dissociation in cm^-3 s^-1"""
    return evaluate(photodissociation("H_2").rate + cosmic_ray_dissociation("H_2").rate, inputs)


def compute_h2_rates(snapshot_path: str, output_filepath=None):
    """Computes the formation and destruction rates for gas in the snapshot referenced by snapshot_path, and writes
    an HDF5 file, by default in the directory H2_formation_destruction next to the snapshot. Returns its path.
    """
    print(snapshot_path)
    if ".hdf5" not in snapshot_path:
        return
    if output_filepath is None:
        output_filepath = rates_file_path(snapshot_path)
    makedirs(dirname(output_filepath), exist_ok=True)

    fields_to_load = (
        "Masses",
        "Density",
        "Coordinates",
        "SmoothingLength",
        "Temperature",
        "Dust_Temperature",
        "MolecularMassFraction",
        "NeutralHydrogenAbundance",
        "Velocities",
    )

    with h5py.File(snapshot_path, "r") as F:
        header = dict(F["Header"].attrs)
        boxsize = header["BoxSize"]
        r = np.sum((F["PartType0/Coordinates"][:] - 0.5 * boxsize) ** 2, axis=1) ** 0.5
        radial_cut = r < boxsize * 0.4
        # snapshots are single precision, which cgs volumes overflow
        pdata = {f: np.float64(F["PartType0/" + f][:][radial_cut]) for f in fields_to_load}
        particle_ids = F["PartType0/ParticleIDs"][:][radial_cut]
        metal_keys = header["Metals_Atomic_Number_Or_Key"]
        helium, iron = (int(np.flatnonzero(metal_keys == k)[0]) for k in (HE_ATOMIC_NUMBER, FE_ATOMIC_NUMBER))
        Z, Z_He, Z_Fe = (np.float64(F["PartType0/Metallicity"][:, k][radial_cut]) for k in (0, helium, iron))
        E_FUV = np.float64(F["PartType0/PhotonEnergy"][:, 1][radial_cut])  # FUV band

    unit_length, unit_mass, unit_velocity = (header[f"Unit{q}_In_CGS"] for q in ("Length", "Mass", "Velocity"))
    time_Myr = header["Time"] * (unit_length / unit_velocity * u.s).to_value(u.Myr)

    density = pdata["Density"] * unit_mass / unit_length**3
    volume = pdata["Masses"] / pdata["Density"] * unit_length**3
    X_H = 1 - Z - Z_He
    x_H0 = pdata["NeutralHydrogenAbundance"]
    f_H2 = pdata["MolecularMassFraction"]  # mass fraction of the neutral H that is molecular
    n_Htot = X_H * density / PROTONMASS_CGS
    n_H = x_H0 * (1 - f_H2) * n_Htot
    n_H2 = 0.5 * x_H0 * f_H2 * n_Htot

    M = Meshoid(pdata["Coordinates"], n_jobs=get_num_threads())  # else the neighbor search takes every core
    column_density = (
        0.5 * pdata["SmoothingLength"] * pdata["Density"]
        + pdata["Density"] ** 2 / np.sum(M.D(pdata["Density"]) ** 2, axis=1) ** 0.5
    )

    inputs = {
        "T": pdata["Temperature"],
        "Td": pdata["Dust_Temperature"],
        "Z_d": Z / SolarAbundances.mass_fraction["Z"],
        "n_Htot": n_Htot,
        "n_H": n_H,
        "n_H_2": n_H2,
        "x_H_2": n_H2 / n_Htot,
        "x_Fe": Z_Fe / (MASS_NUMBER["Fe"] * X_H),
        "G_LW": E_FUV * unit_mass * unit_velocity**2 / volume / U_HABING,
        "N_H": column_density * unit_mass / unit_length**2 / PROTONMASS_CGS,
        "Δx": volume ** (1.0 / 3),
        "∇v": np.sqrt(np.sum(M.D(pdata["Velocities"]) ** 2, axis=(1, 2))) * unit_velocity / unit_length,
        "ISRF": header["InterstellarRadiationFieldStrength"],
    }
    inputs["f_d"] = evaluate(dust_survival(T_dust), inputs)

    # cm^-3 s^-1 of H2 molecules to Msun/Myr of H2
    to_Msun_Myr = volume * 2 * PROTONMASS_CGS * (u.g / u.s).to(u.Msun / u.Myr)
    form = (H2_formation_rate(inputs) * to_Msun_Myr).clip(0)
    form_unclumped = (H2_formation_rate(inputs, clumping=False) * to_Msun_Myr).clip(0)
    destruction = H2_destruction_rate(inputs) * to_Msun_Myr

    per_cell = {
        "G0": inputs["G_LW"],
        "n_H": n_H,
        "ColumnDensity": inputs["N_H"],
        "ClumpingFactor": evaluate(clumping_factor, inputs),
        "H2_Formation_Rate_Msun_Myr": form,
        "H2_Formation_Rate_NoClumping_Msun_Myr": form_unclumped,
        "H2_Destruction_Rate_Msun_Myr": destruction,
    }
    with h5py.File(output_filepath + ".tmp", "w") as F:
        F.attrs["jaco_version"] = version("jaco")
        F.create_dataset("ParticleIDs", data=particle_ids, compression="gzip", shuffle=True)
        for name, data in per_cell.items():
            F.create_dataset(name, data=data, dtype=np.float32, compression="gzip", shuffle=True)
        F.create_dataset("H2_Formation_Rate_total", data=np.sum(form))
        F.create_dataset("H2_Destruction_Rate_total", data=np.sum(destruction))
        F.create_dataset("Time_Myr", data=time_Myr)
    replace(output_filepath + ".tmp", output_filepath)  # an interrupted run leaves no truncated file under the final name

    return output_filepath


def main():
    snappaths = argv[1:]
    Parallel(n_jobs=2)(delayed(compute_h2_rates)(s) for s in snappaths)
    # [compute_h2_rates(s) for s in snappaths]


if __name__ == "__main__":
    main()
