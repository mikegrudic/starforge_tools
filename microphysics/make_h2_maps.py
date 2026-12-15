"""Projects the per-cell H2 formation and destruction rates written by h2_formation_destruction.py into maps, with
the formation rate also split between jet material (jet mass fraction >= 0.5) and the rest, each with and without
the clumping factor. Also writes the totals of each rate over all cells that have rates.

Usage: python make_h2_maps.py [simulation output directory]"""

from os import makedirs, replace
from os.path import dirname
from sys import argv
from glob import glob
from natsort import natsorted
import numpy as np
from numba import get_num_threads
from meshoid import Meshoid
import h5py

DEFAULT_OUTPUT_DIR = "/mnt/ceph/users/starforge/STARFORGE_RT/STARFORGE_v1.2/M2e4_R10/M2e4_R10_Z1_S0_A2_B0.1_I1_Res271_n2_sol0.5_42/output"
FEEDBACK_TRACER_KEY = -3  # header key of the Metallicity columns tracing jets, winds and SNe, in that order
RES = 1024
RMAX_OVER_BOXSIZE = 0.2  # default half-width of the maps: 2 cloud radii in the usual box of 10 cloud radii


def map_file_path(rates_path):
    return rates_path.replace(".hdf5", "_MAP.hdf5")


def snapshot_file_path(rates_path):
    snapnum = rates_path.split("_")[-1].split(".hdf5")[0]
    return rates_path.split("/H2_formation_destruction/")[0] + f"/snapshot_{snapnum}.hdf5"


def make_map(snapshot_path, rates_path, map_path, rmax=None):
    """Writes to map_path the maps of the rates in rates_path, which were computed from the snapshot at snapshot_path.
    rmax is the half-width of the maps about the box center in code length units (pc), by default
    RMAX_OVER_BOXSIZE * BoxSize"""
    with h5py.File(rates_path) as F:
        jaco_version = F.attrs["jaco_version"]
        particle_ids = F["ParticleIDs"][:]
        J_F = {
            "": np.float64(F["H2_Formation_Rate_Msun_Myr"][:]),
            "_noclump": np.float64(F["H2_Formation_Rate_NoClumping_Msun_Myr"][:]),
        }
        J_D = np.float64(F["H2_Destruction_Rate_Msun_Myr"][:])
        time_Myr = F["Time_Myr"][()]

    with h5py.File(snapshot_path) as F:
        boxsize = F["Header"].attrs["BoxSize"]
        jet_tracer = int(np.flatnonzero(F["Header"].attrs["Metals_Atomic_Number_Or_Key"] == FEEDBACK_TRACER_KEY)[0])
        coordinates = F["PartType0/Coordinates"][:]
        # the cells h2_formation_destruction.py kept, in its order. ParticleIDs are not unique, so cannot select on them
        radial_cut = np.sum((coordinates - 0.5 * boxsize) ** 2, axis=1) ** 0.5 < boxsize * 0.4
        if not np.array_equal(F["PartType0/ParticleIDs"][:][radial_cut], particle_ids):
            raise ValueError(f"cells of {rates_path} do not match those selected from {snapshot_path}")
        coordinates = coordinates[radial_cut] - 0.5 * boxsize
        masses = np.float64(F["PartType0/Masses"][:][radial_cut])
        smoothing_length = np.float64(F["PartType0/SmoothingLength"][:][radial_cut])
        f_jet = F["PartType0/Metallicity"][:, jet_tracer][radial_cut]

    if rmax is None:
        rmax = RMAX_OVER_BOXSIZE * boxsize
    M = Meshoid(coordinates, masses, smoothing_length, n_jobs=get_num_threads())
    X = Y = np.linspace(-rmax, rmax, RES)
    X, Y = np.meshgrid(X, Y, indexing="ij")
    args = {"size": 2 * rmax, "res": RES, "center": np.zeros(3)}
    is_jet = f_jet >= 0.5
    sigma_JF_jet = {k: M.SurfaceDensity(np.where(is_jet, J, 0), **args) for k, J in J_F.items()}
    sigma_JF_nonjet = {k: M.SurfaceDensity(np.where(is_jet, 0, J), **args) for k, J in J_F.items()}
    maps = {"Sigma_JD_Msun_Myr_pc2": M.SurfaceDensity(J_D, **args), "Sigma_gas_Msun_pc2": M.SurfaceDensity(masses, **args)}
    totals = {"JD_total_Msun_Myr": J_D.sum()}
    for k, J in J_F.items():  # "" with the clumping factor, "_noclump" without
        maps[f"Sigma_JF{k}_Msun_Myr_pc2"] = sigma_JF_jet[k] + sigma_JF_nonjet[k]
        maps[f"Sigma_JF{k}_jet_Msun_Myr_pc2"] = sigma_JF_jet[k]
        maps[f"Sigma_JF{k}_nonjet_Msun_Myr_pc2"] = sigma_JF_nonjet[k]
        totals[f"JF{k}_total_Msun_Myr"] = J.sum()
        totals[f"JF{k}_jet_total_Msun_Myr"] = J[is_jet].sum()
        totals[f"JF{k}_nonjet_total_Msun_Myr"] = J[~is_jet].sum()

    makedirs(dirname(map_path), exist_ok=True)
    with h5py.File(map_path + ".tmp", "w") as F:
        F.attrs["jaco_version"] = jaco_version
        for name, data in {**maps, "X_pc": X, "Y_pc": Y}.items():
            F.create_dataset(name, data=data, dtype=np.float32, compression="gzip", shuffle=True)
        for name, data in totals.items():  # over all cells with rates, not only those in the maps
            F.create_dataset(name, data=data)
        F.create_dataset("Time_Myr", data=time_Myr)
    replace(map_path + ".tmp", map_path)  # an interrupted run leaves no truncated file under the final name


def main():
    output_dir = argv[1] if len(argv) > 1 else DEFAULT_OUTPUT_DIR
    rates_paths = glob(output_dir + "/H2_formation_destruction/H2_formation_destruction_*.hdf5")
    for rates_path in natsorted(f for f in rates_paths if not f.endswith("_MAP.hdf5")):
        print(rates_path)
        make_map(snapshot_file_path(rates_path), rates_path, map_file_path(rates_path))


if __name__ == "__main__":
    main()
