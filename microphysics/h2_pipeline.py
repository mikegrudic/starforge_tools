"""Runs the H2 formation/destruction pipeline on snapshots, one at a time: per-cell rates (h2_formation_destruction.py),
then maps and totals (make_h2_maps.py), written to the directory H2_formation_destruction next to each snapshot.
Snapshots whose outputs are already there are skipped, so an interrupted batch can simply be run again.

Usage: python h2_pipeline.py [--rmax RMAX] [--discard-rates] snapshot_XXX.hdf5 [...]

The per-cell rate files take 25 bytes per gas cell. With --discard-rates they go to temporary storage and only the
maps and totals are kept."""

import argparse
import sys
import traceback
from os.path import abspath
from tempfile import TemporaryDirectory
from time import time
import h5py
from h2_formation_destruction import compute_h2_rates, rates_file_path
from make_h2_maps import make_map, map_file_path


def is_current(path):
    """Whether path is a complete output of the current pipeline: earlier versions did not record the jaco version"""
    try:
        with h5py.File(path) as F:
            return "jaco_version" in F.attrs
    except OSError:
        return False


def process(snapshot_path, rmax=None, discard_rates=False):
    snapshot_path = abspath(snapshot_path)
    rates_path = rates_file_path(snapshot_path)
    map_path = map_file_path(rates_path)
    if is_current(map_path) and (discard_rates or is_current(rates_path)):
        return "already done"

    t0 = time()
    with TemporaryDirectory() as tmp:
        if discard_rates:
            rates_path = compute_h2_rates(snapshot_path, tmp + "/rates.hdf5")
        elif not is_current(rates_path):
            compute_h2_rates(snapshot_path, rates_path)
        t1 = time()
        if not is_current(map_path):  # an existing map came from the same rates
            make_map(snapshot_path, rates_path, map_path, rmax)
    return f"rates {t1 - t0:.0f} s, maps {time() - t1:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("snapshots", nargs="+")
    parser.add_argument("--rmax", type=float, help="half-width of the maps in pc (default: 0.2 BoxSize)")
    parser.add_argument("--discard-rates", action="store_true", help="keep only the maps and totals")
    args = parser.parse_args()

    failed = False
    for snapshot_path in args.snapshots:
        try:
            print(f"{snapshot_path}: {process(snapshot_path, args.rmax, args.discard_rates)}", flush=True)
        except Exception:  # one write, so that concurrent tasks sharing a log do not interleave their tracebacks
            sys.stderr.write(f"{snapshot_path}: FAILED\n{traceback.format_exc()}")
            failed = True
    sys.exit(failed)


if __name__ == "__main__":
    main()
