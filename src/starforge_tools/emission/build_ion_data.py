"""Builds data/ion_balance.hdf5, the rate tables behind ionization.py, from the atomic data of a Cloudy release
(written against c23.01). Run once; the output ships with the package:

    python -m starforge_tools.emission.build_ion_data /path/to/c23.01

Per element, for stages i = 0..Z-1 on a common temperature grid, log10 of the rate coefficients [cm^3 s^-1] of
  alpha   X^(i+1) + e  -> X^i             radiative + dielectronic recombination
  coll    X^i + e      -> X^(i+1) + 2e    collisional ionization
  ct_rec  X^(i+1) + H  -> X^i + H+        charge transfer
  ct_ion  X^i + H+     -> X^(i+1) + H
and the photoionization cross section sigma [cm^2] of stage i at the photon energies IP_i * x.

Sources, all as Cloudy uses them: photoionization fits of Verner & Yakovlev 1995 and Verner+ 1996; Badnell's
radiative and dielectronic recombination fits, with Verner's older radiative fits and Cloudy's mean dielectronic rate
where Badnell has none (low stages of Ca and Fe; see each element's rr_source/dr_source); collisional ionization of
Voronov 1997 scaled to Dere 2007; charge transfer of Kingdon & Ferland 1996 with Cloudy's later replacements.
Not included: charge transfer with He, three-body recombination, density suppression of dielectronic recombination,
Auger ionization, recombination on grains.
"""

import re
import sys
from pathlib import Path
import numpy as np
import h5py

ELEMENTS = {2: "He", 6: "C", 7: "N", 8: "O", 10: "Ne", 12: "Mg", 14: "Si", 16: "S", 17: "Cl", 18: "Ar", 20: "Ca",
            26: "Fe"}
LOG_T = np.linspace(1.0, 9.0, 161)
X_GRID = np.geomspace(1.0, 100.0, 300)  # photon energy / ionization potential
RATE_FLOOR = 1e-99
EV_PER_K = 8.617333262e-5
EV_PER_INVCM = 1.239841984e-4
N_SHELLS = 7
CT_DALGARNO = 1.92e-9  # per unit charge: Cloudy's estimate for X^(q>4) + H


def data_rows(path, magic=True, comment="#"):
    """Rows of numbers from a Cloudy data file, skipping comments, text and the leading magic number."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.split(comment)[0].strip()
        if not line:
            continue
        if line.startswith("*"):
            break
        try:
            rows.append([float(v) for v in line.split()])
        except ValueError:
            continue
    return rows[1:] if magic else rows


def c_array(source, name):
    """Numbers of a brace-initialized C array `name` in a source file."""
    text = Path(source).read_text()
    start = text.index(name)
    body = text[text.index("{", start):text.index(";", start)]
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    return np.array([float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)])


class CloudyData:
    def __init__(self, root):
        data, source = Path(root) / "data", Path(root) / "source"

        self.ip = {}  # (Z, charge) -> eV
        for row in data_rows(data / "ionization_potentials.dat"):
            self.ip[int(row[0]), int(row[1])] = row[2] * EV_PER_INVCM

        rows = data_rows(data / "phfit.dat")
        self.shell_l, self.n_inner, self.n_outer = ([int(v) for v in r] for r in rows[:3])
        split = next(i for i, r in enumerate(rows) if len(r) == 3 and r[0] == -1)
        # (shell, electrons, Z) -> Eth, E0, sigma0, ya, P, yw
        self.ph1 = {(int(r[0]) + 1, int(r[1]) + 1, int(r[2]) + 1): r[3:] for r in rows[3:split]}
        # (electrons, Z) -> E0, sigma0, ya, P, yw, y0, y1
        self.ph2 = {(int(r[0]) + 1, int(r[1]) + 1): r[2:] for r in rows[split + 1:] if r[0] >= 0}

        # Badnell fits for the ground state (M = 1) of the recombining ion: (Z, its electrons) -> coefficients
        self.rr = {(int(r[0]), int(r[1])): r[4:] for r in data_rows(data / "badnell_rr.dat", magic=False) if r[2] == 1}
        lines = (data / "badnell_dr.dat").read_text().splitlines()
        heads = [i for i, line in enumerate(lines) if line.split()[:4] == ["Z", "N", "M", "W"]]
        part = lambda a, b: {(int(r[0]), int(r[1])): np.array(r[4:]) for r in
                             ([float(v) for v in line.split()] for line in lines[a:b] if line.strip()) if r[2] == 1}
        dr_c, dr_e = part(heads[0] + 1, heads[1]), part(heads[1] + 1, len(lines))
        self.dr = {k: (dr_c[k], dr_e[k][:len(dr_c[k])]) for k in dr_c}
        self.dr_mean = c_array(source / "ion_recomb_Badnell.cpp", "BadnelDR_RateSave[LIMELM]")

        # Verner's radiative recombination fits: (electrons after recombination, Z) -> coefficients
        self.rr_power, self.rr_vf, self.rr_fe = {}, {}, {}
        tables = iter((self.rr_power, self.rr_vf))
        table = next(tables)
        for r in data_rows(data / "rad_rec.dat"):
            if r[0] == -1:
                table = next(tables, None)
            elif table is None:
                self.rr_fe[int(r[0]) + 1] = r[1:]
            else:
                table[int(r[0]) + 1, int(r[1]) + 1] = r[2:]

        # (electrons, Z) -> dE, P, A, X, K
        self.coll = {(int(r[0]) + 1, int(r[1]) + 1): r[2:] for r in data_rows(data / "coll_ion.dat") if r[0] >= 0}
        self.dere = c_array(source / "atmdat_adfa.cpp", "DereRatio[30][30]").reshape(30, 30)

        self.ct_ion = np.array(data_rows(data / "ctiondata.dat")).reshape(30, 4, 8)
        self.ct_rec = np.array(data_rows(data / "ctrecombdata.dat")).reshape(30, 4, 7)

    # ---- photoionization: t_ADfA::phfit ----
    def outer_shell(self, Z, ne):
        if Z == ne and Z > 18:
            return 7
        if Z == ne + 1 and Z in (20, 21, 22, 25, 26):
            return 7
        return self.n_outer[ne - 1]

    def shell_cross_section(self, Z, ne, shell, E):
        """Partial photoionization cross section [Mb] of one shell of the ion with ne electrons at energies E [eV]"""
        E = np.asarray(E, dtype=float)
        zero = np.zeros_like(E)
        nout = self.outer_shell(Z, ne)
        if shell > nout or (shell == 6 and Z in (19, 20) and ne >= 19) or (shell, ne, Z) not in self.ph1:
            return zero
        eth, e0, s0, ya, p, yw = self.ph1[shell, ne, Z]
        if shell == nout:
            eth = self.ip[Z, Z - ne]
        nint = self.n_inner[ne - 1]
        if Z in (15, 17, 19) or (Z > 20 and Z != 26):
            einn = 0.0
        elif ne < 3:
            einn = 1e30
        elif nint == nout:
            einn = eth
        else:
            einn = self.ph1[nint, ne, Z][0]

        y = E / e0
        q = 0.5 * p - self.shell_l[shell - 1] - 5.5
        inner_fit = s0 * ((y - 1) ** 2 + yw**2) * y**q * (np.sqrt(y / ya) + 1) ** -p
        if shell <= nint or (ne, Z) not in self.ph2:
            sigma = inner_fit
        else:
            e0, s0, ya, p, yw, y0, y1 = self.ph2[ne, Z]
            x = E / e0 - y0
            z = np.sqrt(x**2 + y1**2)
            outer_fit = s0 * ((x - 1) ** 2 + yw**2) * z ** (0.5 * p - 5.5) * (1 + np.sqrt(z / ya)) ** -p
            # the valence fit covers every shell above the inner ones up to their threshold
            sigma = np.where(E >= einn, inner_fit, zero if shell < nout else outer_fit)
        return np.where(E >= eth, sigma, 0.0)

    def cross_section(self, Z, charge, E):
        """Total photoionization cross section [cm^2] of X^charge"""
        return 1e-18 * sum(self.shell_cross_section(Z, Z - charge, s, E) for s in range(1, N_SHELLS + 1))

    # ---- recombination X^(i+1) + e -> X^i: ion_recom_calculate ----
    def recombination(self, Z, i, T):
        n_before = Z - i - 1  # electrons of the recombining ion
        if (Z, n_before) in self.rr:
            c = list(self.rr[Z, n_before]) + [0.0, 0.0]
            A, B, T0, T1, C, T2 = c[:6]
            B = B + C * np.exp(-T2 / T)
            D, F = np.sqrt(T / T0), np.sqrt(T / T1)
            rr, rr_source = A / (D * (1 + D) ** (1 - B) * (1 + F) ** (1 + B)), "Badnell"
        else:
            rr, rr_source = self.verner_rr(Z, n_before + 1, T), "Verner"
        if n_before == 0:
            dr, dr_source = 0.0, "none"
        elif (Z, n_before) in self.dr:
            c, e = self.dr[Z, n_before]
            dr, dr_source = (c * np.exp(-e / T[:, None])).sum(axis=1) / T**1.5, "Badnell"
        else:
            dr, dr_source = self.dr_mean[i], "mean"
        return rr + dr, rr_source, dr_source

    def verner_rr(self, Z, n_after, T):
        if n_after <= 3 or n_after == 11 or Z in (6, 7, 8, 10) or (Z == 26 and n_after > 11):
            a, b, t0, t1 = self.rr_vf[n_after, Z]
            tt = np.sqrt(T / t0)
            return a / (tt * (tt + 1) ** (1 - b) * (1 + np.sqrt(T / t1)) ** (1 + b))
        t4 = T * 1e-4
        if Z == 26 and n_after <= 13:
            a, b, c = self.rr_fe[n_after]
            return a / t4 ** (b + c * np.log10(t4))
        a, b = self.rr_power[n_after, Z]
        return a / t4**b

    # ---- collisional ionization X^i + e: t_ADfA::coll_ion_hybrid ----
    def collisional_ionization(self, Z, i, T):
        dE, P, A, X, K = self.coll[Z - i, Z]
        u = dE / (T * EV_PER_K)
        rate = A * (1 + P * np.sqrt(u)) / (X + u) * u**K * np.exp(-np.minimum(u, 700.0))
        return np.where(u > 80, 0.0, rate) * (self.dere[Z - 1, i] or 1.0)

    # ---- charge transfer with H: ChargTranEval ----
    def charge_transfer(self, Z, i, T):
        """(X^(i+1) + H -> X^i + H+, X^i + H+ -> X^(i+1) + H) rate coefficients"""
        t4, lnT = T * 1e-4, np.log(T)
        if i > 3:
            rec = np.full_like(T, CT_DALGARNO * (i + 1))
        else:
            a, b, c, d, t_lo, t_hi = self.ct_rec[Z - 1, i, :6]
            t = np.clip(T, t_lo, t_hi) * 1e-4
            rec = a * 1e-9 * t**b * (1 + c * np.exp(d * t)) if t_hi > 0 else np.zeros_like(T)
        ion = np.zeros_like(T)
        if i < 3 and self.ct_ion[Z - 1, i, 0] > 0:
            a, b, c, d, t_lo, t_hi, dE = self.ct_ion[Z - 1, i, :7]
            t = np.clip(T, t_lo, t_hi) * 1e-4
            ion = a * 1e-9 * t**b * (1 + c * np.exp(d * t)) * np.exp(-dE * 1e4 / T)

        # Cloudy's replacements of the Kingdon & Ferland fits
        if (Z, i) == (2, 0):
            rec = rec + 7.47e-15 * t4**2.06 * (1 + 9.93 * np.exp(-3.89 * t4))
        elif (Z, i) == (8, 0):  # Stancil+ 1999
            rec = np.polyval([1.1963502e-13, -2.8577012e-12, 2.9979994e-11, -1.3146803e-10, 2.3651505e-10,
                              2.3344302e-10], lnT)
            ion = np.polyval([1.1580844e-14, -2.6139493e-13, 2.0699463e-12, -3.6606214e-12, -1.488594e-12,
                              -3.7282001e-13, -7.6767404e-14], lnT)
            cold = np.exp(-21.134531 - 242.06831 / T + 84.761441 / T**2)
            ion = np.where(T > 200, ion, np.where(T > 190, 2.18733e-12 * (T - 190) + 1.85823e-10, cold))
            rec, ion = np.where(T > 10, rec, 3.744e-10), np.where(T > 10, ion, 4.749e-20)
        elif (Z, i) == (8, 1):  # Barragan+ 2006
            rec = np.where(T <= 1500, 0.5337e-9 * (T / 100) ** -0.076,
                           0.4344e-9 + 0.6340e-9 * np.log10(np.maximum(T, 1500) / 1500) ** 2.06)
        elif (Z, i) == (7, 0):  # Lin+ 2005; polynomial fits, held constant above 1e5 K
            t = np.minimum(T, 1e5)
            poly = lambda a, b, c, d: a * t - b * t * np.log(t) + c * t**2 + d * np.log(t)
            ion = poly(1.64e-16, 8.76e-17, 2.41e-20, 9.83e-13) * np.exp(-10985.0 / T)
            rec = poly(1.56e-15, 1.79e-16, 1.15e-20, 1.08e-13) + poly(6.83e-16, 7.40e-17, 3.73e-21,
                                                                         1.75e-15) * np.exp(-16680.0 / T)
        elif (Z, i) == (7, 1):  # Barragan+ 2006
            rec = np.where(T <= 1500, 0.8692e-9 * (T / 1500) ** 0.17,
                           np.where(T <= 2e4, 0.9703e-9 * (T / 1e4) ** 0.058,
                                    1.0101e-9 + 1.4589e-9 * np.log10(np.maximum(T, 2e4) / 2e4) ** 2.06))
        elif (Z, i) == (26, 0):
            ion = np.full_like(T, 5.4e-9)
        elif (Z, i) == (17, 0):
            ion = np.full_like(T, 1e-9)
        elif (Z, i) == (16, 0):
            ion = np.full_like(T, 1e-14)
        elif (Z, i) == (12, 0):
            ion = np.where(T < 1e5, 9.76e-12 * t4**3.14 * (1 + 55.54 * np.exp(-1.12 * t4)), 0.0)
        elif (Z, i) == (14, 0):
            ion = np.where(T < 1e5, 0.92e-12 * t4**1.15 * (1 + 0.80 * np.exp(-0.24 * t4)), 0.0)
        return np.maximum(rec, 0.0), np.maximum(ion, 0.0)


def build(cloudy_root, output):
    cloudy = CloudyData(cloudy_root)
    T = 10.0**LOG_T
    log = lambda rate: np.log10(np.maximum(rate, RATE_FLOOR)).astype(np.float32)
    with h5py.File(output, "w") as F:
        F.attrs["source"] = f"Cloudy atomic data, {Path(cloudy_root).name}; see build_ion_data.py"
        F["log_T"], F["x"] = LOG_T, X_GRID
        for Z, symbol in ELEMENTS.items():
            alpha, coll, ct_rec, ct_ion, sigma, ip = (np.zeros((Z, n)) for n in (len(T),) * 4 + (len(X_GRID), 1))
            rr_source, dr_source = [], []
            for i in range(Z):
                alpha[i], rr, dr = cloudy.recombination(Z, i, T)
                rr_source.append(rr), dr_source.append(dr)
                coll[i] = cloudy.collisional_ionization(Z, i, T)
                ct_rec[i], ct_ion[i] = cloudy.charge_transfer(Z, i, T)
                ip[i] = cloudy.ip[Z, i]
                sigma[i] = cloudy.cross_section(Z, i, ip[i, 0] * X_GRID)
            g = F.create_group(symbol)
            g.attrs["Z"] = Z
            g.attrs["rr_source"], g.attrs["dr_source"] = ",".join(rr_source), ",".join(dr_source)
            g["IP"] = ip[:, 0]
            for name, table in (("alpha", alpha), ("coll", coll), ("ct_rec", ct_rec), ("ct_ion", ct_ion)):
                g.create_dataset(name, data=log(table), compression="gzip")
            g.create_dataset("sigma", data=sigma.astype(np.float32), compression="gzip")


if __name__ == "__main__":
    build(sys.argv[1], Path(__file__).parent / "data" / "ion_balance.hdf5")
