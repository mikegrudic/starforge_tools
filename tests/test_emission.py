"""Tests of starforge_tools.emission: ionization balance against Cloudy, emissivity tables against PyNeb, and the
snapshot interface."""

import numpy as np
import pytest
from starforge_tools.emission import Line, emissivity, gas_state, line_luminosity
from starforge_tools.emission import ionization as ion

# First (optically thin) zone of models in the Cloudy c23.01 test suite, from its published outputs: gas state,
# incident blackbody, ratio U of ionizing photon to H density, and ionization fractions from the neutral up.
CLOUDY_PHOTOIONIZED = {
    "hii_blister": dict(T=8621.0, n_H=1e4, n_e=1.1e4, x_H0=1.5e-4, T_eff=4e4, log_U=-1.4768, fractions={
        "He": [7.4e-4, 0.961, 0.0385], "C": [6.6e-7, 0.0147, 0.964, 0.0212], "N": [1.29e-6, 0.0139, 0.956, 0.0301],
        "O": [3.34e-6, 0.0429, 0.939, 0.0182], "Ne": [1.92e-5, 0.115, 0.883, 0.00154],
        "S": [1.65e-7, 0.00796, 0.788, 0.204]}),
    "hii_coolstar": dict(T=7155.0, n_H=100.0, n_e=109.9, x_H0=1.43e-4, T_eff=2e4, log_U=-1.5303, fractions={
        "He": [0.0193, 0.981], "C": [6.68e-6, 0.271, 0.729], "N": [9.07e-5, 0.609, 0.391],
        "O": [1.23e-4, 0.964, 0.0362], "Ne": [0.00215, 0.995, 0.00247], "S": [1.49e-6, 0.122, 0.878]}),
    "hii_Um3": dict(T=9329.0, n_H=1e3, n_e=1093.0, x_H0=5.85e-3, T_eff=5.6e4, log_U=-3.0, fractions={
        "He": [0.0121, 0.959, 0.0292], "C": [3.93e-4, 0.19, 0.805, 0.0047], "N": [7.94e-4, 0.27, 0.723, 0.00655],
        "O": [0.00258, 0.396, 0.598, 0.00352], "Ne": [8.9e-4, 0.322, 0.676], "S": [1.64e-4, 0.162, 0.818, 0.0203]}),
    "pn_paris": dict(T=18870.0, n_H=3e3, n_e=3612.0, x_H0=2.11e-4, T_eff=1.5e5, log_U=-1.3194, fractions={
        "He": [6.53e-7, 0.0065, 0.994], "C": [1.49e-9, 9.87e-6, 0.00445, 0.0785, 0.917],
        "N": [3.59e-10, 4.58e-6, 0.00576, 0.198, 0.462, 0.334],
        "O": [1.28e-10, 1.97e-6, 0.00319, 0.232, 0.622, 0.139, 0.00435],
        "Ne": [1.85e-11, 1.15e-6, 0.00311, 0.204, 0.706, 0.0868],
        "S": [5.78e-10, 1.18e-5, 0.00431, 0.0985, 0.303, 0.378, 0.216]}),
}
# coronal equilibrium at 1e7 K (coll_t7)
CLOUDY_CORONAL = {"C": [0, 0, 0, 0, 2.99e-6, 0.00165, 0.998], "N": [0, 0, 0, 0, 0, 3.03e-5, 0.0052, 0.995],
                  "O": [0, 0, 0, 0, 0, 0, 2.25e-4, 0.0149, 0.985]}


def band_energy_densities(T_eff, n_photon, bands=ion.STARFORGE_BANDS):
    """Energy density in each band [erg cm^-3] of a blackbody with n_photon H-ionizing photons per cm^3"""
    grids = [np.geomspace(b.E_min, b.E_max, 4000) for b in bands]
    energy = np.array([np.trapezoid(ion.blackbody_spectrum(E, T_eff), E) for E in grids])
    E = np.geomspace(13.598, bands[0].E_max, 4000)
    photons = np.trapezoid(ion.blackbody_spectrum(E, T_eff) / (E * ion.EV), E)
    return (n_photon * energy / photons)[None, :]


@pytest.mark.parametrize("model", CLOUDY_PHOTOIONIZED)
def test_photoionized_balance_matches_cloudy(model):
    m = CLOUDY_PHOTOIONIZED[model]
    u = band_energy_densities(m["T_eff"], 10.0 ** m["log_U"] * m["n_H"])
    n_H0, n_Hp = m["x_H0"] * m["n_H"], (1 - m["x_H0"]) * m["n_H"]
    for element, cloudy in m["fractions"].items():
        coefficients = ion.photoionization_coefficients(element, ion.STARFORGE_BANDS, m["T_eff"])
        for charge, expected in enumerate(cloudy):
            if expected < 0.01:
                continue
            f = ion.ion_fraction(element, charge, [m["T"]], [m["n_e"]], [n_H0], [n_Hp], u, coefficients)[0]
            assert f == pytest.approx(expected, rel=0.15), f"{model}: {element}+{charge}"


def test_coronal_balance_matches_cloudy():
    T, n_e = [1e7], [1.209e10]
    for element, cloudy in CLOUDY_CORONAL.items():
        for charge, expected in enumerate(cloudy):
            if expected > 1e-3:
                f = ion.ion_fraction(element, charge, T, n_e, [206.0], [1e10])[0]
                assert f == pytest.approx(expected, rel=0.05), f"{element}+{charge}"


def test_fractions_sum_to_one():
    rng = np.random.default_rng(1)
    N = 200
    T, n_e = 10 ** rng.uniform(1, 8, N), 10 ** rng.uniform(-3, 8, N)
    n_H0, n_Hp = 10 ** rng.uniform(-6, 8, N), 10 ** rng.uniform(-6, 8, N)
    u = 10 ** rng.uniform(-20, -6, (N, 3))
    for element in ("He", "O", "S", "Fe"):
        coefficients = ion.photoionization_coefficients(element, ion.STARFORGE_BANDS, 3.5e4)
        Z = ion.element_data(element)["Z"]
        total = sum(ion.ion_fraction(element, q, T, n_e, n_H0, n_Hp, u, coefficients) for q in range(Z + 1))
        assert np.allclose(total, 1.0, rtol=1e-9)


def test_line_parsing():
    assert Line.parse("[O III] 5007") == Line.parse("O3_5007") == Line("O", 3, (5007.0,), "collisional")
    blend = Line.parse("S2 6716+6731")
    assert blend.waves == (6716.0, 6731.0) and blend.ion_charge == 1
    halpha = Line.parse("Halpha")
    assert halpha.kind == "recombination" and halpha.ion_charge == 1 and halpha.key == "H1_6563_rec"
    with pytest.raises(ValueError):
        Line.parse("five thousand angstroms")


def test_halpha_case_B():
    # Draine (2011) eq. 14.8 with H-alpha / H-beta = 2.86
    assert emissivity("Halpha", 1e4, 100.0) == pytest.approx(2.86 * 1.24e-25, rel=0.01)


@pytest.mark.parametrize("spec,atom,wave", [("O3 5007", ("O", 3), 5007), ("S2 6716+6731", ("S", 2), (6716, 6731)),
                                            ("N2 6584", ("N", 2), 6584)])
def test_tables_match_pyneb(spec, atom, wave):
    pyneb = pytest.importorskip("pyneb")
    rng = np.random.default_rng(0)
    T, n_e = 10 ** rng.uniform(3.5, 4.6, 50), 10 ** rng.uniform(0, 7, 50)
    direct = sum(pyneb.Atom(*atom).getEmissivity(T, n_e, wave=w, product=False) for w in np.atleast_1d(wave))
    assert np.allclose(emissivity(spec, T, n_e), direct, rtol=0.02)


# Single-zone Cloudy c23.01 models (38,000 K blackbody; optically thin; fixed temperature): line, T [K], n_e and
# emitting-ion density [cm^-3], volume emissivity [erg cm^-3 s^-1]. H-alpha is Cloudy's case B prediction.
CLOUDY_EMISSIVITIES = [
    ("Halpha", 1e4, 110.1, 100, 3.892e-21),
    ("O3 5007", 1e4, 110.1, 0.02618, 1.009e-20),
    ("S3 9531", 1e4, 110.1, 0.000921, 1.924e-21),
    ("O2 3726+3729", 1e4, 103.8, 0.02995, 1.055e-20),
    ("N2 6584", 1e4, 103.8, 0.003822, 2.362e-21),
    ("S2 6716+6731", 1e4, 103.8, 0.00076, 3.872e-21),
    ("O1 6300", 1e4, 103.8, 0.001531, 9.996e-23),
    ("O3 5007", 6000.0, 110.1, 0.0246, 1.624e-21),
    ("Halpha", 6000.0, 110.1, 99.9, 6.231e-21),
]


@pytest.mark.parametrize("line,T,n_e,n_ion,cloudy", CLOUDY_EMISSIVITIES)
def test_emissivities_match_cloudy(line, T, n_e, n_ion, cloudy):
    assert emissivity(line, T, n_e) * n_e * n_ion == pytest.approx(cloudy, rel=0.08)


def snapshot(**overrides):
    """Four cells in pc / Msun / km/s units: HII region, ionization front, cold cloud, hot bubble."""
    n = 4
    solar = np.array([0.0142, 0.27, 2.53e-3, 7.41e-4, 6.13e-3, 1.34e-3, 7.57e-4, 7.12e-4, 3.31e-4, 6.87e-5, 1.38e-3])
    energy = np.zeros((n, 5))
    energy[:2, 0] = [1e-3, 1e-7]
    data = {
        "Header": {"UnitMass_In_CGS": 1.989e33, "UnitLength_In_CGS": 3.085678e18, "UnitVelocity_In_CGS": 1e5},
        "PartType0/Density": np.array([1.0, 30.0, 1e4, 0.01], dtype=np.float32),
        "PartType0/Masses": np.full(n, 1e-3, dtype=np.float32),
        "PartType0/Temperature": np.array([9e3, 6e3, 20.0, 3e6], dtype=np.float32),
        "PartType0/ElectronAbundance": np.array([1.1, 0.5, 1e-6, 1.16], dtype=np.float32),
        "PartType0/HII": np.array([0.999, 0.5, 1e-7, 1.0], dtype=np.float32),
        "PartType0/NeutralHydrogenAbundance": np.array([1e-3, 0.5, 1.0, 0.0], dtype=np.float32),
        "PartType0/MolecularMassFraction": np.array([0.0, 0.0, 0.9, 0.0], dtype=np.float32),
        "PartType0/Metallicity": np.tile(solar, (n, 1)).astype(np.float32),
        "PartType0/PhotonEnergy": energy.astype(np.float32),
    }
    data.update(overrides)
    return data


def test_snapshot_line_luminosity():
    snap = snapshot()
    state = gas_state(snap)
    L = line_luminosity(snap, ["Halpha", "O3 5007", "S2 6716+6731"])
    assert L.shape == (4, 3) and np.isfinite(L).all() and (L >= 0).all()
    # H lines use the snapshot's own ionization
    expected = emissivity("Halpha", state.T, state.n_e) * state.n_e * state.n_Hp * state.volume
    assert np.allclose(L[:, 0], expected, rtol=1e-12)
    # [O III] comes from the HII region; neither the cold cloud nor the coronal gas emits it
    assert L[0, 1] > 0 and L[2, 1] < 1e-10 * L[0, 1] and L[3, 1] < 1e-10 * L[0, 1]
    # [S II] is relatively stronger at the front than in the fully ionized gas
    assert L[1, 2] / L[1, 1] > 10 * L[0, 2] / L[0, 1]
    assert np.array_equal(line_luminosity(snap, "O3 5007"), L[:, 1])


def test_snapshot_mask_and_missing_fields():
    snap = snapshot()
    L = line_luminosity(snap, ["Halpha", "O3 5007"])
    keep = np.array([True, False, True, True])
    assert np.allclose(line_luminosity(snap, ["Halpha", "O3 5007"], mask=keep), L[keep])
    # without radiation only collisions and charge transfer ionize: no O++ in the 9000 K gas
    dark = snapshot(**{"PartType0/PhotonEnergy": None, "PartType0/MolecularMassFraction": None})
    assert gas_state(dark).u_bands is None
    L_dark = line_luminosity(dark, ["Halpha", "O3 5007"])
    assert np.allclose(L_dark[:, 0], L[:, 0]) and L_dark[0, 1] < 1e-6 * L[0, 1]
    with pytest.raises(KeyError):
        gas_state(snapshot(**{"PartType0/Temperature": None}))


def test_snapshot_fewer_bands():
    # the fixture's radiation is all in band 0, so dropping the other bands must not change anything
    snap = snapshot()
    L = line_luminosity(snap, ["Halpha", "O3 5007", "S2 6716+6731"])
    for energy in (snap["PartType0/PhotonEnergy"][:, 0], snap["PartType0/PhotonEnergy"][:, :1]):
        state = gas_state(snapshot(**{"PartType0/PhotonEnergy": energy}))
        assert state.bands == ion.STARFORGE_BANDS[:1] and state.u_bands.shape == (4, 1)
        assert np.allclose(line_luminosity(state, ["Halpha", "O3 5007", "S2 6716+6731"]), L, rtol=1e-12)


def test_stellar_spectrum_hardness():
    # hotter stars put more of the ionizing energy above the O+ edge
    cool, hot = (snapshot(**{"PartType5/StarLuminosity_Solar": np.array([L]),
                             "PartType5/ProtoStellarRadius_inSolar": np.array([R])}) for L, R in ((2e4, 6.0), (5e5, 10.0)))
    f = [gas_state(s).ion_fraction("O", 2)[0] for s in (cool, hot)]
    assert f[1] > 3 * f[0]
    assert gas_state(cool, T_eff=gas_state(hot).sources[0]).ion_fraction("O", 2)[0] == pytest.approx(f[1])
