"""Loader for Gregor's Dec-2026 ml_fit_data count-window pickles.

Each pickle is a numpy array of shape (N_lines, 75) of INTEGER photon counts:
one row per line crossing, 75 columns = 2 MHz frequency bins spanning +/-75 MHz
around the line's resonance (column 37 = center, 0 MHz offset). The line shape
and linewidth are raw counts; the only processing was center-alignment. See
data/raw_data/gregor_2026-12/README.md for provenance and geometry.

Run with /usr/bin/python3 (the project interpreter); needs only numpy.
"""

import os
import pickle

import numpy as np

_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw_data", "gregor_2026-12", "ml_fit_data",
)

# Window geometry (from Gregor's counts_around_resonance_6000lines.ipynb)
BIN_WIDTH_MHZ = 2.0      # MHz per bin
WINDOW_HW_MHZ = 75.0     # half-width of the crop window, MHz
N_BINS = 75
CENTER_BIN = 37

# True parameters per experiment: (power_nW, trans, mu_true, sigma_prop, lam, gamma_true).
# gamma_true is per-power (8.5 MHz @1nW, 14.1 MHz @3nW); mu/sigma_prop/lam are per
# (power, trans). Matches data_explanation.md and src/fisher.py EXPERIMENTS.
EXPERIMENTS = [
    (1, 5, 9.393, 2.576, 2.232, 8.5),
    (1, 10, 12.372, 3.445, 2.122, 8.5),
    (1, 20, 17.316, 4.141, 2.286, 8.5),
    (1, 40, 38.405, 7.198, 2.351, 8.5),
    (1, 60, 61.374, 9.851, 2.593, 8.5),
    (1, 80, 79.365, 12.627, 2.758, 8.5),
    (1, 100, 70.817, 17.221, 2.636, 8.5),
    (3, 5, 13.204, 3.724, 2.186, 14.1),
    (3, 10, 24.476, 5.639, 2.158, 14.1),
    (3, 20, 34.279, 8.319, 2.264, 14.1),
    (3, 40, 84.892, 24.013, 2.475, 14.1),
    (3, 60, 103.203, 23.95, 2.741, 14.1),
    (3, 80, 137.537, 32.107, 2.911, 14.1),
    (3, 100, 175.707, 40.975, 3.087, 14.1),
]

TRANSMISSIONS = [5, 10, 20, 40, 60, 80, 100]


def freq_offset_mhz():
    """Frequency offset of each of the 75 columns, in MHz (column 37 -> 0)."""
    return (np.arange(N_BINS) - CENTER_BIN) * BIN_WIDTH_MHZ


def _filename(power_nW, trans):
    return f"ml_fit_data_{power_nW}nw_trans_{trans:02d}.p"


def load_ml_fit_data(power_nW, trans):
    """Load one experiment's count-window array as a (N_lines, 75) numpy array."""
    path = os.path.join(_DATA_DIR, _filename(power_nW, trans))
    with open(path, "rb") as f:
        return np.asarray(pickle.load(f))


def true_params(power_nW, trans):
    """Return dict(power_nW, trans, mu_true, sigma_prop, lam, gamma_true)."""
    for (p, t, mu, sp, lam, g) in EXPERIMENTS:
        if p == power_nW and t == trans:
            return dict(power_nW=p, trans=t, mu_true=mu, sigma_prop=sp,
                        lam=lam, gamma_true=g)
    raise KeyError(f"no experiment ({power_nW}nW, trans={trans})")


def load_all():
    """List of dicts (metadata + 'data' array) for all 14 experiments."""
    out = []
    for (p, t, mu, sp, lam, g) in EXPERIMENTS:
        out.append(dict(power_nW=p, trans=t, mu_true=mu, sigma_prop=sp,
                        lam=lam, gamma_true=g, data=load_ml_fit_data(p, t)))
    return out
