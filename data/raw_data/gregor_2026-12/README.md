# Gregor's Dec 2026 delivery — pre-fit photon-count data

Received from Gregor Pieplow (AG Schröder, HU Berlin) 04.12.2026 as `exp_data 2.zip`.
This is the data the 06.11.2026 journal entry refers to: real scans that Gregor fitted
**only to locate each line's center**, so we can optimise directly on the photon counts
and avoid both the fit-error channel (FM#8) and the Voigt-vs-Lorentzian line-shape gap
(FM#6).

## ml_fit_data/ — the target we optimise against

14 pickles `ml_fit_data_{1nW,3nW}_trans_{05..100}.p`, one per (power, transmission)
experiment. Each unpickles to a numpy array of shape `(N_lines, 75)` of INTEGER photon
counts.

Geometry (from Gregor's `counts_around_resonance_6000lines.ipynb`):

- 75 columns = 75 consecutive frequency bins of **2 MHz** width
- span = **±75 MHz** around each line's resonance; column 37 is the center (0 MHz offset)
- column `i` ↔ offset `(i - 37) * 2 MHz`, for `i = 0..74`
- each row = one line crossing (one trace or retrace of one sweep); each value is the
  photon count in that bin, computed as `round(rate * bin_time)`

The only processing chain was: read raw trace/retrace matrices → calibrate frequency
via the wavemeter → rebin to 2 MHz → convert rate to integer counts → fit each line
(Voigt) *only to find its center* → crop the ±75 MHz window. The line shape and
linewidth are untouched raw counts.

## Provenance / generation

- `notebooks_generator/` — Gregor's notebooks that produced the pickles
  (`counts_around_resonance_6000lines.ipynb` is the one that writes them).
- `src/gregor/ple_tools.py` — Gregor's loader/fitter (lmfit Lorentzian / Voigt /
  Pseudo-Voigt → fwhm + stderr). Reference estimator, not used by the pipeline.
- The full raw scans (`20220221_3nW_MCproject/`, `20220224_1nW_MCproject/`,
  `Data_pb_power10/`, `Data_6000lines/`, ~4.6 GB) are **not** in the repo; if/when
  extracted they live in `data/raw_data/gregor_2026-12/raw_scans/` (gitignored).

## Notes

- `test_data.p` (in the original zip) is byte-identical to `ml_fit_data_3nw_trans_05.p`
  — a duplicate, not a held-out set. Not ingested.
- Lines are biased toward bright ones: Gregor's intensity filter keeps only lines above
  a count threshold, so `n_lines` grows with transmission (selection bias).
- The ±75 MHz window captures ~93% of a γ ≈ 8.5 MHz Lorentzian's area — the 26a EDA
  quantifies this truncation.

## True parameters per experiment (from data_explanation.md / src/fisher.py)

| power | trans | μ_true | σ_prop | λ      | γ_true |
|-------|-------|--------|--------|--------|--------|
| 1nW   | 05    | 9.393  | 2.576  | 2.232  | 8.5    |
| 1nW   | 10    | 12.372 | 3.445  | 2.122  | 8.5    |
| 1nW   | 20    | 17.316 | 4.141  | 2.286  | 8.5    |
| 1nW   | 40    | 38.405 | 7.198  | 2.351  | 8.5    |
| 1nW   | 60    | 61.374 | 9.851  | 2.593  | 8.5    |
| 1nW   | 80    | 79.365 | 12.627 | 2.758  | 8.5    |
| 1nW   | 100   | 70.817 | 17.221 | 2.636  | 8.5    |
| 3nW   | 05    | 13.204 | 3.724  | 2.186  | 14.1   |
| 3nW   | 10    | 24.476 | 5.639  | 2.158  | 14.1   |
| 3nW   | 20    | 34.279 | 8.319  | 2.264  | 14.1   |
| 3nW   | 40    | 84.892 | 24.013 | 2.475  | 14.1   |
| 3nW   | 60    | 103.203| 23.95  | 2.741  | 14.1   |
| 3nW   | 80    | 137.537| 32.107 | 2.911  | 14.1   |
| 3nW   | 100   | 175.707| 40.975 | 3.087  | 14.1   |
