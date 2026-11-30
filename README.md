# Numerical replication code

This repository contains pricing, calibration, validation, and plotting code for finite orthogonal-polynomial expansions of option-pricing densities. The deterministic numerical examples can run with the parameters defined by their algorithms.

## Run the numerical examples

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py check-examples
python -B reproduce.py examples
```

`check-examples` runs the moment, pricing, Greek, and integration checks. `examples` also regenerates the admissible-region, density, convergence, price, implied-volatility, and Greek figures. The complete redraw may take several minutes. The scripts write generated figures under `code/figures/` and the computed envelope summary under `code/results/`.

## Run the market analyses

The empirical commands read separately supplied study settings, retained quotes, and fit records. See [the empirical input specification](INPUTS.md) for the file layout and data requirements.

```sh
python -B reproduce.py verify-market
python -B reproduce.py market-figures
```

`verify-market` reprices the retained single-asset and cross-sectional samples, verifies the joint, wider-bound, fixed-shape, constrained, and American fits, and recomputes the diagnostics. `market-figures` redraws the market-fit and joint-residual figures from the stored fits.

| Analysis | Implementation |
| --- | --- |
| Admissible region and moment extrema | `envelope_valid_region.py` |
| Density, prices, Greeks, implied volatility, and expansion order | `density_example.py`, `greeks_example.py`, `convergence_example.py`, `reproduce_examples.py` |
| Single-asset option fit, source-quote filtering, and fixed-shape grid fits | `revised_calibration.py` |
| Joint calibration and same-reference moment adjustments | `round2_joint_calibration.py` |
| Wider-bound sensitivity | `round2_joint_boundary_sensitivity.py` |
| Fixed-shape, two-loss, and constrained fits | `round2_continuous_calibration.py` |
| Retained-fit diagnostics and discrete-dividend exercise analysis | `round2_diagnostics.py`, `round2_american_completion.py` |
| Joint residual comparison | `plot_joint_calibration_residuals.py` |
