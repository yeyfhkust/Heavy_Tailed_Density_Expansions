"""Reproduce the paper's numerical examples and verify the saved market fits."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "code" / "python"
RESULTS = ROOT / "code" / "results"


def run(script, *options):
    print(f"\nRunning {script} {' '.join(options)}", flush=True)
    path = ROOT / script
    subprocess.run(
        [sys.executable, "-B", str(path), *options],
        cwd=ROOT,
        env=dict(os.environ, MPLBACKEND="Agg"),
        check=True,
    )


def check_market_inputs():
    manifest = ROOT / "data" / "market_manifest.json"
    if not manifest.is_file():
        return
    checksums = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
    for relative, expected in checksums.items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing or invalid replication input: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"The retained file differs from the original snapshot: {relative}")
    print(f"Verified {len(checksums)} retained market files.", flush=True)


def verify_single_asset():
    import numpy as np
    from revised_calibration import EGB2, bs_calls, implied_vol, load_single_asset_targets
    from study_inputs import input_name, study

    report = json.loads((RESULTS / input_name("single_fit")).read_text(encoding="utf-8"))
    with (RESULTS / input_name("single_fit_prices")).open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    strikes, targets = load_single_asset_targets()
    np.testing.assert_array_equal(strikes, [float(row["strike"]) for row in saved])
    np.testing.assert_array_equal(targets, [float(row["mid"]) for row in saved])

    case = study()["single_asset"]
    horizon = case["horizon"]
    rate = case["annual_rate"] * horizon
    spot = case["spot"] * np.exp(-case["dividend_yield"] * horizon)
    model = EGB2(report["c1"], report["c2"])
    prices = {
        "BS": bs_calls(strikes, report["bs_vol"], spot, rate, horizon),
        "base": model.calls(strikes, report["base_sigma"], spot=spot, R=rate, accurate=True),
        "expansion": model.calls(
            strikes, report["sigma"], report["kappa3"], report["kappa4"],
            spot=spot, R=rate, accurate=True,
        ),
    }
    for label, values in prices.items():
        expected = [float(row[f"{label}_price"]) for row in saved]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-8)
        errors = values - targets
        np.testing.assert_allclose(np.sum((errors / targets) ** 2), report["SSE"][label], atol=1e-10)
        np.testing.assert_allclose(np.sqrt(np.mean(errors ** 2)), report["RMSE"][label], atol=1e-10)
    for label, values in {**prices, "market": targets}.items():
        ivs = [implied_vol(strike, value, spot, rate, horizon) for strike, value in zip(strikes, values)]
        np.testing.assert_allclose(ivs, [float(row[f"{label}_IV"]) for row in saved], rtol=0, atol=1e-8)
    assert min(model.critical(report["kappa3"], report["kappa4"])[1]) >= 0
    print("Verified the single-asset prices, implied volatilities, losses and positivity check.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-examples", "examples", "verify-market", "market-figures"))
    command = parser.parse_args().command

    if command in {"check-examples", "examples"}:
        run("reproduce_examples.py")
        if command == "examples":
            for script in ("envelope_valid_region.py", "density_example.py", "convergence_example.py", "greeks_example.py"):
                run(f"code/python/{script}")
        return

    sys.path.insert(0, str(SCRIPTS))
    from study_inputs import input_name, study

    study()
    check_market_inputs()
    if command == "verify-market":
        from revised_calibration import verify_selected

        verify_single_asset()
        verify_selected()
        for script in (
            "round2_joint_calibration.py",
            "round2_joint_boundary_sensitivity.py",
            "round2_continuous_calibration.py",
            "round2_american_completion.py",
        ):
            run(f"code/python/{script}", "--verify-only")
        run("code/python/round2_diagnostics.py", "--check")
    else:
        from revised_calibration import plot_single_asset

        plot_single_asset(json.loads((RESULTS / input_name("single_fit")).read_text(encoding="utf-8")))
        run("code/python/plot_joint_calibration_residuals.py")


if __name__ == "__main__":
    main()
