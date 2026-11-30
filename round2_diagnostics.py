"""Round-two diagnostics for the already retained option-price fits.

Run from any directory with Python 3 (standard library only):
    python code/python/round2_diagnostics.py
    python code/python/round2_diagnostics.py --check

This script does not calibrate or reprice a model. It recomputes both losses
from the existing, full-precision model prices and the original calibration
targets. The single-asset fit uses the rounded mids actually fitted in the
manuscript, not newly reconstructed bid--ask midpoints. Bid--ask quotes enter
only the diagnostic comparison with the expansion-minus-base difference.
The cash-dividend calculation is an explicitly retrospective, deterministic
scenario and is not an estimated American early-exercise premium.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

from study_inputs import input_name, study


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "code" / "results"
MODEL_KEYS = ("BS", "base", "expansion")
CSV_PRICE_KEYS = ("BS_price", "base_price", "expansion_price")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def assert_close(observed: float, expected: float, label: str) -> None:
    if not math.isclose(observed, expected, rel_tol=1e-11, abs_tol=1e-12):
        raise AssertionError(f"{label}: {observed!r} != {expected!r}")


def summarize(name: str, rows: list[dict[str, float]], *, is_european: bool) -> dict:
    n = len(rows)
    if not n or any(row["mid"] <= 0 or row["ask"] <= row["bid"] for row in rows):
        raise ValueError(f"Invalid quote data for {name}")
    sse = {
        model: math.fsum(((row[model] - row["mid"]) / row["mid"]) ** 2 for row in rows)
        for model in MODEL_KEYS
    }
    rmse = {
        model: math.sqrt(math.fsum((row[model] - row["mid"]) ** 2 for row in rows) / n)
        for model in MODEL_KEYS
    }
    gaps = [abs(row["expansion"] - row["base"]) for row in rows]
    ratios = [gap / ((row["ask"] - row["bid"]) / 2) for gap, row in zip(gaps, rows)]
    return {
        "underlying": name,
        "exercise_style": "European" if is_european else "American",
        "role": "primary European illustration" if is_european else "supplementary European-call approximation",
        "quote_unit": "index points" if is_european else "USD per share",
        "n": n,
        "relative_SSE": sse,
        "RMSE": rmse,
        "relative_SSE_reduction_base_to_expansion_pct": 100 * (sse["base"] - sse["expansion"]) / sse["base"],
        "RMSE_change_expansion_minus_base": rmse["expansion"] - rmse["base"],
        "max_abs_expansion_minus_base": max(gaps),
        "max_abs_gap_over_half_spread": max(ratios),
        "correction_within_half_spread_count": sum(ratio <= 1 for ratio in ratios),
        "median_bid_ask_spread": statistics.median(row["ask"] - row["bid"] for row in rows),
        "within_bid_ask_counts": {
            model: sum(row["bid"] <= row[model] <= row["ask"] for row in rows)
            for model in MODEL_KEYS
        },
    }


def compute() -> dict:
    config = study()
    index_sample = config["index_sample"]
    single_asset = config["single_asset"]
    single_symbol = single_asset["symbol"]
    european = index_sample["symbols"]
    supplemental = [name for name in index_sample["initial_estimates"] if name not in european]
    symbols = (*european, single_symbol, *supplemental)

    inputs = (
        RESULTS / input_name("single_fit"),
        RESULTS / input_name("single_fit_prices"),
        ROOT / "code" / "python" / input_name("single_quotes"),
        RESULTS / input_name("selected_quotes"),
        RESULTS / input_name("index_summary"),
        RESULTS / "round2_dividend_sources.json",
    )
    single_fit = json.loads(inputs[0].read_text(encoding="utf-8"))
    single_prices = read_csv(inputs[1])
    single_quotes = {float(row["K"]): row for row in read_csv(inputs[2])}
    single_rows = []
    midpoint_rounding = []
    for i, row in enumerate(single_prices):
        strike = float(row["strike"])
        quote = single_quotes[strike]
        converted = {"strike": strike, "mid": float(row["mid"]), "bid": float(quote["bid"]), "ask": float(quote["ask"])}
        midpoint_rounding.append(abs(converted["mid"] - (converted["bid"] + converted["ask"]) / 2))
        for model, key in zip(MODEL_KEYS, CSV_PRICE_KEYS):
            converted[model] = float(row[key])
            assert_close(converted[model], single_fit["prices"][model][i], f"{single_symbol} {model} stored price")
        single_rows.append(converted)
    grouped = defaultdict(list)
    grouped[single_symbol] = single_rows
    selected_quotes = read_csv(inputs[3])
    for row in selected_quotes:
        grouped[row["underlying"]].append({
            "strike": float(row["strike"]),
            "mid": float(row["mid"]),
            "bid": float(row["bid"]),
            "ask": float(row["ask"]),
            **{model: float(row[key]) for model, key in zip(MODEL_KEYS, CSV_PRICE_KEYS)},
        })
    assert len(single_rows) == single_asset["contract_count"]
    assert len(selected_quotes) == index_sample["retained_count"]
    assert set(grouped) == set(symbols)
    assert all(len(grouped[name]) <= index_sample["max_calls"] for name in (*european, *supplemental))
    summaries = [summarize(name, grouped[name], is_european=name in european) for name in symbols]
    reference = json.loads(inputs[4].read_text(encoding="utf-8"))
    for summary in summaries:
        name = summary["underlying"]
        for model in MODEL_KEYS:
            expected = single_fit["SSE"][model] if name == single_symbol else reference[name][f"SSE_{model}"]
            assert_close(summary["relative_SSE"][model], expected, f"{name} {model} SSE")
            if name == single_symbol:
                assert_close(summary["RMSE"][model], single_fit["RMSE"][model], f"{name} {model} RMSE")

    source = json.loads(inputs[5].read_text(encoding="utf-8"))
    distribution = source["distribution"]
    quote_date = date.fromisoformat(single_asset["quote_date"])
    ex_date = date.fromisoformat(distribution["ex_date"])
    expiry = date.fromisoformat(single_asset["expiry"])
    assert quote_date < ex_date < expiry
    annual_rate = single_asset["annual_rate"]
    days_to_ex = (ex_date - quote_date).days
    dividend = distribution["gross_distribution_usd_per_interest"]
    bound = dividend * math.exp(-annual_rate * days_to_ex / 365)
    single_summary = next(summary for summary in summaries if summary["underlying"] == single_symbol)
    return {
        "method": "Arithmetic diagnostics of retained fits; no recalibration, repricing, or quote correction.",
        "loss_definitions": {
            "relative_SSE": "sum_i ((model_i - calibration_target_i) / calibration_target_i)^2; dimensionless",
            "RMSE": "sqrt(mean_i (model_i - calibration_target_i)^2); in each underlying's quote unit",
            "relative_SSE_reduction_base_to_expansion_pct": "100 * (SSE_base - SSE_expansion) / SSE_base",
            "max_abs_gap_over_half_spread": "max_i abs(expansion_i-base_i) / ((ask_i-bid_i)/2)",
        },
        f"{single_symbol}_target_rounding": {
            "policy": f"Preserve rounded two-decimal calibration targets already used in {inputs[1].name} and {inputs[0].name}. Source bid/ask used only for spread diagnostics.",
            "max_abs_target_minus_exact_quote_midpoint": max(midpoint_rounding),
        },
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "summaries": summaries,
        f"{single_symbol}_retrospective_dividend_scenario": {
            "quote_date": quote_date.isoformat(),
            "expiry": expiry.isoformat(),
            "ex_date": ex_date.isoformat(),
            "days_quote_to_expiry": (expiry - quote_date).days,
            "days_quote_to_ex": days_to_ex,
            "realized_gross_cash_dividend_usd_rounded": dividend,
            "annual_rate": annual_rate,
            "conservative_premium_upper_bound_usd": bound,
            "bound_over_max_expansion_minus_base_gap": bound / single_summary["max_abs_expansion_minus_base"],
            "assumptions": "Retrospective deterministic nonnegative dividend entitlements; constant nonnegative rate; nonnegative stock and a true risk-neutral discounted cum-dividend gains martingale; American and European calls in the same dividend model. Cash paid after ex-date has a value at ex-date no greater than its nominal amount, so discounting nominal D to ex-date is conservative.",
            "interpretation": f"An upper scale bound, not an estimated premium, evidence of a negligible premium, or an error certificate for the separately calibrated continuous-yield European approximation. The realized dividend is not assumed known on the {quote_date.isoformat()} quote date.",
        },
    }


def csv_report(report: dict) -> str:
    buffer = io.StringIO(newline="")
    fieldnames = ["underlying", "exercise_style", "quote_unit", "n", "SSE_BS", "SSE_base", "SSE_expansion", "base_to_expansion_SSE_reduction_pct", "RMSE_BS", "RMSE_base", "RMSE_expansion", "max_abs_expansion_minus_base", "max_abs_gap_over_half_spread"]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for summary in report["summaries"]:
        writer.writerow({
            **{key: summary[key] for key in ("underlying", "exercise_style", "quote_unit", "n", "max_abs_expansion_minus_base", "max_abs_gap_over_half_spread")},
            **{f"SSE_{model}": summary["relative_SSE"][model] for model in MODEL_KEYS},
            **{f"RMSE_{model}": summary["RMSE"][model] for model in MODEL_KEYS},
            "base_to_expansion_SSE_reduction_pct": summary["relative_SSE_reduction_base_to_expansion_pct"],
        })
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify saved diagnostics without changing any files.")
    args = parser.parse_args()
    report = compute()
    json_text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    csv_text = csv_report(report)
    for suffix, content in (("json", json_text), ("csv", csv_text)):
        path = RESULTS / f"round2_diagnostics.{suffix}"
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise AssertionError(f"Saved diagnostics are stale: {path}")
        else:
            with path.open("w", encoding="utf-8", newline="") as stream:
                stream.write(content)
    summaries = report["summaries"]
    print(f"Verified {sum(row['n'] for row in summaries)} retained prices in {len(summaries)} cross-sections: stored SSE values agree; no calibration was run.")
    for summary in report["summaries"]:
        sse = summary["relative_SSE"]
        rmse = summary["RMSE"]
        print(f"{summary['underlying']:4s}: SSE {sse['BS']:.6f} {sse['base']:.6f} {sse['expansion']:.6f}; reduction {summary['relative_SSE_reduction_base_to_expansion_pct']:.3f}%; RMSE {rmse['BS']:.4f} {rmse['base']:.4f} {rmse['expansion']:.4f}; max gap/halfspread {summary['max_abs_gap_over_half_spread']:.3f}")
    single_symbol = study()["single_asset"]["symbol"]
    scenario = report[f"{single_symbol}_retrospective_dividend_scenario"]
    print(f"{single_symbol} retrospective deterministic-dividend upper bound: ${scenario['conservative_premium_upper_bound_usd']:.6f}, {scenario['bound_over_max_expansion_minus_base_gap']:.2f} times the largest retained correction.")


if __name__ == "__main__":
    main()
