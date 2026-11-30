"""Plot the verified joint fits without recalibrating any model.

Top row: relative residuals of relative-loss fits.
Bottom row: quote-price residuals of price-loss fits.
Every retained quote for each configured European index, common original box.
"""
from datetime import date
from pathlib import Path
import csv
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

from plot_style import apply_style, NAVY, RUST
from study_inputs import study

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "code/results/round2_joint_calibration.json"


def display_date(iso_date):
    day = date.fromisoformat(iso_date)
    return f"{day.day} {day:%B %Y}"


def gain_label(gain):
    if 0 <= gain < 0.001:
        return "SSE gain <0.001%"
    return f"SSE gain {gain:.4f}%" if gain < 0.01 else f"SSE gain {gain:.3f}%"


def main():
    config = study()
    sample = config["index_sample"]
    names = sample["symbols"]
    quote_date = display_date(sample["quote_date"])
    expiry = display_date(sample["expiry"])
    provider = config.get("data_provider")
    subtitle = f"Quote: {quote_date}; expiry: {expiry}"
    if provider:
        subtitle += f"; {provider}"

    source_bytes = SOURCE.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    report = json.loads(source_bytes)
    fits = {(row["underlying"], row["optimized_loss"]): row for row in report["fits"]}
    assert len(fits) == 2 * len(names)
    apply_style()
    plt.rcParams.update({
        "font.size": 8.2, "axes.titlesize": 9.0, "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
        "legend.fontsize": 8.3, "mathtext.fontset": "stix",
        "axes.linewidth": 0.65, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.unicode_minus": False,
        "savefig.bbox": None,
    })
    fig, axes = plt.subplots(2, len(names), figsize=(8.5, 5.8), sharex=True, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.175, top=0.805,
                        wspace=0.55, hspace=0.84)
    fig.suptitle("European index calls: jointly fitted base and expansion",
                 y=0.987, fontsize=11.1, fontweight="bold")
    fig.text(0.5, 0.943, subtitle, ha="center", fontsize=8.3, color="#444444")
    fig.text(0.085, 0.896, "(a) Relative-price calibration", fontsize=9.3, fontweight="bold")
    fig.text(0.085, 0.490, "(b) Unweighted price calibration", fontsize=9.3, fontweight="bold")

    plotted_rows, checked = [], []
    for row_index, loss in enumerate(("relative", "dollar")):
        for column, name in enumerate(names):
            fit = fits[name, loss]
            quotes = sorted(fit["prices"], key=lambda item: item["strike"])
            assert 0 < len(quotes) == fit["n"] <= sample["max_calls"]
            strike = np.array([item["strike"] for item in quotes])
            mid = np.array([item["mid"] for item in quotes])
            base = np.array([item["base"] for item in quotes])
            expanded = np.array([item["expansion"] for item in quotes])
            moneyness = strike / fit["forward"]
            assert np.all(np.diff(strike) > 0)
            assert np.all(mid > 0)
            for model, prices in (("base", base), ("expansion", expanded)):
                g = float(np.sum(((mid - prices) / mid) ** 2))
                d = float(np.sum((mid - prices) ** 2))
                rmse = math.sqrt(d / len(mid))
                for metric, value in (("relative_SSE", g), ("dollar_SSE", d), ("quote_unit_RMSE", rmse)):
                    assert math.isclose(value, fit[model][metric], rel_tol=2e-12, abs_tol=2e-12), (name, loss, model, metric)
            gain_key = "relative_SSE_reduction_pct" if loss == "relative" else "dollar_SSE_reduction_pct"
            metric_key = "relative_SSE" if loss == "relative" else "dollar_SSE"
            recalculated_gain = 100 * (fit["base"][metric_key] - fit["expansion"][metric_key]) / fit["base"][metric_key]
            assert math.isclose(recalculated_gain, fit[gain_key], rel_tol=2e-9, abs_tol=2e-9)

            base_error = mid - base
            expansion_error = mid - expanded
            if loss == "relative":
                base_error = 100 * base_error / mid
                expansion_error = 100 * expansion_error / mid
            ax = axes[row_index, column]
            ax.axhline(0, color="#6a6a6a", linewidth=0.7, zorder=1)
            ax.plot(moneyness, base_error, color=NAVY, linewidth=1.2,
                    marker="o", markersize=3.2, markerfacecolor="white",
                    markeredgewidth=0.9, label="EGB2 base", zorder=3)
            ax.plot(moneyness, expansion_error, color=RUST, linewidth=1.25,
                    linestyle=(0, (4, 2)), marker="x", markersize=3.2,
                    markeredgewidth=0.85, label="Fourth-order expansion", zorder=4)
            max_abs = max(float(np.max(np.abs(base_error))), float(np.max(np.abs(expansion_error))), 1e-8)
            ax.set_ylim(-1.14 * max_abs, 1.14 * max_abs)
            ax.set_xlim(0.84, 1.16)
            ax.set_xticks((0.85, 1.00, 1.15))
            ax.set_xticklabels(("0.85", "1.00", "1.15"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.grid(axis="y", color="#e7e7e7", linewidth=0.45, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_title(name + "\n" + gain_label(fit[gain_key]), pad=7, linespacing=1.4)
            if row_index == 1:
                ax.set_xlabel(r"Moneyness $K/F$", labelpad=4)
            if column == 0:
                ax.set_ylabel("Relative residual (%)" if row_index == 0 else "Price residual (index points)", labelpad=7)
            for i, item in enumerate(quotes):
                plotted_rows.append({"underlying": name, "optimized_loss": loss,
                                     "strike": item["strike"], "forward": fit["forward"],
                                     "moneyness": float(moneyness[i]), "mid": item["mid"],
                                     "base_price": item["base"], "expansion_price": item["expansion"],
                                     "base_plotted_residual": float(base_error[i]),
                                     "expansion_plotted_residual": float(expansion_error[i]),
                                     "residual_unit": "percent of mid" if loss == "relative" else "index points"})
            checked.append({"underlying": name, "loss": loss, "quotes": len(quotes),
                            "objective_gain_pct": fit[gain_key], "base_rmse": fit["base"]["quote_unit_RMSE"],
                            "expansion_rmse": fit["expansion"]["quote_unit_RMSE"]})

    handles = [Line2D([0], [0], color=NAVY, lw=1.2, marker="o", ms=3.2, mfc="white", label="EGB2 base"),
               Line2D([0], [0], color=RUST, lw=1.25, ls="--", marker="x", ms=3.2, label="Fourth-order expansion")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.076),
               ncol=2, frameon=False, handlelength=3.0, columnspacing=2.5)
    fig.text(0.5, 0.043, "Residual = market mid - model price; closer to zero is better. Y scales differ across indices.",
             ha="center", fontsize=7.5)
    fig.text(0.5, 0.018, "Each row uses separately calibrated parameters. Both models share the same original parameter bounds.",
             ha="center", fontsize=7.5)

    target = ROOT / "code/figures/joint_calibration_residuals"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target.with_suffix(".png"), dpi=320, facecolor="white")
    fig.savefig(target.with_suffix(".pdf"), facecolor="white",
                metadata={"Title": "European index calls: jointly fitted base and expansion",
                          "Subject": "Verified original-box joint calibrations; no recalibration"})
    plt.close(fig)
    caption = ("Jointly calibrated EGB2 base and fourth-order expansion on the configured European index option samples. "
               "All retained calls are shown. Panel (a) plots 100 times market-mid-minus-model "
               "divided by market mid for relative-SSE calibration. Panel (b) plots market-mid-minus-model in index "
               "points for unweighted price-SSE calibration. The two rows use separately fitted parameter sets. "
               "Each panel uses a common vertical scale for the two models; scales differ across indices. "
               "Labels report the reduction in the objective minimized in that row. The base and expansion each "
               "jointly estimate their reference parameters under the same original bounds. "
               f"Quotes: {quote_date}; expiry: {expiry}.")
    if provider:
        caption += f" Source: {provider}."
    target.with_name(target.name + "_caption.txt").write_text(caption + "\n", encoding="utf-8")
    output = target.parent / "joint_residual_plot_data.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plotted_rows[0]))
        writer.writeheader()
        writer.writerows(plotted_rows)
    assert SOURCE.read_bytes() == source_bytes, "Source calibration results changed"
    validation = {"calibration_input_sha256": source_hash, "recalibration_performed": False,
                  "figure": "joint_calibration_residuals", "data_rows": len(plotted_rows),
                  "indices": list(names), "objective_metrics_recomputed_and_matched": True,
                  "checks": checked, "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for p in (target.with_suffix(".png"), target.with_suffix(".pdf"))}}
    (target.parent / "joint_residual_plot_checks.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
