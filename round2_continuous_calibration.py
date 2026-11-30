"""Continuous, dual-loss robustness calibration for configured index samples.

The previous fits and source files are read-only. Shapes (c1,c2), forwards,
quotes and rates are retained. For each loss the base scale is reoptimized;
the expansion then reoptimizes that same scale and two globally feasible
polynomial coefficients. The base is explicitly retained as a candidate.

Examples:
    python code/python/round2_continuous_calibration.py --benchmark
    python code/python/round2_continuous_calibration.py --workers 2
    python code/python/round2_continuous_calibration.py --verify-only

Requires the already-used numpy, scipy and mpmath dependencies. No market
data is downloaded. Results remain conditional, bounded-search in-sample
fits, not proofs of global optimality or evidence from new market samples.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import differential_evolution, least_squares, minimize, minimize_scalar
from scipy.special import betaln, roots_legendre

from revised_calibration import EGB2
from study_inputs import input_name, study


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "code" / "results"
MARGIN = 1e-8
ANGLE_LIMIT = math.pi / 2 - 1e-3
SCALE_MULTIPLIERS = (0.25, 4.0)
GX, GW = roots_legendre(256)


def index_horizon_return():
    sample = study()["index_sample"]
    return sample["annual_rate"] * sample["horizon"]


def inputs(name):
    params = json.loads((OUT / input_name("index_summary")).read_text(encoding="utf-8"))[name]
    with (OUT / input_name("selected_quotes")).open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["underlying"] == name]
    strikes = np.array([float(row["strike"]) for row in rows])
    mid = np.array([float(row["mid"]) for row in rows])
    return params, strikes, mid


class FixedShapePricing:
    def __init__(self, a, b, forward, strikes):
        self.base = EGB2(a, b)
        self.a, self.b = a, b
        self.forward = forward
        self.discount = math.exp(-index_horizon_return())
        self.strikes = np.asarray(strikes)
        self.log_strikes = np.log(self.strikes)
        self.p3 = self.base.p[3] / math.sqrt(self.base.h[3])
        self.p4 = self.base.p[4] / math.sqrt(self.base.h[4])
        self.log_beta = betaln(a, b)
        self.evaluations = 0

    def coefficients(self, angle, radial):
        # H = normalized P4 + tan(angle)*normalized P3. Every admissible
        # nonzero quartic with k4>0 has such a ray; the finite angle range is
        # reported, and zero correction is retained independently.
        rho = math.tan(angle)
        h = self.p4.copy()
        h[:4] += rho * self.p3
        roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(h))
        real = roots.real[np.abs(roots.imag) < 1e-7]
        hmin = float(np.min(np.polynomial.polynomial.polyval(real, h)))
        if not hmin < 0:
            raise ArithmeticError("A nonconstant zero-mean polynomial must have a negative minimum.")
        beta4 = radial / -hmin
        beta3 = rho * beta4
        return beta3 / math.sqrt(self.base.h[3]), beta4 / math.sqrt(self.base.h[4])

    def decode(self, x):
        sigma = math.exp(x[0])
        k3, k4 = self.coefficients(x[1], x[2])
        return sigma, k3, k4

    def calls(self, sigma, k3=0.0, k4=0.0):
        self.evaluations += 1
        mgf = self.base.mgf(sigma, k3, k4)
        if not (mgf > 0 and 0 < sigma < self.b):
            raise ArithmeticError("Invalid exponential moment or scale")
        mu = math.log(self.forward) - math.log(mgf)
        starts = (self.log_strikes - mu) / sigma
        q = self.base.q(k3, k4)

        def segment(lo, hi):
            y = lo[:, None] + (GX[None, :] + 1) * ((hi - lo) / 2)[:, None]
            density = np.exp(self.a * y - (self.a + self.b) * np.logaddexp(0, y) - self.log_beta)
            correction = np.polynomial.polynomial.polyval(y, q)
            payoff = self.strikes[:, None] * np.expm1(sigma * (y - starts[:, None]))
            return ((hi - lo) / 2) * np.sum(GW[None, :] * payoff * density * correction, axis=1)

        middle = np.maximum(starts, 0)
        upper = middle + 65 / (self.b - sigma)
        answer = segment(starts, middle) + segment(middle, upper)
        return self.discount * answer

    def validate(self, sigma, k3, k4):
        q = self.base.q(k3, k4)
        roots, values = self.base.critical(k3, k4)
        if np.min(values) < -1e-7:
            raise ArithmeticError("Global positivity certificate failed")

        def weighted_density(y, tilt=0.0):
            polynomial = float(np.polynomial.polynomial.polyval(y, q))
            if polynomial <= 0:
                if polynomial < -1e-7:
                    raise ArithmeticError("Negative polynomial in independent quadrature")
                return 0.0
            log_value = (self.a + tilt) * y - (self.a + self.b) * np.logaddexp(0, y) - self.log_beta + math.log(polynomial)
            return math.exp(log_value) if log_value > -745 else 0.0

        def whole_line(tilt):
            return quad(lambda y: weighted_density(y, tilt), -np.inf, 0, epsabs=1e-11, epsrel=1e-11, limit=250)[0] + quad(lambda y: weighted_density(y, tilt), 0, np.inf, epsabs=1e-11, epsrel=1e-11, limit=250)[0]

        mass = whole_line(0.0)
        moment = whole_line(sigma)
        mgf = self.base.mgf(sigma, k3, k4)
        mu = math.log(self.forward) - math.log(mgf)
        prices = []
        errors = []
        for strike in self.strikes:
            start = (math.log(strike) - mu) / sigma

            def integrand(y):
                z = sigma * (y - start)
                if z <= 0:
                    return 0.0
                # Stable payoff*density evaluation, including the infinite tail.
                log_payoff = math.log(strike) + (math.log(math.expm1(z)) if z < 50 else z + math.log1p(-math.exp(-z)))
                polynomial = float(np.polynomial.polynomial.polyval(y, q))
                if polynomial <= 0:
                    return 0.0
                log_value = log_payoff + self.a * y - (self.a + self.b) * np.logaddexp(0, y) - self.log_beta + math.log(polynomial)
                return math.exp(log_value) if log_value > -745 else 0.0

            cuts = [(start, 0), (0, np.inf)] if start < 0 else [(start, np.inf)]
            pieces = [quad(integrand, lo, hi, epsabs=1e-9, epsrel=1e-11, limit=250) for lo, hi in cuts]
            prices.append(self.discount * sum(piece[0] for piece in pieces))
            errors.append(self.discount * sum(piece[1] for piece in pieces))
        prices = np.array(prices)
        fast = self.calls(sigma, k3, k4)
        difference = float(np.max(np.abs(fast - prices)))
        if abs(mass - 1) > 2e-9 or abs(moment / mgf - 1) > 2e-9 or difference > 2e-6:
            raise ArithmeticError(f"Independent quadrature failed: mass={mass}, mgf ratio={moment/mgf}, price gap={difference}")
        return prices, {
            "density_mass": mass,
            "exponential_moment_quad": moment,
            "exponential_moment_formula": float(mgf),
            "forward_ratio_quad": moment / mgf,
            "max_fast_minus_infinite_quad_price": difference,
            "max_quad_error_estimate": max(errors),
            "critical_points": roots.tolist(),
            "critical_values": values.tolist(),
            "min_Q": float(np.min(values)),
        }


def metrics(prices, mid):
    return {
        "relative_SSE": float(np.sum(((prices - mid) / mid) ** 2)),
        "dollar_SSE": float(np.sum((prices - mid) ** 2)),
        "quote_unit_RMSE": float(np.sqrt(np.mean((prices - mid) ** 2))),
    }


def fit_one(name, loss):
    started = time.perf_counter()
    previous, strikes, mid = inputs(name)
    old_scale, a, b, old_k3, old_k4 = previous["params"]
    engine = FixedShapePricing(a, b, previous["F"], strikes)
    scale_bounds = (max(1e-5, SCALE_MULTIPLIERS[0] * old_scale), min(SCALE_MULTIPLIERS[1] * old_scale, 0.9 * b))
    logs = np.log(scale_bounds)
    weights = mid if loss == "relative" else np.ones_like(mid)

    def residual(prices):
        return (prices - mid) / weights

    def base_loss(log_scale):
        r = residual(engine.calls(math.exp(log_scale)))
        return float(r @ r)

    grid = np.linspace(*logs, 81)
    grid_losses = [base_loss(x) for x in grid]
    base_candidates = [(value, x) for value, x in zip(grid_losses, grid)]
    for index in np.argsort(grid_losses)[:6]:
        result = minimize_scalar(base_loss, bounds=(grid[max(0, index - 1)], grid[min(len(grid) - 1, index + 1)]), method="bounded", options={"xatol": 1e-13})
        base_candidates.append((float(result.fun), float(result.x)))
    base_objective, base_log_scale = min(base_candidates)
    base_scale = math.exp(base_log_scale)
    normalization = math.sqrt(base_objective)

    def model_residual(x):
        return residual(engine.calls(*engine.decode(x))) / normalization

    def model_loss(x):
        r = model_residual(x)
        return float(r @ r)

    bounds = [(float(logs[0]), float(logs[1])), (-ANGLE_LIMIT, ANGLE_LIMIT), (0.0, 1 - MARGIN)]
    seed = 67100 + study()["index_sample"]["symbols"].index(name) * 10 + (0 if loss == "relative" else 1)
    de = differential_evolution(model_loss, bounds, seed=seed, popsize=10, maxiter=160, tol=1e-9, atol=1e-11, polish=False, updating="immediate")
    starts = [de.x]
    # Multiple widely separated rays; radial interior and near-boundary starts.
    for angle in np.linspace(-1.45, 1.45, 9):
        for radial in (0.35, 0.95):
            starts.append(np.array([base_log_scale, angle, radial]))
    # Also retain the previous nonzero correction as a direct candidate when present.
    if old_k4 > 0:
        beta_ratio = old_k3 * math.sqrt(engine.base.h[3]) / (old_k4 * math.sqrt(engine.base.h[4]))
        angle = math.atan(beta_ratio)
        unit_k3, unit_k4 = engine.coefficients(angle, 1.0)
        radial = old_k4 / unit_k4
        starts.append(np.array([math.log(old_scale), angle, min(1 - MARGIN, max(0.0, radial))]))

    candidates = [(1.0, np.array([base_log_scale, 0.0, 0.0]), "base (zero correction)")]
    local_summaries = []
    lower, upper = np.array(bounds).T
    for start in starts:
        result = least_squares(model_residual, np.clip(start, lower + 1e-12, upper - 1e-12), bounds=(lower, upper), xtol=2e-11, ftol=2e-11, gtol=2e-11, max_nfev=450, x_scale="jac")
        value = float(result.fun @ result.fun)
        candidates.append((value, result.x, "continuous correction"))
        local_summaries.append({"initial": np.asarray(start).tolist(), "final": result.x.tolist(), "normalized_objective": value, "success": bool(result.success), "status": int(result.status), "nfev": int(result.nfev)})
    candidates.append((float(de.fun), de.x, "differential evolution correction"))
    _, chosen, candidate_kind = min(candidates, key=lambda x: x[0])
    sigma, k3, k4 = engine.decode(chosen)
    if candidate_kind.startswith("base"):
        sigma, k3, k4 = base_scale, 0.0, 0.0
    base_prices, base_check = engine.validate(base_scale, 0.0, 0.0)
    expanded_prices, expanded_check = engine.validate(sigma, k3, k4)
    base_metrics, expansion_metrics = metrics(base_prices, mid), metrics(expanded_prices, mid)
    criterion = "relative_SSE" if loss == "relative" else "dollar_SSE"
    if expansion_metrics[criterion] > base_metrics[criterion] + max(1e-9, 1e-8 * base_metrics[criterion]):
        raise AssertionError("Expansion lost its explicitly retained nested base.")
    return {
        "underlying": name,
        "optimized_loss": loss,
        "quote_unit": "index points (contract multiplier not applied)",
        "n": len(mid),
        "shape_c1_c2": [a, b],
        "forward": previous["F"],
        "scale_bounds": list(scale_bounds),
        "angle_bounds": [-ANGLE_LIMIT, ANGLE_LIMIT],
        "radial_bounds": [0.0, 1 - MARGIN],
        "base": {"sigma": base_scale, "kappa3": 0.0, "kappa4": 0.0, **base_metrics, "validation": base_check},
        "expansion": {"sigma": sigma, "kappa3": k3, "kappa4": k4, "angle": float(chosen[1]), "radial": float(chosen[2]), **expansion_metrics, "validation": expanded_check},
        "selected_loss_reduction_pct": 100 * (base_metrics[criterion] - expansion_metrics[criterion]) / base_metrics[criterion],
        "relative_SSE_reduction_pct": 100 * (base_metrics["relative_SSE"] - expansion_metrics["relative_SSE"]) / base_metrics["relative_SSE"],
        "dollar_SSE_reduction_pct": 100 * (base_metrics["dollar_SSE"] - expansion_metrics["dollar_SSE"]) / base_metrics["dollar_SSE"],
        "retained_previous_base_relative_SSE": previous["SSE_base"],
        "retained_previous_expansion_relative_SSE": previous["SSE_expansion"],
        "optimizer": {"seed": seed, "differential_evolution_success": bool(de.success), "differential_evolution_message": str(de.message), "differential_evolution_nfev": int(de.nfev), "local_starts": len(starts), "local_runs": local_summaries, "selected_candidate": candidate_kind, "total_pricing_evaluations": engine.evaluations},
        "prices": [{"strike": float(k), "mid": float(m), "base": float(p0), "expansion": float(p4)} for k, m, p0, p4 in zip(strikes, mid, base_prices, expanded_prices)],
        "elapsed_seconds": time.perf_counter() - started,
    }


def metadata():
    sample = study()["index_sample"]
    input_files = (input_name("selected_quotes"), input_name("index_summary"))
    return {
        "description": "Additional fixed-shape, continuous-coefficient robustness fits; original calibrations remain unchanged.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "horizon": sample["horizon"],
        "annual_rate": sample["annual_rate"],
        "shape_policy": "Retain each previous c1,c2; optimize scale separately under each loss, then optimize the same scale and a globally nonnegative quartic correction. Not a joint shape calibration.",
        "parameterization": "H=P4/sqrt(h4)+tan(angle)*P3/sqrt(h3), beta4=t/(-min_R H), beta3=tan(angle)*beta4, kappa_n=beta_n/sqrt(h_n). Q>=1-t, with t<=1-1e-8. The base is explicitly retained.",
        "search_policy": "Base: 81-point log-scale scan plus six local bounded refinements. Expansion: seeded differential evolution plus 19 or 20 bounded least-squares starts. Finite bounds and best-found language; no global-optimum certification.",
        "scale_policy": "Same scale bounds for base and expansion: [0.25*s_old, min(4*s_old,0.9*c2)], with 1e-5 lower floor.",
        "loss_policy": "Separate relative-price SSE and unweighted quote-price SSE fits. All cross-loss metrics are reported; no universal loss dominance is assumed.",
        "validation": "Global polynomial critical points; adaptive infinite-tail call quadrature independent of 256-point finite Gauss-Legendre optimizer; independent full-line density mass and exponential moment checks.",
        "data_limitation": "These additional fits use the same selected quotes as the baseline fits.",
        "source_sha256": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in input_files},
    }


def fit_pareto(name, required_dollar_reduction=0.0):
    """Minimize relative SSE without worsening the original base dollar SSE.

    The retained relative-loss base, rather than a dollar-refitted base,
    supplies both the benchmark and the unweighted-loss constraint. Scale
    is restricted to its +/-5% neighborhood; the zero correction is retained.
    """
    started = time.perf_counter()
    previous, strikes, mid = inputs(name)
    old_scale, a, b, old_k3, old_k4 = previous["params"]
    engine = FixedShapePricing(a, b, previous["F"], strikes)
    original_prices = engine.calls(old_scale)
    original_metrics = metrics(original_prices, mid)
    g0, d0 = original_metrics["relative_SSE"], original_metrics["dollar_SSE"]
    bounds = [(math.log(0.95 * old_scale), math.log(1.05 * old_scale)), (-ANGLE_LIMIT, ANGLE_LIMIT), (0.0, 1 - MARGIN)]

    def objective(x):
        return metrics(engine.calls(*engine.decode(x)), mid)["relative_SSE"] / g0

    safety = 1e-7  # A small inward margin makes final independent validation strict.

    def dollar_constraint(x):
        return 1 - required_dollar_reduction - safety - metrics(engine.calls(*engine.decode(x)), mid)["dollar_SSE"] / d0

    starts = []
    for angle in np.linspace(-1.45, 1.45, 11):
        for radial in (0.05, 0.5, 0.95):
            starts.append(np.array([math.log(old_scale), angle, radial]))
    existing_path = OUT / "round2_continuous_calibration.json"
    if existing_path.exists():
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        for fit in existing["fits"]:
            if fit["underlying"] == name:
                expanded = fit["expansion"]
                starts.append(np.array([math.log(expanded["sigma"]), expanded["angle"], expanded["radial"]]))
        for fit in existing.get("pareto_fits", []) if required_dollar_reduction > 0 else []:
            if fit["underlying"] == name:
                expanded = fit["expansion"]
                starts[0] = np.array([math.log(expanded["sigma"]), expanded["angle"], expanded["radial"]])
    lower, upper = np.array(bounds).T
    zero = np.array([math.log(old_scale), 0.0, 0.0])
    candidates = [(1.0, zero, "retained original base")] if required_dollar_reduction == 0 else []
    runs = []
    for start in starts:
        start = np.clip(start, lower + 1e-12, upper - 1e-12)
        result = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=[{"type": "ineq", "fun": dollar_constraint}], options={"ftol": 1e-11, "maxiter": 600})
        constraint = float(dollar_constraint(result.x))
        value = float(objective(result.x))
        runs.append({"initial": start.tolist(), "final": result.x.tolist(), "normalized_relative_SSE": value, "normalized_constraint_slack_after_safety_margin": constraint, "success": bool(result.success), "status": int(result.status), "message": str(result.message), "nfev": int(result.nfev)})
        if constraint >= -1e-9 and np.isfinite(value):
            candidates.append((value, result.x, "continuous epsilon-constrained correction"))
    if not candidates:
        raise ArithmeticError(f"No feasible fit found for {name}, required dollar reduction {required_dollar_reduction}")
    _, chosen, kind = min(candidates, key=lambda item: item[0])
    sigma, k3, k4 = engine.decode(chosen)
    if kind == "retained original base":
        sigma, k3, k4 = old_scale, 0.0, 0.0
    base_prices, base_check = engine.validate(old_scale, 0.0, 0.0)
    expanded_prices, expanded_check = engine.validate(sigma, k3, k4)
    base_metrics, expansion_metrics = metrics(base_prices, mid), metrics(expanded_prices, mid)
    if (required_dollar_reduction == 0 and expansion_metrics["relative_SSE"] > base_metrics["relative_SSE"] + 1e-9) or expansion_metrics["dollar_SSE"] > (1 - required_dollar_reduction) * base_metrics["dollar_SSE"] + 1e-9:
        raise AssertionError("Independent quadrature did not confirm Pareto feasibility.")
    return {
        "underlying": name,
        "optimized_loss": f"relative subject to retained-base dollar-SSE reduction >= {100 * required_dollar_reduction:g}%",
        "required_dollar_reduction_fraction": required_dollar_reduction,
        "quote_unit": "index points (contract multiplier not applied)",
        "n": len(mid),
        "shape_c1_c2": [a, b],
        "forward": previous["F"],
        "scale_bounds": [0.95 * old_scale, 1.05 * old_scale],
        "angle_bounds": [-ANGLE_LIMIT, ANGLE_LIMIT],
        "radial_bounds": [0.0, 1 - MARGIN],
        "base": {"sigma": old_scale, "kappa3": 0.0, "kappa4": 0.0, **base_metrics, "validation": base_check},
        "expansion": {"sigma": sigma, "kappa3": k3, "kappa4": k4, "angle": float(chosen[1]), "radial": float(chosen[2]), **expansion_metrics, "validation": expanded_check},
        "selected_loss_reduction_pct": 100 * (base_metrics["relative_SSE"] - expansion_metrics["relative_SSE"]) / base_metrics["relative_SSE"],
        "relative_SSE_reduction_pct": 100 * (base_metrics["relative_SSE"] - expansion_metrics["relative_SSE"]) / base_metrics["relative_SSE"],
        "dollar_SSE_reduction_pct": 100 * (base_metrics["dollar_SSE"] - expansion_metrics["dollar_SSE"]) / base_metrics["dollar_SSE"],
        "constraint": {"reference": "Original retained relative-loss base at its original scale and shape.", "dollar_SSE_upper_bound": (1 - required_dollar_reduction) * base_metrics["dollar_SSE"], "required_dollar_SSE_reduction_fraction": required_dollar_reduction, "normalized_inward_safety_margin": safety, "actual_dollar_SSE_slack": (1 - required_dollar_reduction) * base_metrics["dollar_SSE"] - expansion_metrics["dollar_SSE"]},
        "optimizer": {"method": "SLSQP", "local_starts": len(starts), "local_runs": runs, "selected_candidate": kind, "total_pricing_evaluations": engine.evaluations},
        "prices": [{"strike": float(k), "mid": float(m), "base": float(p0), "expansion": float(p4)} for k, m, p0, p4 in zip(strikes, mid, base_prices, expanded_prices)],
        "elapsed_seconds": time.perf_counter() - started,
    }


def save(report):
    report["metadata"]["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["metadata"]["epsilon_policy"] = "Additional epsilon-constrained fits benchmark the original relative-loss base at its original scale. Scale stays within +/-5% of that base. 35 deterministic SLSQP starts minimize relative SSE subject to dollar SSE <= (1-epsilon)*original dollar SSE. An inward 1e-7 fractional safety margin is used during optimization. At epsilon=0 the original base is explicitly retained; at positive epsilon it is not treated as feasible. Strict frontier fits use epsilon=.001 and .01 on the selected samples."
    (OUT / "round2_continuous_calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ["underlying", "optimized_loss", "n", "c1", "c2", "base_sigma", "expansion_sigma", "kappa3", "kappa4", "base_relative_SSE", "expansion_relative_SSE", "base_RMSE", "expansion_RMSE", "relative_SSE_reduction_pct", "dollar_SSE_reduction_pct", "min_Q", "max_quad_price_difference"]
    with (OUT / "round2_continuous_calibration.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in report["fits"]:
            base, expansion = result["base"], result["expansion"]
            writer.writerow({"underlying": result["underlying"], "optimized_loss": result["optimized_loss"], "n": result["n"], "c1": result["shape_c1_c2"][0], "c2": result["shape_c1_c2"][1], "base_sigma": base["sigma"], "expansion_sigma": expansion["sigma"], "kappa3": expansion["kappa3"], "kappa4": expansion["kappa4"], "base_relative_SSE": base["relative_SSE"], "expansion_relative_SSE": expansion["relative_SSE"], "base_RMSE": base["quote_unit_RMSE"], "expansion_RMSE": expansion["quote_unit_RMSE"], "relative_SSE_reduction_pct": result["relative_SSE_reduction_pct"], "dollar_SSE_reduction_pct": result["dollar_SSE_reduction_pct"], "min_Q": expansion["validation"]["min_Q"], "max_quad_price_difference": expansion["validation"]["max_fast_minus_infinite_quad_price"]})
    if report.get("pareto_fits"):
        fields = ["underlying", "n", "base_sigma", "expansion_sigma", "kappa3", "kappa4", "base_relative_SSE", "expansion_relative_SSE", "base_RMSE", "expansion_RMSE", "relative_SSE_reduction_pct", "dollar_SSE_reduction_pct", "dollar_SSE_slack", "min_Q", "max_quad_price_difference"]
        with (OUT / "round2_continuous_calibration_pareto.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for result in report["pareto_fits"]:
                base, expansion = result["base"], result["expansion"]
                writer.writerow({"underlying": result["underlying"], "n": result["n"], "base_sigma": base["sigma"], "expansion_sigma": expansion["sigma"], "kappa3": expansion["kappa3"], "kappa4": expansion["kappa4"], "base_relative_SSE": base["relative_SSE"], "expansion_relative_SSE": expansion["relative_SSE"], "base_RMSE": base["quote_unit_RMSE"], "expansion_RMSE": expansion["quote_unit_RMSE"], "relative_SSE_reduction_pct": result["relative_SSE_reduction_pct"], "dollar_SSE_reduction_pct": result["dollar_SSE_reduction_pct"], "dollar_SSE_slack": result["constraint"]["actual_dollar_SSE_slack"], "min_Q": expansion["validation"]["min_Q"], "max_quad_price_difference": expansion["validation"]["max_fast_minus_infinite_quad_price"]})
    if report.get("frontier_fits"):
        fields = ["underlying", "required_dollar_SSE_reduction_pct", "base_relative_SSE", "expansion_relative_SSE", "base_RMSE", "expansion_RMSE", "relative_SSE_reduction_pct", "dollar_SSE_reduction_pct", "sigma", "kappa3", "kappa4", "min_Q", "max_quad_price_difference"]
        with (OUT / "round2_continuous_calibration_frontier.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for result in report["frontier_fits"]:
                base, expansion = result["base"], result["expansion"]
                writer.writerow({"underlying": result["underlying"], "required_dollar_SSE_reduction_pct": 100 * result["required_dollar_reduction_fraction"], "base_relative_SSE": base["relative_SSE"], "expansion_relative_SSE": expansion["relative_SSE"], "base_RMSE": base["quote_unit_RMSE"], "expansion_RMSE": expansion["quote_unit_RMSE"], "relative_SSE_reduction_pct": result["relative_SSE_reduction_pct"], "dollar_SSE_reduction_pct": result["dollar_SSE_reduction_pct"], "sigma": expansion["sigma"], "kappa3": expansion["kappa3"], "kappa4": expansion["kappa4"], "min_Q": expansion["validation"]["min_Q"], "max_quad_price_difference": expansion["validation"]["max_fast_minus_infinite_quad_price"]})


def show(result):
    b, e = result["base"], result["expansion"]
    print(f"{result['underlying']} {result['optimized_loss']}: relative SSE {b['relative_SSE']:.8g}->{e['relative_SSE']:.8g} ({result['relative_SSE_reduction_pct']:+.3f}%); RMSE {b['quote_unit_RMSE']:.7g}->{e['quote_unit_RMSE']:.7g}; dollar SSE gain {result['dollar_SSE_reduction_pct']:+.3f}%; minQ {e['validation']['min_Q']:.3g}; {result['elapsed_seconds']:.1f}s", flush=True)


def verify(report):
    all_fits = report["fits"] + report.get("pareto_fits", []) + report.get("frontier_fits", [])
    for result in all_fits:
        _, strikes, mid = inputs(result["underlying"])
        engine = FixedShapePricing(*result["shape_c1_c2"], result["forward"], strikes)
        for model in ("base", "expansion"):
            fit = result[model]
            prices, validation = engine.validate(fit["sigma"], fit["kappa3"], fit["kappa4"])
            checked = metrics(prices, mid)
            for key, value in checked.items():
                if not math.isclose(value, fit[key], rel_tol=1e-9, abs_tol=1e-9):
                    raise AssertionError(f"Saved {result['underlying']} {model} {key} disagrees")
            stored_prices = np.array([row[model] for row in result["prices"]])
            if float(np.max(np.abs(prices - stored_prices))) > 1e-7:
                raise AssertionError(f"Saved {result['underlying']} {model} price vector disagrees")
        show(result)
        if "constraint" in result and result["expansion"]["dollar_SSE"] > result["constraint"]["dollar_SSE_upper_bound"] + 1e-9:
            raise AssertionError("Saved Pareto fit violates the dollar constraint")
    print(f"Independent verification passed for {len(all_fits)} dual-loss/epsilon-constrained fits.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pareto", action="store_true", help="Add epsilon-constrained fits without replacing existing dual-loss results.")
    parser.add_argument("--frontier", action="store_true", help="Add epsilon-frontier fits requiring 0.1%% and 1%% reductions in original-base dollar SSE.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--underlyings", nargs="+", help="Symbols from the supplied study configuration")
    parser.add_argument("--losses", nargs="+", choices=("relative", "dollar"), default=["relative", "dollar"])
    args = parser.parse_args()
    symbols = study()["index_sample"]["symbols"]
    args.underlyings = args.underlyings or symbols
    if any(name not in symbols for name in args.underlyings):
        parser.error("Every requested symbol must appear in the supplied study configuration.")
    path = OUT / "round2_continuous_calibration.json"
    if args.verify_only:
        verify(json.loads(path.read_text(encoding="utf-8")))
        return
    if args.benchmark:
        benchmark_symbol = args.underlyings[0]
        previous, strikes, mid = inputs(benchmark_symbol)
        sigma, a, b, k3, k4 = previous["params"]
        engine = FixedShapePricing(a, b, previous["F"], strikes)
        started = time.perf_counter()
        for _ in range(200):
            engine.calls(sigma, k3, k4)
        elapsed = time.perf_counter() - started
        prices, validation = engine.validate(sigma, k3, k4)
        print(json.dumps({"milliseconds_per_price_vector": elapsed / 200 * 1000, "underlying": benchmark_symbol, "previous_SSE_recomputed": metrics(prices, mid)["relative_SSE"], "validation": validation}, indent=2))
        return
    report = json.loads(path.read_text(encoding="utf-8")) if (args.resume or args.pareto or args.frontier) and path.exists() else {"metadata": metadata(), "fits": []}
    if args.frontier:
        done = {(row["underlying"], row["required_dollar_reduction_fraction"]) for row in report.get("frontier_fits", [])}
        jobs = [(name, reduction) for name in args.underlyings for reduction in (0.001, 0.01) if (name, reduction) not in done]
        fit_function = fit_pareto
        fit_collection = "frontier_fits"
        report.setdefault(fit_collection, [])
    elif args.pareto:
        done = {row["underlying"] for row in report.get("pareto_fits", [])}
        jobs = [(name,) for name in args.underlyings if name not in done]
        fit_function = fit_pareto
        fit_collection = "pareto_fits"
        report.setdefault(fit_collection, [])
    else:
        done = {(row["underlying"], row["optimized_loss"]) for row in report["fits"]}
        jobs = [(name, loss) for name in args.underlyings for loss in args.losses if (name, loss) not in done]
        fit_function = fit_one
        fit_collection = "fits"
    print(f"Starting {len(jobs)} fixed-shape continuous fits with {args.workers} worker(s).", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fit_function, *job): job for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            report[fit_collection].append(result)
            report[fit_collection].sort(key=lambda row: (symbols.index(row["underlying"]), row.get("required_dollar_reduction_fraction", 0), row["optimized_loss"]))
            save(report)
            show(result)
    save(report)
    print("Completed continuous robustness fits. Original data and fits were not modified.", flush=True)


if __name__ == "__main__":
    main()
