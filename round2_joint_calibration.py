"""Fair joint calibration of EGB2 base and fourth-order density families.

Both models optimize scale and both shapes in the SAME original parameter
box. The expanded model adds two globally nonnegative polynomial parameters.
Original fits remain read-only. Run with at most two worker processes:

    python code/python/round2_joint_calibration.py --benchmark
    python code/python/round2_joint_calibration.py --underlyings SYMBOL_A SYMBOL_B
    python code/python/round2_joint_calibration.py --resume
    python code/python/round2_joint_calibration.py --verify-only

Shapes move at every trial. Centered/standardized moments make the polynomial
construction inexpensive; retained solutions are independently repriced with
the high-precision original-coordinate basis and adaptive infinite quadrature.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import differential_evolution, least_squares
from scipy.special import betaln, betainc, expit, polygamma, roots_legendre

from round2_continuous_calibration import FixedShapePricing, index_horizon_return, metrics
from study_inputs import input_name, study


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "code" / "results"
LOWER = np.array([0.015, 0.35, 0.35])
UPPER = np.array([0.5, 5.0, 5.0])
ANGLE_LIMIT = math.pi / 2 - 1e-3
MARGIN = 1e-8
GX, GW = roots_legendre(256)


def raw_moments(cumulants):
    moments = [1.0]
    for n in range(1, len(cumulants)):
        moments.append(math.fsum(math.comb(n - 1, k - 1) * cumulants[k] * moments[n - k] for k in range(1, n + 1)))
    return np.array(moments)


@lru_cache(maxsize=4096)
def basis(a, b):
    orders = np.arange(8)
    cumulants = polygamma(orders, a) + (-1.0) ** (orders + 1) * polygamma(orders, b)
    mean, variance = float(cumulants[0]), float(cumulants[1])
    sd = math.sqrt(variance)
    standardized = np.r_[0.0, cumulants / sd ** np.arange(1, 9)]
    standardized[1] = 0.0
    standardized[2] = 1.0
    moments = raw_moments(standardized)
    hankel = moments[np.add.outer(np.arange(5), np.arange(5))]
    polys, norms = [], []
    for n in range(5):
        p = np.zeros(5)
        p[n] = 1.0
        for q, h in zip(polys, norms):
            p -= float(p @ hankel @ q) / h * q
        h = float(p @ hankel @ p)
        if not h > 0:
            raise ArithmeticError("Nonpositive standardized polynomial norm")
        polys.append(p)
        norms.append(h)
    return mean, sd, tuple(polys), np.array(norms)


@lru_cache(maxsize=8192)
def ray_unit(a, b, angle):
    mean, sd, polys, norms = basis(a, b)
    rho = math.tan(angle)
    h = polys[4] / math.sqrt(norms[4]) + rho * polys[3] / math.sqrt(norms[3])
    roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(h))
    real = roots.real[np.abs(roots.imag) < 1e-7]
    hmin = float(np.min(np.polynomial.polynomial.polyval(real, h)))
    if not hmin < 0:
        raise ArithmeticError("Ray minimum is not negative")
    return rho / -hmin, 1.0 / -hmin


@lru_cache(maxsize=16384)
def tilted_moments(a, b, sigma):
    mean, sd, _, _ = basis(a, b)
    orders = np.arange(4)
    cumulants = polygamma(orders, a + sigma) + (-1.0) ** (orders + 1) * polygamma(orders, b - sigma)
    cumulants = cumulants / sd ** np.arange(1, 5)
    cumulants[0] -= mean / sd
    return raw_moments(np.r_[0.0, cumulants])


def base_prices(params, forward, strikes):
    sigma, a, b = params
    if not (0 < sigma < b):
        return None
    log_mgf = betaln(a + sigma, b - sigma) - betaln(a, b)
    mu = math.log(forward) - log_mgf
    u = expit((mu - np.log(strikes)) / sigma)
    discount = math.exp(-index_horizon_return())
    return discount * (forward * betainc(b - sigma, a + sigma, u) - strikes * betainc(b, a, u))


class JointPricing:
    def __init__(self, forward, strikes):
        self.forward = forward
        self.discount = math.exp(-index_horizon_return())
        self.strikes = strikes
        self.log_strikes = np.log(strikes)
        self.evaluations = 0

    def decode(self, x):
        sigma, a, b = np.exp(x[:3])
        if len(x) == 3 or x[4] == 0:
            return float(sigma), float(a), float(b), 0.0, 0.0
        mean, sd, _, norms = basis(float(a), float(b))
        beta3, beta4 = ray_unit(float(a), float(b), float(x[3]))
        return float(sigma), float(a), float(b), x[4] * beta3 / (sd ** 3 * math.sqrt(norms[3])), x[4] * beta4 / (sd ** 4 * math.sqrt(norms[4]))

    def calls(self, x):
        self.evaluations += 1
        sigma, a, b = map(float, np.exp(x[:3]))
        if not (0 < sigma < b):
            return None
        if len(x) == 3 or x[4] == 0:
            return base_prices((sigma, a, b), self.forward, self.strikes)
        mean, sd, polys, norms = basis(a, b)
        beta3, beta4 = ray_unit(a, b, float(x[3]))
        beta3 *= x[4]
        beta4 *= x[4]
        q = beta3 * polys[3] / math.sqrt(norms[3]) + beta4 * polys[4] / math.sqrt(norms[4])
        q = q.copy()
        q[0] += 1
        correction_moment = float(q @ tilted_moments(a, b, sigma))
        if not correction_moment > 0:
            return None
        log_mgf = betaln(a + sigma, b - sigma) - betaln(a, b) + math.log(correction_moment)
        mu = math.log(self.forward) - log_mgf
        starts = (self.log_strikes - mu) / sigma
        log_beta = betaln(a, b)

        def segment(lo, hi):
            y = lo[:, None] + (GX[None, :] + 1) * ((hi - lo) / 2)[:, None]
            log_density = a * y - (a + b) * np.logaddexp(0, y) - log_beta
            correction = np.polynomial.polynomial.polyval((y - mean) / sd, q)
            z = sigma * (y - starts[:, None])
            log_expm1 = np.full_like(z, -np.inf)
            small = (z > 0) & (z < 50)
            large = z >= 50
            log_expm1[small] = np.log(np.expm1(z[small]))
            log_expm1[large] = z[large] + np.log1p(-np.exp(-z[large]))
            integrand = np.exp(self.log_strikes[:, None] + log_expm1 + log_density) * correction
            return (hi - lo) / 2 * np.sum(GW[None, :] * integrand, axis=1)

        middle = np.maximum(starts, 0)
        upper = middle + 65 / (b - sigma)
        prices = self.discount * (segment(starts, middle) + segment(middle, upper))
        if not np.all(np.isfinite(prices)):
            return None
        return prices


def data(name):
    previous = json.loads((OUT / input_name("index_summary")).read_text(encoding="utf-8"))[name]
    with (OUT / input_name("selected_quotes")).open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["underlying"] == name]
    strikes = np.array([float(row["strike"]) for row in rows])
    target = np.array([float(row["mid"]) for row in rows])
    return previous, strikes, target


def base_starts(previous):
    old = np.array(previous["params"][:3])
    old_variance = float(polygamma(1, old[1]) + polygamma(1, old[2]))
    starts = [old]
    for a, b in ((0.35, 5), (0.35, 1.5), (0.5, 2), (1, 1), (3, 3), (5, 0.35), (1.5, 0.35)):
        new_variance = float(polygamma(1, a) + polygamma(1, b))
        sigma = np.clip(old[0] * math.sqrt(old_variance / new_variance), 0.015, 0.3)
        starts.append(np.array([sigma, a, b]))
    return starts


def record_optimizer(result, initial):
    return {"initial": np.asarray(initial).tolist(), "final": result.x.tolist(), "normalized_objective": float(result.fun @ result.fun), "success": bool(result.success), "status": int(result.status), "nfev": int(result.nfev), "optimality": float(result.optimality)}


def certificate(params, forward, strikes, target, optimizer_prices=None):
    sigma, a, b, k3, k4 = params
    independent = FixedShapePricing(a, b, forward, strikes)
    prices, check = independent.validate(sigma, k3, k4)
    high = independent.base
    check["max_optimizer_minus_high_precision_quad_price"] = float(np.max(np.abs(prices - optimizer_prices))) if optimizer_prices is not None else None
    if optimizer_prices is not None and check["max_optimizer_minus_high_precision_quad_price"] > 2e-6:
        raise ArithmeticError("Moving-basis optimizer failed independent high-precision-basis quadrature")
    check["density_mass"] = float(check["density_mass"])
    check["forward_ratio_quad"] = float(check["forward_ratio_quad"])
    if check["min_Q"] < 0:
        raise ArithmeticError("Independent high-precision-basis critical-point test found a negative density factor")
    moments = {"Y_mean": high.mean, "Y_variance": high.var, "reference_skewness": high.skew, "reference_excess_kurtosis": high.kurt, "attained_skewness": high.skew + k3 * high.h[3] / high.var ** 1.5, "attained_excess_kurtosis": high.kurt + (k3 * (high.cross - 4 * high.mean * high.h[3]) + k4 * high.h[4]) / high.var ** 2, "horizon_log_standard_deviation": sigma * math.sqrt(high.var)}
    return {"sigma": sigma, "c1": a, "c2": b, "kappa1": 0.0, "kappa2": 0.0, "kappa3": k3, "kappa4": k4, **metrics(prices, target), "moments": moments, "validation": check}, prices


def fit_one(name, loss):
    started = time.perf_counter()
    previous, strikes, target = data(name)
    engine = JointPricing(previous["F"], strikes)
    weights = target if loss == "relative" else np.ones_like(target)
    old_prices = base_prices(previous["params"][:3], previous["F"], strikes)
    normalization = float(np.linalg.norm((old_prices - target) / weights))
    lower, upper = np.log(LOWER), np.log(UPPER)

    def residual(x, divisor=normalization):
        prices = engine.calls(x)
        if prices is None:
            return np.full(len(target), 1e5)
        return (prices - target) / weights / divisor

    def objective(x):
        rr = residual(x)
        return float(rr @ rr)

    seed = 71900 + study()["index_sample"]["symbols"].index(name) * 10 + (0 if loss == "relative" else 1)
    base_de = differential_evolution(objective, list(zip(lower, upper)), seed=seed, popsize=12, maxiter=160, tol=1e-10, atol=1e-12, polish=False)
    base_initials = [np.log(point) for point in base_starts(previous)] + [base_de.x]
    base_runs = []
    base_candidates = [(float(base_de.fun), base_de.x, "differential evolution")]
    for initial in base_initials:
        result = least_squares(residual, np.clip(initial, lower + 1e-12, upper - 1e-12), bounds=(lower, upper), x_scale="jac", max_nfev=1200, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        base_runs.append(record_optimizer(result, initial))
        base_candidates.append((float(result.fun @ result.fun), result.x, "joint local base"))
    base_cost, base_x, _ = min(base_candidates, key=lambda item: item[0])
    expansion_normalization = math.sqrt(base_cost) * normalization

    def expansion_residual(x):
        return residual(x, expansion_normalization)

    def expansion_objective(x):
        rr = expansion_residual(x)
        return float(rr @ rr)

    expanded_lower = np.r_[lower, -ANGLE_LIMIT, 0.0]
    expanded_upper = np.r_[upper, ANGLE_LIMIT, 1 - MARGIN]
    expanded_bounds = list(zip(expanded_lower, expanded_upper))
    expanded_de = differential_evolution(expansion_objective, expanded_bounds, seed=seed + 200, popsize=12, maxiter=230, tol=1e-9, atol=1e-11, polish=False)
    initials = [expanded_de.x]
    for angle in np.linspace(-1.45, 1.45, 9):
        for radial in (0.35, 0.95):
            initials.append(np.r_[base_x, angle, radial])
    # Start from the previous conditional fits too, without changing their files.
    conditional_path = OUT / "round2_continuous_calibration.json"
    if conditional_path.exists():
        conditional = json.loads(conditional_path.read_text(encoding="utf-8"))
        for row in conditional["fits"]:
            if row["underlying"] == name and row["optimized_loss"] == loss:
                fit = row["expansion"]
                a, b = row["shape_c1_c2"]
                initials.append(np.r_[np.log([fit["sigma"], a, b]), fit["angle"], fit["radial"]])
    candidates = [(1.0, np.r_[base_x, 0.0, 0.0], "explicitly retained joint base"), (float(expanded_de.fun), expanded_de.x, "joint differential evolution")]
    local_runs = []
    for initial in initials:
        initial = np.clip(initial, expanded_lower + 1e-12, expanded_upper - 1e-12)
        result = least_squares(expansion_residual, initial, bounds=(expanded_lower, expanded_upper), x_scale="jac", max_nfev=900, ftol=2e-11, xtol=2e-11, gtol=2e-11)
        local_runs.append(record_optimizer(result, initial))
        candidates.append((float(result.fun @ result.fun), result.x, "joint local expansion"))
    _, expanded_x, chosen = min(candidates, key=lambda item: item[0])
    base_params = engine.decode(base_x)
    expanded_params = engine.decode(expanded_x)
    base_fit, p0 = certificate(base_params, previous["F"], strikes, target, engine.calls(base_x))
    expanded_fit, p4 = certificate(expanded_params, previous["F"], strikes, target, engine.calls(expanded_x))
    criterion = "relative_SSE" if loss == "relative" else "dollar_SSE"
    if expanded_fit[criterion] > base_fit[criterion] + max(1e-8, 1e-8 * base_fit[criterion]):
        raise ArithmeticError("Joint expansion lost its explicitly nested base under independent integration")
    return {"underlying": name, "optimized_loss": loss, "n": len(target), "forward": previous["F"], "quote_unit": "index points; no contract multiplier", "base": base_fit, "expansion": expanded_fit, "relative_SSE_reduction_pct": 100 * (base_fit["relative_SSE"] - expanded_fit["relative_SSE"]) / base_fit["relative_SSE"], "dollar_SSE_reduction_pct": 100 * (base_fit["dollar_SSE"] - expanded_fit["dollar_SSE"]) / base_fit["dollar_SSE"], "optimizer": {"seed_base_de": seed, "seed_expansion_de": seed + 200, "base_de_success": bool(base_de.success), "base_de_nfev": int(base_de.nfev), "base_local_runs": base_runs, "expansion_de_success": bool(expanded_de.success), "expansion_de_nfev": int(expanded_de.nfev), "expansion_local_runs": local_runs, "selected_candidate": chosen, "total_pricing_evaluations": engine.evaluations}, "prices": [{"strike": float(k), "mid": float(m), "base": float(x0), "expansion": float(x4)} for k, m, x0, x4 in zip(strikes, target, p0, p4)], "elapsed_seconds": time.perf_counter() - started}


def metadata():
    sample = study()["index_sample"]
    input_files = (input_name("selected_quotes"), input_name("index_summary"))
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "description": "Joint three-parameter base versus joint five-parameter expansion, under common original parameter bounds and targets.", "bounds": {"sigma": [0.015, 0.5], "c1": [0.35, 5.0], "c2": [0.35, 5.0], "additional_scale_constraint": "sigma<c2", "angle": [-ANGLE_LIMIT, ANGLE_LIMIT], "radial": [0.0, 1 - MARGIN]}, "horizon": sample["horizon"], "annual_rate": sample["annual_rate"], "base_method": "Exact incomplete-beta price, DE population 36 up to 160 generations, nine local starts (including DE) with up to 1200 evaluations.", "expansion_method": "Centered standardized polynomial construction and normalized feasible rays; DE population 60 up to 230 generations; 20 local starts with up to 900 evaluations. Explicit joint-base candidate retained.", "validation": "Original-coordinate 55-decimal polynomial construction, global critical-point test, independent infinite-tail adaptive call quadrature, density mass and exponential-moment checks. Both losses recomputed from the independent prices.", "interpretation": "Best feasible bounded in-sample fits found, not globally certified optima, complexity-adjusted performance or out-of-sample evidence. Fixed-shape comparisons remain distinct conditional moment-adjustment exercises.", "source_sha256": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in input_files}}


def save(report):
    # Populate the same moment fields for earlier checkpoints without refitting.
    for fit in report["fits"]:
        for model in ("base", "expansion"):
            current = fit[model]
            a, b = current["c1"], current["c2"]
            variance = float(polygamma(1, a) + polygamma(1, b))
            current["moments"]["reference_skewness"] = float((polygamma(2, a) - polygamma(2, b)) / variance ** 1.5)
            current["moments"]["reference_excess_kurtosis"] = float((polygamma(3, a) + polygamma(3, b)) / variance ** 2)
            current["kappa1"] = 0.0
            current["kappa2"] = 0.0
    report["metadata"]["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "round2_joint_calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ["underlying", "optimized_loss", "n", "base_sigma", "base_c1", "base_c2", "expansion_sigma", "expansion_c1", "expansion_c2", "kappa3", "kappa4", "base_relative_SSE", "expansion_relative_SSE", "base_RMSE", "expansion_RMSE", "relative_SSE_reduction_pct", "dollar_SSE_reduction_pct", "min_Q", "max_optimizer_quad_gap"]
    with (OUT / "round2_joint_calibration.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for fit in report["fits"]:
            base, expanded = fit["base"], fit["expansion"]
            writer.writerow({"underlying": fit["underlying"], "optimized_loss": fit["optimized_loss"], "n": fit["n"], **{f"base_{key}": base[key] for key in ("sigma", "c1", "c2")}, **{f"expansion_{key}": expanded[key] for key in ("sigma", "c1", "c2")}, "kappa3": expanded["kappa3"], "kappa4": expanded["kappa4"], "base_relative_SSE": base["relative_SSE"], "expansion_relative_SSE": expanded["relative_SSE"], "base_RMSE": base["quote_unit_RMSE"], "expansion_RMSE": expanded["quote_unit_RMSE"], "relative_SSE_reduction_pct": fit["relative_SSE_reduction_pct"], "dollar_SSE_reduction_pct": fit["dollar_SSE_reduction_pct"], "min_Q": expanded["validation"]["min_Q"], "max_optimizer_quad_gap": expanded["validation"]["max_optimizer_minus_high_precision_quad_price"]})


def show(fit):
    b, e = fit["base"], fit["expansion"]
    print(f"{fit['underlying']} {fit['optimized_loss']}: g {b['relative_SSE']:.9g}->{e['relative_SSE']:.9g} ({fit['relative_SSE_reduction_pct']:+.4f}%); RMSE {b['quote_unit_RMSE']:.8g}->{e['quote_unit_RMSE']:.8g}; dollar SSE gain {fit['dollar_SSE_reduction_pct']:+.4f}%; shapes {b['c1']:.6g},{b['c2']:.6g}->{e['c1']:.6g},{e['c2']:.6g}; minQ {e['validation']['min_Q']:.3g}; seconds {fit['elapsed_seconds']:.1f}", flush=True)


def verify(report):
    for fit in report["fits"]:
        _, strikes, target = data(fit["underlying"])
        for name in ("base", "expansion"):
            current = fit[name]
            params = tuple(current[key] for key in ("sigma", "c1", "c2", "kappa3", "kappa4"))
            if name == "base" and (params[3] != 0.0 or params[4] != 0.0):
                raise AssertionError("Base must be the zero-correction model")
            if current.get("kappa1", 0.0) != 0.0 or current.get("kappa2", 0.0) != 0.0:
                raise AssertionError("Low-order correction coefficients must remain zero")
            for value, lo, hi in zip(params[:3], LOWER, UPPER):
                if not lo - 1e-12 <= value <= hi + 1e-12:
                    raise AssertionError("Common original box violated")
            if not params[0] < params[2]:
                raise AssertionError("Exponential-moment strip violated")
            verified, prices = certificate(params, fit["forward"], strikes, target)
            for key in ("relative_SSE", "dollar_SSE", "quote_unit_RMSE"):
                if not math.isclose(verified[key], current[key], rel_tol=1e-9, abs_tol=1e-9):
                    raise AssertionError(f"Saved metric disagrees: {fit['underlying']} {name} {key}")
            if np.max(np.abs(prices - np.array([row[name] for row in fit["prices"]]))) > 1e-7:
                raise AssertionError("Saved price vector disagrees")
            # The independently constructed P3/P4 are orthogonal to degrees
            # zero, one and two. Check their numerical moment implications.
            exact_basis = FixedShapePricing(params[1], params[2], fit["forward"], strikes).base
            from revised_calibration import moments as original_moments
            raw = original_moments(params[1], params[2], n=8)
            correction_moments = []
            for degree in (0, 1, 2):
                change3 = float(exact_basis.p[3] @ raw[degree:degree + 4])
                change4 = float(exact_basis.p[4] @ raw[degree:degree + 5])
                change = params[3] * change3 + params[4] * change4
                correction_moments.append(change)
                if abs(change) > 1e-8 * max(1.0, abs(raw[degree])):
                    raise AssertionError("Correction changed a protected low-order moment")
        criterion = "relative_SSE" if fit["optimized_loss"] == "relative" else "dollar_SSE"
        if fit["expansion"][criterion] > fit["base"][criterion] + max(1e-8, 1e-8 * fit["base"][criterion]):
            raise AssertionError("Independently verified nested loss did not improve")
        show(fit)
    print(f"Independent joint-calibration verification passed for {len(report['fits'])} fits.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--underlyings", nargs="+", help="Symbols from the supplied study configuration")
    parser.add_argument("--losses", nargs="+", choices=("relative", "dollar"), default=["relative", "dollar"])
    args = parser.parse_args()
    sample = study()["index_sample"]
    symbols = sample["symbols"]
    args.underlyings = args.underlyings or sample["execution_order"]
    if any(name not in symbols for name in args.underlyings):
        parser.error("Every requested symbol must appear in the supplied study configuration.")
    path = OUT / "round2_joint_calibration.json"
    if args.verify_only:
        verify(json.loads(path.read_text(encoding="utf-8")))
        return
    if args.benchmark:
        previous, strikes, target = data(args.underlyings[0])
        engine = JointPricing(previous["F"], strikes)
        x = np.r_[np.log(previous["params"][:3]), -0.6, 0.7]
        started = time.perf_counter()
        for i in range(200):
            test = x.copy()
            test[1] += i * 1e-5
            engine.calls(test)
        elapsed = time.perf_counter() - started
        fit, prices = certificate(engine.decode(x), previous["F"], strikes, target, engine.calls(x))
        print(json.dumps({"milliseconds_per_moving_shape_price_vector": elapsed / 200 * 1000, "validation": fit["validation"]}, indent=2))
        return
    report = json.loads(path.read_text(encoding="utf-8")) if args.resume and path.exists() else {"metadata": metadata(), "fits": []}
    done = {(fit["underlying"], fit["optimized_loss"]) for fit in report["fits"]}
    jobs = [(name, loss) for name in args.underlyings for loss in args.losses if (name, loss) not in done]
    print(f"Starting {len(jobs)} fair joint calibrations using {args.workers} workers.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fit_one, *job): job for job in jobs}
        for future in as_completed(futures):
            fit = future.result()
            report["fits"].append(fit)
            report["fits"].sort(key=lambda row: (symbols.index(row["underlying"]), row["optimized_loss"]))
            save(report)
            show(fit)
    save(report)


if __name__ == "__main__":
    main()
