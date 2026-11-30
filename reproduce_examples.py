"""Run deterministic pricing, moment, and integration examples."""

from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import betainc, betaln, digamma

sys.path.insert(0, str(Path(__file__).resolve().parent / "code" / "python"))
from greeks_example import (  # noqa: E402
    build_corrections,
    egb2_moments_raw,
    greeks,
    implied_volatility,
    moment_against_monomial,
    monic_orthogonal_polynomials,
)


def check_incomplete_beta_recurrence():
    """Check the recurrence using a central difference and quadrature."""
    c1, c2, z0 = 1.5, 2.5, 1.2
    step = 1e-6

    def a0(left_shape, right_shape):
        return betainc(right_shape, left_shape, 1 / (1 + z0))

    difference = (
        a0(c1 + step, c2) - a0(c1 - step, c2)
        - a0(c1, c2 + step) + a0(c1, c2 - step)
    ) / (2 * step)
    a1, _ = quad(
        lambda y: y * np.exp(c1 * y - (c1 + c2) * np.logaddexp(0, y) - betaln(c1, c2)),
        np.log(z0), 60,
    )
    beta_value = a0(c1, c2)
    discrepancy = difference - a1
    residual = discrepancy + (digamma(c1) - digamma(c2)) * beta_value
    if abs(residual) > 1e-9:
        raise AssertionError(f"Unexpected incomplete-beta recurrence residual {residual:.3g}")
    print("Incomplete-beta recurrence")
    print(f"A0 = {beta_value:.9f}, A1 = {a1:.9f}")
    print(f"Uncorrected discrepancy = {discrepancy:.9f}, corrected residual = {residual:.3g}")


def print_moments_and_polynomials():
    """Print the attained moments and the low-order polynomial coefficients."""
    targets = (
        ("base", 0.0, 0.0),
        ("moderate skew", -0.30, 0.50),
        ("fat tail", 0.0, 1.50),
        ("skew + fat tail", -0.20, 1.00),
    )
    bases = ((1.0, 1.0), (0.5, 0.5), (2.0, 2.0), (1.0, 2.0))
    references = {}
    for c1, c2 in bases:
        moments = egb2_moments_raw(c1, c2)
        polys, norms = monic_orthogonal_polynomials(moments, 4)
        corrections = build_corrections(moments, polys, norms, targets, verbose=False)
        references[c1, c2] = (moments, polys, corrections)
        print(f"\nAttained moments and polynomials | EGB2({c1:g}, {c2:g})")
        for name, case in corrections.items():
            print(f"{name:16s} {case['scale']:7.3f}  {case['attained_skew']:8.3f}  {case['attained_exkurt']:8.3f}")
        print("Polynomial coefficients, constant term first")
        for order, (poly, norm) in enumerate(zip(polys, norms)):
            print(f"P{order} coefficients {np.around(poly, decimals=6)}, squared norm {norm:.8f}")
        if (c1, c2) == (1.0, 2.0):
            cross_term = moment_against_monomial(polys[3], moments, 4)
            if round(cross_term, 1) != -2262.7:
                raise AssertionError(f"Unexpected fourth-moment cross term {cross_term:.8f}")
            print(f"Skewed-base cross moment | <y^4, P3> = {cross_term:.8f}, squared norms {norms[3]:.8f}, {norms[4]:.8f}")

    return references[1.0, 1.0]


def print_logistic_greeks(reference):
    """Compute the prices and sensitivities at the selected illustrative strikes."""
    moments, polys, corrections = reference
    spot, rate = 100.0, 0.05
    sigma = 0.25 / np.sqrt(moments[2] - moments[1] ** 2)
    print("\nLogistic base and fat-tail correction")
    print(f"{'Case':9s} {'Strike':>6s} {'Price':>9s} {'Delta':>9s} {'Gamma':>10s} {'Vega':>10s} {'IV':>8s}")
    for name in ("base", "fat tail"):
        for strike in (90, 100, 110):
            price, delta, gamma, vega = greeks(
                spot, strike, rate, sigma, 1.0, 1.0, corrections[name]["kappa"], polys,
            )
            iv = implied_volatility(spot, strike, rate, price)
            print(f"{name:9s} {strike:6d} {price:9.4f} {delta:9.4f} {gamma:10.6f} {vega:10.4f} {iv:8.4f}")


def main():
    check_incomplete_beta_recurrence()
    reference = print_moments_and_polynomials()
    print_logistic_greeks(reference)


if __name__ == "__main__":
    main()
