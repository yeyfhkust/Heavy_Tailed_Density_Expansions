"""
Change in prices and Greeks when the expansion order reaches the first
nonzero coefficient.

The logistic fat-tail correction has kappa_n = 0 for every n other than 4.
Orders below 4 are the base call. Orders 4 through 8 are the same fourth-order
call. The figure plots that change from the order-0 truncation on a linear
scale. It does not plot a logarithm of the error against N = 8: that reference
is identically zero at the right edge, and the quadrature noise between N = 4
and N = 8 is not another coefficient.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

from greeks_example import (
    egb2_moments_raw, monic_orthogonal_polynomials,
    polyval, kappas_for_target_moments,
)

rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['legend.fontsize'] = 8
rcParams['figure.dpi'] = 150


def truncate_kappa(kappa, N):
    """Coefficients through order N. The location and the call both see this."""
    out = np.zeros_like(kappa)
    out[:N + 1] = kappa[:N + 1]
    return out


def greeks_order(S0, K, r, sigma, c1, c2, kappa, polys, N, degree,
                 h_spot=0.1, h_sig=1e-3):
    """Delta, Gamma and Vega for a truncation of order N.

    Monomial integrals are taken once up to ``degree``, the degree of the
    stored polynomials. Raising the quadrature limit with N would move the
    shared integrals by the tolerance of the adaptive rule. Those shifts are
    not coefficients.
    """
    from greeks_example import call_price_egb2_expansion
    kappa_N = truncate_kappa(kappa, N)
    price = lambda s: call_price_egb2_expansion(
        s, K, r, sigma, c1, c2, kappa_N, polys, degree)
    p0 = price(S0)
    delta = (price(S0 + h_spot) - price(S0 - h_spot)) / (2 * h_spot)
    gamma = (price(S0 + h_spot) - 2 * p0 + price(S0 - h_spot)) / h_spot**2

    price_sig = lambda sig: call_price_egb2_expansion(
        S0, K, r, sig, c1, c2, kappa_N, polys, degree)
    vega = (price_sig(sigma + h_sig) - price_sig(sigma - h_sig)) / (2 * h_sig)
    return p0, delta, gamma, vega


def build_correction(moments, polys, norms, target_skew, target_exkurt, N,
                     y_grid=None):
    """Construct a single valid correction for the given target moments."""
    if y_grid is None:
        y_grid = np.linspace(-10, 10, 2000)
    kappa = np.zeros(N + 1)
    kappa[0] = 1.0
    kappa3, kappa4 = kappas_for_target_moments(
        moments, polys, norms, target_skew, target_exkurt)
    if N >= 3:
        kappa[3] = kappa3
    if N >= 4:
        kappa[4] = kappa4

    corr = sum(kappa[n] * polyval(polys[n], y_grid) for n in range(N + 1))
    min_corr = np.min(corr)
    scale = 1.0
    kappa_try = kappa.copy()
    while min_corr < -1e-6 and scale > 1e-4:
        scale *= 0.7
        kappa_try = kappa.copy()
        kappa_try[3:] *= scale
        corr = sum(kappa_try[n] * polyval(polys[n], y_grid)
                   for n in range(N + 1))
        min_corr = np.min(corr)
    return kappa_try if min_corr >= -1e-6 else kappa


def main():
    S0 = 100.0
    r = 0.05
    target_log_vol = 0.25
    c1, c2 = 1.0, 1.0  # logistic base
    N_max = 8
    orders = list(range(N_max + 1))

    # Fat-tail correction
    target_skew, target_exkurt = 0.0, 1.5

    # Build polynomials up to N_max
    moments = egb2_moments_raw(c1, c2, max_moment=2 * N_max)
    polys, norms = monic_orthogonal_polynomials(moments, N_max)
    var_y = moments[2] - moments[1]**2
    sigma = target_log_vol / np.sqrt(var_y)

    kappa = build_correction(moments, polys, norms, target_skew,
                             target_exkurt, N_max)

    print("=" * 70)
    print("Change from the order-0 truncation (logistic base, fat-tail)")
    print("=" * 70)
    print(f"Base EGB2({c1},{c2}), sigma={sigma:.4f}, target ex. kurt={target_exkurt}")
    print(f"kappa = {kappa}")

    strikes = np.linspace(80, 120, 41)
    keys = ('price', 'delta', 'gamma', 'vega')

    def grid(N):
        rows = []
        for K in strikes:
            rows.append(greeks_order(
                S0, K, r, sigma, c1, c2, kappa, polys, N, N_max))
        return np.asarray(rows, dtype=float)

    base = grid(0)
    corrected = grid(4)
    # Spot-check the two regimes. With kappa_n = 0 for n != 4 and a fixed
    # quadrature degree, these orders are the same call.
    for N, reference, name in (
            (1, base, 'base'), (3, base, 'base'),
            (5, corrected, 'fourth order'), (8, corrected, 'fourth order')):
        sample = greeks_order(
            S0, 100.0, r, sigma, c1, c2, kappa, polys, N, N_max)
        at_100 = int(np.argmin(np.abs(strikes - 100.0)))
        gap = np.max(np.abs(sample - reference[at_100]))
        print(f"K=100, N={N} versus {name}: max abs gap {gap:.3e}")

    change = np.max(np.abs(corrected - base), axis=0)
    print("max |change| price, delta, gamma, vega:", change)

    # Strike on the horizontal axis. The left column is the level of
    # every order below 4. The right column is the change at order 4
    # and above. Orders are not an axis, so identical orders are not
    # drawn as a line through zero.
    dprice = corrected[:, 0] - base[:, 0]
    dvega = corrected[:, 3] - base[:, 3]
    print('price level', base[:, 0].min(), base[:, 0].max())
    print('price change', dprice.min(), dprice.max())
    print('vega level', base[:, 3].min(), base[:, 3].max())
    print('vega change', dvega.min(), dvega.max())

    from plot_style import NAVY, RUST, apply_style, bare
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.15))
    panels = (
        (axes[0, 0], base[:, 0], NAVY, r'Price, $N<4$', 'Call price', False),
        (axes[0, 1], dprice, RUST, r'Price, $N\geq 4$ minus $N<4$',
         'Change in call price', True),
        (axes[1, 0], base[:, 3], NAVY, r'Vega, $N<4$', 'Vega', False),
        (axes[1, 1], dvega, RUST, r'Vega, $N\geq 4$ minus $N<4$',
         'Change in Vega', True),
    )
    for ax, y, color, title, ylab, is_diff in panels:
        ax.plot(strikes, y, color=color, lw=1.7)
        bare(ax, r'Strike $K$', ylab, title)
        if is_diff:
            ax.axhline(0.0, color='#b0b0b0', lw=0.7, zorder=0)
            lo, hi = float(np.min(y)), float(np.max(y))
            span = max(hi - lo, 1e-6)
            ax.set_ylim(lo - 0.12 * span, max(hi, 0.0) + 0.28 * span)
        else:
            ax.set_ylim(0.0, float(np.max(y)) * 1.06)
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / 'figures' / 'convergence_example.pdf'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close()
    print('Saved:', out)


if __name__ == '__main__':
    main()
