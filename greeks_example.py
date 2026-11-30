"""
Numerical illustration of European call prices, Greeks and implied-volatility
smiles under several EGB2 bases and fourth-order EGB2 expansions.

The parameterization follows the draft exactly: Y = (log S_T - mu)/sigma has
density f_EGBD(y; 0, 1, c1, c2), and the expansion is
    f_N(y) = [1 + sum_{n=1}^N kappa_n P_n(y)] f_EGBD(y; 0,1,c1,c2).
The martingale restriction determines mu from S0, r and sigma.

Greeks are computed by central finite differences of the closed-form call
price approximation.  Implied volatilities are obtained by inverting the
Black-Scholes formula with a bisection search.
"""

from pathlib import Path
import warnings
import numpy as np
from scipy import integrate, special, optimize
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['legend.fontsize'] = 8
rcParams['figure.dpi'] = 150


# ---------------------------------------------------------------------------
# EGB2 density and MGF in the draft's raw parameterization
# ---------------------------------------------------------------------------

def egb2_pdf_raw(y, c1, c2):
    """Raw EGB2 density f(y; 0, 1, c1, c2)."""
    y = np.asarray(y, dtype=float)
    scalar_input = (y.ndim == 0)
    y = np.atleast_1d(y)
    log_num = np.empty_like(y, dtype=float)
    pos = y >= 0
    neg = ~pos
    log_num[pos] = -c2 * y[pos] - (c1 + c2) * np.log1p(np.exp(-y[pos]))
    log_num[neg] = c1 * y[neg] - (c1 + c2) * np.log1p(np.exp(y[neg]))
    result = np.exp(log_num - np.log(special.beta(c1, c2)))
    return result.item() if scalar_input else result


def egb2_moments_raw(c1, c2, max_moment=8):
    """Raw moments of Y ~ f_EGBD(y; 0,1,c1,c2)."""
    moments = [1.0]
    for k in range(1, max_moment + 1):
        val, _ = integrate.quad(lambda y: y**k * egb2_pdf_raw(y, c1, c2),
                                -np.inf, np.inf, limit=200)
        moments.append(val)
    return np.array(moments)


def egb2_mgf_raw(phi, c1, c2):
    """MGF of Y ~ f_EGBD(y; 0,1,c1,c2)."""
    return special.gamma(c2 - phi) * special.gamma(c1 + phi) / \
           (special.gamma(c1) * special.gamma(c2))


def mgf_base_derivatives(phi, c1, c2, max_order):
    """
    Compute M^{(k)}(phi) for k=0,...,max_order, where M is the base EGB2 MGF.
    Uses the recurrence M^{(k)} = sum_{j=0}^{k-1} C(k-1,j) C^{(k-j)} M^{(j)}
    with C^{(m)}(phi) = psi^{(m-1)}(c1+phi) + (-1)^m psi^{(m-1)}(c2-phi).
    """
    derivatives = [egb2_mgf_raw(phi, c1, c2)]
    for k in range(1, max_order + 1):
        val = 0.0
        for j in range(k):
            m = k - j
            cumulant_deriv = special.polygamma(m - 1, c1 + phi) + \
                             (-1.0)**m * special.polygamma(m - 1, c2 - phi)
            val += special.comb(k - 1, j, exact=True) * cumulant_deriv * derivatives[j]
        derivatives.append(val)
    return derivatives


def mgf_expansion(phi, c1, c2, kappa, polys):
    """
    MGF of the truncated expansion density,
        M_hat(phi) = sum_n kappa_n E[exp(phi Y) P_n(Y)].
    """
    max_order = max(len(p) - 1 for p in polys)
    derivs = mgf_base_derivatives(phi, c1, c2, max_order)
    total = 0.0
    for n, p in enumerate(polys):
        if n >= len(kappa):
            break
        term = 0.0
        for k, coeff in enumerate(p):
            term += coeff * derivs[k]
        total += kappa[n] * term
    return total


# ---------------------------------------------------------------------------
# Orthogonal polynomials w.r.t. the raw EGB2 density
# ---------------------------------------------------------------------------

def monic_orthogonal_polynomials(moments, max_degree):
    from numpy.polynomial import polynomial as P
    polys = [np.array([1.0])]
    norms = [1.0]
    for n in range(1, max_degree + 1):
        coeffs_xn = np.zeros(n + 1)
        coeffs_xn[n] = 1.0
        p_n = coeffs_xn.copy()
        for i in range(n):
            ip = np.dot(polys[i], moments[n:n + len(polys[i])])
            p_i_padded = np.pad(polys[i], (0, n + 1 - len(polys[i])))
            p_n -= (ip / norms[i]) * p_i_padded
        norm = 0.0
        for i in range(n + 1):
            for j in range(n + 1):
                norm += p_n[i] * p_n[j] * moments[i + j]
        polys.append(p_n)
        norms.append(norm)
    return polys, norms


def polyval(p, x):
    from numpy.polynomial import polynomial as P
    return P.polyval(x, p)


# ---------------------------------------------------------------------------
# A_n functionals and call price
# ---------------------------------------------------------------------------

def A_n_integral(n, c1, c2, z0):
    """Monomial functional A_n(c1,c2;z0) by direct numerical integration.

    This is the integral against (log z)^n, not against the orthogonal
    polynomial P_n.  Call prices use poly_A instead.
    """
    integrand = lambda z: (np.log(z))**n * z**(c1 - 1) / (1 + z)**(c1 + c2)
    val, _ = integrate.quad(integrand, z0, np.inf, limit=200)
    return val / special.beta(c1, c2)


def monomial_A(max_n, c1, c2, z0):
    """A_0, ..., A_{max_n} in one quadrature."""
    max_n = int(max_n)

    def integrand(z):
        logz = np.log(z)
        powers = np.empty(max_n + 1, dtype=float)
        powers[0] = 1.0
        for k in range(1, max_n + 1):
            powers[k] = powers[k - 1] * logz
        return powers * z**(c1 - 1) / (1.0 + z)**(c1 + c2)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', integrate.IntegrationWarning)
        val, _ = integrate.quad_vec(integrand, z0, np.inf, limit=200, epsabs=1e-8)
    return np.asarray(val, dtype=float) / special.beta(c1, c2)


def poly_A(poly, monomials):
    """Integral functional of P(log z), with P given in the monomial basis."""
    degree = len(poly) - 1
    return float(np.dot(poly, monomials[:degree + 1]))


def call_price_egb2_expansion(S0, K, r, sigma, c1, c2, kappa, polys, N=4):
    """European call under the orthogonal expansion of the EGB2 density.

    The location mu is recomputed from the martingale restriction for the
    supplied spot and scale, using the same polynomials that enter the price.
    """
    M_hat_sigma = mgf_expansion(sigma, c1, c2, kappa, polys)
    mu = r + np.log(S0) - np.log(M_hat_sigma)
    y0 = (np.log(K) - mu) / sigma
    z0 = np.exp(y0)

    beta_ratio = special.beta(c1 + sigma, c2 - sigma) / special.beta(c1, c2)
    A_stock = monomial_A(N, c1 + sigma, c2 - sigma, z0)
    A_cash = monomial_A(N, c1, c2, z0)
    term1 = 0.0
    term2 = 0.0
    for n in range(N + 1):
        if n >= len(kappa):
            break
        term1 += kappa[n] * poly_A(polys[n], A_stock)
        term2 += kappa[n] * poly_A(polys[n], A_cash)

    price = np.exp(mu - r) * beta_ratio * term1 - K * np.exp(-r) * term2
    return price


# ---------------------------------------------------------------------------
# Greeks by finite differences
# ---------------------------------------------------------------------------

def greeks(S0, K, r, sigma, c1, c2, kappa, polys, N=4, h_spot=0.1, h_sig=1e-3):
    """Delta, Gamma and Vega by central finite differences."""
    price = lambda s: call_price_egb2_expansion(
        s, K, r, sigma, c1, c2, kappa, polys, N)
    p0 = price(S0)
    delta = (price(S0 + h_spot) - price(S0 - h_spot)) / (2 * h_spot)
    gamma = (price(S0 + h_spot) - 2 * p0 + price(S0 - h_spot)) / h_spot**2

    price_sig = lambda sig: call_price_egb2_expansion(
        S0, K, r, sig, c1, c2, kappa, polys, N)
    vega = (price_sig(sigma + h_sig) - price_sig(sigma - h_sig)) / (2 * h_sig)
    return p0, delta, gamma, vega


# ---------------------------------------------------------------------------
# Black-Scholes and implied volatility
# ---------------------------------------------------------------------------

def black_scholes_call(S, K, r, sigma_bs, T=1.0):
    """Black-Scholes call price with time-to-maturity T."""
    if sigma_bs <= 0:
        return max(S - K * np.exp(-r * T), 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma_bs**2) * T) / (sigma_bs * np.sqrt(T))
    d2 = d1 - sigma_bs * np.sqrt(T)
    return S * special.ndtr(d1) - K * np.exp(-r * T) * special.ndtr(d2)


def implied_volatility(S, K, r, price, T=1.0, tol=1e-10, max_iter=200):
    """Implied volatility by Brent's method; returns NaN if bracket fails."""
    objective = lambda v: black_scholes_call(S, K, r, v, T) - price
    # Try to bracket the root
    lo, hi = 1e-6, 5.0
    f_lo, f_hi = objective(lo), objective(hi)
    # Expand upper bound if necessary
    while f_lo * f_hi > 0 and hi < 20.0:
        hi *= 2.0
        f_hi = objective(hi)
    if f_lo * f_hi > 0:
        return np.nan
    try:
        return optimize.brentq(objective, lo, hi, xtol=tol, maxiter=max_iter)
    except ValueError:
        return np.nan


# ---------------------------------------------------------------------------
# Moment-matching construction of valid corrections
# ---------------------------------------------------------------------------

def moment_against_monomial(poly, moments, power):
    """Inner product of y^power with a polynomial, under raw moments."""
    return float(sum(coef * moments[power + k] for k, coef in enumerate(poly)))


def standardized_moments(moments):
    """Skewness and excess kurtosis from raw moments m0, m1, ..."""
    mu = moments[1]
    m2 = moments[2]
    m3 = moments[3]
    m4 = moments[4]
    var = m2 - mu**2
    mu3 = m3 - 3.0 * mu * m2 + 2.0 * mu**3
    mu4 = m4 - 4.0 * mu * m3 + 6.0 * mu**2 * m2 - 3.0 * mu**4
    sd = np.sqrt(var)
    return mu3 / sd**3, mu4 / sd**4 - 3.0


def expansion_raw_moments(base_moments, polys, kappa):
    """Raw moments of the N=4 expansion. Mean and variance stay at the base."""
    moments = np.array(base_moments, dtype=float).copy()
    if len(kappa) > 3 and len(polys) > 3:
        moments[3] = base_moments[3] + kappa[3] * moment_against_monomial(polys[3], base_moments, 3)
    if len(kappa) > 4 and len(polys) > 4:
        cross = moment_against_monomial(polys[3], base_moments, 4) if len(polys) > 3 else 0.0
        moments[4] = (
            base_moments[4]
            + kappa[3] * cross
            + kappa[4] * moment_against_monomial(polys[4], base_moments, 4)
        )
    return moments


def kappas_for_target_moments(base_moments, polys, norms, target_skew, target_exkurt):
    """Invert (skewness, excess kurtosis) with the asymmetric fourth-moment map."""
    mu = base_moments[1]
    m2 = base_moments[2]
    var = m2 - mu**2
    sd = np.sqrt(var)
    mu3 = target_skew * sd**3
    mu4 = (target_exkurt + 3.0) * sd**4
    m3 = mu3 + 3.0 * mu * m2 - 2.0 * mu**3
    m4 = mu4 + 4.0 * mu * m3 - 6.0 * mu**2 * m2 + 3.0 * mu**4
    cross = moment_against_monomial(polys[3], base_moments, 4)
    kappa3 = (m3 - base_moments[3]) / norms[3]
    kappa4 = (m4 - base_moments[4] - kappa3 * cross) / norms[4]
    return kappa3, kappa4


def correction_polynomial(kappa, polys):
    """Low-to-high coefficients of Q = sum kappa_n P_n."""
    degree = max(len(np.asarray(polys[n])) for n in range(len(kappa)))
    q = np.zeros(degree)
    for n, k in enumerate(kappa):
        if k == 0.0:
            continue
        p = np.asarray(polys[n], dtype=float) * float(k)
        q[:len(p)] += p
    return q


def globally_nonnegative(kappa, polys, tol=-1e-8):
    """True when Q(y) >= 0 for every real y.

    A negative leading coefficient sends Q to -infinity. Otherwise the
    global minimum is attained at a real critical point.
    """
    from numpy.polynomial import polynomial as P
    q = correction_polynomial(kappa, polys)
    while len(q) > 1 and abs(q[-1]) <= 1e-14:
        q = q[:-1]
    if (len(q) - 1) % 2 == 1 or q[-1] < tol:
        return False
    dq = P.polyder(q)
    if dq.size == 0 or np.all(np.abs(dq) <= 1e-16):
        return float(q[0]) >= tol
    roots = P.polyroots(dq)
    for r in np.atleast_1d(roots):
        if abs(r.imag) > 1e-7:
            continue
        if P.polyval(float(r.real), q) < tol:
            return False
    return True


def build_corrections(base_moments, polys, norms, target_specs, N=4,
                      y_grid=None, verbose=True):
    """
    Convert target (skewness, excess kurtosis) pairs into raw kappa vectors.

    Admissibility is Q(y) >= 0 for every real y. A negative kappa_4 is
    rejected, because the leading term then drives Q to -infinity. Any other
    violation is removed by scaling (kappa_3, kappa_4) toward the origin.
    """
    del y_grid  # retained so older callers keep working
    valid_cases = {}
    for name, target_skew, target_exkurt in target_specs:
        kappa = np.zeros(N + 1)
        kappa[0] = 1.0
        if name != 'base':
            kappa3, kappa4 = kappas_for_target_moments(
                base_moments, polys, norms, target_skew, target_exkurt)
            if N >= 3:
                kappa[3] = kappa3
            if N >= 4:
                kappa[4] = kappa4

        scale = 1.0
        kappa_try = kappa.copy()
        # kappa_4 < 0 cannot be repaired by a positive scale.
        if N >= 4 and kappa_try[4] < -1e-12:
            scale = 0.0
            kappa_try[3:] = 0.0
        else:
            while (not globally_nonnegative(kappa_try, polys)) and scale > 1e-4:
                scale *= 0.7
                kappa_try = kappa.copy()
                kappa_try[3:] *= scale
            if not globally_nonnegative(kappa_try, polys):
                scale = 0.0
                kappa_try = kappa.copy()
                kappa_try[3:] = 0.0
        if globally_nonnegative(kappa_try, polys):
            att_m = expansion_raw_moments(base_moments, polys, kappa_try)
            att_s, att_k = standardized_moments(att_m)
            valid_cases[name] = {
                'kappa': kappa_try,
                'scale': scale,
                'target_skew': target_skew,
                'target_exkurt': target_exkurt,
                'attained_skew': att_s,
                'attained_exkurt': att_k,
                'kappa4': float(kappa_try[4]) if N >= 4 else 0.0,
            }
            if verbose:
                print(f"{name}: target skew={target_skew:.2f}, "
                      f"target ex. kurt={target_exkurt:.2f}, "
                      f"scale={scale:.4f}, attained skew={att_s:.4f}, "
                      f"attained ex. kurt={att_k:.4f}, "
                      f"kappa4={kappa_try[4]:.6e}")
        else:
            if verbose:
                print(f"{name}: INVALID")
    return valid_cases


# ---------------------------------------------------------------------------
# Main example
# ---------------------------------------------------------------------------

def main():
    S0 = 100.0
    r = 0.05
    target_log_vol = 0.25  # target annualised log-return s.d.
    N = 4

    # Multiple base parameterizations: (label, c1, c2)
    base_specs = [
        ('Logistic', 1.0, 1.0),
        ('Hyperbolic secant', 0.5, 0.5),
        ('EGB2(2,2)', 2.0, 2.0),
        ('Skewed EGB2(1,2)', 1.0, 2.0),
    ]

    # Four correction scenarios specified by (skewness, excess kurtosis)
    target_specs = [
        ('base', 0.0, 0.0),
        ('moderate skew', -0.3, 0.5),
        ('fat tail', 0.0, 1.5),
        ('skew + fat tail', -0.2, 1.0),
    ]

    # Pre-compute polynomials and valid corrections for every base.
    # sigma is normalised so that the annualised log-return s.d.
    # sigma * sqrt(Var(Y)) is the same across bases.
    base_data = {}
    print("=" * 70)
    print("Building valid fourth-order corrections for each base")
    print("=" * 70)
    for label, c1, c2 in base_specs:
        moments = egb2_moments_raw(c1, c2, max_moment=2 * N)
        polys, norms = monic_orthogonal_polynomials(moments, N)
        cases = build_corrections(moments, polys, norms, target_specs, N=N)
        var_y = moments[2] - moments[1]**2
        sigma = target_log_vol / np.sqrt(var_y)
        base_data[(label, c1, c2)] = {
            'moments': moments,
            'polys': polys,
            'norms': norms,
            'cases': cases,
            'sigma': sigma,
        }
        base_skew, base_exkurt = standardized_moments(moments)
        print(f"\n{label} EGB2({c1},{c2}): base skew={base_skew:.3f}, "
              f"base ex. kurt={base_exkurt:.3f}, "
              f"sigma={sigma:.4f}, "
              f"valid cases={list(cases.keys())}")

    from plot_style import (
        BASE_COLOR, BASE_DASH, CASE_DRAW, NAVY, PANEL_TITLE, RUST,
        apply_style, bare, draw_line, outside_legend, polish,
    )
    apply_style()

    figure_dir = Path(__file__).resolve().parents[1] / 'figures'
    figure_dir.mkdir(exist_ok=True)

    # Strike grid
    strikes = np.linspace(80, 120, 41)
    sigmas = np.linspace(0.10, 0.35, 41)

    # -------------------------------------------------------------
    # Call prices: differences, not the common price level.
    # The level hides the comparison once every base has the same
    # annualised variance. Scale-zero corrections are the base and
    # are omitted from the right panel.
    # -------------------------------------------------------------
    def prices_for(label, c1, c2, case_name):
        data = base_data[(label, c1, c2)]
        kappa = data['cases'][case_name]['kappa']
        sigma = data['sigma']
        return np.array([
            call_price_egb2_expansion(
                S0, K, r, sigma, c1, c2, kappa, data['polys'], N)
            for K in strikes
        ])

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 4.15))
    logistic_base = prices_for('Logistic', 1.0, 1.0, 'base')
    for label, c1, c2 in base_specs:
        gap = prices_for(label, c1, c2, 'base') - logistic_base
        draw_line(axes[0], strikes, gap, BASE_COLOR[label], label,
                  ls=BASE_DASH[label])
    axes[0].axhline(0.0, color='#8a8a8a', lw=0.8, zorder=1)
    bare(axes[0], r'Strike $K$', 'Price minus logistic', 'Uncorrected bases')
    axes[0].legend(
        frameon=False, handlelength=2.4, fontsize=7.2, loc='upper center',
        bbox_to_anchor=(0.5, -0.24), ncol=2,
    )

    corr_dash = {
        'moderate skew': (0, (5, 1.5)),
        'fat tail': '-',
        'skew + fat tail': (0, (1.4, 1.15)),
    }
    for label, c1, c2 in base_specs:
        data = base_data[(label, c1, c2)]
        base_px = prices_for(label, c1, c2, 'base')
        for case_name, ls in corr_dash.items():
            if data['cases'][case_name]['scale'] <= 1e-12:
                continue
            gap = prices_for(label, c1, c2, case_name) - base_px
            draw_line(
                axes[1], strikes, gap, BASE_COLOR[label],
                f'{label}, {PANEL_TITLE[case_name].lower()}', ls=ls, lw=1.6,
            )
    axes[1].axhline(0.0, color='#8a8a8a', lw=0.8, zorder=1)
    bare(axes[1], r'Strike $K$', 'Price minus own base', 'Positive-scale corrections')
    axes[1].legend(
        frameon=False, handlelength=2.4, fontsize=6.5, loc='upper center',
        bbox_to_anchor=(0.5, -0.24), ncol=1,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.42)
    fig.savefig(figure_dir / 'greeks_prices_by_base.pdf')
    fig.savefig(figure_dir / 'greeks_prices_by_base.png', dpi=300)
    plt.close()
    print(f"\nSaved in {figure_dir}: greeks_prices_by_base.{{pdf,png}}")

    # -------------------------------------------------------------
    # Delta / Gamma / Vega for the logistic base
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    series = {name: {'price': [], 'delta': [], 'gamma': [], 'vega': []}
              for name, *_ in CASE_DRAW}
    for (label, c1, c2), data in base_data.items():
        if label != 'Logistic':
            continue
        polys = data['polys']
        sigma = data['sigma']
        for case_name in series:
            kappa = data['cases'][case_name]['kappa']
            for K in strikes:
                p, d, g, v = greeks(S0, K, r, sigma, c1, c2, kappa, polys, N)
                series[case_name]['price'].append(p)
                series[case_name]['delta'].append(d)
                series[case_name]['gamma'].append(g)
                series[case_name]['vega'].append(v)

    panels = (
        (axes[0, 0], 'price', 'Price minus base'),
        (axes[0, 1], 'delta', 'Delta minus base'),
        (axes[1, 0], 'gamma', 'Gamma minus base'),
        (axes[1, 1], 'vega', 'Vega minus base'),
    )
    for ax, key, ylab in panels:
        diff = np.asarray(series['fat tail'][key]) - np.asarray(series['base'][key])
        draw_line(ax, strikes, diff, RUST, 'Fat tail minus base')
        ax.axhline(0.0, color='#8a8a8a', lw=0.8, zorder=1)
        bare(ax, r'Strike $K$', ylab)

    fig.tight_layout()
    fig.savefig(figure_dir / 'greeks_example.pdf')
    fig.savefig(figure_dir / 'greeks_example.png', dpi=300)
    plt.close()
    print(f"Saved in {figure_dir}: greeks_example.{{pdf,png}}")

    # -------------------------------------------------------------
    # ATM Vega as a function of sigma
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (label, c1, c2), data in base_data.items():
        if label != 'Logistic':
            continue
        polys = data['polys']
        # Scale-zero corrections are the base. Drawing them on the
        # same curve reads as a missing series, so they are omitted.
        for case_name, color in (('base', NAVY), ('fat tail', RUST)):
            kappa = data['cases'][case_name]['kappa']
            vegas = []
            for sig in sigmas:
                _, _, _, v = greeks(S0, S0, r, sig, c1, c2, kappa, polys, N)
                vegas.append(v)
            draw_line(ax, sigmas, vegas, color,
                      'Base' if case_name == 'base' else 'Fat tail')
    polish(ax, r'Scale $\sigma$', 'At-the-money Vega', loc='upper left')
    fig.tight_layout()
    fig.savefig(figure_dir / 'vega_example.pdf')
    fig.savefig(figure_dir / 'vega_example.png', dpi=300)
    plt.close()
    print(f"Saved in {figure_dir}: vega_example.{{pdf,png}}")

    # -------------------------------------------------------------
    # Implied-volatility smiles
    # -------------------------------------------------------------
    iv = {}
    for (label, c1, c2), data in base_data.items():
        sigma = data['sigma']
        for case_name, _, _ in target_specs:
            if case_name not in data['cases']:
                continue
            kappa = data['cases'][case_name]['kappa']
            ivs = []
            for K in strikes:
                price = call_price_egb2_expansion(
                    S0, K, r, sigma, c1, c2, kappa, data['polys'], N)
                ivs.append(implied_volatility(S0, K, r, price))
            iv[(label, case_name)] = np.asarray(ivs)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))
    axes = axes.ravel()
    for label, c1, c2 in base_specs:
        draw_line(axes[0], strikes, iv[(label, 'base')], BASE_COLOR[label],
                  label, ls=BASE_DASH[label])
    bare(axes[0], r'Strike $K$', 'Implied volatility', 'Uncorrected bases')

    print("\nIV minus own base at K=80, 100, 120")
    for ax, (case_name, _, _) in zip(axes[1:], target_specs[1:]):
        for label, c1, c2 in base_specs:
            data = base_data[(label, c1, c2)]
            if data['cases'][case_name]['scale'] <= 1e-12:
                continue
            gap = iv[(label, case_name)] - iv[(label, 'base')]
            draw_line(ax, strikes, gap, BASE_COLOR[label], label,
                      ls=BASE_DASH[label])
            print(f"  {label:22} {case_name:16} "
                  f"{gap[0]:+.5f} {gap[20]:+.5f} {gap[-1]:+.5f}")
        ax.axhline(0.0, color='#8a8a8a', lw=0.8, zorder=1)
        bare(ax, r'Strike $K$', 'IV minus own base', PANEL_TITLE[case_name])

    outside_legend(fig, axes[0])
    fig.savefig(figure_dir / 'greeks_iv_smiles.pdf')
    fig.savefig(figure_dir / 'greeks_iv_smiles.png', dpi=300)
    plt.close()
    print(f"Saved in {figure_dir}: greeks_iv_smiles.{{pdf,png}}")

    # -------------------------------------------------------------
    # Table: prices, Greeks and IV at selected strikes
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Prices, Greeks and implied volatilities at selected strikes")
    print("=" * 70)
    selected = [90, 100, 110]
    for (label, c1, c2), data in base_data.items():
        polys = data['polys']
        sigma = data['sigma']
        print(f"\n{label} (c1={c1}, c2={c2})")
        for case_name, case in data['cases'].items():
            kappa = case['kappa']
            print(f"\n  Correction: {case_name}")
            print(f"  scale={case['scale']:.4f}, "
                  f"attained skew={case['attained_skew']:.4f}, "
                  f"attained ex.kurt={case['attained_exkurt']:.4f}")
            print(f"  {'K':>6} {'Price':>10} {'Delta':>10} "
                  f"{'Gamma':>12} {'Vega':>12} {'IV':>10}")
            for K in selected:
                p, d, g, v = greeks(S0, K, r, sigma, c1, c2, kappa, polys, N)
                iv = implied_volatility(S0, K, r, p)
                print(f"  {K:6.1f} {p:10.4f} {d:10.4f} "
                      f"{g:12.6f} {v:12.4f} {iv:10.4f}")


if __name__ == '__main__':
    main()
