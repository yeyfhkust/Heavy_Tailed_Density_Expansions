"""
The valid-region figure is the envelope of the mean-variance slice.
Running this file calls envelope_valid_region.main.
"""

import numpy as np
from numpy.polynomial import polynomial as P
from scipy import integrate, special, stats
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.size'] = 11
rcParams['axes.labelsize'] = 12
rcParams['legend.fontsize'] = 10
rcParams['figure.dpi'] = 150


def gaussian_pdf(x):
    return stats.norm.pdf(x)


def logistic_pdf(x):
    """Standardized logistic: mean 0, variance 1."""
    return stats.logistic.pdf(x, loc=0.0, scale=np.sqrt(3.0) / np.pi)


def hypsec_pdf(x):
    """Standardized hyperbolic secant: mean 0, variance 1."""
    return 0.5 / np.cosh(0.5 * np.pi * x)


def egb2_pdf(x, c1, c2):
    """Standardized EGB2(c1, c2) density with mean 0 and variance 1.

    The raw variable is Y = mu + sd * X, so f_X(x) = f_Y(mu + sd x) * sd.
    The mean is a difference of digamma values, not trigamma values.
    """
    mu_raw = special.polygamma(0, c1) - special.polygamma(0, c2)
    var_raw = special.polygamma(1, c1) + special.polygamma(1, c2)
    sd_raw = np.sqrt(var_raw)
    y = mu_raw + sd_raw * np.asarray(x, dtype=float)

    log_num = np.empty_like(y, dtype=float)
    pos = y >= 0
    log_num[pos] = -c2 * y[pos] - (c1 + c2) * np.log1p(np.exp(-y[pos]))
    log_num[~pos] = c1 * y[~pos] - (c1 + c2) * np.log1p(np.exp(y[~pos]))
    log_pdf = log_num - np.log(special.beta(c1, c2)) + np.log(sd_raw)
    return np.exp(log_pdf)


def raw_moments(pdf, max_moment, a=-np.inf, b=np.inf, limit=200):
    moments = [1.0]
    for k in range(1, max_moment + 1):
        val, _ = integrate.quad(lambda x: x**k * pdf(x), a, b, limit=limit)
        moments.append(val)
    return np.array(moments)


def monic_orthogonal_polynomials(moments, max_degree):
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
    return P.polyval(x, p)


def standardized_moments_from_raw(moments):
    mu = moments[1]
    var = moments[2] - mu**2
    sigma = np.sqrt(var)
    std = np.zeros(len(moments))
    for r in range(len(moments)):
        for j in range(r + 1):
            std[r] += special.comb(r, j) * ((-mu)**(r - j)) * moments[j]
        std[r] /= sigma**r
    return std


def valid_region_cloud_symmetric(p3, p4, norm3, norm4, base_excess,
                                  kappa3_max, kappa4_max, n_grid=600):
    """Vectorized sampling of valid standardized (s,k) points."""
    kappa3 = np.linspace(-kappa3_max, kappa3_max, n_grid)
    kappa4 = np.linspace(0.0, kappa4_max, n_grid)
    y_test = np.linspace(-12, 12, 1500)
    p3v = polyval(p3, y_test)
    p4v = polyval(p4, y_test)
    # correction[i,j,t] = 1 + kappa3[i]*p3v[t] + kappa4[j]*p4v[t]
    correction = 1.0 + kappa3[:, None, None] * p3v[None, None, :] + \
                 kappa4[None, :, None] * p4v[None, None, :]
    min_corr = correction.min(axis=2)
    valid = min_corr >= -1e-8
    K3, K4 = np.meshgrid(kappa3, kappa4, indexing='ij')
    s = K3[valid] * norm3
    k = base_excess + K4[valid] * norm4
    return s, k


def valid_region_cloud_egb2(p3, p4, norms, std_moments,
                            kappa3_max, kappa4_max, n_grid=500):
    """Vectorized sampling for possibly asymmetric EGB2 base."""
    kappa3 = np.linspace(-kappa3_max, kappa3_max, n_grid)
    kappa4 = np.linspace(0.0, kappa4_max, n_grid)
    y_test = np.linspace(-12, 12, 1200)
    p3v = polyval(p3, y_test)
    p4v = polyval(p4, y_test)
    correction = 1.0 + kappa3[:, None, None] * p3v[None, None, :] + \
                 kappa4[None, :, None] * p4v[None, None, :]
    min_corr = correction.min(axis=2)
    valid = min_corr >= -1e-8
    K3, K4 = np.meshgrid(kappa3, kappa4, indexing='ij')

    m1n = std_moments[1]
    m2n = std_moments[2]
    # <x^4, P_3> is zero only when the base is symmetric.
    cross = float(sum(p3[k] * std_moments[4 + k] for k in range(len(p3))))
    m3n = std_moments[3] + K3[valid] * norms[3]
    m4n = std_moments[4] + K3[valid] * cross + K4[valid] * norms[4]
    s = (m3n - 3 * m1n * m2n + 2 * m1n**3) / (m2n - m1n**2)**1.5
    k = (m4n - 4 * m1n * m3n + 6 * m1n**2 * m2n - 3 * m1n**4) / \
        (m2n - m1n**2)**2 - 3.0
    return s, k


def plot_cloud(ax, s, k, base_s, base_k, color, label):
    """Fill the positivity grid.

    The rectangular lattice in (kappa3, kappa4) aliases to vertical
    lines. A sub-step jitter, used only for drawing, lets neighbouring
    columns blend. The bar chart uses the unjittered arrays.
    """
    from matplotlib.colors import ListedColormap

    s = np.asarray(s, dtype=float)
    k = np.asarray(k, dtype=float)
    rng = np.random.default_rng(0)
    s = s + rng.uniform(-0.015, 0.015, s.size)
    k = k + rng.uniform(-0.05, 0.05, k.size)
    ax.hexbin(
        s, k, gridsize=28, cmap=ListedColormap([color]),
        mincnt=1, linewidths=0, alpha=0.72, edgecolors="none",
        rasterized=True,
    )
    ax.scatter([base_s], [base_k], color=color, s=28, zorder=5,
               edgecolors="black", linewidths=0.6, label=label)


def compute_case(pdf, name, symmetric=True, c1=None, c2=None,
                 kappa3_max=0.6, kappa4_max=0.25):
    print(name)
    if symmetric:
        moments = raw_moments(pdf, 8)
        base_s, base_k = 0.0, moments[4] - 3.0
        polys, norms = monic_orthogonal_polynomials(moments, 4)
        s, k = valid_region_cloud_symmetric(polys[3], polys[4], norms[3], norms[4],
                                            base_k, kappa3_max, kappa4_max)
    else:
        moments = raw_moments(pdf, 8)
        std_moments = standardized_moments_from_raw(moments)
        base_s, base_k = std_moments[3], std_moments[4] - 3.0
        polys, norms = monic_orthogonal_polynomials(std_moments, 4)
        s, k = valid_region_cloud_egb2(polys[3], polys[4], norms, std_moments,
                                       kappa3_max, kappa4_max)
    return s, k, base_s, base_k


def add_panel_label(ax, label):
    ax.set_title(f"{label}  {ax.get_title()}", loc="left", fontsize=11, pad=6)


def main():
    from plot_style import apply_style, bare
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.8))

    # Symmetric bases (top-left)
    cases_sym = [
        ('Gaussian', gaussian_pdf, 'C0', True, 0.6, 0.25),
        ('Logistic', logistic_pdf, 'C1', True, 0.6, 0.25),
        ('Hyperbolic secant', hypsec_pdf, 'C2', True, 0.5, 0.20),
        ('EGB2(2,2)', lambda x: egb2_pdf(x, 2.0, 2.0), 'C3', True, 0.5, 0.18),
    ]
    sym_results = []
    for name, pdf, color, sym, k3m, k4m in cases_sym:
        s, k, base_s, base_k = compute_case(pdf, name, symmetric=sym,
                                            kappa3_max=k3m, kappa4_max=k4m)
        plot_cloud(axes[0, 0], s, k, base_s, base_k, color, name)
        sym_results.append((name, s, k, base_s, base_k))

    bare(axes[0, 0], 'Skewness', 'Excess kurtosis', '(a) Symmetric bases')
    axes[0, 0].axhline(0, color='black', lw=0.5)
    axes[0, 0].axvline(0, color='black', lw=0.5)
    axes[0, 0].set_xlim(-1.5, 1.5)
    axes[0, 0].set_ylim(-1, 18)
    axes[0, 0].legend(loc='upper right', frameon=False, fontsize=7)

    # Skewed EGB2 bases (top-right)
    cases_skew = [
        ('EGB2(1,2)', 1.0, 2.0, 'C4', 0.6, 0.20),
        ('EGB2(2,1)', 2.0, 1.0, 'C5', 0.6, 0.20),
        ('EGB2(1,3)', 1.0, 3.0, 'C6', 0.7, 0.18),
        ('EGB2(3,1)', 3.0, 1.0, 'C7', 0.7, 0.18),
    ]
    skew_results = []
    for name, c1, c2, color, k3m, k4m in cases_skew:
        s, k, base_s, base_k = compute_case(
            lambda x: egb2_pdf(x, c1, c2), name, symmetric=False,
            c1=c1, c2=c2, kappa3_max=k3m, kappa4_max=k4m)
        plot_cloud(axes[0, 1], s, k, base_s, base_k, color, name)
        skew_results.append((name, s, k, base_s, base_k))

    bare(axes[0, 1], 'Skewness', 'Excess kurtosis', '(b) Skewed EGB2 bases')
    axes[0, 1].axhline(0, color='black', lw=0.5)
    axes[0, 1].axvline(0, color='black', lw=0.5)
    axes[0, 1].set_xlim(-3.3, 3.3)
    axes[0, 1].set_ylim(-1, 18)
    axes[0, 1].legend(loc='upper center', frameon=False, fontsize=7)

    # Bottom-left: zoomed symmetric bases near the origin
    sym_colors = {name: color for name, _, color, _, _, _ in cases_sym}
    for name, s, k, base_s, base_k in sym_results:
        plot_cloud(axes[1, 0], s, k, base_s, base_k, sym_colors[name], name)

    bare(axes[1, 0], 'Skewness', 'Excess kurtosis',
         '(c) Symmetric bases, zoom')
    axes[1, 0].axhline(0, color='black', lw=0.5)
    axes[1, 0].axvline(0, color='black', lw=0.5)
    axes[1, 0].set_xlim(-1.0, 1.0)
    axes[1, 0].set_ylim(-0.5, 5.0)
    axes[1, 0].legend(loc='upper right', frameon=False, fontsize=7)

    # Bottom-right: maximum excess kurtosis across all bases
    all_results = sym_results + skew_results
    names = [r[0] for r in all_results]
    max_kurt = [np.max(r[2]) for r in all_results]
    base_kurt = [r[4] for r in all_results]
    skew_colors = {name: color for name, _, _, color, _, _ in cases_skew}
    colors = [sym_colors[name] if name in sym_colors else skew_colors[name]
              for name in names]

    y_pos = np.arange(len(names))
    axes[1, 1].barh(y_pos, max_kurt, color=colors, edgecolor='black',
                    linewidth=0.5)
    axes[1, 1].scatter(base_kurt, y_pos, color='black', marker='D', s=35,
                       zorder=5, label='Base excess kurtosis')
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(names)
    bare(axes[1, 1], 'Excess kurtosis', '', '(d) Maximum excess kurtosis')
    axes[1, 1].legend(loc='lower right', frameon=False, fontsize=7)
    axes[1, 1].set_xlim(0, max(max_kurt) * 1.15)

    plt.tight_layout()
    plt.savefig('valid_region_plot.pdf')
    plt.savefig('valid_region_plot.png', dpi=300)
    plt.close()

    # Summary of boundary extremes
    print("\n=== Boundary extremes ===")
    for name, s_arr, k_arr, base_s, base_k in all_results:
        print(f"{name}: base=({base_s:.3f},{base_k:.3f}), "
              f"max k={np.max(k_arr):.3f}, max |s|={np.max(np.abs(s_arr)):.3f}")

    print("\nPlots saved to valid_region_plot.pdf and valid_region_plot.png")


if __name__ == '__main__':
    from envelope_valid_region import main as envelope_main
    envelope_main()
