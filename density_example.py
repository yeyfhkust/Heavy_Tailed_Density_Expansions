"""
Density verification for EGB2-base polynomial expansions.

For several base distributions and fourth-order corrections this script:
  * plots the corrected density f_N(y) = [1 + sum_n kappa_n P_n(y)] f_0(y);
  * checks that each corrected density integrates to one;
  * checks the first four raw moments against the theoretical values
    implied by the orthogonal-polynomial construction.

The moment-matching construction fixes the mean and variance of the base
(E[Y]=0, Var(Y)=Var_0(Y)) and perturbs only the third and fourth raw
moments.  Hence the first two raw moments of f_N should equal those of the
base, while the third and fourth should match the targets.
"""

from pathlib import Path
import warnings
import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt
from matplotlib import rcParams

from greeks_example import (
    egb2_pdf_raw, egb2_moments_raw, monic_orthogonal_polynomials,
    polyval, build_corrections
)

rcParams['font.size'] = 10
rcParams['axes.labelsize'] = 11
rcParams['legend.fontsize'] = 8
rcParams['figure.dpi'] = 150


def corrected_density(y, c1, c2, kappa, polys):
    """Expansion density f_N(y)."""
    base = egb2_pdf_raw(y, c1, c2)
    corr = sum(kappa[n] * polyval(polys[n], y) for n in range(len(kappa)))
    return base * corr


def verify_density(c1, c2, kappa, polys, label, case_name, verbose=True):
    """Check normalisation and first four raw moments."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', integrate.IntegrationWarning)
        total, _ = integrate.quad(
            lambda y: corrected_density(y, c1, c2, kappa, polys),
            -np.inf, np.inf, limit=200)

    raw_moms = []
    for k in range(1, 5):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', integrate.IntegrationWarning)
            mk, _ = integrate.quad(
                lambda y: y**k * corrected_density(y, c1, c2, kappa, polys),
                -np.inf, np.inf, limit=200)
        raw_moms.append(mk)

    base_moms = egb2_moments_raw(c1, c2, max_moment=8)
    var_y = base_moms[2] - base_moms[1]**2
    sigma_raw = np.sqrt(var_y)

    # Theoretical raw moments. The fourth moment receives kappa_3 through
    # <y^4, P_3>, which vanishes only for a symmetric base.
    target_m3 = base_moms[3] + kappa[3] * np.dot(polys[3], base_moms[3:7])
    cross = np.dot(polys[3], base_moms[4:8])
    target_m4 = (base_moms[4]
                 + kappa[3] * cross
                 + kappa[4] * np.dot(polys[4], base_moms[4:9]))

    if verbose:
        print(f"\n{label} -- {case_name}")
        print(f"  integral = {total:.8e}")
        print(f"  E[Y]     = {raw_moms[0]: .6e}  (base={base_moms[1]: .6e})")
        print(f"  E[Y^2]   = {raw_moms[1]: .6f}  (base={base_moms[2]: .6f})")
        print(f"  E[Y^3]   = {raw_moms[2]: .6f}  (target={target_m3: .6f})")
        print(f"  E[Y^4]   = {raw_moms[3]: .6f}  (target={target_m4: .6f})")
        skew = raw_moms[2] / raw_moms[1]**1.5
        exkurt = raw_moms[3] / raw_moms[1]**2 - 3.0
        print(f"  skewness = {skew:.4f}, excess kurtosis = {exkurt:.4f}")

    return {
        'integral': total,
        'moments': raw_moms,
        'target_m3': target_m3,
        'target_m4': target_m4,
    }


def main():
    N = 4
    target_specs = [
        ('base', 0.0, 0.0),
        ('moderate skew', -0.3, 0.5),
        ('fat tail', 0.0, 1.5),
        ('skew + fat tail', -0.2, 1.0),
    ]
    base_specs = [
        ('Logistic', 1.0, 1.0),
        ('Hyperbolic secant', 0.5, 0.5),
        ('EGB2(2,2)', 2.0, 2.0),
        ('Skewed EGB2(1,2)', 1.0, 2.0),
    ]

    print("=" * 70)
    print("Density verification for fourth-order EGB2 expansions")
    print("=" * 70)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))
    axes = axes.ravel()
    from plot_style import (
        BASE_COLOR, BASE_DASH, PANEL_TITLE, apply_style, bare, draw_line,
        outside_legend,
    )
    apply_style()

    all_errors = []
    bases = build_all_bases(base_specs, target_specs, N)
    y_grid = np.linspace(-8, 8, 1000)
    for (label, c1, c2), data in bases.items():
        kappa = data['cases']['base']['kappa']
        dens = corrected_density(y_grid, c1, c2, kappa, data['polys'])
        draw_line(axes[0], y_grid, dens, BASE_COLOR[label], label,
                  ls=BASE_DASH[label])
        if label == 'Logistic':
            res = verify_density(c1, c2, kappa, data['polys'], label, 'base',
                                 verbose=True)
            all_errors.append(abs(res['integral'] - 1.0))
            all_errors.append(abs(res['moments'][2] - res['target_m3']))
            all_errors.append(abs(res['moments'][3] - res['target_m4']))
    bare(axes[0], r'$y$', r'Density $f_N(y)$', 'Uncorrected bases')

    for ax, (case_name, _, _) in zip(axes[1:], target_specs[1:]):
        for (label, c1, c2), data in bases.items():
            case = data['cases'][case_name]
            if case['scale'] <= 1e-12:
                if label == 'Logistic':
                    res = verify_density(
                        c1, c2, case['kappa'], data['polys'], label,
                        case_name, verbose=True)
                    all_errors.append(abs(res['integral'] - 1.0))
                    all_errors.append(abs(res['moments'][2] - res['target_m3']))
                    all_errors.append(abs(res['moments'][3] - res['target_m4']))
                continue
            polys = data['polys']
            base_dens = corrected_density(
                y_grid, c1, c2, data['cases']['base']['kappa'], polys)
            dens = corrected_density(y_grid, c1, c2, case['kappa'], polys)
            gap = dens - base_dens
            draw_line(ax, y_grid, gap, BASE_COLOR[label], label,
                      ls=BASE_DASH[label])
            print(f"  {label:22} {case_name:16} "
                  f"max|df|={np.max(np.abs(gap)):.4f}")
            if label == 'Logistic':
                res = verify_density(c1, c2, case['kappa'], polys, label,
                                     case_name, verbose=True)
                all_errors.append(abs(res['integral'] - 1.0))
                all_errors.append(abs(res['moments'][2] - res['target_m3']))
                all_errors.append(abs(res['moments'][3] - res['target_m4']))
        ax.axhline(0.0, color='#8a8a8a', lw=0.8, zorder=1)
        bare(ax, r'$y$', 'Density minus base', PANEL_TITLE[case_name])

    outside_legend(fig, axes[0])
    figure_dir = Path(__file__).resolve().parents[1] / 'figures'
    figure_dir.mkdir(exist_ok=True)
    fig.savefig(figure_dir / 'density_example.pdf')
    fig.savefig(figure_dir / 'density_example.png', dpi=300)
    plt.close()
    print(f"\nSaved in {figure_dir}: density_example.{{pdf,png}}")

    if all_errors:
        print(f"\nMaximum density/moment error: {max(all_errors):.3e}")


def build_all_bases(base_specs, target_specs, N):
    """Pre-compute orthogonal polynomials and corrections for all bases."""
    out = {}
    for label, c1, c2 in base_specs:
        moments = egb2_moments_raw(c1, c2, max_moment=2 * N)
        polys, norms = monic_orthogonal_polynomials(moments, N)
        cases = build_corrections(moments, polys, norms, target_specs, N=N,
                                  verbose=False)
        out[(label, c1, c2)] = {
            'moments': moments,
            'polys': polys,
            'norms': norms,
            'cases': cases,
        }
    return out


if __name__ == '__main__':
    main()
