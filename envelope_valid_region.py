"""
Envelope of the fourth-order mean-variance slice.

On kappa_1 = kappa_2 = 0,
    Q(y) = 1 + kappa_3 P_3(y) + kappa_4 P_4(y),
with P_n the monic orthogonal polynomials of the base. A coefficient with
kappa_4 > 0 lies on the boundary iff Q(y*) = Q'(y*) = 0 and Q is
nonnegative at every real root of Q'. When the Wronskian
    Delta = P_3 P_4' - P_4 P_3'
is nonzero, that linear system has the unique solution
    kappa_3 = -P_4' / Delta,   kappa_4 = P_3' / Delta.
The figure is the image of this curve under the affine map to standardized
skewness and excess kurtosis. Symmetric maxima use the closed form
    kappa_4 = -1 / min P_4,   kappa_3 = 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from matplotlib.patches import Polygon
from numpy.polynomial.polynomial import polyroots, polyval

from plot_style import GREEN, INK, NAVY, PURPLE, RUST, apply_style, bare

mp.mp.dps = 50

CODE = Path(__file__).resolve().parents[1]
OUT_PDF = CODE / "figures" / "valid_region_plot.pdf"
OUT_JSON = CODE / "results" / "envelope_results.json"


def moments_from_cumulants(cumulants):
    """Raw moments from cumulants. cumulants[n-1] is the order-n cumulant."""
    moments = [mp.mpf(1)]
    for n in range(1, len(cumulants) + 1):
        total = mp.mpf(0)
        for k in range(n):
            total += mp.binomial(n - 1, k) * cumulants[n - 1 - k] * moments[k]
        moments.append(total)
    return moments


def egb2_cumulants(c1, c2, n_max=8):
    c1 = mp.mpf(c1)
    c2 = mp.mpf(c2)
    out = []
    for n in range(1, n_max + 1):
        out.append(mp.polygamma(n - 1, c1) + ((-1) ** n) * mp.polygamma(n - 1, c2))
    return out


def gaussian_cumulants(n_max=8):
    out = [mp.mpf(0)] * n_max
    out[1] = mp.mpf(1)
    return out


def monic_orthogonal(moments, degree):
    """Monic polynomial of exact degree `degree`, orthogonal to lower degrees."""
    hankel = mp.matrix(degree)
    rhs = mp.matrix(degree, 1)
    for j in range(degree):
        rhs[j] = -moments[degree + j]
        for k in range(degree):
            hankel[j, k] = moments[j + k]
    coeff = mp.lu_solve(hankel, rhs)
    poly = [coeff[i] for i in range(degree)] + [mp.mpf(1)]
    norm2 = mp.mpf(0)
    for i in range(degree + 1):
        norm2 += poly[i] * moments[degree + i]
    return poly, norm2


def poly_eval(coeff, y):
    total = mp.mpf(0)
    power = mp.mpf(1)
    for c in coeff:
        total += c * power
        power *= y
    return total


def poly_deriv(coeff):
    return [k * coeff[k] for k in range(1, len(coeff))]


def inner_poly(coeff, moments, shift):
    total = mp.mpf(0)
    for i, c in enumerate(coeff):
        total += c * moments[shift + i]
    return total


def to_float_coeff(coeff):
    return np.array([float(c) for c in coeff], dtype=float)


def real_roots(coeff):
    roots = polyroots(np.array(coeff, dtype=float))
    real = []
    for r in roots:
        if abs(r.imag) < 1e-8 * max(1.0, abs(r.real)):
            real.append(float(r.real))
    return real


def classify_base(name, cumulants):
    moments = moments_from_cumulants(cumulants)
    mu = moments[1]
    var = moments[2] - mu ** 2
    sigma = mp.sqrt(var)
    m3c = moments[3] - 3 * mu * moments[2] + 2 * mu ** 3
    m4c = (
        moments[4]
        - 4 * mu * moments[3]
        + 6 * mu ** 2 * moments[2]
        - 3 * mu ** 4
    )
    skew0 = m3c / sigma ** 3
    exkurt0 = m4c / var ** 2 - 3

    p3, n3 = monic_orthogonal(moments, 3)
    p4, n4 = monic_orthogonal(moments, 4)
    cross = inner_poly(p3, moments, 4)
    d3 = poly_deriv(p3)
    d4 = poly_deriv(p4)

    # Standardized monic polynomials, for a second evaluation of the same curve.
    std_cum = [cumulants[n] / sigma ** (n + 1) for n in range(len(cumulants))]
    std_moments = moments_from_cumulants(std_cum)
    r3, nr3 = monic_orthogonal(std_moments, 3)
    r4, nr4 = monic_orthogonal(std_moments, 4)
    rcross = inner_poly(r3, std_moments, 4)

    return {
        "name": name,
        "mu": mu,
        "sigma": sigma,
        "var": var,
        "skew0": skew0,
        "exkurt0": exkurt0,
        "p3": p3,
        "p4": p4,
        "d3": d3,
        "d4": d4,
        "n3": n3,
        "n4": n4,
        "cross": cross,
        "r3": r3,
        "r4": r4,
        "nr3": nr3,
        "nr4": nr4,
        "rcross": rcross,
        "moments": moments,
    }


def wronskian_leading_check(base):
    """Delta is monic of degree 6: leading term y^6."""
    p3 = to_float_coeff(base["p3"])
    p4 = to_float_coeff(base["p4"])
    d3 = to_float_coeff(base["d3"])
    d4 = to_float_coeff(base["d4"])
    # convolution of coefficients, highest degree first in this check via np.polymul
    # numpy.polynomial uses low-to-high, np.polymul uses high-to-low.
    a = np.polymul(p3[::-1], d4[::-1])
    b = np.polymul(p4[::-1], d3[::-1])
    width = max(len(a), len(b))
    a = np.pad(a, (width - len(a), 0))
    b = np.pad(b, (width - len(b), 0))
    delta = a - b
    return float(delta[0]), int(width - 1)


def common_critical_points(base):
    """Real y where P3' and P4' vanish together."""
    d3 = to_float_coeff(base["d3"])
    roots = real_roots(d3)
    hits = []
    for y in roots:
        if abs(polyval(y, to_float_coeff(base["d4"]))) < 1e-8:
            hits.append(y)
    return hits


def ray_edge(base):
    """kappa_3 = 0, kappa_4 = -1 / min P4, evaluated at the real critical points."""
    d4 = [mp.mpf(c) for c in base["d4"]]
    p4 = [mp.mpf(c) for c in base["p4"]]
    roots = mp.polyroots(d4[::-1])
    values = []
    for r in roots:
        if abs(mp.im(r)) > mp.mpf("1e-20"):
            continue
        y = mp.re(r)
        values.append((y, poly_eval(p4, y)))
    if not values:
        raise RuntimeError(f"{base['name']}: P4' has no real root")
    y_min, pmin = min(values, key=lambda t: t[1])
    if pmin >= 0:
        raise RuntimeError(f"{base['name']}: P4 has no negative value")
    kappa4 = -1 / pmin
    float_values = [(float(y), float(v)) for y, v in values]
    return kappa4, y_min, pmin, float_values


def map_raw_float(base, kappa3, kappa4):
    mu = float(base["mu"])
    m2 = float(base["moments"][2])
    m3b = float(base["moments"][3])
    m4b = float(base["moments"][4])
    var = float(base["var"])
    sigma = float(base["sigma"])
    m3 = m3b + kappa3 * float(base["n3"])
    m4 = m4b + kappa3 * float(base["cross"]) + kappa4 * float(base["n4"])
    m3c = m3 - 3 * mu * m2 + 2 * mu ** 3
    m4c = m4 - 4 * mu * m3 + 6 * mu ** 2 * m2 - 3 * mu ** 4
    return m3c / sigma ** 3, m4c / var ** 2 - 3


def map_raw(base, kappa3, kappa4):
    mu = base["mu"]
    var = base["var"]
    sigma = base["sigma"]
    moments = base["moments"]
    m3 = moments[3] + kappa3 * base["n3"]
    m4 = moments[4] + kappa3 * base["cross"] + kappa4 * base["n4"]
    m3c = m3 - 3 * mu * moments[2] + 2 * mu ** 3
    m4c = m4 - 4 * mu * m3 + 6 * mu ** 2 * moments[2] - 3 * mu ** 4
    skew = m3c / sigma ** 3
    exkurt = m4c / var ** 2 - 3
    return skew, exkurt


def map_std(base, kappa3_s, kappa4_s):
    skew = base["skew0"] + kappa3_s * base["nr3"]
    exkurt = (
        base["exkurt0"]
        + kappa3_s * base["rcross"]
        + kappa4_s * base["nr4"]
    )
    return skew, exkurt


def envelope_cloud(base, y_grid):
    p3 = to_float_coeff(base["p3"])
    p4 = to_float_coeff(base["p4"])
    d3 = to_float_coeff(base["d3"])
    d4 = to_float_coeff(base["d4"])
    skews = []
    kurts = []
    k3s = []
    k4s = []
    ys = []
    for y in y_grid:
        p3y = float(polyval(y, p3))
        p4y = float(polyval(y, p4))
        d3y = float(polyval(y, d3))
        d4y = float(polyval(y, d4))
        delta = p3y * d4y - p4y * d3y
        scale = max(1.0, abs(p3y) * abs(d4y), abs(p4y) * abs(d3y))
        if abs(delta) < 1e-9 * scale:
            continue
        kappa3 = -d4y / delta
        kappa4 = d3y / delta
        if kappa4 <= 1e-14:
            continue
        if abs(kappa3) > 50 or kappa4 > 50:
            continue
        q_coeff = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        q_coeff = q_coeff + kappa3 * np.pad(p3, (0, max(0, 4 - len(p3))))
        # P3 is degree 3, P4 degree 4. Build Q properly.
        q = np.zeros(5, dtype=float)
        q[0] = 1.0
        q[: len(p3)] += kappa3 * p3
        q[: len(p4)] += kappa4 * p4
        dq = poly_deriv_np(q)
        roots = real_roots(dq)
        if len(roots) == 0:
            continue
        vals = [float(polyval(r, q)) for r in roots]
        if min(vals) < -1e-7:
            continue
        skew, exkurt = map_raw_float(base, kappa3, kappa4)
        skews.append(skew)
        kurts.append(exkurt)
        k3s.append(kappa3)
        k4s.append(kappa4)
        ys.append(float(y))
    return (
        np.array(skews),
        np.array(kurts),
        np.array(k3s),
        np.array(k4s),
        np.array(ys),
    )


def poly_deriv_np(coeff):
    return np.array([k * coeff[k] for k in range(1, len(coeff))], dtype=float)


def order_polygon(skew, kurt, skew_in, kurt_in):
    ang = np.arctan2(skew - skew_in, kurt - kurt_in)
    order = np.argsort(ang)
    return skew[order], kurt[order]


def gaussian_analytic(z):
    he3 = z ** 3 - 3 * z
    den = z ** 6 - 3 * z ** 4 + 9 * z ** 2 + 9
    skew = -24 * he3 / den
    kurt = 72 * (z ** 2 - 1) / den
    return skew, kurt


def polish_extremum(base, y_grid, skew, kurt, k3, k4, mode):
    """Refine a sampled extremum. At a stationary point the error is quadratic in the step."""
    if mode == "max_kurt":
        idx = int(np.argmax(kurt))
        pick = np.argmax
    elif mode == "max_skew":
        idx = int(np.argmax(skew))
        pick = np.argmax
    elif mode == "min_skew":
        idx = int(np.argmin(skew))
        pick = np.argmin
    else:
        raise ValueError(mode)
    y0 = float(y_grid[idx])
    half = 0.4
    best = (float(skew[idx]), float(kurt[idx]), float(k3[idx]), float(k4[idx]), y0)
    for _ in range(4):
        window = np.linspace(y0 - half, y0 + half, 4001)
        s2, k2, a2, b2, y2 = envelope_cloud(base, window)
        if len(k2) == 0:
            break
        series = {"max_kurt": k2, "max_skew": s2, "min_skew": s2}[mode]
        j = int(pick(series))
        best = (float(s2[j]), float(k2[j]), float(a2[j]), float(b2[j]), float(y2[j]))
        if abs(best[4] - y0) > 0.6 * half:
            y0 = best[4]
            half *= 2
            continue
        y0 = best[4]
        half *= 0.15
    return best


def summarise(base, y_grid):
    skew, kurt, k3, k4, ys = envelope_cloud(base, y_grid)
    if len(kurt) < 10:
        raise RuntimeError(f"{base['name']}: envelope filter kept too few points")
    kappa4_ray, y_touch, pmin, crit_values = ray_edge(base)
    skew_ray, kurt_ray = map_raw(base, mp.mpf(0), kappa4_ray)
    identified = mp.identify(kurt_ray, {"pi": mp.pi}, full=True)
    # Standardized ray must reproduce the same excess kurtosis.
    r4 = to_float_coeff(base["r4"])
    r4_min = min(float(polyval(y, r4)) for y in real_roots(poly_deriv_np(r4)))
    kappa4_std = -1.0 / r4_min
    skew_std, kurt_std = map_std(base, mp.mpf(0), mp.mpf(kappa4_std))

    max_k = polish_extremum(base, ys, skew, kurt, k3, k4, "max_kurt")
    max_s = polish_extremum(base, ys, skew, kurt, k3, k4, "max_skew")
    min_s = polish_extremum(base, ys, skew, kurt, k3, k4, "min_skew")

    leading, degree = wronskian_leading_check(base)
    common = common_critical_points(base)

    interior_s = float(base["skew0"])
    interior_k = float((base["exkurt0"] + kurt_ray) / 2)
    # The origin is the limit of the envelope. The ray point is the exact
    # highest coefficient on kappa_3 = 0, which a uniform y-grid undershoots.
    extra_s = [
        float(base["skew0"]),
        float(skew_ray),
        max_s[0],
        min_s[0],
        max_k[0],
    ]
    extra_k = [
        float(base["exkurt0"]),
        float(kurt_ray),
        max_s[1],
        min_s[1],
        max_k[1],
    ]
    poly_s = np.concatenate([skew[::8], extra_s])
    poly_k = np.concatenate([kurt[::8], extra_k])
    poly_s, poly_k = order_polygon(poly_s, poly_k, interior_s, interior_k)
    pts = np.column_stack([poly_s, poly_k])
    edges = np.diff(pts, axis=0, append=pts[:1])
    nxt = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    # A convex polygon, read counterclockwise or clockwise, has turns of one sign.
    turn_sign = float(np.min(turns * np.sign(np.sum(turns))))

    return {
        "name": base["name"],
        "skew0": float(base["skew0"]),
        "exkurt0": float(base["exkurt0"]),
        "sigma": float(base["sigma"]),
        "mu": float(base["mu"]),
        "n3": float(base["n3"]),
        "n4": float(base["n4"]),
        "cross": float(base["cross"]),
        "p3": [float(c) for c in base["p3"]],
        "p4": [float(c) for c in base["p4"]],
        "kappa4_ray": float(kappa4_ray),
        "ray_touch": float(y_touch),
        "p4_min": float(pmin),
        "kurt_ray_identify": identified,
        "p4_critical_values": crit_values,
        "skew_ray": float(skew_ray),
        "kurt_ray": float(kurt_ray),
        "kurt_ray_standardized_check": float(kurt_std),
        "skew_ray_standardized_check": float(skew_std),
        "max_kurt_point": {
            "skew": max_k[0],
            "exkurt": max_k[1],
            "kappa3": max_k[2],
            "kappa4": max_k[3],
            "y": max_k[4],
        },
        "max_skew_point": {
            "skew": max_s[0],
            "exkurt": max_s[1],
            "kappa3": max_s[2],
            "kappa4": max_s[3],
            "y": max_s[4],
        },
        "min_skew_point": {
            "skew": min_s[0],
            "exkurt": min_s[1],
            "kappa3": min_s[2],
            "kappa4": min_s[3],
            "y": min_s[4],
        },
        "delta_leading": leading,
        "delta_degree": degree,
        "common_critical_points": common,
        "n_boundary": int(len(kurt)),
        "turn_sign": turn_sign,
        "polygon": (poly_s, poly_k),
    }


def gaussian_reference():
    z = np.linspace(-40, 40, 20001)
    z = z[np.abs(z) > 1e-3]
    s, k = gaussian_analytic(z)
    keep = k >= -1e-8
    return s[keep], k[keep]


def fmt(x, digits=4):
    return f"{x:.{digits}f}"


def main():
    y_grid = np.concatenate([
        np.linspace(-80, -8, 8000),
        np.linspace(-8, 8, 16001),
        np.linspace(8, 80, 8000),
    ])
    specs = [
        ("Gaussian", gaussian_cumulants()),
        ("Logistic", egb2_cumulants(1, 1)),
        ("Hyperbolic secant", egb2_cumulants(mp.mpf("1") / 2, mp.mpf("1") / 2)),
        ("EGB2(2,2)", egb2_cumulants(2, 2)),
        ("EGB2(1,2)", egb2_cumulants(1, 2)),
        ("EGB2(2,1)", egb2_cumulants(2, 1)),
        ("EGB2(1,3)", egb2_cumulants(1, 3)),
        ("EGB2(3,1)", egb2_cumulants(3, 1)),
    ]
    results = []
    for name, cum in specs:
        print("building", name, flush=True)
        base = classify_base(name, cum)
        print("  scanning envelope", name, flush=True)
        results.append(summarise(base, y_grid))

    g_s, g_k = gaussian_reference()
    gauss = next(r for r in results if r["name"] == "Gaussian")
    gauss["analytic_max_kurt"] = float(np.max(g_k))
    gauss["analytic_max_skew"] = float(np.max(g_s))
    gauss["analytic_min_skew"] = float(np.min(g_s))

    serializable = []
    for r in results:
        item = {k: v for k, v in r.items() if k != "polygon"}
        item["polygon_skew_head"] = [float(x) for x in r["polygon"][0][:5]]
        serializable.append(item)
        print(
            f"{r['name']}: base ({r['skew0']:.6f}, {r['exkurt0']:.6f})  "
            f"ray k={r['kurt_ray']:.6f}  "
            f"max k={r['max_kurt_point']['exkurt']:.6f} at s={r['max_kurt_point']['skew']:.6f}  "
            f"s in [{r['min_skew_point']['skew']:.6f}, {r['max_skew_point']['skew']:.6f}]  "
            f"std check {r['kurt_ray_standardized_check']:.6f}  "
            f"Delta lead {r['delta_leading']:.6f} deg {r['delta_degree']}  "
            f"common roots {r['common_critical_points']}  "
            f"id {r['kurt_ray_identify']}  turn {r['turn_sign']}"
        )
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    draw(results)
    print("wrote", OUT_PDF)


def draw(results):
    apply_style()
    by = {r["name"]: r for r in results}
    sym_names = ["Hyperbolic secant", "Logistic", "EGB2(2,2)", "Gaussian"]
    sym_colors = {
        "Gaussian": NAVY,
        "Logistic": "#c46b2c",
        "Hyperbolic secant": GREEN,
        "EGB2(2,2)": PURPLE,
    }
    skew_names = ["EGB2(1,2)", "EGB2(2,1)", "EGB2(1,3)", "EGB2(3,1)"]
    skew_colors = {
        "EGB2(1,2)": NAVY,
        "EGB2(2,1)": RUST,
        "EGB2(1,3)": GREEN,
        "EGB2(3,1)": PURPLE,
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.8))

    def paint(ax, names, colors, xlim, ylim):
        for name in names:
            r = by[name]
            s, k = r["polygon"]
            ax.add_patch(Polygon(
                np.column_stack([s, k]),
                closed=True,
                facecolor=colors[name],
                edgecolor=colors[name],
                alpha=0.28,
                linewidth=1.05,
                joinstyle="round",
                label=name,
            ))
            ax.scatter(
                [r["skew0"]], [r["exkurt0"]],
                s=28, color=colors[name], edgecolors="black",
                linewidths=0.6, zorder=5,
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    paint(axes[0, 0], sym_names, sym_colors, (-1.6, 1.6), (-1.0, 18.0))
    bare(axes[0, 0], "Skewness", "Excess kurtosis", "(a) Symmetric bases")
    axes[0, 0].axhline(0, color="black", lw=0.5)
    axes[0, 0].axvline(0, color="black", lw=0.5)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=7)

    paint(axes[0, 1], skew_names, skew_colors, (-3.4, 3.4), (-1.0, 18.0))
    bare(axes[0, 1], "Skewness", "Excess kurtosis", "(b) Skewed EGB2 bases")
    axes[0, 1].axhline(0, color="black", lw=0.5)
    axes[0, 1].axvline(0, color="black", lw=0.5)
    axes[0, 1].legend(loc="upper center", frameon=False, fontsize=7)

    paint(axes[1, 0], sym_names, sym_colors, (-1.0, 1.0), (-0.5, 5.0))
    bare(axes[1, 0], "Skewness", "Excess kurtosis", "(c) Symmetric bases, zoom")
    axes[1, 0].axhline(0, color="black", lw=0.5)
    axes[1, 0].axvline(0, color="black", lw=0.5)
    axes[1, 0].legend(loc="upper right", frameon=False, fontsize=7)

    bar_names = [
        "Gaussian", "Logistic", "Hyperbolic secant", "EGB2(2,2)",
        "EGB2(1,2)", "EGB2(2,1)", "EGB2(1,3)", "EGB2(3,1)",
    ]
    bar_colors = [sym_colors[n] if n in sym_colors else skew_colors[n] for n in bar_names]
    xpos = np.arange(len(bar_names))
    maxima = []
    for n in bar_names:
        r = by[n]
        if abs(r["skew0"]) < 1e-8:
            maxima.append(r["kurt_ray"])
        else:
            maxima.append(r["max_kurt_point"]["exkurt"])
    bases = [by[n]["exkurt0"] for n in bar_names]
    axes[1, 1].bar(xpos, maxima, color=bar_colors, width=0.72, zorder=2)
    axes[1, 1].scatter(
        xpos, bases, marker="D", s=22, color="black", zorder=3, label="Base",
    )
    axes[1, 1].set_xticks(xpos)
    axes[1, 1].set_xticklabels(
        ["Gaussian", "Logistic", "Sech", "EGB2(2,2)", "EGB2(1,2)", "EGB2(2,1)", "EGB2(1,3)", "EGB2(3,1)"],
        rotation=40, ha="right", fontsize=7,
    )
    bare(axes[1, 1], "", "Excess kurtosis", "(d) Envelope maximum")
    axes[1, 1].legend(frameon=False, fontsize=7)
    axes[1, 1].set_ylim(0, 18)

    fig.tight_layout()
    OUT_PDF.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PDF)
    plt.close(fig)


if __name__ == "__main__":
    main()
