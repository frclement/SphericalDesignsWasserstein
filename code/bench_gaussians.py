"""Gaussian benchmark in the setup of Leluc, Dieuleveut, Portier, Segers & Zhuman,
"Sliced-Wasserstein Estimation with Spherical Harmonics as Control Variates" (SHCV, ICML 2024,
Sec. 5.1; github.com/RemiLELUC/SHCV, scripts/synthetic_gaussian_{exact,sampled}.py).

  * One pair of Gaussians per dimension d, drawn exactly as in their scripts:
        np.random.seed(0); mu_X, mu_Y ~ N(1, I_d); tabX, tabY ~ N(0, 1)^(d x d);
        cov_X = tabX^T tabX, cov_Y = tabY^T tabY.
  * Target SW_2^2 (p = 2); error measure: MSE over N_RUNS = 100 runs, each run with a fresh
    randomization of the direction set (see directions.py).
  * Two settings (output folders results/gaussians/{exact,sampled}):
      exact   - closed-form 1D W_2^2 between the projected Gaussians,
      sampled - SW_2^2 between 1000 points drawn once from each Gaussian
                (default_rng(0).multivariate_normal, X then Y).
  * References (more accurate than the paper's 1e8 random projections):
      exact   - d = 3: generalized spiral with 4e6 points; d = 4, 5: product cubatures exact to
                degree 131; other d: mean over Haar rotations of a fixed set (projective Riesz,
                n = 2048, for d <= 20; the weighted degree-5 rule for d = 50), 4e7 directions,
      sampled - control variate: SW(Gaussian fits) by the exact-case reference, plus the mean
                of [empirical - closed form for the fits] over Haar rotations of the projective
                Riesz set (n = 2048), 2e6 directions.
    References are cached in the cache folder; references_p{p}.csv lists them with their
    estimated absolute accuracy.

Outputs: results_p{p}.csv (one row per d, n, method, run), references_p{p}.csv.

Usage:
    python bench_gaussians.py                                   # both settings, paper grid
    python bench_gaussians.py --mode exact --d 3 4 --n 256 --runs 10
    python bench_gaussians.py --d 3 --methods "Rot. icosahedra" # add methods to the results
    python bench_gaussians.py --methods all                     # every method of directions.py
"""
import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np

import directions as dr
import pointsets as ps
from sw import sw_empirical, sw_gaussians, wp_pow_1d_gaussians
from utils import drop_rows, upsert_rows

DS = [3, 4, 5, 7, 8, 20, 50]
NS = [128, 256, 512, 1024, 2048]
N_RUNS = 100
P = 2
MODES = ("exact", "sampled")
PAPER_SEED = 0                    # np.random.seed(0) for the Gaussians, default_rng(0) for samples
M_SAMPLES = 1000                  # points per Gaussian in the sampled setting
OUT_DIR = os.path.join(dr.RESULTS_DIR, "gaussians")

REF_N_3D = 4_000_000              # d = 3: dense spiral
REF_PRODUCT_P = (101, 131)        # d = 4, 5 product cubatures: degrees (check, reference)
REF_ROT_BUDGET = 40_000_000       # other d: directions in rotated copies of a fixed set
REF_ROT_RIESZ_DIMS = (7, 8, 10, 20)  # fixed set: proj. Riesz n = 2048 here, else degree5_rule(d)
REF_SEED, REF_VERSION = 12345, 2  # seed of the reference rotations
CV_BUDGET = 2_000_000             # sampled setting: directions for the control-variate term
CV_SET_N = 2048                   # rotated set for that term: projective Riesz, n = 2048


def paper_methods(d):
    """Methods of the paper's Gaussian figures and tables in dimension d (all methods except
    Monte Carlo, and SSW only for d < 10); Rot. icosahedra (d = 3) is for the variant figure."""
    return [name for name, _, _ in dr.methods_for(d)
            if name != dr.MC and not (name == "SSW" and d >= 10)]


# ---------------------------------------------------------------------------
# Gaussians and samples, as in the SHCV scripts
# ---------------------------------------------------------------------------

def paper_gaussians(d):
    """(mu_X, cov_X, mu_Y, cov_Y) as drawn by synthetic_gaussian_*.py with seed 0."""
    rs = np.random.RandomState(PAPER_SEED)
    mu_X = rs.normal(loc=1, scale=1, size=d)
    mu_Y = rs.normal(loc=1, scale=1, size=d)
    tabX = rs.normal(size=(d, d))
    tabY = rs.normal(size=(d, d))
    return mu_X, tabX.T @ tabX, mu_Y, tabY.T @ tabY


def paper_samples(d):
    mu_X, cov_X, mu_Y, cov_Y = paper_gaussians(d)
    gen = np.random.default_rng(seed=PAPER_SEED)
    X = gen.multivariate_normal(mean=mu_X, cov=cov_X, size=M_SAMPLES)
    Y = gen.multivariate_normal(mean=mu_Y, cov=cov_Y, size=M_SAMPLES)
    return X, Y


# ---------------------------------------------------------------------------
# Reference values
# ---------------------------------------------------------------------------

def _product_rule_value(m1, S1, m2, S2, p, P, d):
    """SW_p^p by a product cubature exact to degree P on S^3 (d = 4) or S^4 (d = 5):
    theta = (sqrt(1 - t) u, sqrt(t) v), u on S^1 (equispaced), v on S^1 (d = 4) or S^2 (half
    Lebedev rule, d = 5), t on [0, 1] by Gauss quadrature for the density of |v-part|^2."""
    Nu = P + 1 if d == 4 else P + 1 + (P + 1) % 2
    phi = 2 * np.pi * np.arange(Nu) / Nu
    U = np.c_[np.cos(phi), np.sin(phi)]
    if d == 4:
        V, wv = U.copy(), np.full(len(U), 1 / len(U))
        x, wt = np.polynomial.legendre.leggauss((P + 2) // 4 + 1)
    else:
        from scipy.special import roots_jacobi
        V, wv = ps.lebedev_quadrature(P, half=True)
        wv = wv / wv.sum()
        x, wt = roots_jacobi((P + 2) // 4 + 1, 0.0, 0.5)
    t, wt = (x + 1) / 2, wt / wt.sum()
    total = 0.0
    for tk, wk in zip(t, wt):
        A, B = np.sqrt(1 - tk) * U, np.sqrt(tk) * V
        th = np.concatenate([np.repeat(A, len(B), 0), np.tile(B, (len(A), 1))], axis=1)
        s1 = np.sqrt(np.einsum("ij,jk,ik->i", th, S1, th))
        s2 = np.sqrt(np.einsum("ij,jk,ik->i", th, S2, th))
        f = wp_pow_1d_gaussians(th @ (m1 - m2), s1 - s2, p).reshape(len(A), len(B))
        total += wk * (f.mean(0) @ wv if d == 5 else f.mean())
    return total


def _rotated_value(m1, S1, m2, S2, d, p, X, w, budget, chunk_dirs=400_000):
    """Mean over R = budget / len(X) Haar rotations of the weighted rule (X, w) (unbiased);
    returns (mean, standard error, R)."""
    R = max(200, budget // len(X))
    rng = np.random.default_rng([REF_SEED, d, REF_VERSION])
    k = max(1, chunk_dirs // len(X))
    vals = []
    for r0 in range(0, R, k):
        Qs = ps.haar_orthogonal(min(k, R - r0), d, rng)
        th = np.einsum("nd,ked->kne", X, Qs).reshape(-1, d)
        s1 = np.sqrt(np.einsum("ij,jk,ik->i", th, S1, th))
        s2 = np.sqrt(np.einsum("ij,jk,ik->i", th, S2, th))
        vals.append(wp_pow_1d_gaussians(th @ (m1 - m2), s1 - s2, p).reshape(len(Qs), len(X)) @ w)
    vals = np.concatenate(vals)
    return vals.mean(), vals.std(ddof=1) / np.sqrt(R), R


def _key(*arrays):
    return hashlib.sha1(b"".join(np.ascontiguousarray(a, dtype=float).tobytes()
                                 for a in arrays)).hexdigest()[:16]


def gaussian_reference(m1, S1, m2, S2, d, p):
    """(SW_p^p between N(m1, S1) and N(m2, S2), estimated relative accuracy); cached for d > 3."""
    if d == 3:
        ref = sw_gaussians(ps.generalized_spiral(REF_N_3D), m1, S1, m2, S2, p=p)
        half = sw_gaussians(ps.generalized_spiral(REF_N_3D // 2), m1, S1, m2, S2, p=p)
        return ref, abs(ref - half) / ref
    m1, S1, m2, S2 = (np.asarray(a, dtype=float) for a in (m1, S1, m2, S2))
    path = os.path.join(dr.CACHE_DIR, f"gauss_ref_v{REF_VERSION}_d{d}_p{p}_{_key(m1, S1, m2, S2)}"
                                      f"_B{REF_ROT_BUDGET}.json")
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        return r["ref"], r["ref_err"]
    t0 = time.time()
    if d in (4, 5):
        ref = _product_rule_value(m1, S1, m2, S2, p, REF_PRODUCT_P[1], d)
        check = _product_rule_value(m1, S1, m2, S2, p, REF_PRODUCT_P[0], d)
        info = {"method": f"product cubature, degree {REF_PRODUCT_P[1]}",
                "check_degree": REF_PRODUCT_P[0], "check_value": float(check)}
        ref_err = max(abs(ref - check) / ref, 1e-15)
    else:
        if d in REF_ROT_RIESZ_DIMS:
            X = dr.projective_riesz_points(2048, d)
            w, name = np.full(len(X), 1 / len(X)), "proj. Riesz s=1, n=2048"
        else:
            (X, w), name = ps.degree5_rule(d), "weighted degree-5 rule"
        ref, se, R = _rotated_value(m1, S1, m2, S2, d, p, X, w, REF_ROT_BUDGET)
        ref_err = se / ref
        info = {"method": f"{R} Haar rotations of {name} ({len(X)} directions)"}
    os.makedirs(dr.CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"ref": float(ref), "ref_err": float(ref_err), "d": d, "p": p,
                   "seconds": round(time.time() - t0, 1), **info}, f, indent=2)
    return ref, ref_err


def _cv_term(X, Y, mX, SX, mY, SY, d, p, budget, chunk_dirs=50_000):
    """Mean of (empirical W_p^p - closed form for the Gaussian fits) over Haar rotations of
    the projective Riesz set; returns (mean, standard error, rotations)."""
    S = dr.projective_riesz_points(CV_SET_N, d)
    R = max(50, budget // len(S))
    rng = np.random.default_rng([REF_SEED, d, 7])
    k = max(1, chunk_dirs // len(S))
    vals = []
    for r0 in range(0, R, k):
        for Q in ps.haar_orthogonal(min(k, R - r0), d, rng):
            th = S @ Q.T
            vals.append(sw_empirical(X, Y, th, p=p, batch=1024)
                        - sw_gaussians(th, mX, SX, mY, SY, p=p))
    vals = np.array(vals)
    return vals.mean(), vals.std(ddof=1) / np.sqrt(R), R


def reference(mode, d, p):
    """(reference SW_p^p, absolute accuracy) for the SHCV setting `mode`."""
    mu_X, cov_X, mu_Y, cov_Y = paper_gaussians(d)
    if mode == "exact":
        ref, rel = gaussian_reference(mu_X, cov_X, mu_Y, cov_Y, d, p)
        return ref, rel * ref
    X, Y = paper_samples(d)
    path = os.path.join(dr.CACHE_DIR, f"shcv_sampled_ref_d{d}_m{M_SAMPLES}_p{p}_{_key(X, Y)}"
                                      f"_cv{CV_BUDGET}_B{REF_ROT_BUDGET}.json")
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        return r["ref"], r["ref_abs_err"]
    t0 = time.time()
    mX, SX, mY, SY = X.mean(0), np.cov(X.T), Y.mean(0), np.cov(Y.T)
    g_ref, g_rel = gaussian_reference(mX, SX, mY, SY, d, p)
    c, c_se, R = _cv_term(X, Y, mX, SX, mY, SY, d, p, CV_BUDGET)
    ref, abs_err = g_ref + c, float(np.hypot(c_se, g_rel * g_ref))
    os.makedirs(dr.CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"ref": float(ref), "ref_abs_err": abs_err, "gauss_fit_ref": float(g_ref),
                   "gauss_fit_ref_rel_err": float(g_rel), "cv_mean": float(c), "cv_se": float(c_se),
                   "cv_rotations": int(R), "seconds": round(time.time() - t0, 1)}, f, indent=2)
    return ref, abs_err


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

FIELDS = ["d", "n", "p", "method", "run", "run_seed", "n_directions", "estimate", "reference",
          "sq_error", "rel_error"]


def run(mode, ds=DS, ns=NS, n_runs=N_RUNS, p=P, names=None, out_dir=OUT_DIR):
    """Run the bench; names: methods to run (default: paper_methods(d)). Earlier rows of the
    cases run now are replaced, other rows are kept."""
    out = os.path.join(out_dir, mode)
    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, f"results_p{p}.csv")
    plan = {d: [m for m in dr.methods_for(d) if m[0] in (names or paper_methods(d))] for d in ds}
    k = drop_rows(csv_path, lambda r: int(r["d"]) in plan and int(r["n"]) in ns
                  and r["method"] in {m[0] for m in plan[int(r["d"])]})
    if k:
        print(f"replacing {k} earlier rows in {csv_path}")
    new_file = not os.path.exists(csv_path)
    refs = []
    with open(csv_path, "a", newline="") as fcsv:
        writer = csv.writer(fcsv)
        if new_file:
            writer.writerow(FIELDS)
        for d in ds:
            t0 = time.time()
            ref, ref_abs = reference(mode, d, p)
            refs.append({"d": d, "reference": repr(float(ref)), "abs_accuracy": repr(float(ref_abs))})
            print(f"[{mode}] d={d}: reference SW_{p}^{p} = {ref:.10g} (+-{ref_abs:.1e}; "
                  f"{time.time() - t0:.1f}s)", flush=True)
            if mode == "exact":
                mu_X, cov_X, mu_Y, cov_Y = paper_gaussians(d)
                estimate = lambda th, w: sw_gaussians(th, mu_X, cov_X, mu_Y, cov_Y, p=p, weights=w)
            else:
                X, Y = paper_samples(d)
                estimate = lambda th, w: sw_empirical(X, Y, th, p=p, weights=w)
            for n in ns:
                for name, make, prepare in plan[d]:
                    reason = prepare(n, d) if prepare else None
                    if reason:
                        print(f"  d={d:2d} n={n:5d} {name:26s} skipped: {reason}", flush=True)
                        continue
                    t1 = time.time()
                    sq = []
                    for r in range(n_runs):
                        seed = dr.run_seed(d, n, name, r)
                        theta, w = make(n, d, np.random.default_rng(seed))
                        est = estimate(theta, w)
                        sq.append((est - ref) ** 2)
                        writer.writerow([d, n, p, name, r, seed, len(theta), repr(float(est)),
                                         repr(float(ref)), repr(float(sq[-1])),
                                         repr(float(abs(est - ref) / ref))])
                    print(f"  d={d:2d} n={n:5d} {name:26s} MSE {np.mean(sq):.2e} "
                          f"({time.time() - t1:.1f}s)", flush=True)
                fcsv.flush()
    upsert_rows(os.path.join(out, f"references_p{p}.csv"), ["d", "reference", "abs_accuracy"],
                refs, key=lambda r: str(r["d"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gaussian bench in the SHCV paper's setup")
    ap.add_argument("--mode", choices=MODES + ("both",), default="both")
    ap.add_argument("--d", type=int, nargs="+", default=DS)
    ap.add_argument("--n", type=int, nargs="+", default=NS)
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--p", type=float, default=P)
    ap.add_argument("--methods", nargs="+", metavar="NAME",
                    help="methods to run (exact names from directions.METHOD_NAMES, or 'all'); "
                         "default: the paper's methods for each d")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--cache-dir", default=None, help=f"default {dr.CACHE_DIR}")
    a = ap.parse_args()
    if a.cache_dir:
        dr.set_cache_dir(a.cache_dir)
    names = None
    if a.methods:
        names = dr.METHOD_NAMES if a.methods == ["all"] else a.methods
        dr.check_names(names)
    p = int(a.p) if float(a.p).is_integer() else a.p
    for mode in (MODES if a.mode == "both" else (a.mode,)):
        run(mode, a.d, a.n, a.runs, p, names, a.out_dir)
