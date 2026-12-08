"""Direction sets on the sphere S^{d-1} used in the experiments.

Random / energy-based sets
  * haar_orthogonal, orthonormal_sphere_samples  - Haar-random orthonormal frames
  * riesz_minimize                               - minimizers of the Riesz s-energy
  * projective_riesz_minimize                    - minimizers of the projective Riesz energy
  * ssw_minimize                                 - minimizers of SSW_2^2 to Unif(S^{d-1})
  * generalized_spiral                           - Rakhmanov-Saff-Zhou spiral on S^2
Spherical designs
  * icosahedron, dodecahedron, dn_roots, d4_roots, e7_roots, e8_roots - classical designs
  * antipodal_spherical_design, spherical_design - numerical search for t-designs
  * rotated_designs, rotated_icosahedra          - whole randomly rotated copies, antipodes removed
  * design_error, design_moment_error            - checks
Weighted rules (quadratures)
  * lebedev_quadrature                           - Lebedev rules on S^2 (from SciPy)
  * ahrens_beylkin_quadrature                    - icosahedrally invariant rules on S^2
  * degree5_rule                                 - weighted degree-5 rule in any d
  * rotated_weighted_rule, halve_if_antipodal
"""
from itertools import combinations, combinations_with_replacement, product
from math import ceil, comb

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation
from scipy.special import eval_chebyt, eval_chebyu, eval_gegenbauer, eval_legendre, gammaln

# ---------------------------------------------------------------------------
# Haar rotations and orthonormal frames
# ---------------------------------------------------------------------------


def haar_orthogonal(num, d, rng):
    """num independent Haar-distributed orthogonal d x d matrices, shape (num, d, d)."""
    A = rng.standard_normal((num, d, d))
    Q, R = np.linalg.qr(A)
    s = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    s[s == 0] = 1.0
    return Q * s[:, None, :]                     # the sign fix makes Q exactly Haar


def orthonormal_sphere_samples(n, d, rng=None, whole_frames=True):
    """Unit vectors from independent Haar-random orthonormal frames (d vectors each).

    whole_frames=True: floor(n / d) whole frames (fewer than n vectors when d does not divide
    n; one truncated frame if n < d). False: ceil(n / d) frames, the last one truncated,
    exactly n vectors.
    """
    rng = np.random.default_rng(rng)
    num_blocks = max(1, n // d) if whole_frames else -(-n // d)
    V = haar_orthogonal(num_blocks, d, rng).transpose(0, 2, 1)
    return V.reshape(-1, d)[:n]


# ---------------------------------------------------------------------------
# Riesz and projective Riesz energy minimizers
# ---------------------------------------------------------------------------

CHUNK_FROM = 1024         # from this many points, energies are computed in parallel row blocks
CHUNK_ROWS = 1024
CHUNK_THREADS = 8


def _blocks_parallel(n, block, work):
    """Run work(I) for row blocks I of range(n) in a thread pool (numpy releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    blocks = [np.arange(a, min(a + block, n)) for a in range(0, n, block)]
    with ThreadPoolExecutor(CHUNK_THREADS) as ex:
        return list(ex.map(work, blocks))


def _riesz_energy_and_grad(X, s):
    """Riesz s-energy of the points X (n, d) and its gradient (O(n^2) memory)."""
    sq = np.einsum("ij,ij->i", X, X)
    r2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.fill_diagonal(r2, 1.0)
    r = np.sqrt(np.maximum(r2, 1e-300))
    if s == 0:                                       # logarithmic energy
        pair_E, dE_dr = -np.log(r), -1.0 / r
    else:                                            # sign(s) r^(-s)
        pair_E, dE_dr = np.sign(s) * r ** (-s), -abs(s) * r ** (-s - 1)
    np.fill_diagonal(pair_E, 0.0)
    np.fill_diagonal(dE_dr, 0.0)
    c = dE_dr / r                                    # grad_i = sum_j c_ij (x_i - x_j)
    return 0.5 * pair_E.sum(), c.sum(axis=1)[:, None] * X - c @ X


def _riesz_energy_and_grad_chunked(X, s, block=CHUNK_ROWS):
    """Same as _riesz_energy_and_grad with O(block * n) memory, blocks in parallel."""
    n = len(X)
    sq = np.einsum("ij,ij->i", X, X)

    def work(I):
        k = np.arange(len(I))
        r2 = sq[I, None] + sq[None, :] - 2 * X[I] @ X.T
        r2[k, I] = 1.0
        np.maximum(r2, 1e-300, out=r2)
        if s == 1:
            pair_E = 1.0 / np.sqrt(r2)
            c = -pair_E / r2
        else:
            r = np.sqrt(r2)
            if s == 0:
                pair_E, dE_dr = -np.log(r), -1.0 / r
            else:
                pair_E, dE_dr = np.sign(s) * r ** (-s), -abs(s) * r ** (-s - 1)
            c = dE_dr / r
        pair_E[k, I] = 0.0
        c[k, I] = 0.0
        return 0.5 * pair_E.sum(), c.sum(axis=1)[:, None] * X[I] - c @ X

    out = _blocks_parallel(n, block, work)
    return sum(e for e, _ in out), np.vstack([g for _, g in out])


def riesz_energy(X, s):
    """(energy, gradient) of the Riesz s-energy, chunked for large n."""
    return (_riesz_energy_and_grad_chunked if len(X) >= CHUNK_FROM
            else _riesz_energy_and_grad)(X, s)


def _projective_riesz_energy_and_grad(X, s, eps=1e-15):
    """E = sum_{i != j} (1 - <x_i, x_j>^2)^(-s/2) (s > 0; log for s = 0) and its gradient."""
    n = len(X)
    G = X @ X.T
    u = np.clip(1.0 - G ** 2, eps, None)             # sin^2 of the angles
    off = ~np.eye(n, dtype=bool)
    if s == 0:
        pair_E, coef = -0.5 * np.log(u), G / u
    else:
        pair_E, coef = np.sign(s) * u ** (-s / 2), abs(s) * G * u ** (-s / 2 - 1)
    coef[~off] = 0.0
    return pair_E[off].sum(), 2.0 * coef @ X


def _projective_riesz_energy_and_grad_chunked(X, s, eps=1e-15, block=CHUNK_ROWS):
    """Same as _projective_riesz_energy_and_grad with O(block * n) memory."""
    n = len(X)

    def work(I):
        k = np.arange(len(I))
        G = X[I] @ X.T
        u = 1.0 - G * G
        np.maximum(u, eps, out=u)
        if s == 1:
            pair_E = 1.0 / np.sqrt(u)
            coef = G * pair_E / u
        elif s == 0:
            pair_E, coef = -0.5 * np.log(u), G / u
        else:
            pair_E, coef = np.sign(s) * u ** (-s / 2), abs(s) * G * u ** (-s / 2 - 1)
        pair_E[k, I] = 0.0
        coef[k, I] = 0.0
        return pair_E.sum(), 2.0 * coef @ X

    out = _blocks_parallel(n, block, work)
    return sum(e for e, _ in out), np.vstack([g for _, g in out])


def projective_riesz_energy(X, s):
    """(energy, gradient) of the projective Riesz energy, chunked for large n."""
    return (_projective_riesz_energy_and_grad_chunked if len(X) >= CHUNK_FROM
            else _projective_riesz_energy_and_grad)(X, s)


def _minimize_on_sphere(energy, n, d, s, n_restarts, max_iter, tol, seed, x0):
    """L-BFGS on unconstrained Y with points X = Y / |Y|; best of n_restarts random starts
    (or a single start x0). Returns (X, energy)."""
    rng = np.random.default_rng(seed)
    opts = {"maxiter": max_iter, "ftol": tol, "gtol": 1e-10}
    if x0 is not None:
        n_restarts = 1

    def fun(y):
        Y = y.reshape(n, d)
        norms = np.linalg.norm(Y, axis=1, keepdims=True)
        X = Y / norms
        E, G = energy(X, s)
        G_tan = G - np.sum(G * X, axis=1, keepdims=True) * X
        return E, (G_tan / norms).ravel()

    best_X, best_E = None, np.inf
    for _ in range(n_restarts):
        y0 = (np.asarray(x0, float) if x0 is not None else rng.normal(size=(n, d))).ravel()
        res = minimize(fun, y0, jac=True, method="L-BFGS-B", options=opts)
        Y = res.x.reshape(n, d)
        X = Y / np.linalg.norm(Y, axis=1, keepdims=True)
        E, _ = energy(X, s)
        if E < best_E:
            best_X, best_E = X, E
    return best_X, best_E


def riesz_minimize(n, d, s, n_restarts=5, max_iter=10000, tol=1e-12, seed=None, x0=None):
    """n points on S^{d-1} that (locally) minimize the Riesz s-energy sum_{i != j} |x_i - x_j|^-s.
    Returns (X, energy)."""
    return _minimize_on_sphere(riesz_energy, n, d, s, n_restarts, max_iter, tol, seed, x0)


def projective_riesz_minimize(n, d, s, n_restarts=5, max_iter=10000, tol=1e-12, seed=None,
                              x0=None):
    """n unit vectors (lines) in R^d that (locally) minimize
    sum_{i != j} (1 - <x_i, x_j>^2)^(-s/2). Returns (X, energy)."""
    return _minimize_on_sphere(projective_riesz_energy, n, d, s, n_restarts, max_iter, tol,
                               seed, x0)


# ---------------------------------------------------------------------------
# Spherical sliced Wasserstein minimizers (Bonet et al., "Spherical Sliced-Wasserstein",
# ICLR 2023): point sets minimizing SSW_2^2 between their empirical measure and Unif(S^{d-1})
# ---------------------------------------------------------------------------

def ssw2_unif(X, U):
    """SSW_2^2(mu_X, Unif) on the great circles U (L, d, 2) and its gradient in X (n, d).

    Each point is projected to the circle coordinate t = (pi + atan2(-z_2, -z_1)) / (2 pi),
    z = U^T x; the circular W_2^2 to the uniform measure of the sorted t is
    mean(t^2) - mean(t)^2 + (1/n^2) sum_i (n + 1 - 2i) t_i + 1/12.
    Returns (mean over the L circles, gradient).
    """
    n, d = X.shape
    L = len(U)
    Um = U.transpose(1, 0, 2).reshape(d, 2 * L)
    Z = (X @ Um).reshape(n, L, 2).transpose(1, 0, 2)
    t = (np.pi + np.arctan2(-Z[..., 1], -Z[..., 0])) / (2 * np.pi)
    order = np.argsort(t, axis=1)
    ts = np.take_along_axis(t, order, axis=1)
    m = ts.mean(axis=1, keepdims=True)
    c = (n + 1 - 2 * np.arange(1, n + 1)) / n ** 2
    W = (ts ** 2).mean(1) - m[:, 0] ** 2 + ts @ c + 1 / 12
    gs = 2 * (ts - m) / n + c
    g = np.empty_like(gs)
    np.put_along_axis(g, order, gs, axis=1)
    r2 = np.maximum(Z[..., 0] ** 2 + Z[..., 1] ** 2, 1e-300)
    dz = np.stack([-Z[..., 1], Z[..., 0]], axis=-1) / (2 * np.pi * r2[..., None])
    A = (g[..., None] * dz).transpose(1, 0, 2).reshape(n, 2 * L)
    return W.mean(), A @ Um.T / L


def random_great_circles(L, d, rng):
    """L uniformly random great circles, as (L, d, 2) orthonormal pairs."""
    Q, R = np.linalg.qr(rng.standard_normal((L, d, 2)))
    return Q * np.sign(np.diagonal(R, axis1=-2, axis2=-1))[:, None, :]


def ssw_minimize(n, d, n_iter=2000, n_proj=500, lr=32.0, seed=None, x0=None, eval_proj=20000):
    """n points on S^{d-1} minimizing SSW_2^2 to the uniform distribution by Riemannian
    gradient descent (n_proj new random great circles per step, step lr * n * cosine decay).
    Returns (X, SSW_2^2 of X on eval_proj fixed random great circles)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) if x0 is None else np.array(x0, dtype=float)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    for k in range(n_iter):
        _, G = ssw2_unif(X, random_great_circles(n_proj, d, rng))
        G -= np.sum(G * X, axis=1, keepdims=True) * X
        X = X - lr * n * 0.5 * (1 + np.cos(np.pi * k / n_iter)) * G
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    E = random_great_circles(eval_proj, d, np.random.default_rng(12345))
    return X, np.mean([ssw2_unif(X, E[i:i + 1000])[0] for i in range(0, eval_proj, 1000)])


# ---------------------------------------------------------------------------
# Spiral (d = 3)
# ---------------------------------------------------------------------------

def generalized_spiral(n):
    """Generalized spiral points on S^2 (Rakhmanov, Saff & Zhou)."""
    i = np.arange(1, n + 1)
    theta = np.arccos(1 - (2 * i - 1) / n)
    phi = np.mod(1.8 * np.sqrt(n) * theta, 2 * np.pi)
    return np.column_stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                            np.cos(theta)])


# ---------------------------------------------------------------------------
# Classical spherical designs
# ---------------------------------------------------------------------------

def icosahedron():
    """The 12 vertices of the regular icosahedron (an antipodal 5-design on S^2)."""
    phi = (1 + np.sqrt(5)) / 2
    V = []
    for a in (-1, 1):
        for b in (-phi, phi):
            V += [(0, a, b), (a, b, 0), (b, 0, a)]
    X = np.array(V, dtype=float)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def dodecahedron():
    """The 20 vertices of the regular dodecahedron (an antipodal 5-design on S^2)."""
    phi = (1 + np.sqrt(5)) / 2
    V = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    for a in (-1 / phi, 1 / phi):
        for b in (-phi, phi):
            V += [(0, a, b), (a, b, 0), (b, 0, a)]
    X = np.array(V, dtype=float)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def dn_roots(n):
    """The 2n(n-1) roots of D_n, normalized: an antipodal 3-design on S^{n-1} (5-design for n = 4)."""
    R = []
    for i, j in combinations(range(n), 2):
        for si in (-1, 1):
            for sj in (-1, 1):
                v = np.zeros(n)
                v[i], v[j] = si, sj
                R.append(v)
    return np.array(R) / np.sqrt(2)


def d4_roots():
    """The 24 roots of D_4 (vertices of the 24-cell): an antipodal 5-design on S^3."""
    return dn_roots(4)


def e8_roots():
    """The 240 roots of E_8, normalized: an antipodal 7-design on S^7."""
    R = []
    for i, j in combinations(range(8), 2):
        for si, sj in product((-1, 1), repeat=2):
            v = np.zeros(8)
            v[i], v[j] = si, sj
            R.append(v)
    for s in product((-0.5, 0.5), repeat=8):
        if sum(x < 0 for x in s) % 2 == 0:
            R.append(np.array(s))
    X = np.array(R)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def e7_roots():
    """The 126 roots of E_7 in R^7 (the E_8 roots orthogonal to (e_1 + e_2)/sqrt 2):
    an antipodal 5-design on S^6."""
    X8 = e8_roots()
    r = np.zeros(8)
    r[:2] = 1 / np.sqrt(2)
    X = X8[np.abs(X8 @ r) < 1e-12]
    B = np.linalg.svd(np.eye(8) - np.outer(r, r))[0][:, :7]
    return X @ B


def remove_antipodal(X, tol=1e-9):
    """Keep one point of each antipodal pair: point i is dropped if -x_i appears earlier."""
    G = X @ X.T
    keep = np.ones(len(X), dtype=bool)
    for i in range(len(X)):
        if np.flatnonzero(keep[:i] & (G[i, :i] < -1 + tol)).size:
            keep[i] = False
    return X[keep]


def rotated_icosahedra(n, randomize_first=False, seed=None):
    """6 * floor(n / 6) points on S^2: whole randomly rotated icosahedra, antipodes removed
    (6 of the 12 vertices per copy). randomize_first also rotates the first copy."""
    rng = np.random.default_rng(seed)
    base = icosahedron()
    copies = []
    for k in range(max(1, n // 6)):
        if k == 0 and not randomize_first:
            copies.append(base)
        else:
            copies.append(base @ Rotation.random(random_state=rng).as_matrix().T)
    return remove_antipodal(np.vstack(copies))[:n]


def rotated_designs(n, base, randomize_first=False, seed=None):
    """At most n points: whole randomly rotated copies of the antipodal design `base` (N
    points), antipodes removed, i.e. (N/2) * floor(n / (N/2)) points (one copy truncated to
    n points if n < N/2). randomize_first also rotates the first copy."""
    rng = np.random.default_rng(seed)
    base = np.asarray(base, dtype=float)
    d = base.shape[1]

    def copy(k):
        if k == 0 and not randomize_first:
            return base
        return base @ haar_orthogonal(1, d, rng)[0].T

    half = len(base) // 2
    return remove_antipodal(np.vstack([copy(k) for k in range(max(1, n // half))]))[:n]


# ---------------------------------------------------------------------------
# Numerical search for spherical t-designs
# ---------------------------------------------------------------------------

def _gegenbauer_normalized(l, d, x):
    """G_l(x) = C_l^lam(x) / C_l^lam(1), lam = (d - 2) / 2, and its derivative."""
    if d == 2:
        return eval_chebyt(l, x), l * eval_chebyu(l - 1, x)
    lam = (d - 2) / 2
    c1 = eval_gegenbauer(l, lam, 1.0)
    return (eval_gegenbauer(l, lam, x) / c1,
            2 * lam * eval_gegenbauer(l - 1, lam + 1, x) / c1)


def design_energy(X, t):
    """A_t(X) = N^-2 sum_{l=1}^t sum_{i,j} G_l(<x_i, x_j>) >= 0, zero exactly for t-designs.
    Returns (A_t, gradient)."""
    N, d = X.shape
    Gram = np.clip(X @ X.T, -1.0, 1.0)
    E, coef = 0.0, np.zeros_like(Gram)
    for l in range(1, t + 1):
        G, dG = _gegenbauer_normalized(l, d, Gram)
        E += G.sum()
        coef += dG
    return E / N ** 2, 2 * coef @ X / N ** 2


def design_error(X, t):
    """Per-degree residuals N^-2 sum_{i,j} G_l(<x_i, x_j>), l = 1..t (the mean square
    integration error of a unit-norm degree-l harmonic over random rotations of X)."""
    N, d = X.shape
    Gram = np.clip(X @ X.T, -1.0, 1.0)
    return np.array([_gegenbauer_normalized(l, d, Gram)[0].sum() / N ** 2
                     for l in range(1, t + 1)])


def _monomial_exponents(d, k):
    rows = []
    for c in combinations_with_replacement(range(d), k):
        a = np.zeros(d, dtype=int)
        np.add.at(a, list(c), 1)
        rows.append(a)
    return np.array(rows, dtype=int).reshape(-1, d)


def _sphere_monomial_moments(alpha, d):
    """Exact averages of x^alpha over the uniform measure on S^{d-1}."""
    k = alpha.sum(axis=1)
    logm = (gammaln(d / 2) - gammaln(d / 2 + k / 2)
            + np.sum(gammaln((alpha + 1) / 2) - gammaln(0.5), axis=1))
    return np.where(np.all(alpha % 2 == 0, axis=1), np.exp(logm), 0.0)


def design_conditions(d, t, antipodal):
    """Exponents and targets of the moment equations of a t-design (degrees t and t - 1 span
    all degrees <= t on the sphere; only the top even degree for antipodal sets)."""
    degrees = [t - (t % 2)] if antipodal else [k for k in (t, t - 1) if k >= 1]
    alpha = np.vstack([_monomial_exponents(d, k) for k in degrees if k >= 1])
    return alpha, _sphere_monomial_moments(alpha, d)


def moment_residual(Y, alpha, target, jac=True):
    """Residuals mean_i u_i^alpha - E[x^alpha], u_i = y_i / |y_i|, and the Jacobian in Y."""
    N, d = Y.shape
    K = len(target)
    norms = np.linalg.norm(Y, axis=1, keepdims=True)
    U = Y / norms
    J = np.empty((K, N * d)) if jac else None
    r = -target.astype(float)
    chunk = max(1, int(2e7 // (K * d)))
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        Uc = U[i0:i1]
        P = Uc[:, None, :] ** alpha[None]
        r += np.prod(P, axis=2).sum(axis=0) / N
        if not jac:
            continue
        ones = np.ones(P.shape[:2] + (1,))
        pre = np.cumprod(np.concatenate([ones, P[:, :, :-1]], axis=2), axis=2)
        rev = P[:, :, ::-1]
        suf = np.cumprod(np.concatenate([ones, rev[:, :, :-1]], axis=2), axis=2)[:, :, ::-1]
        dP = np.where(alpha[None] > 0,
                      alpha[None] * Uc[:, None, :] ** np.maximum(alpha[None] - 1, 0), 0.0)
        Ju = dP * pre * suf / N
        s = np.einsum("nkd,nd->nk", Ju, Uc)
        Jy = (Ju - s[..., None] * Uc[:, None, :]) / norms[i0:i1, :, None]
        J[:, i0 * d:i1 * d] = Jy.transpose(1, 0, 2).reshape(K, (i1 - i0) * d)
    return r, J


def _gauss_newton_polish(Y, alpha, target, max_iter=50, tol=1e-14):
    """Minimum-norm Gauss-Newton on the moment equations, with step halving."""
    r, J = moment_residual(Y, alpha, target)
    err = np.abs(r).max()
    for _ in range(max_iter):
        if err < tol:
            break
        step = np.linalg.lstsq(J, -r, rcond=None)[0].reshape(Y.shape)
        lam = 1.0
        while lam > 1e-4:
            Y_new = Y + lam * step
            Y_new /= np.linalg.norm(Y_new, axis=1, keepdims=True)
            r_new, _ = moment_residual(Y_new, alpha, target, jac=False)
            if np.linalg.norm(r_new) < np.linalg.norm(r):
                break
            lam /= 2
        else:
            break
        Y = Y_new
        r, J = moment_residual(Y, alpha, target)
        err = np.abs(r).max()
    return Y, err


def min_design_size(d, t=5, antipodal=False):
    """Counting bound: smallest N for which a generic t-design on S^{d-1} can exist (free
    parameters N(d-1) - d(d-1)/2 >= number of conditions). Even for antipodal sets."""
    gauge = d * (d - 1) // 2
    if antipodal:
        te = t - (t % 2)
        return 2 * ceil((comb(d + te - 1, te) - 1 + gauge) / (d - 1))
    conditions = comb(d + t - 1, t) + comb(d + t - 2, t - 1) - 1
    return ceil((conditions + gauge) / (d - 1))


def design_moment_error(X, t):
    """Max |mean_i x_i^alpha - E[x^alpha]| over the monomials of degrees t and t - 1:
    a machine-precision check that X is a t-design (~1e-15 if it is)."""
    alpha, target = design_conditions(X.shape[1], t, antipodal=False)
    return np.abs(moment_residual(X, alpha, target, jac=False)[0]).max()


def _find_design(M, d, t, antipodal, n_restarts, seed, tol, lbfgs_iter):
    """L-BFGS on design_energy from random starts, then Gauss-Newton on the moment equations.
    Antipodal designs optimize M free points U, X = [U; -U]."""
    rng = np.random.default_rng(seed)
    alpha, target = design_conditions(d, t, antipodal)
    expand = (lambda U: np.vstack([U, -U])) if antipodal else (lambda U: U)

    def fun(y):
        Y = y.reshape(M, d)
        norms = np.linalg.norm(Y, axis=1, keepdims=True)
        U = Y / norms
        E, G = design_energy(expand(U), t)
        if antipodal:
            G = G[:M] - G[M:]
        G_tan = G - np.sum(G * U, axis=1, keepdims=True) * U
        return E, (G_tan / norms).ravel()

    best_X, best_err = None, np.inf
    for _ in range(n_restarts):
        res = minimize(fun, rng.normal(size=(M, d)).ravel(), jac=True, method="L-BFGS-B",
                       options={"maxiter": lbfgs_iter, "ftol": 1e-16, "gtol": 1e-14})
        U = res.x.reshape(M, d)
        U, _ = _gauss_newton_polish(U / np.linalg.norm(U, axis=1, keepdims=True), alpha, target)
        X = expand(U)
        err = design_moment_error(X, t)
        if err < best_err:
            best_X, best_err = X, err
        if best_err < tol:
            break
    return best_X, best_err


def spherical_design(N, d=3, t=5, n_restarts=20, seed=None, tol=1e-12, lbfgs_iter=3000):
    """Numerical spherical t-design with N points on S^{d-1}. Returns (X, moment error)."""
    return _find_design(N, d, t, False, n_restarts, seed, tol, lbfgs_iter)


def antipodal_spherical_design(M, d=3, t=5, n_restarts=20, seed=None, tol=1e-12,
                               lbfgs_iter=3000):
    """Numerical antipodal t-design {+-y_1, ..., +-y_M} on S^{d-1} (odd degrees hold by
    symmetry). Returns (X, moment error), X of shape (2M, d) ordered as [Y; -Y]."""
    return _find_design(M, d, t, True, n_restarts, seed, tol, lbfgs_iter)


# ---------------------------------------------------------------------------
# Weighted rules
# ---------------------------------------------------------------------------

_PRIMITIVE_POLY = {4: 0b10011, 5: 0b100101, 6: 0b1000011, 7: 0b10001001, 8: 0b100011101}


def bch_orthogonal_array(k):
    """Binary orthogonal array of strength 4 with k <= 255 columns, (2^(2m), k) of 0/1: the
    dual of the double-error-correcting BCH code of length 2^m - 1, first k coordinates."""
    m = max(4, int(np.ceil(np.log2(k + 1))))
    poly, q = _PRIMITIVE_POLY[m], 2 ** m
    exp = np.zeros(2 * q, dtype=np.int64)
    log = np.zeros(q, dtype=np.int64)
    v = 1
    for i in range(q - 1):
        exp[i] = v
        log[v] = i
        v <<= 1
        if v & q:
            v ^= poly
    exp[q - 1:2 * (q - 1)] = exp[:q - 1]

    def mul(a, b):
        return np.where((a == 0) | (b == 0), 0, exp[(log[a] + log[b]) % (q - 1)])

    def trace(y):
        t, z = np.zeros_like(y), y.copy()
        for _ in range(m):
            t ^= z
            z = mul(z, z)
        return t

    a = np.arange(q)[:, None]
    xj = exp[np.arange(k)][None, :]
    TA = trace(mul(a, xj))
    TB = trace(mul(a, mul(xj, mul(xj, xj))))
    return (TA[:, None, :] ^ TB[None, :, :]).reshape(q * q, k).astype(np.int8)


def degree5_rule(d):
    """Positive-weight cubature on S^{d-1} exact for even polynomials of degree <= 5: the d
    basis vectors (total weight 2/(d+2)) and the rows of a strength-4 orthogonal array as
    sign vectors / sqrt(d) (total weight d/(d+2)). Returns (X, w), w summing to 1."""
    S = 1.0 - 2.0 * bch_orthogonal_array(d)
    X = np.vstack([np.eye(d), S / np.sqrt(d)])
    w = np.concatenate([np.full(d, 2 / (d + 2) / d), np.full(len(S), d / (d + 2) / len(S))])
    return X, w


def rotated_weighted_rule(n, X, w, seed=None):
    """floor(n / len(X)) (at least 1) independently Haar-rotated copies of the weighted rule
    (X, w), each copy with total weight 1/copies. Returns (points, weights)."""
    rng = np.random.default_rng(seed)
    k = max(1, n // len(X))
    Qs = haar_orthogonal(k, X.shape[1], rng)
    return np.vstack([X @ Q.T for Q in Qs]), np.tile(w, k) / k


def halve_if_antipodal(X, w, tol=1e-9):
    """If the rule is antipodally symmetric with equal weights on x and -x, keep one node per
    pair and double its weight (exact for even integrands such as the SW integrand).
    Returns (X, w, halved)."""
    G = X @ X.T
    partner = np.argmin(G, axis=1)
    sym = (np.all(G[np.arange(len(X)), partner] < -1 + tol)
           and np.allclose(w, w[partner], rtol=1e-9, atol=1e-15))
    if not sym:
        return X, w, False
    keep = np.ones(len(X), dtype=bool)
    for i in range(len(X)):
        if keep[i]:
            keep[partner[i]] = False
    return X[keep], 2 * w[keep], True


# Lebedev rules (Lebedev & Laikov 1999), tabulated in scipy.integrate.lebedev_rule (SciPy >= 1.15).
LEBEDEV_PRECISIONS = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35,
                      41, 47, 53, 59, 65, 71, 77, 83, 89, 95, 101, 107, 113, 119, 125, 131)
LEBEDEV_SIZES = (6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434,
                 590, 770, 974, 1202, 1454, 1730, 2030, 2354, 2702, 3074, 3470, 3890,
                 4334, 4802, 5294, 5810)
LEBEDEV_NEGATIVE = (13, 25, 27)       # rules with some negative weights


def lebedev_quadrature(precision, half=False, randomize=False, seed=None):
    """Lebedev rule on S^2 exact for polynomials of degree <= precision. half: one node per
    antipodal pair, weight doubled (exact for even functions). randomize: Haar rotation.
    Returns (X, w), w summing to 1."""
    from scipy.integrate import lebedev_rule
    if precision not in LEBEDEV_PRECISIONS:
        raise ValueError(f"precision {precision} not available; choose from {LEBEDEV_PRECISIONS}")
    x, w = lebedev_rule(precision)
    X = np.asarray(x, dtype=float).T
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    if half:
        G = X @ X.T
        keep = np.ones(len(X), dtype=bool)
        for i in range(len(X)):
            if keep[i]:
                keep[np.flatnonzero(G[i, i + 1:] < -1 + 1e-12) + i + 1] = False
        if keep.sum() * 2 != len(X):
            raise RuntimeError("Lebedev rule is not antipodally symmetric")
        X, w = X[keep], 2 * w[keep]
    if randomize:
        X = X @ haar_orthogonal(1, 3, np.random.default_rng(seed))[0].T
    return X, w


def lebedev_precision_for(n, half=False, positive_only=True):
    """Highest Lebedev precision whose (half) rule has at most n nodes."""
    best = None
    for prec, size in zip(LEBEDEV_PRECISIONS, LEBEDEV_SIZES):
        if positive_only and prec in LEBEDEV_NEGATIVE:
            continue
        if (size // 2 if half else size) <= n:
            best = prec
    if best is None:
        raise ValueError(f"no Lebedev rule with <= {n} nodes")
    return best


# ---------------------------------------------------------------------------
# Icosahedrally invariant quadratures on S^2 (Ahrens & Beylkin, Proc. R. Soc. A 2009)
#
# Nodes are unions of orbits of the icosahedral rotation group I (order 60): generic orbits
# (60 points; free generator and weight) and optionally the special orbits of vertices (12),
# face centers (20) and edge midpoints (30). An I-invariant rule is exact for all harmonics
# of degree <= N once it is exact for the I-invariant ones (about 60x fewer). The system is
# solved by Levenberg-Marquardt from random starts, with positive weights w = v^2.
# ---------------------------------------------------------------------------

def icosahedral_group():
    """The 60 rotation matrices of the symmetry group of icosahedron()."""
    phi = (1 + np.sqrt(5)) / 2
    v = np.array([0, 1, phi]) / np.linalg.norm([0, 1, phi])
    f = np.array([0, 1, phi]) + np.array([0, -1, phi]) + np.array([phi, 0, 1])
    f /= np.linalg.norm(f)
    gens = [Rotation.from_rotvec(2 * np.pi / 5 * v).as_matrix(),
            Rotation.from_rotvec(2 * np.pi / 3 * f).as_matrix()]
    group, keys, frontier = [np.eye(3)], {tuple(np.round(np.eye(3), 8).ravel())}, [np.eye(3)]
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                m = h @ g
                k = tuple(np.round(m, 8).ravel())
                if k not in keys:
                    keys.add(k)
                    group.append(m)
                    new.append(m)
        frontier = new
    G = np.array(group)
    assert len(G) == 60, len(G)
    return G


def _orbit(p, G, dedupe=False):
    X = np.einsum("gij,j->gi", G, p / np.linalg.norm(p))
    if dedupe:
        _, idx = np.unique(np.round(X, 8), axis=0, return_index=True)
        X = X[np.sort(idx)]
    return X


def icosahedral_special_orbits():
    """Special orbits of I: vertices (12), face centers (20), edge midpoints (30)."""
    G = icosahedral_group()
    V = icosahedron()
    Gram = V @ V.T
    adjacent = lambda i, j: abs(Gram[i, j] - 1 / np.sqrt(5)) < 1e-9
    a = next(j for j in range(1, 12) if adjacent(0, j))
    b = next(j for j in range(1, 12) if adjacent(0, j) and adjacent(a, j))
    return {12: _orbit(V[0], G, dedupe=True),
            20: _orbit(V[0] + V[a] + V[b], G, dedupe=True),
            30: _orbit(V[0] + V[a], G, dedupe=True)}


def _real_harmonics(X, N):
    """Real orthonormal spherical harmonics of degree 0..N at X (n, 3): ((N+1)^2, n)."""
    from scipy.special import sph_harm_y
    polar = np.arccos(np.clip(X[:, 2], -1, 1))
    azim = np.arctan2(X[:, 1], X[:, 0])
    rows = []
    for l in range(N + 1):
        m = np.arange(0, l + 1)[:, None]
        Y = sph_harm_y(l, m, polar[None, :], azim[None, :])
        rows += [Y[:1].real, np.sqrt(2) * Y[1:].real, np.sqrt(2) * Y[1:].imag]
    return np.vstack(rows)


def _n_invariant_harmonics(l):
    """Number of I-invariant harmonics of degree l: coefficient of t^l in the Molien series
    (1 + t^15) / ((1 - t^6)(1 - t^10))."""
    count = lambda k: sum(1 for b in range(k // 10 + 1) if (k - 10 * b) % 6 == 0) if k >= 0 else 0
    return count(l) + count(l - 15)


def quadrature_error(X, w, N):
    """Max |sum_i w_i Y(x_i) - mean of Y| over all harmonics Y of degree <= N on S^2."""
    target = np.zeros((N + 1) ** 2)
    target[0] = 1 / np.sqrt(4 * np.pi)
    return np.abs(_real_harmonics(X, N) @ w - target).max()


def _legendre_all(x, N):
    """P_0..P_N and their derivatives at x: arrays (N+1, *x.shape)."""
    P = np.empty((N + 1,) + x.shape)
    dP = np.zeros_like(P)
    P[0] = 1.0
    if N >= 1:
        P[1] = x
        dP[1] = 1.0
    for l in range(1, N):
        P[l + 1] = ((2 * l + 1) * x * P[l] - l * P[l - 1]) / (l + 1)
        dP[l + 1] = dP[l - 1] + (2 * l + 1) * P[l]
    return P, dP


def ahrens_beylkin_quadrature(N, n_restarts=10, seed=None, tol=1e-12, max_extra=3,
                              analytic_jac=False):
    """Icosahedrally invariant quadrature on S^2 exact for polynomials of degree <= N, with
    positive weights. Tries orbit configurations in increasing node count and returns the
    first that solves the invariant conditions to tol. Returns (X, w, err), w summing to 1.

    Conditions: for an I-invariant rule, exactness at degree l >= 1 is equivalent to
    Q(P_l(<., z_j>)) = 0 at d_l generic points z_j (d_l = number of invariant harmonics of
    degree l), plus sum of weights = 1; the result is checked on the full harmonic basis.
    The rules in points/ahrens_beylkin were built with the default settings (seed 0).
    """
    G = icosahedral_group()
    special = icosahedral_special_orbits()
    rng = np.random.default_rng(seed)
    g = len(G)
    sizes_special = tuple(sorted(special))

    zrng = np.random.default_rng(12345)              # test functions: zonal, fixed centers
    tests = [(l, z / np.linalg.norm(z)) for l in range(1, N + 1)
             for z in zrng.normal(size=(_n_invariant_harmonics(l), 3))]
    t_deg = np.array([l for l, _ in tests])
    t_pts = np.array([z for _, z in tests]).reshape(-1, 3)
    t_scale = np.sqrt(2 * t_deg + 1)
    m = len(tests) + 1

    configs = []                                     # (nodes, generic orbits, special orbits)
    for k in range(0, (N + 1) ** 2 // g + 3):
        for r in range(len(sizes_special) + 1):
            for S in combinations(sizes_special, r):
                if m <= 3 * k + len(S) <= m + max_extra + 2:
                    configs.append((g * k + sum(S), k, S))
    configs.sort()

    def orbit_tests(X):
        return t_scale * eval_legendre(t_deg[:, None], np.clip(t_pts @ X.T, -1, 1)).sum(axis=1)

    special_tests = {s: orbit_tests(special[s]) for s in special}

    def assemble(params, k, S):
        P, v = params[:3 * k].reshape(k, 3), params[3 * k:]
        X = [_orbit(p, G) for p in P] + [special[s] for s in S]
        sizes = [g] * k + list(S)
        w = np.concatenate([np.full(n, vi ** 2) for n, vi in zip(sizes, v)])
        return np.vstack(X) if X else np.zeros((0, 3)), w

    def residual(params, k, S):
        P, v = params[:3 * k].reshape(k, 3), params[3 * k:]
        r = np.zeros(m)
        r[0] = sum(n * vi ** 2 for n, vi in zip([g] * k + list(S), v)) - 1.0
        for p, vi in zip(P, v[:k]):
            r[1:] += vi ** 2 * orbit_tests(_orbit(p, G))
        for s, vi in zip(S, v[k:]):
            r[1:] += vi ** 2 * special_tests[s]
        return r

    sel = (t_deg[:, None] == np.arange(N + 1)[None, :]).T[:, :, None]

    def jacobian(params, k, S):
        P, v = params[:3 * k].reshape(k, 3), params[3 * k:]
        J = np.zeros((m, len(params)))
        for o, (n, vi) in enumerate(zip([g] * k + list(S), v)):
            J[0, 3 * k + o] = 2 * n * vi
        for o, (p, vi) in enumerate(zip(P, v[:k])):
            nrm = np.linalg.norm(p)
            ph = p / nrm
            C = np.clip(t_pts @ (G @ ph).T, -1, 1)
            Pl, dPl = _legendre_all(C, N)
            J[1:, 3 * k + o] = 2 * vi * t_scale * (Pl * sel).sum(0).sum(1)
            dC = (np.einsum("hji,tj->thi", G, t_pts) - C[:, :, None] * ph) / nrm
            J[1:, 3 * o:3 * o + 3] = vi ** 2 * t_scale[:, None] * np.einsum(
                "th,thi->ti", (dPl * sel).sum(0), dC)
        for s_i, (s, vi) in enumerate(zip(S, v[k:])):
            J[1:, 3 * k + k + s_i] = 2 * vi * special_tests[s]
        return J

    for n_nodes, k, S in configs:
        n_orb = k + len(S)
        for _ in range(n_restarts):
            v0 = np.full(n_orb, 1 / np.sqrt(n_nodes))
            p0 = np.concatenate([rng.normal(size=3 * k), v0 * (1 + 0.1 * rng.normal(size=n_orb))])
            sol = least_squares(residual, p0, args=(k, S), method="trf",
                                jac=jacobian if analytic_jac else "2-point",
                                xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000)
            X, w = assemble(sol.x, k, S)
            err = quadrature_error(X, w, N)
            if err < tol:
                return X, w, err
    raise RuntimeError(f"no invariant quadrature of degree {N} found")
