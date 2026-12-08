"""Sliced Wasserstein estimators: SW_p^p = E_theta W_p^p(theta # mu, theta # nu), estimated
by a (weighted) average over a set of directions theta."""
import numpy as np
from scipy.special import gamma, hyp1f1, ndtr


def _normalize(theta):
    theta = np.asarray(theta, dtype=float)
    return theta / np.linalg.norm(theta, axis=1, keepdims=True)


def wp_pow_1d_gaussians(mu, delta, p):
    """W_p^p between N(a, s1^2) and N(b, s2^2) with mu = a - b, delta = s1 - s2: the quantiles
    differ by mu + delta Z, so W_p^p = E|mu + delta Z|^p (exact for every p > 0)."""
    mu, delta = np.broadcast_arrays(np.asarray(mu, float), np.abs(np.asarray(delta, float)))
    if p == 2:
        return mu ** 2 + delta ** 2
    out = np.abs(mu) ** p
    nz = delta > 1e-300 * (1 + np.abs(mu))
    m, s = mu[nz], delta[nz]
    if p == 1:                                         # folded normal mean
        out[nz] = (s * np.sqrt(2 / np.pi) * np.exp(-m ** 2 / (2 * s ** 2))
                   + m * (1 - 2 * ndtr(-m / s)))
    else:
        # E|N(m, s^2)|^p = s^p 2^(p/2) Gamma((p+1)/2) / sqrt(pi) e^-x 1F1((p+1)/2; 1/2; x),
        # x = m^2 / (2 s^2); Gauss-Hermite where the kink is far from the Gaussian mass
        x = m ** 2 / (2 * s ** 2)
        far = np.abs(m) > 12 * s
        val = np.empty_like(m)
        c = 2 ** (p / 2) * gamma((p + 1) / 2) / np.sqrt(np.pi)
        val[~far] = s[~far] ** p * c * np.exp(-x[~far]) * hyp1f1((p + 1) / 2, 0.5, x[~far])
        z, w = np.polynomial.hermite_e.hermegauss(80)
        val[far] = np.abs(m[far, None] + s[far, None] * z) ** p @ (w / np.sqrt(2 * np.pi))
        out[nz] = val
    return out


def sw_gaussians(theta, m1, S1, m2, S2, p=2, weights=None):
    """SW_p^p between N(m1, S1) and N(m2, S2): closed-form 1D W_p^p averaged over theta
    (weights: optional direction weights, uniform if None)."""
    theta = _normalize(theta)
    mu = theta @ (np.asarray(m1) - np.asarray(m2))
    s1 = np.sqrt(np.einsum("ij,jk,ik->i", theta, S1, theta))
    s2 = np.sqrt(np.einsum("ij,jk,ik->i", theta, S2, theta))
    return np.average(wp_pow_1d_gaussians(mu, s1 - s2, p), weights=weights)


def _wp_pow_1d_batch(PX, PY, p):
    """Exact 1D W_p^p between uniform empirical measures, one row per direction."""
    n, m = PX.shape[1], PY.shape[1]
    PX = np.sort(PX, axis=1)
    PY = np.sort(PY, axis=1)
    if n == m:
        return np.mean(np.abs(PX - PY) ** p, axis=1)
    t = np.union1d(np.arange(n + 1) / n, np.arange(m + 1) / m)
    mid = (t[:-1] + t[1:]) / 2
    ix = np.minimum((mid * n).astype(int), n - 1)
    iy = np.minimum((mid * m).astype(int), m - 1)
    return (np.abs(PX[:, ix] - PY[:, iy]) ** p) @ np.diff(t)


def sw_empirical(X, Y, theta, p=2, batch=1024, weights=None):
    """SW_p^p between the point clouds X (n, d) and Y (m, d) with the directions theta
    (weights: optional direction weights, uniform if None)."""
    theta = _normalize(theta)
    w = (np.full(len(theta), 1 / len(theta)) if weights is None
         else np.asarray(weights) / np.sum(weights))
    total = 0.0
    for s in range(0, len(theta), batch):
        th = theta[s:s + batch]
        total += _wp_pow_1d_batch((X @ th.T).T, (Y @ th.T).T, p) @ w[s:s + batch]
    return total


def load_point_clouds(path):
    """List of (n_i, 3) float arrays from the ShapeNet .npy file."""
    data = np.load(path, allow_pickle=True)
    if data.dtype == object:
        return [np.asarray(c, dtype=float) for c in data]
    if data.ndim == 3:
        return [c.astype(float) for c in data]
    raise ValueError(f"unexpected array shape {data.shape}")
