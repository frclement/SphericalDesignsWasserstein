"""The direction-set methods compared in the experiments, with their per-run randomization.

Each method is (name, dims, make, prepare):
  * dims    - dimensions where it applies (None = all),
  * make    - make(n, d, rng) -> (theta, weights or None) for one run with budget n,
  * prepare - optional prepare(n, d) -> reason (str) to skip the case, or None.
Every run gets a fresh randomization: random methods use a new seed, fixed sets (spiral,
Riesz, projective Riesz, SSW, Lebedev, Ahrens-Beylkin) get an independent Haar rotation,
and designs are used as whole, independently rotated copies (antipodes removed).

Expensive sets are built once and cached in CACHE_DIR (.npz). The numerical t-designs and
the Ahrens-Beylkin rules used in the paper are read from the points/ folder when present,
so the paper's sets are used exactly without rebuilding them.
"""
import os
import time
import zlib

import numpy as np

import pointsets as ps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POINTS_DIR = os.path.join(ROOT, "points")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
CACHE_DIR = os.environ.get("SW_CACHE_DIR", os.path.join(ROOT, "cache"))

MASTER_SEED = 0               # run seeds derive from it (run_seed)
CACHE_SEED = 0                # seed of the cached sets (Riesz, SSW, designs, Ahrens-Beylkin)
RIESZ_S = 1                   # Riesz parameter s
PROJ_RIESZ_S = 1              # projective Riesz parameter s
DESIGN_T = 5                  # strength of the main rotated designs
EXTRA_DESIGN_TS = {7: {3, 4, 5, 7, 8}, 11: {3}}   # higher-strength designs: t -> dimensions
DESIGN_MAX_SIZE = 5000        # equal-weight designs larger than this are not searched
SSW_ITERS, SSW_PROJ, SSW_LR = 2000, 500, 32.0

MC = "Random (MC)"
RIESZ = f"Riesz s={RIESZ_S}"
PROJ_RIESZ = f"Proj. Riesz s={PROJ_RIESZ_S}"
DESIGN = f"Rot. {DESIGN_T}-design"
E7_NAME, E8_NAME = "Rot. E7 roots (5-design)", "Rot. E8 roots (7-design)"
D4_NAME, D5_NAME = "Rot. D4 roots (5-design)", "Rot. D5 roots (3-design)"


def set_cache_dir(path):
    global CACHE_DIR
    CACHE_DIR = path


def cached(name, build):
    """Arrays saved in CACHE_DIR/name.npz, or build() (a dict of arrays), saved there."""
    path = os.path.join(CACHE_DIR, name + ".npz")
    if os.path.exists(path):
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    t0 = time.time()
    out = build()
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(path, **out)
    print(f"    [cache] built {name} in {time.time() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Fixed sets (built once per (n, d), then rotated in each run)
# ---------------------------------------------------------------------------

def riesz_file(d, n, projective=False):
    """points/riesz/riesz_s1_d{d}_n{n}.txt or points/projective_riesz/projriesz_s1_d{d}_n{n}.txt."""
    if projective:
        return os.path.join(POINTS_DIR, "projective_riesz", f"projriesz_s{PROJ_RIESZ_S}_d{d}_n{n}.txt")
    return os.path.join(POINTS_DIR, "riesz", f"riesz_s{RIESZ_S}_d{d}_n{n}.txt")


def riesz_points(n, d):
    """n points minimizing the Riesz s-energy on S^{d-1}: from points/riesz, or built (one
    random start, seed CACHE_SEED) and cached."""
    if os.path.exists(riesz_file(d, n)):
        return np.loadtxt(riesz_file(d, n), ndmin=2)
    return cached(f"riesz_n{n}_d{d}_s{RIESZ_S}_seed{CACHE_SEED}",
                  lambda: {"X": ps.riesz_minimize(n, d, s=RIESZ_S, n_restarts=1,
                                                  seed=CACHE_SEED)[0]})["X"]


def projective_riesz_points(n, d):
    """n lines minimizing the projective Riesz energy in R^d: from points/projective_riesz, or
    built (one random start, seed CACHE_SEED) and cached."""
    if os.path.exists(riesz_file(d, n, projective=True)):
        return np.loadtxt(riesz_file(d, n, projective=True), ndmin=2)
    return cached(f"projriesz_n{n}_d{d}_s{PROJ_RIESZ_S}_seed{CACHE_SEED}",
                  lambda: {"X": ps.projective_riesz_minimize(n, d, s=PROJ_RIESZ_S, n_restarts=1,
                                                             seed=CACHE_SEED)[0]})["X"]


def ssw_points(n, d):
    return cached(f"ssw_n{n}_d{d}_it{SSW_ITERS}_L{SSW_PROJ}_lr{SSW_LR:g}_seed{CACHE_SEED}",
                  lambda: {"X": ps.ssw_minimize(n, d, n_iter=SSW_ITERS, n_proj=SSW_PROJ,
                                                lr=SSW_LR, seed=CACHE_SEED)[0]})["X"]


# Half-size M of the antipodal base designs (2M points, M directions per rotated copy).
# Default: counting bound + 2; d = 3 sizes are the smallest found (and t = 5: dodecahedron).
BASE_DESIGN_M = {(3, 5): 10, (3, 7): 16, (3, 11): 35}


def base_design_M(d, t=DESIGN_T):
    return BASE_DESIGN_M.get((d, t), ps.min_design_size(d, t, antipodal=True) // 2 + 2)


def design_file(d, t, N):
    return os.path.join(POINTS_DIR, "designs", f"design_d{d}_t{t}_N{N}.txt")


def base_design(d, t=DESIGN_T, M=None):
    """Antipodal t-design with 2M points: the dodecahedron for d = 3, t = 5; otherwise the
    numerical design from points/designs, or searched (seed CACHE_SEED) and cached."""
    M = base_design_M(d, t) if M is None else M
    if (d, t, M) == (3, 5, 10):
        return ps.dodecahedron()
    path = design_file(d, t, 2 * M)
    if os.path.exists(path):
        return np.loadtxt(path, ndmin=2)

    def build():
        X, err = ps.antipodal_spherical_design(M, d=d, t=t, seed=CACHE_SEED, n_restarts=3)
        return {"X": X, "err": np.array(err)}
    out = cached(f"design_d{d}_t{t}_M{M}_seed{CACHE_SEED}", build)
    if out["err"] > 1e-10:
        raise RuntimeError(f"no antipodal {t}-design with {2 * M} points found in d={d}")
    return out["X"]


def ahrens_beylkin_file(N):
    return os.path.join(POINTS_DIR, "ahrens_beylkin", f"ahrens_beylkin_N{N}.txt")


def ahrens_beylkin_full(N):
    """Full Ahrens-Beylkin rule of degree N (X, w): from points/ahrens_beylkin, or built
    (seed CACHE_SEED; can take hours for N ~ 75) and cached."""
    path = ahrens_beylkin_file(N)
    if os.path.exists(path):
        A = np.loadtxt(path, ndmin=2)
        return A[:, :3], A[:, 3]

    def build():
        X, w, err = ps.ahrens_beylkin_quadrature(N, seed=CACHE_SEED)
        return {"X": X, "w": w, "err": np.array(err)}
    rule = cached(f"ahrens_beylkin_N{N}_seed{CACHE_SEED}", build)
    return rule["X"], rule["w"]


def ahrens_beylkin_rule(n):
    """Ahrens-Beylkin rule of the largest degree N with at most n directions after halving
    (one node per antipodal pair, weight doubled). Returns (X, w, N)."""
    N = int(np.sqrt(3 * n)) - 1                      # nodes ~ (N + 1)^2 / 3
    while N >= 5:
        try:
            X, w = ahrens_beylkin_full(N)
        except RuntimeError:
            N -= 1
            continue
        X, w, _ = ps.halve_if_antipodal(X, w)
        if len(X) <= n:
            return X, w, N
        N -= 1
    raise RuntimeError(f"no Ahrens-Beylkin rule with <= {n} directions")


# ---------------------------------------------------------------------------
# Per-run randomization
# ---------------------------------------------------------------------------

def _rotate(X, rng):
    return X @ ps.haar_orthogonal(1, X.shape[1], rng)[0].T


def _seed(rng):
    return int(rng.integers(2 ** 32))


def _copies(n, X, w, rng):
    """As many whole, independently rotated copies of the weighted rule (X, w) as fit in n."""
    if n // len(X) <= 1:
        return _rotate(X, rng), w
    return ps.rotated_weighted_rule(n, X, w, seed=_seed(rng))


def _lebedev(n, rng):
    """Half Lebedev rule of the highest positive-weight precision with <= n directions, in
    as many whole rotated copies as fit in n."""
    prec = ps.lebedev_precision_for(n, half=True)
    X, w = ps.lebedev_quadrature(prec, half=True)
    if n // len(X) <= 1:
        return ps.lebedev_quadrature(prec, half=True, randomize=True, seed=_seed(rng))
    return ps.rotated_weighted_rule(n, X, w, seed=_seed(rng))


def _rotated_design(base):
    return lambda n, d, rng: (ps.rotated_designs(n, base=base(d), randomize_first=True,
                                                 seed=_seed(rng)), None)


def _design_prepare(t):
    """Skip a rotated t-design when one copy (M directions) does not fit in n, or when the
    design is too large to search."""
    def prepare(n, d):
        M = base_design_M(d, t)
        if n < M:
            return f"n={n} < {M} directions per copy"
        if 2 * M > DESIGN_MAX_SIZE:
            return f"design size {2 * M} too large to build"
        try:
            base_design(d, t)
        except RuntimeError as e:
            return str(e)
        return None
    return prepare


METHODS = [
    (MC, None, lambda n, d, rng: (rng.normal(size=(n, d)), None), None),
    ("Spiral", {3}, lambda n, d, rng: (_rotate(ps.generalized_spiral(n), rng), None), None),
    ("Rot. icosahedra", {3},
     lambda n, d, rng: (ps.rotated_icosahedra(n, randomize_first=True, seed=_seed(rng)), None),
     None),
    (RIESZ, None, lambda n, d, rng: (_rotate(riesz_points(n, d), rng), None), None),
    (PROJ_RIESZ, None, lambda n, d, rng: (_rotate(projective_riesz_points(n, d), rng), None),
     None),
    ("SSW", None, lambda n, d, rng: (_rotate(ssw_points(n, d), rng), None), None),
    ("Orthonormal frames", None,
     lambda n, d, rng: (ps.orthonormal_sphere_samples(n, d, rng), None), None),
    (DESIGN, None, _rotated_design(lambda d: base_design(d)), _design_prepare(DESIGN_T)),
    (E7_NAME, {7}, _rotated_design(lambda d: ps.e7_roots()), None),
    (E8_NAME, {8}, _rotated_design(lambda d: ps.e8_roots()), None),
    (D4_NAME, {4}, _rotated_design(lambda d: ps.d4_roots()), None),
    (D5_NAME, {5}, _rotated_design(lambda d: ps.dn_roots(5)), None),
    *[(f"Rot. {t}-design", dims, _rotated_design(lambda d, t=t: base_design(d, t)),
       _design_prepare(t)) for t, dims in EXTRA_DESIGN_TS.items()],
    ("Lebedev", {3}, lambda n, d, rng: _lebedev(n, rng), None),
    ("Ahrens-Beylkin", {3},
     lambda n, d, rng: (lambda X, w, N: _copies(n, X, w, rng))(*ahrens_beylkin_rule(n)), None),
]
METHOD_NAMES = [m[0] for m in METHODS]          # also the order of methods in plots and tables
MAKE = {m[0]: m[2] for m in METHODS}


def methods_for(d, names=None):
    """[(name, make, prepare)] of the methods that apply in dimension d (optionally only names)."""
    return [(name, make, prepare) for name, dims, make, prepare in METHODS
            if (dims is None or d in dims) and (names is None or name in names)]


# Names whose run seeds come from an earlier name of the method: the paper's d = 3 SSW runs of
# the Gaussian bench were made when SSW was called "SSW min. (Bonet)".
SEED_NAME = {("SSW", 3): "SSW min. (Bonet)"}


def run_seed(d, n, name, r):
    """Seed of run r: from (MASTER_SEED, d, n, method name, r), independent of the other methods."""
    name = SEED_NAME.get((name, d), name)
    ss = np.random.SeedSequence([MASTER_SEED, d, n, zlib.crc32(name.encode()), r])
    return int(ss.generate_state(1, dtype=np.uint64)[0])


def display_name(name, d):
    """Label in plots and tables (in d = 5 the 5-design shows its directions per copy)."""
    if d == 5 and name == DESIGN:
        return f"{DESIGN} ({base_design_M(d)} dirs/copy)"
    return name


def check_names(names, allowed=METHOD_NAMES):
    unknown = set(names) - set(allowed)
    if unknown:
        raise SystemExit(f"unknown methods {sorted(unknown)}; choose from {list(allowed)}")
