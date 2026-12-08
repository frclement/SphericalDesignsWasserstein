"""Export the numerically found point sets from a cache folder to points/ as text files.

  * points/designs/design_d{d}_t{t}_N{N}.txt - antipodal spherical t-designs on S^{d-1}, N
    points, one point per line (d coordinates), ordered [Y; -Y] (row i + N/2 = -row i);
  * points/ahrens_beylkin/ahrens_beylkin_N{N}.txt - icosahedrally invariant quadratures on S^2
    exact to degree N, one node per line: x y z weight (weights sum to 1);
  * points/riesz/riesz_s1_d{d}_n{n}.txt, points/projective_riesz/projriesz_s1_d{d}_n{n}.txt -
    the Riesz (s = 1) and projective Riesz (s = 1) sets used in the paper, one unit vector
    per line;
  * points/index.csv - one line per file: size, strength / degree, the check error recomputed
    here, and where the set is used.

Usage: python export_points.py --cache-dir path/to/cache
"""
import argparse
import csv
import glob
import os
import re

import numpy as np

import directions as dr
import pointsets as ps

# Sets the code uses: base designs of the Gaussian / ShapeNet / style-transfer benches, the
# design-error table, and the Ahrens-Beylkin rules picked for the budgets 128 ... 2048.
BENCH_DS = (3, 4, 5, 7, 8, 20, 50)


def design_use(d, t, M):
    uses = []
    if t == dr.DESIGN_T and d in BENCH_DS and M == dr.base_design_M(d) and d != 3:
        uses.append(f"Rot. {t}-design, d = {d}")
    if t in dr.EXTRA_DESIGN_TS and d in dr.EXTRA_DESIGN_TS[t] and M == dr.base_design_M(d, t):
        uses.append(f"Rot. {t}-design, d = {d}")
    if (d, t, M) == (3, 5, 10):
        uses.append("design_errors_d3 table (the benches use the dodecahedron)")
    if (d, t, M) == (4, 5, 16):
        uses.append("design_errors_d4 table")
    if (d, t) == (10, 5) and M == dr.base_design_M(d):
        uses.append("Rot. 5-design, d = 10 (not in the paper)")
    return "; ".join(uses) or "not used in the paper"


BENCH_NS = (128, 256, 512, 1024, 2048)
STYLE_LS = (10, 21, 25, 30, 100)
RIESZ_SETS = {(d, n) for d in BENCH_DS for n in BENCH_NS} | {(3, L) for L in STYLE_LS}


def riesz_use(d, n, projective):
    uses = []
    if n in BENCH_NS:
        uses.append("Gaussian bench" + (" and ShapeNet" if d == 3 else ""))
    if d == 3 and n in STYLE_LS:
        uses.append("color transfer")
    if projective and n == 2048:
        uses.append("sampled-setting reference (control variate)")
        if d in (7, 8, 20):
            uses.append("closed-form reference")
    return "; ".join(uses)


def main(cache, points):
    os.makedirs(os.path.join(points, "designs"), exist_ok=True)
    os.makedirs(os.path.join(points, "ahrens_beylkin"), exist_ok=True)
    index = []
    for f in sorted(glob.glob(os.path.join(cache, "design_d*_t*_M*_seed0.npz"))):
        d, t, M = map(int, re.search(r"design_d(\d+)_t(\d+)_M(\d+)_seed0", f).groups())
        with np.load(f) as z:
            X = z["X"]
        err = ps.design_moment_error(X, t)
        if err > 1e-10:
            print(f"skip {os.path.basename(f)}: moment error {err:.1e}")
            continue
        assert np.allclose(X[M:], -X[:M]), f
        path = dr.design_file(d, t, 2 * M)
        np.savetxt(path, X, fmt="%.17g")
        index.append({"file": os.path.relpath(path, points).replace(os.sep, "/"), "kind": "antipodal t-design",
                      "d": d, "t_or_degree": t, "points": 2 * M, "directions_per_copy": M,
                      "check_error": f"{err:.1e}", "used_for": design_use(d, t, M)})
    ab = {}
    for f in glob.glob(os.path.join(cache, "ahrens_beylkin_N*_seed0.npz")):
        N = int(re.search(r"_N(\d+)_seed0", f).group(1))
        with np.load(f) as z:
            ab[N] = (z["X"], z["w"])
        np.savetxt(dr.ahrens_beylkin_file(N), np.column_stack(ab[N]), fmt="%.17g")
    dr.set_cache_dir(cache)
    used_ab = {n: dr.ahrens_beylkin_rule(n)[2] for n in (128, 256, 512, 1024, 2048)}
    for N, (X, w) in sorted(ab.items()):
        budgets = [n for n, M in used_ab.items() if M == N]
        # ahrens_beylkin_rule(n) tries degrees from int(sqrt(3n)) - 1 down to the one it uses
        tried = [n for n, M in used_ab.items() if M < N <= int(np.sqrt(3 * n)) - 1]
        use = (f"Ahrens-Beylkin, L = {', '.join(map(str, budgets))}" if budgets else
               f"loaded and rejected (too many nodes) for L = {', '.join(map(str, tried))}"
               if tried else "not used in the paper")
        index.append({"file": os.path.relpath(dr.ahrens_beylkin_file(N), points).replace(os.sep, "/"),
                      "kind": "Ahrens-Beylkin quadrature (x y z w)", "d": 3, "t_or_degree": N,
                      "points": len(X), "directions_per_copy": len(ps.halve_if_antipodal(X, w)[0]),
                      "check_error": f"{ps.quadrature_error(X, w, N):.1e}", "used_for": use})
    for projective in (False, True):
        prefix = "projriesz" if projective else "riesz"
        energy = ps.projective_riesz_energy if projective else ps.riesz_energy
        os.makedirs(os.path.dirname(dr.riesz_file(3, 1, projective)), exist_ok=True)
        for d, n in sorted(RIESZ_SETS):
            f = os.path.join(cache, f"{prefix}_n{n}_d{d}_s1_seed0.npz")
            if not os.path.exists(f):
                print(f"missing {os.path.basename(f)}")
                continue
            with np.load(f) as z:
                X = z["X"]
            path = dr.riesz_file(d, n, projective)
            np.savetxt(path, X, fmt="%.17g")
            index.append({"file": os.path.relpath(path, points).replace(os.sep, "/"),
                          "kind": ("projective Riesz s=1 (lines)" if projective
                                   else "Riesz s=1"),
                          "d": d, "t_or_degree": "", "points": n, "directions_per_copy": n,
                          "check_error": f"{np.abs(np.linalg.norm(X, axis=1) - 1).max():.1e}",
                          "energy": repr(float(energy(X, 1)[0])),
                          "used_for": riesz_use(d, n, projective)})
    fields = list(dict.fromkeys(k for row in index for k in row))
    with open(os.path.join(points, "index.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fields, restval="")
        wr.writeheader()
        wr.writerows(index)
    print(f"wrote {len(index)} files and index.csv in {points}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export cached designs and quadratures to points/")
    ap.add_argument("--cache-dir", default=dr.CACHE_DIR)
    ap.add_argument("--points-dir", default=dr.POINTS_DIR)
    a = ap.parse_args()
    dr.POINTS_DIR = a.points_dir
    main(a.cache_dir, a.points_dir)
