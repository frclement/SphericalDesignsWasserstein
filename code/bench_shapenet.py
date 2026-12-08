"""ShapeNet benchmark (d = 3): SW_2^2 between pairs of 3D point clouds.

For each pair of clouds of data/data_3D_point_cloud.npy and each sampling budget n, every
method estimates SW_p^p N_RUNS = 20 times (fresh randomization per run, see directions.py).
The reference is computed with a generalized spiral of REF_N = 4e6 directions; its relative
accuracy is estimated from the half-size spiral. References are cached.

Outputs in results/shapenet: results_p{p}.csv (one row per pair, n, method, run) and
references_p{p}.csv.

Usage:
    python bench_shapenet.py                         # the paper's pairs (8, 32), (32, 35), (8, 35)
    python bench_shapenet.py --pairs 0 1 2 3 --n 256 512 --runs 5
    python bench_shapenet.py --methods "Rot. icosahedra"
"""
import argparse
import csv
import json
import os
import time
import zlib

import numpy as np

import directions as dr
import pointsets as ps
from sw import load_point_clouds, sw_empirical
from utils import drop_rows, upsert_rows

DATA = os.path.join(dr.DATA_DIR, "data_3D_point_cloud.npy")
PAIRS = [(8, 32), (32, 35), (8, 35)]
NS = [256, 512, 1024, 2048]
N_RUNS = 20
P = 2
D = 3
SEED = 0                          # master seed of the run seeds
REF_N = 4_000_000                 # reference: dense spiral
OUT_DIR = os.path.join(dr.RESULTS_DIR, "shapenet")
# the paper's methods (Rot. icosahedra only for the icosahedron variant of the figures)
PAPER_METHODS = [name for name, _, _ in dr.methods_for(D) if name != dr.MC]


def run_seed(i, j, n, name, r):
    """Seed of one run, from (SEED, pair, n, method name, run)."""
    ss = np.random.SeedSequence([SEED, i, j, n, zlib.crc32(name.encode()), r])
    return int(ss.generate_state(1, dtype=np.uint64)[0])


def reference(X, Y, i, j, p):
    """(SW_p^p from a REF_N-point spiral, relative accuracy vs the half spiral); cached."""
    path = os.path.join(dr.CACHE_DIR, f"shapenet_ref_{i}-{j}_p{p}_N{REF_N}.json")
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        return r["ref"], r["ref_err"]
    ref = sw_empirical(X, Y, ps.generalized_spiral(REF_N), p=p, batch=512)
    half = sw_empirical(X, Y, ps.generalized_spiral(REF_N // 2), p=p, batch=512)
    ref_err = abs(ref - half) / ref
    os.makedirs(dr.CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"ref": ref, "half": half, "ref_err": ref_err, "REF_N": REF_N}, f, indent=2)
    return ref, ref_err


FIELDS = ["i", "j", "n", "p", "method", "run", "run_seed", "n_directions", "estimate",
          "reference", "rel_error"]


def run(pairs=PAIRS, ns=NS, n_runs=N_RUNS, p=P, names=None, data=DATA, out_dir=OUT_DIR):
    names = names or PAPER_METHODS
    plan = dr.methods_for(D, names)
    clouds = load_point_clouds(data)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"results_p{p}.csv")
    k = drop_rows(csv_path, lambda r: r["method"] in names and int(r["n"]) in ns
                  and (int(r["i"]), int(r["j"])) in {tuple(q) for q in pairs})
    if k:
        print(f"replacing {k} earlier rows in {csv_path}")
    new_file = not os.path.exists(csv_path)
    refs = []
    with open(csv_path, "a", newline="") as fcsv:
        writer = csv.writer(fcsv)
        if new_file:
            writer.writerow(FIELDS)
        for i, j in pairs:
            X, Y = clouds[i].astype(np.float64), clouds[j].astype(np.float64)
            t0 = time.time()
            ref, ref_err = reference(X, Y, i, j, p)
            refs.append({"i": i, "j": j, "reference": repr(float(ref)),
                         "rel_accuracy": repr(float(ref_err))})
            print(f"\nclouds {i} vs {j}: reference SW_{p}^{p} = {ref:.8g} "
                  f"(rel. accuracy ~{ref_err:.1e}, {time.time() - t0:.1f}s)", flush=True)
            for n in ns:
                for name, make, prepare in plan:
                    reason = prepare(n, D) if prepare else None
                    if reason:
                        print(f"  n={n:5d} {name:24s} skipped: {reason}", flush=True)
                        continue
                    t1 = time.time()
                    errs = []
                    for r in range(n_runs):
                        seed = run_seed(i, j, n, name, r)
                        theta, w = make(n, D, np.random.default_rng(seed))
                        est = sw_empirical(X, Y, theta, p=p, weights=w)
                        errs.append(abs(est - ref) / ref)
                        writer.writerow([i, j, n, p, name, r, seed, len(theta), est, ref, errs[-1]])
                    print(f"  n={n:5d} {name:24s} mean rel. err {np.mean(errs):.2e} "
                          f"({time.time() - t1:.1f}s)", flush=True)
                fcsv.flush()
    upsert_rows(os.path.join(out_dir, f"references_p{p}.csv"),
                ["i", "j", "reference", "rel_accuracy"], refs,
                key=lambda r: (str(r["i"]), str(r["j"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SW direction-set benchmark on ShapeNet (d = 3)")
    ap.add_argument("--pairs", type=int, nargs="+", metavar="I J",
                    help="cloud indices, two per pair (default: 8 32 32 35 8 35)")
    ap.add_argument("--n", type=int, nargs="+", default=NS)
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--p", type=float, default=P)
    ap.add_argument("--methods", nargs="+", metavar="NAME",
                    help="methods to run (exact names, or 'all'); default: the paper's methods")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--cache-dir", default=None, help=f"default {dr.CACHE_DIR}")
    a = ap.parse_args()
    if a.cache_dir:
        dr.set_cache_dir(a.cache_dir)
    if a.pairs and len(a.pairs) % 2:
        raise SystemExit("--pairs needs an even number of indices")
    names = None
    if a.methods:
        names = [m for m, _, _ in dr.methods_for(D)] if a.methods == ["all"] else a.methods
        dr.check_names(names)
    p = int(a.p) if float(a.p).is_integer() else a.p
    pairs = list(zip(a.pairs[::2], a.pairs[1::2])) if a.pairs else PAIRS
    run(pairs, a.n, a.runs, p, names, a.data, a.out_dir)
