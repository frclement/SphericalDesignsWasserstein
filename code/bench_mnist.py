"""MNIST benchmark (d = 784), after Sisouk, Delon & Tierny, "A User's Guide to Sampling
Strategies for Sliced Optimal Transport" (TMLR 2025, arXiv:2502.02275), Sec. 4.5.

  * MNIST training images as points of R^784 (pixels in [0, 1]); for each digit, 600 random
    images split into 3 groups of 200: 30 point clouds of 200 points, 10 classes;
  * the 30 x 30 matrix of SW_2^2 estimates for each budget L in {100, 1100, ..., 10100};
    reference matrix from 10^6 directions (Haar orthonormal frames, 32 batches);
  * 2D layouts of sqrt(matrix) by MDS and t-SNE (perplexity 10), k-means (k = 10) on each
    layout, scored by NMI and ARI against the digit labels;
  * N_RUNS = 10 runs per method and budget, and the relative error of the SW_2^2 matrix,
    ||D_hat - D_ref||_F / ||D_ref||_F over the 435 pairs.

Methods: Monte Carlo, orthonormal frames (exactly L directions, last frame truncated), Riesz
(s = 1, random start, at most 100 L-BFGS steps), projective Riesz (s = 1, started from
orthonormal frames, at most 100 L-BFGS steps), SSW (250 steps); fixed sets are built once
(cached) and randomly rotated in each run. No 5-design exists at these budgets in d = 784.

Data: data/mnist/train-images-idx3-ubyte.gz and train-labels-idx1-ubyte.gz.
Outputs in results/mnist: results.csv, reference.csv, reference_matrix.npy, summary_scores.csv,
rel_error_vs_n.png, tsne_ari_vs_n.png, mds_ari_vs_n.png, reference_matrix.png.

Usage: python bench_mnist.py [--runs 10] [--ns 100 1100] [--methods ...] [--replot]
"""
import argparse
import csv
import gzip
import os
import time
import zlib

import numpy as np

import directions as dr
import pointsets as ps
from utils import method_color, save_figure

D = 784
DATA_DIR = os.path.join(dr.DATA_DIR, "mnist")
OUT_DIR = os.path.join(dr.RESULTS_DIR, "mnist")
SEED = 0
PER_CLASS, GROUP = 600, 200
NS = list(range(100, 10101, 1000))
N_RUNS = 10
REF_N = 1_000_000
PR_ITERS = 100
SSW_ITERS, SSW_PROJ, SSW_LR = 250, 500, 32.0
TSNE_PERPLEXITY = 10
BLOCK = 1024                       # directions per projection block

MC, ORTHO, RIESZ, PRIESZ, SSW = dr.MC, "Orthonormal frames", dr.RIESZ, dr.PROJ_RIESZ, "SSW"
METHOD_NAMES = [MC, ORTHO, RIESZ, PRIESZ, SSW]


# ---------------------------------------------------------------------------
# Data and SW_2^2 matrices
# ---------------------------------------------------------------------------

def mnist():
    with gzip.open(os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz")) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, D)
    with gzip.open(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz")) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return X, y


def clouds():
    """(30, 200, 784) clouds in [0, 1] and their digit labels (3 clouds per digit)."""
    X, y = mnist()
    rng = np.random.default_rng(SEED)
    C, lab = [], []
    for c in range(10):
        idx = rng.choice(np.flatnonzero(y == c), PER_CLASS, replace=False)
        for g in range(PER_CLASS // GROUP):
            C.append(X[idx[g * GROUP:(g + 1) * GROUP]] / 255.0)
            lab.append(c)
    return np.stack(C), np.array(lab)


def sw2_matrix(C, theta, w=None):
    """Matrix of SW_2^2 estimates between the equal-size clouds C with directions theta:
    from the Gram matrix of the sorted projections, G[a, b] = sum_l w_l mean_i S_a[i,l] S_b[i,l]."""
    if w is None:
        w = np.full(len(theta), 1.0 / len(theta))
    G = np.zeros((len(C), len(C)))
    for k in range(0, len(theta), BLOCK):
        S = np.sort(C @ theta[k:k + BLOCK].T, axis=1) * np.sqrt(w[k:k + BLOCK])
        F = S.reshape(len(C), -1)
        G += F @ F.T / C.shape[1]
    g = np.diag(G)
    M = g[:, None] + g[None, :] - 2 * G
    np.fill_diagonal(M, 0.0)
    return np.maximum(M, 0.0)


def reference(C):
    """SW_2^2 matrix from >= REF_N directions (Haar orthonormal frames) and its standard
    error from 32 independent batches; cached."""
    def build():
        rng = np.random.default_rng([SEED, 1])
        n_batches = 32
        per = -(-REF_N // (n_batches * D))
        Ms = []
        for b in range(n_batches):
            Ms.append(sw2_matrix(C, ps.orthonormal_sphere_samples(per * D, D, rng)))
            print(f"    reference batch {b + 1}/{n_batches}", flush=True)
        Ms = np.stack(Ms)
        return {"D": Ms.mean(0), "se": Ms.std(0, ddof=1) / np.sqrt(n_batches),
                "n_dirs": np.array(n_batches * per * D)}
    return dr.cached(f"mnist_ref_seed{SEED}_N{REF_N}", build)


# ---------------------------------------------------------------------------
# Direction sets
# ---------------------------------------------------------------------------

def proj_riesz_points(n):
    def build():
        x0 = ps.orthonormal_sphere_samples(n, D, np.random.default_rng(SEED), whole_frames=False)
        X, E = ps.projective_riesz_minimize(n, D, s=1, x0=x0, max_iter=PR_ITERS)
        return {"X": X, "E": np.array(E), "E0": np.array(ps.projective_riesz_energy(x0, 1)[0])}
    return dr.cached(f"projriesz_n{n}_d{D}_s1_frames_it{PR_ITERS}_seed{SEED}", build)["X"]


def riesz_points(n):
    """Riesz points from a random start (the +-frame start is a stationary point)."""
    def build():
        X, E = ps.riesz_minimize(n, D, s=1, n_restarts=1, max_iter=PR_ITERS, seed=SEED)
        return {"X": X, "E": np.array(E)}
    return dr.cached(f"riesz_n{n}_d{D}_s1_it{PR_ITERS}_seed{SEED}", build)["X"]


def ssw_points(n):
    return dr.cached(f"ssw_n{n}_d{D}_it{SSW_ITERS}_L{SSW_PROJ}_lr{SSW_LR:g}_seed{SEED}",
                     lambda: {"X": ps.ssw_minimize(n, D, n_iter=SSW_ITERS, n_proj=SSW_PROJ,
                                                   lr=SSW_LR, seed=SEED)[0]})["X"]


def _rotate(X, rng):
    return X @ ps.haar_orthogonal(1, D, rng)[0].T


def directions(name, n, rng):
    if name == MC:
        X = rng.standard_normal((n, D))
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    if name == ORTHO:
        return ps.orthonormal_sphere_samples(n, D, rng, whole_frames=False)
    if name == PRIESZ:
        return _rotate(proj_riesz_points(n), rng)
    if name == RIESZ:
        return _rotate(riesz_points(n), rng)
    if name == SSW:
        return _rotate(ssw_points(n), rng)
    raise ValueError(name)


def run_rng(name, n, r):
    return np.random.default_rng(np.random.SeedSequence([SEED, n, zlib.crc32(name.encode()), r]))


# ---------------------------------------------------------------------------
# Scores and run
# ---------------------------------------------------------------------------

def scores(M, labels, seed):
    """NMI / ARI of k-means (k = 10) on the MDS and t-SNE layouts of sqrt(M)."""
    from sklearn.cluster import KMeans
    from sklearn.manifold import MDS, TSNE
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    Dist = np.sqrt(M)
    out = {}
    layouts = {
        "mds": MDS(n_components=2, metric="precomputed", init="random", n_init=4,
                   random_state=seed, normalized_stress="auto"),
        "tsne": TSNE(n_components=2, metric="precomputed", init="random",
                     perplexity=TSNE_PERPLEXITY, random_state=seed)}
    for key, model in layouts.items():
        pred = KMeans(n_clusters=10, n_init=10, random_state=seed).fit_predict(
            model.fit_transform(Dist))
        out[f"{key}_nmi"] = normalized_mutual_info_score(labels, pred)
        out[f"{key}_ari"] = adjusted_rand_score(labels, pred)
    return out


FIELDS = ["method", "n", "run", "rel_error", "mse", "mds_nmi", "mds_ari", "tsne_nmi", "tsne_ari"]


def run(n_runs, methods=METHOD_NAMES, ns=NS):
    """Run the given methods and budgets; other rows already in results.csv are kept."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "results.csv")
    keep = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            keep = [r for r in csv.DictReader(f)
                    if not (r["method"] in methods and int(r["n"]) in ns)]
    C, labels = clouds()
    ref = reference(C)
    Dref, se = ref["D"], ref["se"]
    iu = np.triu_indices(len(C), 1)
    ref_rel = np.sqrt(np.sum(se[iu] ** 2)) / np.linalg.norm(Dref[iu])
    print(f"reference: {int(ref['n_dirs'])} directions, relative accuracy ~{ref_rel:.1e}", flush=True)
    ref_scores = scores(Dref, labels, 0)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(keep)
        for name in methods:
            for n in ns:
                t1 = time.time()
                directions(name, n, np.random.default_rng(0))          # build / cache first
                errs = []
                for r in range(n_runs):
                    M = sw2_matrix(C, directions(name, n, run_rng(name, n, r)))
                    diff = (M - Dref)[iu]
                    row = {"method": name, "n": n, "run": r,
                           "rel_error": np.linalg.norm(diff) / np.linalg.norm(Dref[iu]),
                           "mse": np.mean(diff ** 2), **scores(M, labels, r)}
                    wr.writerow(row)
                    errs.append(row["rel_error"])
                f.flush()
                print(f"{name:20s} L={n:6d}: rel. error {np.mean(errs):.2e} "
                      f"({time.time() - t1:.0f}s)", flush=True)
    with open(os.path.join(OUT_DIR, "reference.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["n_dirs", "rel_accuracy", *ref_scores])
        wr.writerow([int(ref["n_dirs"]), ref_rel, *ref_scores.values()])
    np.save(os.path.join(OUT_DIR, "reference_matrix.npy"), Dref)


# ---------------------------------------------------------------------------
# Summary and plots
# ---------------------------------------------------------------------------

def load():
    with open(os.path.join(OUT_DIR, "results.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"] = int(r["n"])
        for k in FIELDS[3:]:
            r[k] = float(r[k])
    return rows


def summary(rows):
    """Scores averaged over all budgets and runs, mean (sd); written to summary_scores.csv."""
    lines = ["method,mds_nmi,mds_nmi_sd,tsne_nmi,tsne_nmi_sd,mds_ari,mds_ari_sd,tsne_ari,tsne_ari_sd"]
    print(f"\n{'method':20s} {'MDS NMI':>14s} {'t-SNE NMI':>14s} {'MDS ARI':>14s} {'t-SNE ARI':>14s}")
    for name in METHOD_NAMES:
        R = [r for r in rows if r["method"] == name]
        if not R:
            continue
        vals, cells = [], []
        for k in ("mds_nmi", "tsne_nmi", "mds_ari", "tsne_ari"):
            v = np.array([r[k] for r in R])
            vals += [v.mean(), v.std(ddof=1)]
            cells.append(f"{v.mean():.3f} ({v.std(ddof=1):.3f})")
        print(f"{name:20s} " + " ".join(f"{c:>14s}" for c in cells))
        lines.append(f"{name}," + ",".join(f"{x:.6g}" for x in vals))
    with open(os.path.join(OUT_DIR, "summary_scores.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")


def plot(rows):
    import matplotlib.pyplot as plt
    with open(os.path.join(OUT_DIR, "reference.csv"), newline="") as f:
        ref = next(csv.DictReader(f))
    runs = len({r["run"] for r in rows})
    present = [m for m in METHOD_NAMES if any(r["method"] == m for r in rows)]

    def series(name, key):
        ns = sorted({r["n"] for r in rows if r["method"] == name})
        return ns, [np.array([r[key] for r in rows if r["method"] == name and r["n"] == n])
                    for n in ns]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in present:
        ns, E = series(name, "rel_error")
        ax.plot(ns, [e.mean() for e in E], marker="o", ms=5, lw=1.6, color=method_color(name),
                ls="--" if name == MC else "-", label=name)
        ax.fill_between(ns, [np.quantile(e, 0.25) for e in E], [np.quantile(e, 0.75) for e in E],
                        color=method_color(name), alpha=0.15, lw=0)
    ax.axhline(float(ref["rel_accuracy"]), color="k", ls=":", lw=1, label="reference accuracy")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sampling budget L")
    ax.set_ylabel("relative error of the SW$_2^2$ matrix")
    ax.set_title(f"MNIST, 30 clouds of 200 images, d = {D} ({runs} runs; band = quartiles)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT_DIR, "rel_error_vs_n.png"))

    for key, label in (("tsne_ari", "t-SNE ARI"), ("mds_ari", "MDS ARI")):
        fig, ax = plt.subplots(figsize=(8, 5.0))
        for name in present:
            ns, V = series(name, key)
            ax.plot(ns, [v.mean() for v in V], marker="o", ms=5, lw=1.6, color=method_color(name),
                    ls="--" if name == MC else "-", label=name)
        ax.axhline(float(ref[key]), color="k", ls=":", lw=1, label="reference matrix")
        ax.set_xscale("log")
        ax.set_xlabel("Sampling budget L")
        ax.set_ylabel(f"mean {label}")
        ax.set_title(f"MNIST: k-means on the {label.split()[0]} layout ({runs} runs)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        save_figure(fig, os.path.join(OUT_DIR, f"{key}_vs_n.png"))

    Dref = np.load(os.path.join(OUT_DIR, "reference_matrix.npy"))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(np.sqrt(Dref), cmap="viridis")
    ticks = np.arange(1, 30, 3)
    ax.set_xticks(ticks)
    ax.set_xticklabels(range(10))
    ax.set_yticks(ticks)
    ax.set_yticklabels(range(10))
    ax.set_xlabel("digit (3 clouds each)")
    ax.set_ylabel("digit (3 clouds each)")
    ax.set_title(f"Reference SW$_2$ matrix ({int(ref['n_dirs']):.2g} directions)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT_DIR, "reference_matrix.png"))
    print("saved plots in", OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MNIST SW_2^2-matrix bench (d = 784)")
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--ns", type=int, nargs="+", default=NS)
    ap.add_argument("--methods", nargs="+", default=METHOD_NAMES, choices=METHOD_NAMES)
    ap.add_argument("--replot", action="store_true", help="only redo the summary and plots")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--cache-dir", default=None, help=f"default {dr.CACHE_DIR}")
    a = ap.parse_args()
    OUT_DIR = a.out_dir
    if a.cache_dir:
        dr.set_cache_dir(a.cache_dir)
    if not a.replot:
        run(a.runs, a.methods, a.ns)
    rows = load()
    summary(rows)
    plot(rows)
