"""Color (style) transfer by a sliced-Wasserstein gradient flow, after Nguyen, Bariletto & Ho,
"Quasi-Monte Carlo for 3D Sliced Wasserstein" (ICLR 2024), Sec. 4.3 / App. D.3
(github.com/khainb/Quasi-SW, ColorTransfer/).

  * each image's RGB pixels are reduced to K = 3000 colors with MiniBatchKMeans (n_init=4,
    batch_size=100, random_state=0); X, Y are the 3000 x 3 palettes;
  * Euler scheme Z <- Z - eta * grad_Z [n * SW_2(P_Z, P_Y)], eta = 1, 1000 iterations, colors
    clamped at 0 after each step, a new randomization of the L directions at every iteration;
  * the image is rebuilt by giving each pixel the transported color of its cluster (rounded,
    clipped to 0..255);
  * reported: W_2^2 between the final and the target palettes (POT emd2, squared Euclidean cost).

Methods (directions.py): Monte Carlo, Riesz, projective Riesz, orthonormal frames (exactly L
directions, last frame truncated), rotated 5-design (whole dodecahedron copies, 10 directions
each, so 10 floor(L / 10) directions), half Lebedev rule with its weights (the highest
positive-weight precision with at most L directions), spiral.

Outputs in results/style_transfer: {src}-to-{tgt}_results.csv (one row per L, method, seed),
{src}-to-{tgt}_L{L}.png (seed-0 images with their W_2^2) and one image per method.

Usage:
    python style_transfer.py data/style_images/s1.bmp data/style_images/t1.bmp --L 25 --seeds 10
    python style_transfer.py SRC TGT --L 25 --methods Spiral --seeds 500
"""
import argparse
import csv
import os
import time

import numpy as np
import ot
from PIL import Image
from sklearn.cluster import MiniBatchKMeans

import directions as dr
import pointsets as ps
from utils import save_figure

OUT_DIR = os.path.join(dr.RESULTS_DIR, "style_transfer")
K = 3000
ETA = 1.0
NAMES = [dr.MC, dr.RIESZ, dr.PROJ_RIESZ, "Orthonormal frames", dr.DESIGN, "Lebedev", "Spiral"]
LABELS = {dr.MC: "MC (SW)", dr.RIESZ: "Riesz", dr.PROJ_RIESZ: "Proj. Riesz",
          "Orthonormal frames": "Orthonormal", dr.DESIGN: "5-design", "Lebedev": "Lebedev",
          "Spiral": "Spiral"}


def directions(name, L, rng):
    """(theta, w): unit directions and weights summing to 1 for one iteration."""
    if name == "Orthonormal frames":
        theta, w = ps.orthonormal_sphere_samples(L, 3, rng, whole_frames=False), None
    else:
        theta, w = dr.MAKE[name](L, 3, rng)
    theta = theta / np.linalg.norm(theta, axis=1, keepdims=True)
    if w is None:
        w = np.full(len(theta), 1.0 / len(theta))
    return theta, np.asarray(w, float) / np.sum(w)


def palette(path):
    """(image uint8 H x W x 3, K x 3 centroids, pixel labels); K-means cached."""
    img = np.asarray(Image.open(path).convert("RGB"))
    key = os.path.splitext(os.path.basename(path))[0]

    def build():
        km = MiniBatchKMeans(n_clusters=K, n_init=4, batch_size=100, random_state=0)
        km.fit(img.reshape(-1, 3).astype(float))
        return {"centers": km.cluster_centers_, "labels": km.labels_}
    out = dr.cached(f"style_kmeans_{key}_K{K}", build)
    return img, out["centers"], out["labels"]


def sw_grad(Z, Yproj_sorted, theta, w):
    """SW_2(P_Z, P_Y) = sqrt(sum_l w_l W_2^2(theta_l # P_Z, theta_l # P_Y)) and its gradient in
    Z (equal-size uniform clouds)."""
    n = len(Z)
    P = Z @ theta.T
    order = np.argsort(P, axis=0)
    diff = np.empty_like(P)
    np.put_along_axis(diff, order, np.take_along_axis(P, order, 0) - Yproj_sorted, 0)
    sw2 = np.mean(diff ** 2, axis=0) @ w
    g = (2.0 / n) * diff @ (w[:, None] * theta)
    sw = np.sqrt(sw2)
    return sw, g / (2 * sw) if sw > 0 else 0 * g


def flow(X, Y, name, L, iters, seed):
    rng = np.random.default_rng(seed)
    Z = X.astype(float).copy()
    n = len(Z)
    for _ in range(iters):
        theta, w = directions(name, L, rng)
        _, g = sw_grad(Z, np.sort(Y @ theta.T, axis=0), theta, w)
        Z -= ETA * n * g
        np.maximum(Z, 0, out=Z)
    return np.clip(np.rint(Z), 0, 255)


def w2sq(Z, Y):
    return float(ot.emd2([], [], ot.dist(Z, Y), numItermax=10_000_000))


def figure(src, tgt, imgs, w2, path):
    import matplotlib.pyplot as plt
    panels = ([("Source", src, None)] + [(LABELS[m], imgs[m], w2[m]) for m in NAMES if m in imgs]
              + [("Target", tgt, None)])
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.0))
    for ax, (title, im, w) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title if w is None else f"{title}\n$W_2^2$ = {w:.2f}", fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, path)
    print("saved", path, flush=True)


def main():
    ap = argparse.ArgumentParser(description="SW gradient-flow color transfer")
    ap.add_argument("source")
    ap.add_argument("target")
    ap.add_argument("--L", type=int, nargs="+", default=[25])
    ap.add_argument("--seeds", type=int, default=10, help="run seeds first-seed .. seeds-1")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--methods", nargs="+", default=None, choices=list(LABELS.values()),
                    help="labels to run (default: all); other methods keep their saved rows")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--cache-dir", default=None, help=f"default {dr.CACHE_DIR}")
    a = ap.parse_args()
    if a.cache_dir:
        dr.set_cache_dir(a.cache_dir)
    by_label = {LABELS[m]: m for m in NAMES}
    run_names = NAMES if a.methods is None else [by_label[x] for x in a.methods]
    os.makedirs(a.out_dir, exist_ok=True)
    src, X, lab = palette(a.source)
    tgt, Y, _ = palette(a.target)
    tag = "-to-".join(os.path.splitext(os.path.basename(f))[0] for f in (a.source, a.target))
    print(f"source {src.shape}, target {tgt.shape}, W2^2(X, Y) = {w2sq(X, Y):.2f}", flush=True)
    path = os.path.join(a.out_dir, f"{tag}_results.csv")
    old = []
    if os.path.exists(path):                       # keep the saved rows not rerun now
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f)
                   if not (int(r["L"]) in a.L and r["method"] in run_names
                           and a.first_seed <= int(r["seed"]) < a.seeds)]
    png = lambda L, name: os.path.join(a.out_dir, f"{tag}_L{L}_{LABELS[name].replace(' ', '')}.png")
    rows = []
    for L in a.L:
        imgs, w0 = {}, {}
        for name in NAMES:                         # seed 0 not rerun: saved image and value
            if name in run_names and a.first_seed == 0:
                continue
            v = [float(r["w2sq"]) for r in old
                 if int(r["L"]) == L and r["method"] == name and int(r["seed"]) == 0]
            if os.path.exists(png(L, name)) and v:
                imgs[name], w0[name] = np.asarray(Image.open(png(L, name))), v[0]
        for name in run_names:
            for seed in range(a.first_seed, a.seeds):
                t0 = time.time()
                Z = flow(X, Y, name, L, a.iters, seed)
                w = w2sq(Z, Y)
                rows.append({"L": L, "method": name, "seed": seed, "w2sq": w})
                print(f"L={L:4d} {name:22s} seed {seed}: W2^2 = {w:9.3f} ({time.time() - t0:.1f}s)",
                      flush=True)
                if seed == 0:
                    imgs[name], w0[name] = Z[lab].reshape(src.shape).astype(np.uint8), w
                    Image.fromarray(imgs[name]).save(png(L, name))
        figure(src, tgt, imgs, w0, os.path.join(a.out_dir, f"{tag}_L{L}.png"))
    rows = [{"L": int(r["L"]), "method": r["method"], "seed": int(r["seed"]),
             "w2sq": float(r["w2sq"])} for r in old] + rows
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["L", "method", "seed", "w2sq"])
        wr.writeheader()
        wr.writerows(rows)
    print("\nW2^2 after the last iteration, mean (sd) over seeds")
    for L in a.L:
        for name in NAMES:
            v = np.array([r["w2sq"] for r in rows if r["L"] == L and r["method"] == name])
            if len(v):
                print(f"L={L:4d} {LABELS[name]:12s} {v.mean():9.3f} "
                      f"({v.std(ddof=1) if len(v) > 1 else 0:.3f})  min {v.min():.3f} max {v.max():.3f}")


if __name__ == "__main__":
    main()
