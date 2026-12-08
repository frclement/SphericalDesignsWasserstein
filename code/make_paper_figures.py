"""The paper's figures, drawn from the results CSVs of bench_gaussians.py and bench_shapenet.py.

Figures (in --out, default results/paper; the published versions are in plots/):
  * shcv_{mode}_p2_d{d}_n1024.png     - Gaussian box plots at L = 1024: error |SW_hat - SW| per
                                        run, triangle = RMSE, dashed line = reference accuracy
                                        (closed form for d = 3..8, 1000 samples for d = 20, 50)
  * mse_vs_n_p2_d{d}.png, rmse_vs_n_p2_d{d}.png - Gaussian MSE / RMSE against L (closed form)
  * sw_shapenet_p2_pair{i}-{j}_n1024.png - ShapeNet box plots at L = 1024: relative error,
                                        triangle = mean
  * mse_vs_n_p2_pair{i}-{j}.png, rmse_vs_n_p2_pair{i}-{j}.png - ShapeNet MSE / RMSE against L
  * *_icosahedron.png                 - the d = 3 figures with rotated icosahedra in place of
                                        the rotated dodecahedra (when Rot. icosahedra was run)

Usage: python make_paper_figures.py [--results results] [--out results/paper]
"""
import argparse
import csv
import os

import numpy as np

import bench_gaussians as bg
import bench_shapenet as bs
import directions as dr
import pointsets as ps
from utils import PAPER_RC, method_color, save_figure

P, N_BOX = 2, 1024
SHCV_BOX = [("exact", d) for d in (3, 4, 5, 7, 8)] + [("sampled", d) for d in (20, 50)]
SHCV_MSE = [("exact", d) for d in (3, 4, 5, 7, 8)]
SW = f"SW$_{{{P}}}^{{{P}}}$"
ICO, ICO_SUFFIX = "Rot. icosahedra", "_icosahedron"
XLABEL_SIZE = 17                                   # method names under the box plots (pt)
BOX_LEGEND_LOC = {50: ("lower right", (1.0, 0.08))}   # (loc, bbox_to_anchor) by d
# Paper labels: in d = 3 the rotated 5-design is the dodecahedron.
PAPER_NAMES = {3: {dr.DESIGN: "Rot. dodecahedron"}}
OUT = os.path.join(dr.RESULTS_DIR, "paper")


def label(name, d):
    return PAPER_NAMES.get(d, {}).get(name, dr.display_name(name, d))


def strength_labels(n):
    """d = 3 weighted rules at budget n with their degree of exactness."""
    return {"Lebedev": f"Lebedev ({ps.lebedev_precision_for(n, half=True)}-des.)",
            "Ahrens-Beylkin": f"Ahrens-Beylkin ({dr.ahrens_beylkin_rule(n)[2]}-des.)"}


def _skip_note(fig, d, n, present):
    """Note at the bottom of a box plot for paper methods skipped at budget n."""
    skipped = {}
    for name, _, prepare in dr.methods_for(d, bg.paper_methods(d)):
        reason = prepare(n, d) if (prepare and name not in present) else None
        if reason:
            skipped[name] = reason
    if skipped:
        fig.text(0.01, 0.01, "Skipped: " + "; ".join(f"{dr.display_name(k, d)} ({v})"
                                                      for k, v in skipped.items()),
                 fontsize=11, ha="left", va="bottom", wrap=True)
    return bool(skipped)


def box_plot(values, d, ylabel, title, ref_line, center, center_label, path, skip=None,
             legend_loc="best", names_override=None):
    """values: {method: per-run values}; center: {method: marker value} (green triangle)."""
    import matplotlib.pyplot as plt
    names = list(values)
    x = np.arange(1, len(names) + 1)
    fig, ax = plt.subplots(figsize=(max(8.0, 0.85 * len(names) + 2.5), 7.0))
    ax.boxplot([values[k] for k in names], positions=x)
    ax.plot(x, [center[k] for k in names], ls="none", marker="^", ms=9, color="tab:green",
            label=center_label)
    if ref_line > 0:
        ax.axhline(ref_line, color="k", ls="--", lw=1, label="reference accuracy")
    loc, anchor = legend_loc if isinstance(legend_loc, tuple) else (legend_loc, None)
    ax.legend(loc=loc, bbox_to_anchor=anchor)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([(names_override or {}).get(k, label(k, d)) for k in names],
                       rotation=45, ha="right", fontsize=XLABEL_SIZE)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    has_note = skip(fig) if skip else False
    fig.tight_layout(rect=(0, 0.05 if has_note else 0, 1, 1))
    save_figure(fig, path)
    print("saved", path, flush=True)


def mse_plot(rows, ylabel, path, d, rmse=False):
    """rows: {method: {n: squared errors}}. Plots the MSE against L and, first, its square
    root (RMSE) as rmse_vs_n_*."""
    import matplotlib.pyplot as plt
    if not rmse:
        mse_plot(rows, f"RMSE of {SW}", path.replace("mse_vs_n_", "rmse_vs_n_"), d, rmse=True)
    names = sorted(rows, key=dr.METHOD_NAMES.index)
    leg_cols, leg_size, row_h = 3, 17, 0.4
    leg_rows = int(np.ceil(len(names) / leg_cols))
    width, height = 10.5, 4.3 + row_h * leg_rows
    fig, ax = plt.subplots(figsize=(width, height))
    for m in names:
        ns = sorted(rows[m])
        y = [np.mean(rows[m][n]) for n in ns]
        ax.plot(ns, np.sqrt(y) if rmse else y, marker="o", ms=5, lw=1.6, color=method_color(m),
                ls="--" if m == dr.MC else "-")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted({n for v in rows.values() for n in v}))
    ax.set_xlabel("Sampling budget L")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)                             # no titles: the captions say what is shown
    handles = [plt.Line2D([], [], color=method_color(m), marker="o", ms=5, lw=1.6,
                          ls="--" if m == dr.MC else "-") for m in names]
    fig.legend(handles, [label(m, d) for m in names], loc="lower center", ncol=leg_cols,
               frameon=False, fontsize=leg_size)
    fig.tight_layout(rect=(0, (row_h * leg_rows + 0.1) / height, 1, 1))
    save_figure(fig, path)
    print("saved", path, flush=True)


# ---------------------------------------------------------------------------
# Gaussians (SHCV setup)
# ---------------------------------------------------------------------------

def shcv_rows(results, mode):
    """{d: {method: {n: squared errors}}} and {d: reference accuracy}."""
    rows = {}
    with open(os.path.join(results, "gaussians", mode, f"results_p{P}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(int(r["d"]), {}).setdefault(r["method"], {}).setdefault(
                int(r["n"]), []).append(float(r["sq_error"]))
    with open(os.path.join(results, "gaussians", mode, f"references_p{P}.csv"), newline="") as f:
        acc = {int(r["d"]): float(r["abs_accuracy"]) for r in csv.DictReader(f)}
    return rows, acc


def _paper_only(rows_d, d):
    keep = set(bg.paper_methods(d)) - {ICO}
    return {m: v for m, v in rows_d.items() if m in keep}


def shcv_box(out, mode, d, rows_d, ref_abs, suffix=""):
    sq = {m: np.array(rows_d[m][N_BOX]) for m in sorted(rows_d, key=dr.METHOD_NAMES.index)
          if N_BOX in rows_d[m]}
    runs = len(next(iter(sq.values())))
    box_plot({m: np.sqrt(v) for m, v in sq.items()}, d, ylabel=f"error of {SW}",
             title=(f"Gaussians p = {P}{'' if mode == 'exact' else f', {bg.M_SAMPLES} samples per Gaussian'}"
                    f", d = {d}\nsampling budget L = {N_BOX}  ({runs} runs)"),
             ref_line=ref_abs, center={m: np.sqrt(v.mean()) for m, v in sq.items()},
             center_label="RMSE", path=os.path.join(out, f"shcv_{mode}_p{P}_d{d}_n{N_BOX}{suffix}.png"),
             skip=lambda fig: _skip_note(fig, d, N_BOX, sq),
             legend_loc=BOX_LEGEND_LOC.get(d, "best"),
             names_override=strength_labels(N_BOX) if (mode, d) == ("exact", 3) else None)


def shcv_mse(out, d, rows_d, suffix=""):
    mse_plot(rows_d, f"MSE of {SW}", os.path.join(out, f"mse_vs_n_p{P}_d{d}{suffix}.png"), d)


def with_icosahedra(rows, d=3):
    """rows with the Rot. icosahedra results in place of the rotated 5-design (dodecahedra),
    and the label switched; None if icosahedra were not run."""
    if ICO not in rows:
        return None
    PAPER_NAMES[d][dr.DESIGN] = "Rot. icosahedron"
    return {**_paper_only(rows, d), dr.DESIGN: rows[ICO]}


# ---------------------------------------------------------------------------
# ShapeNet
# ---------------------------------------------------------------------------

def shapenet_rows(results, i, j):
    """{method: {n: relative errors}}, {method: {n: squared errors}} for pair (i, j)."""
    rel, sq = {}, {}
    with open(os.path.join(results, "shapenet", f"results_p{P}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if (int(r["i"]), int(r["j"])) == (i, j):
                m, n = r["method"], int(r["n"])
                rel.setdefault(m, {}).setdefault(n, []).append(float(r["rel_error"]))
                sq.setdefault(m, {}).setdefault(n, []).append(
                    (float(r["estimate"]) - float(r["reference"])) ** 2)
    return rel, sq


def shapenet_ref_accuracy(results):
    with open(os.path.join(results, "shapenet", f"references_p{P}.csv"), newline="") as f:
        return {(int(r["i"]), int(r["j"])): float(r["rel_accuracy"]) for r in csv.DictReader(f)}


def shapenet_box(out, i, j, rel, ref_err, suffix=""):
    errs = {m: np.array(rel[m][N_BOX]) for m in sorted(rel, key=dr.METHOD_NAMES.index)
            if N_BOX in rel[m]}
    runs = len(next(iter(errs.values())))
    box_plot(errs, bs.D, ylabel=f"relative error of {SW}",
             title=f"ShapeNet clouds {i} vs {j}, p = {P}\nsampling budget L = {N_BOX}  ({runs} runs)",
             ref_line=ref_err, center={m: v.mean() for m, v in errs.items()}, center_label="mean",
             path=os.path.join(out, f"sw_shapenet_p{P}_pair{i}-{j}_n{N_BOX}{suffix}.png"))


def shapenet_mse(out, i, j, sq, suffix=""):
    mse_plot(sq, f"MSE of {SW}", os.path.join(out, f"mse_vs_n_p{P}_pair{i}-{j}{suffix}.png"), bs.D)


def main(results, out, pairs):
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    with plt.rc_context(PAPER_RC):
        for mode in ("exact", "sampled"):
            if not os.path.exists(os.path.join(results, "gaussians", mode, f"results_p{P}.csv")):
                continue
            rows, acc = shcv_rows(results, mode)
            for m, d in SHCV_BOX:
                if m == mode and d in rows:
                    shcv_box(out, mode, d, _paper_only(rows[d], d), acc[d])
            for m, d in SHCV_MSE:
                if m == mode and d in rows:
                    shcv_mse(out, d, _paper_only(rows[d], d))
            if mode == "exact" and 3 in rows:
                saved = PAPER_NAMES[3][dr.DESIGN]
                swapped = with_icosahedra(rows[3])
                if swapped is not None:
                    shcv_box(out, "exact", 3, swapped, acc[3], suffix=ICO_SUFFIX)
                    shcv_mse(out, 3, swapped, suffix=ICO_SUFFIX)
                PAPER_NAMES[3][dr.DESIGN] = saved
        if os.path.exists(os.path.join(results, "shapenet", f"results_p{P}.csv")):
            ref_acc = shapenet_ref_accuracy(results)
            for i, j in pairs:
                rel, sq = shapenet_rows(results, i, j)
                if not rel:
                    continue
                shapenet_box(out, i, j, _paper_only(rel, 3), ref_acc[(i, j)])
                shapenet_mse(out, i, j, _paper_only(sq, 3))
                saved = PAPER_NAMES[3][dr.DESIGN]
                rel_i, sq_i = with_icosahedra(rel), with_icosahedra(sq)
                if rel_i is not None:
                    shapenet_box(out, i, j, rel_i, ref_acc[(i, j)], suffix=ICO_SUFFIX)
                    shapenet_mse(out, i, j, sq_i, suffix=ICO_SUFFIX)
                PAPER_NAMES[3][dr.DESIGN] = saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw the paper's figures from the results CSVs")
    ap.add_argument("--results", default=dr.RESULTS_DIR, help="folder with gaussians/ and shapenet/")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--pairs", type=int, nargs="+", metavar="I J", help="ShapeNet pairs")
    ap.add_argument("--cache-dir", default=None, help=f"default {dr.CACHE_DIR}")
    a = ap.parse_args()
    if a.cache_dir:
        dr.set_cache_dir(a.cache_dir)
    pairs = list(zip(a.pairs[::2], a.pairs[1::2])) if a.pairs else bs.PAIRS
    main(a.results, a.out, pairs)
