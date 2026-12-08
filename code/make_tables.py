"""The paper's LaTeX tables (in --out, default results/paper; published versions in plots/).

  * shcv_table_p2_d4-8.tex, shcv_table_p2_d4-7.tex, shcv_table_p2_d20-50.tex - MSE of the
    SW_2^2 estimates (mean over runs of (estimate - reference)^2) in the Gaussian bench, at
    L = 256 and 1024, closed form and sampled settings; best value per column in bold.
  * design_errors_d3.tex, design_errors_d4.tex - RMS integration error per degree l of a
    unit-norm degree-l spherical harmonic over random rotations of a point set,
    e_l = (N^-2 sum_{i,j} G_l(<x_i, x_j>))^(1/2) (G_l the normalized Gegenbauer polynomial),
    for classical vs numerical 5-designs; i.i.d. points give N^(-1/2).

Usage: python make_tables.py [--results results] [--out results/paper]
"""
import argparse
import csv
import math
import os

import numpy as np

import directions as dr
import pointsets as ps

OUT = os.path.join(dr.RESULTS_DIR, "paper")
NS = [256, 1024]

# ---------------------------------------------------------------------------
# Gaussian MSE tables
# ---------------------------------------------------------------------------

GROUPS = {"shcv_table_p2_d4-8.tex": [(4, 5), (7, 8)], "shcv_table_p2_d4-7.tex": [(4, 7)]}
CLASSICAL = {4: dr.D4_NAME, 5: dr.D5_NAME, 7: dr.E7_NAME, 8: dr.E8_NAME}
CLASSICAL_TEX = {4: "$D_4$ (5-design)", 5: "$D_5$ (3-design)", 7: "$E_7$ (5-design)",
                 8: "$E_8$ (7-design)"}
ROWS = [("Orthonormal frames", lambda d: "Orthonormal frames"),
        ("Projective Riesz", lambda d: dr.PROJ_RIESZ),
        ("Riesz", lambda d: dr.RIESZ),
        ("Classical design$^\\dagger$", lambda d: CLASSICAL[d]),
        ("Numerical 5-design", lambda d: dr.DESIGN),
        ("Numerical 7-design", lambda d: "Rot. 7-design"),
        ("SSW", lambda d: "SSW")]
HIGH_DS = (20, 50)
HIGH_ROWS = [("Projective Riesz", lambda d: dr.PROJ_RIESZ),
             ("Riesz", lambda d: dr.RIESZ),
             ("Orthonormal frames", lambda d: "Orthonormal frames"),
             ("Numerical 5-design", lambda d: dr.DESIGN)]
MODE_TEXT = {"exact": "closed-form Gaussian SW", "sampled": "$m = 1000$ samples per Gaussian"}


def mse_stats(results, mode, p=2):
    """{(d, n, method): (MSE, runs)} from the Gaussian results CSV."""
    sq = {}
    with open(os.path.join(results, "gaussians", mode, f"results_p{p}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if int(r["n"]) in NS:
                sq.setdefault((int(r["d"]), int(r["n"]), r["method"]), []).append(
                    float(r["sq_error"]))
    return {k: (float(np.mean(v)), len(v)) for k, v in sq.items()}


def _exp(x):
    e = math.floor(math.log10(x))
    return e + 1 if round(x / 10 ** e, 1) >= 10 else e


def _fmt(x, bold):
    e = _exp(x)
    s = f"{x / 10 ** e:.1f}\\cdot 10^{{{e}}}"
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def mse_table(mode, ds, st, rows=ROWS, note=None):
    cols = [(d, n) for d in ds for n in NS]
    present = {(lab, d, n): (d, n, key(d)) in st for lab, key in rows for d, n in cols}
    best = {(d, n): min(st[(d, n, key(d))][0] for lab, key in rows if present[(lab, d, n)])
            for d, n in cols}
    runs = sorted({st[(d, n, key(d))][1] for lab, key in rows for d, n in cols
                   if present[(lab, d, n)]})
    if note is None:
        note = f"$^\\dagger$Root systems: {', '.join(CLASSICAL_TEX[d] for d in ds)}."
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
        f"\\caption{{MSE of $\\mathrm{{SW}}_2^2$ estimates between the Gaussians of Leluc et al.\\ (2024), "
        f"{MODE_TEXT[mode]}, $d \\in \\{{{', '.join(map(str, ds))}\\}}$, over "
        f"{'/'.join(map(str, runs))} random rotations, for sampling budgets $L = 256$ and $L = 1024$. "
        f"Best value per column in bold. {note}}}",
        f"\\label{{tab:shcv_{mode}_p2_d{''.join(map(str, ds))}}}",
        "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{{len(NS)}}}{{c}}{{$d = {d}$}}" for d in ds) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + len(NS) * i}-{1 + len(NS) * (i + 1)}}}" for i in range(len(ds))),
        "Method & " + " & ".join(f"$L={n}$" for _ in ds for n in NS) + " \\\\", "\\midrule"]
    for lab, key in rows:
        cells = []
        for d, n in cols:
            if not present[(lab, d, n)]:
                cells.append("--")
                continue
            mse = st[(d, n, key(d))][0]
            cells.append(_fmt(mse, mse == best[(d, n)]))
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def mse_tables(results, out):
    files = {name: ["% requires \\usepackage{booktabs}"] for name in
             list(GROUPS) + ["shcv_table_p2_d20-50.tex"]}
    for mode in ("exact", "sampled"):
        st = mse_stats(results, mode)
        for name, groups in GROUPS.items():
            files[name] += [f"% ---- {mode} ----"] + [mse_table(mode, ds, st) + "\n" for ds in groups]
        files["shcv_table_p2_d20-50.tex"] += [
            f"% ---- {mode} ----",
            mse_table(mode, HIGH_DS, st, rows=HIGH_ROWS,
                      note="--: the numerical 5-design needs more than $L$ directions "
                           "(478 per antipodal copy in $d = 20$, 6003 in $d = 50$).") + "\n"]
    for name, parts in files.items():
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(parts))
        print("saved", os.path.join(out, name))


# ---------------------------------------------------------------------------
# Design error tables
# ---------------------------------------------------------------------------

LMAX, TOL = 16, 1e-12


def _exact_degrees(X):
    """Degrees l <= LMAX whose monomial moments all match the sphere to machine precision."""
    ok = set()
    for l in range(1, LMAX + 1):
        alpha, target = ps.design_conditions(X.shape[1], l, antipodal=False)
        res = ps.moment_residual(X, alpha, target, jac=False)[0]
        if np.abs(res[alpha.sum(axis=1) == l]).max() < TOL:
            ok.add(l)
    return ok


def design_errors(X):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    e = np.sqrt(np.maximum(ps.design_error(X, LMAX), 0.0))
    ok = _exact_degrees(X)
    # e_l is the square root of an O(1e-16) residual for exact degrees: round-off shows as ~1e-8
    return [0.0 if (l in ok or e[l - 1] < 1e-6) else e[l - 1] for l in range(1, LMAX + 1)]


def _fmt2(x):
    if x == 0:
        return "$0$"
    ex = math.floor(math.log10(x))
    if round(x / 10 ** ex, 2) >= 10:
        ex += 1
    return f"${x / 10 ** ex:.2f}\\cdot 10^{{{ex}}}$" if ex != 0 else f"${x:.2f}$"


def design_table(d, sets, out):
    cols = [(name, len(X), design_errors(X)) for name, X in sets]
    lines = [
        "\\begin{table}[t]", "\\centering", "\\small",
        f"\\caption{{Integration error of spherical harmonics on $\\mathbb{{S}}^{d - 1}$ ($d = {d}$) by degree $\\ell$: "
        "RMS error, over uniformly random rotations of the point set, of a degree-$\\ell$ harmonic with "
        "unit $L^2$ norm, $e_\\ell = \\big(N^{-2}\\sum_{i,j} G_\\ell(\\langle x_i, x_j\\rangle)\\big)^{1/2}$ "
        "with $G_\\ell$ the normalized Gegenbauer polynomial. For $N$ i.i.d.\\ uniform points "
        "$e_\\ell = N^{-1/2}$ at every degree (last row). Entries $0$ are exact up to round-off ($e_\\ell < 10^{-6}$).}",
        f"\\label{{tab:design_errors_d{d}}}",
        "\\begin{tabular}{c" + "c" * len(cols) + "}", "\\toprule",
        "Degree $\\ell$ & " + " & ".join(f"{name} ($N = {n}$)" for name, n, _ in cols) + " \\\\",
        "\\midrule"]
    for l in range(1, LMAX + 1):
        lines.append(f"{l} & " + " & ".join(_fmt2(e[l - 1]) for _, _, e in cols) + " \\\\")
    lines += ["\\midrule",
              "i.i.d.\\ (same $N$) & " + " & ".join(_fmt2(1 / math.sqrt(n)) for _, n, _ in cols) + " \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    path = os.path.join(out, f"design_errors_d{d}.tex")
    with open(path, "w") as f:
        f.write("% requires \\usepackage{booktabs}\n" + "\n".join(lines) + "\n")
    print("saved", path)


def design_tables(out):
    design_table(4, [("$D_4$ roots", ps.d4_roots()), ("Numerical 5-design", dr.base_design(4))], out)
    # d = 3: the numerical antipodal 5-design with 20 points (the benches use the dodecahedron)
    design_table(3, [("Icosahedron", ps.icosahedron()),
                     ("Numerical 5-design", np.loadtxt(dr.design_file(3, 5, 20)))], out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write the paper's LaTeX tables")
    ap.add_argument("--results", default=dr.RESULTS_DIR)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mse_tables(a.results, a.out)
    design_tables(a.out)
