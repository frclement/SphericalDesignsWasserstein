"""LaTeX table of the color-transfer results for one L: W_2^2 between the final and the target
palettes, summarized over all seeds saved in results/style_transfer/{tag}_results.csv.

Usage: python make_style_table.py [--L 25] [--tag s1-to-t1]
Writes results/style_transfer/{tag}_L{L}_table.tex (booktabs) and prints it.
"""
import argparse
import csv
import os

import numpy as np

import style_transfer as st


def main(L, tag, out_dir):
    with open(os.path.join(out_dir, f"{tag}_results.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["L"]) == L]
    vals = {m: np.array([float(r["w2sq"]) for r in rows if r["method"] == m]) for m in st.NAMES}
    vals = {m: v for m, v in vals.items() if len(v)}
    counts = {len(v) for v in vals.values()}
    runs = min(counts)
    best = min(vals, key=lambda m: vals[m].mean())
    n_dirs = {m: len(st.directions(m, L, np.random.default_rng(0))[0]) for m in vals}
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Color transfer ($L = {L}$ directions per iteration): $W_2^2$ between the "
             rf"final and the target palettes after 1000 iterations, over {runs} runs per method "
             r"(mean $\pm$ standard error, standard deviation, median, minimum and maximum). "
             r"Lower is better; the best mean is in bold.}",
             rf"\label{{tab:style_transfer_L{L}}}",
             r"\begin{tabular}{lrcrrrr}", r"\toprule",
             r"Method & Dir. & Mean $\pm$ s.e. & Std & Median & Min & Max \\", r"\midrule"]
    for m, v in vals.items():
        mean = f"{v.mean():.3f} \\pm {v.std(ddof=1) / np.sqrt(len(v)):.3f}"
        mean = rf"$\mathbf{{{mean}}}$" if m == best else f"${mean}$"
        lines.append(f"{st.LABELS[m]} & {n_dirs[m]} & {mean} & {v.std(ddof=1):.3f} & "
                     f"{np.median(v):.3f} & {v.min():.3f} & {v.max():.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    if len(counts) > 1:
        print(f"note: run counts differ across methods: {sorted(counts)}")
    path = os.path.join(out_dir, f"{tag}_L{L}_table.tex")
    with open(path, "w") as f:
        f.write(tex)
    print(tex)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LaTeX table of the color-transfer results")
    ap.add_argument("--L", type=int, default=25)
    ap.add_argument("--tag", default="s1-to-t1")
    ap.add_argument("--out-dir", default=st.OUT_DIR)
    a = ap.parse_args()
    main(a.L, a.tag, a.out_dir)
