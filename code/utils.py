"""Shared helpers: fixed method colors, robust figure saving, CSV row replacement."""
import csv
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One fixed color per method, the same in every figure. (These reproduce the paper figures;
# note that E7 and SSW share a color, as in the paper's d = 7 plots.)
METHOD_COLORS = {
    "Spiral": "#1f77b4",
    "Riesz s=1": "#ff7f0e",
    "Proj. Riesz s=1": "#2ca02c",
    "SSW": "#d62728",
    "Orthonormal frames": "#7f7f7f",
    "Rot. 5-design": "#9467bd",
    "Rot. D4 roots (5-design)": "#8c564b",
    "Rot. D5 roots (3-design)": "#bcbd22",
    "Rot. E7 roots (5-design)": "#d62728",
    "Rot. E8 roots (7-design)": "#ff9896",
    "Rot. 7-design": "#e377c2",
    "Rot. 11-design": "#17becf",
    "Rot. icosahedra": "#aec7e8",
    "Lebedev": "#000000",
    "Ahrens-Beylkin": "#b8860b",
    "Random (MC)": "#444444",
}

# Paper style: larger fonts
PAPER_RC = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 16,
            "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
            "figure.titlesize": 17}


def method_color(name):
    return METHOD_COLORS.get(name, "#333333")


def save_figure(fig, path, dpi=150, tries=20, wait=0.5):
    """Save via a temporary file and move it into place, retrying for a few seconds (on
    Windows a viewer or indexer can briefly lock a just-written PNG)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    root, ext = os.path.splitext(path)
    tmp = f"{root}.tmp{os.getpid()}{ext}"
    try:
        fig.savefig(tmp, dpi=dpi)
        for k in range(tries):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                if k == tries - 1:
                    raise
                time.sleep(wait)
    finally:
        plt.close(fig)
        if os.path.exists(tmp):
            os.remove(tmp)


def drop_rows(path, drop):
    """Remove the rows with drop(row) true from a CSV file, if it exists; returns how many."""
    if not os.path.exists(path):
        return 0
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    keep = [r for r in rows if not drop(r)]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(keep)
    return len(rows) - len(keep)


def upsert_rows(path, fields, rows, key):
    """Write rows (dicts) into the CSV at path, replacing earlier rows with the same key(row)."""
    new = {key(r): r for r in rows}
    old = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if key(r) not in new]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(old + list(new.values()))
