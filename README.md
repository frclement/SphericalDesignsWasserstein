# SphericalDesignsWasserstein

Spherical designs to improve sampling for sliced Wasserstein: code, point sets and figures.

This folder contains the code that generates the direction sets on the sphere and runs the
four experiments (Gaussians in the SHCV setup, ShapeNet point clouds, MNIST, color transfer).
It also contains the numerically found spherical designs, the raw results, and the figures
and tables of the paper.

```
paper_release/
  README.md          this file
  requirements.txt   Python packages
  code/              direction sets, SW estimators, experiments, figure/table scripts
  points/            numerically found t-designs, Ahrens-Beylkin quadratures, Riesz and
                     projective Riesz sets (.txt)
  plots/             the figures and LaTeX tables of the paper
  results/           raw results of the experiments (CSV), from which plots/ is drawn
  data/              input data: ShapeNet point clouds, MNIST, the two color-transfer images
```

## Installation

Python 3.10 or later (the results were produced with Python 3.14):

```
pip install -r requirements.txt
```

SciPy 1.15 or later is required for the Lebedev rules (`scipy.integrate.lebedev_rule`).
Run every script from the `code/` folder:

```
cd code
```

## Direction sets (`code/pointsets.py`, `code/directions.py`)

`pointsets.py` contains the generators. `directions.py` defines the methods compared in the
experiments: their names, the dimensions they apply to, and how each run is randomized. The
names below are the names used in the results files.

| Method | Construction | Randomization per run |
|---|---|---|
| `Random (MC)` | i.i.d. uniform directions | new draw |
| `Orthonormal frames` | independent Haar-random orthonormal frames (`orthonormal_sphere_samples`) | new frames |
| `Riesz s=1` | minimizer of the Riesz energy sum 1/\|x_i - x_j\| (`riesz_minimize`, L-BFGS) | Haar rotation |
| `Proj. Riesz s=1` | minimizer of the projective Riesz energy sum (1 - <x_i, x_j>^2)^(-1/2) (`projective_riesz_minimize`) | Haar rotation |
| `SSW` | minimizer of SSW_2^2 to the uniform measure (Bonet et al., ICLR 2023; `ssw_minimize`) | Haar rotation |
| `Spiral` (d = 3) | generalized spiral (Rakhmanov-Saff-Zhou; `generalized_spiral`) | Haar rotation |
| `Rot. 5-design`, `Rot. 7-design`, `Rot. 11-design` | whole, independently rotated copies of an antipodal t-design, one point per antipodal pair (`rotated_designs`). In d = 3 the 5-design is the dodecahedron or icosahedron (shown as "Rot. dodecahedron/icosahedron" in the figures); otherwise the designs are the numerical ones in `points/designs` | new rotations |
| `Rot. D4 roots (5-design)`, `Rot. D5 roots (3-design)`, `Rot. E7 roots (5-design)`, `Rot. E8 roots (7-design)` | rotated copies of root systems (classical designs, generated in code) | new rotations |
| `Rot. icosahedra` (d = 3) | rotated copies of the icosahedron (6 directions per copy) | new rotations |
| `Lebedev` (d = 3) | half Lebedev rule (one node per antipodal pair) of the highest positive-weight precision that fits in the budget, with its weights | Haar rotation |
| `Ahrens-Beylkin` (d = 3) | icosahedrally invariant quadrature of the highest degree that fits in the budget (Ahrens & Beylkin 2009; `ahrens_beylkin_quadrature`), with its weights, halved when antipodal | Haar rotation |

Fixed-size sets use whole copies only. A budget L therefore gives (directions per copy) ×
floor(L / directions per copy) directions: 10 per copy for the dodecahedron, and the
directions per copy listed in `points/index.csv` for the other designs. A design is skipped
when one copy does not fit in L. For example, the numerical 5-design in d = 50 would need
6003 directions per copy.

Expensive sets are built once and cached as `.npz` files in `cache/`. You can choose another
folder with `--cache-dir` or the `SW_CACHE_DIR` environment variable. The numerical designs,
the Ahrens-Beylkin rules and the Riesz and projective Riesz sets of the Gaussian, ShapeNet
and color-transfer experiments are in `points/`. The SSW
sets and the MNIST sets (d = 784) are rebuilt deterministically (seed 0) on the first run;
the MNIST ones take a long time.

Run seeds are derived from (seed 0, d, L, method name, run index), so a method's directions
do not depend on which other methods are run.

## Running the experiments

Each bench writes its results to `results/<bench>/`. Rows of the cases that are rerun are
replaced, and the other rows are kept.

### Gaussians, SHCV setup (`bench_gaussians.py`)

This is the setup of Leluc et al., "Sliced-Wasserstein Estimation with Spherical Harmonics as
Control Variates" (ICML 2024, Sec. 5.1). There is one pair of Gaussians per dimension, drawn
exactly as in their scripts. The target is SW_2^2 (p = 2), estimated 100 times per method and
budget L. Two settings:

- `exact`: the closed-form 1D W_2^2 of the projected Gaussians.
- `sampled`: 1000 points drawn once from each Gaussian.

The reference values are more accurate than the paper's 1e8 random projections:

- d = 3: a 4e6-point spiral.
- d = 4, 5: product cubatures exact to degree 131.
- Other d: 4e7 directions in random rotations of a fixed set.
- Sampled setting: a control-variate correction on top of the above.

```
python bench_gaussians.py                                    # both settings, d = 3 4 5 7 8 20 50, L = 128 ... 2048
python bench_gaussians.py --mode exact --d 3 4 --n 256 1024 --runs 10
python bench_gaussians.py --d 3 --methods "Rot. icosahedra"  # add or rerun single methods
python bench_gaussians.py --methods all                      # every method, Monte Carlo included
```

By default it runs the paper's methods for each d: every method that applies except Monte
Carlo, with SSW only for d < 10. In d = 3 this includes `Rot. icosahedra` for the icosahedron
variants of the figures.

Outputs in `results/gaussians/{exact,sampled}/`:

- `results_p2.csv`: one row per (d, L, method, run), with the run seed, the number of
  directions, the estimate, the reference, and the squared and relative errors.
- `references_p2.csv`: the reference value and its absolute accuracy for each d.

### ShapeNet (`bench_shapenet.py`)

SW_2^2 between pairs of 3D point clouds from `data/data_3D_point_cloud.npy`, with 20 runs per
method and budget L = 256 ... 2048. The reference uses a 4e6-point spiral, and its accuracy is
estimated from the 2e6-point spiral.

```
python bench_shapenet.py                                     # the paper's pairs (8, 32), (32, 35), (8, 35)
python bench_shapenet.py --pairs 0 1 2 3 --n 256 512 --runs 5
```

Outputs in `results/shapenet/`: `results_p2.csv` and `references_p2.csv`.

### Color transfer (`style_transfer.py`)

This is the gradient-flow color transfer of Nguyen, Bariletto & Ho, "Quasi-Monte Carlo for 3D
Sliced Wasserstein" (ICLR 2024, Sec. 4.3):

1. Each image is reduced to a 3000-color palette by k-means.
2. The source palette follows an Euler scheme on SW_2 (step 1, 1000 iterations), with new
   directions at every iteration.
3. The score is W_2^2 between the final and the target palettes.

The methods are Monte Carlo, Riesz, projective Riesz, orthonormal frames, rotated 5-design
(dodecahedra), Lebedev and spiral.

```
python style_transfer.py ../data/style_images/s1.bmp ../data/style_images/t1.bmp --L 25 --seeds 500
python style_transfer.py ../data/style_images/s1.bmp ../data/style_images/t1.bmp --L 10 100 --methods Riesz Spiral
```

Outputs in `results/style_transfer/`:

- `s1-to-t1_results.csv`: W_2^2 per budget L, method and seed.
- `s1-to-t1_L{L}.png`: the seed-0 images side by side.
- One image per method.

`results/` contains the paper's runs: L = 10, 21, 30 and 100 with 10 seeds, and L = 25 with
500 seeds.

`python make_style_table.py --L 25` writes a LaTeX table (booktabs) of these results to
`results/style_transfer/s1-to-t1_L25_table.tex`. For each method it gives the number of
directions and the mean ± standard error, standard deviation, median, minimum and maximum of
W_2^2 over all saved seeds.

### MNIST (`bench_mnist.py`)

This follows Sisouk, Delon & Tierny, "A User's Guide to Sampling Strategies for Sliced
Optimal Transport" (TMLR 2025, Sec. 4.5).

1. 30 clouds of 200 MNIST images (d = 784), 3 per digit.
2. The 30 × 30 matrix of SW_2^2 estimates for L = 100, 1100, ..., 10100, with 10 runs.
3. Scores: the relative Frobenius error against a reference matrix from 1e6 directions, and
   the NMI and ARI of k-means on MDS and t-SNE layouts.

```
python bench_mnist.py                        # all methods and budgets (slow: large Riesz / SSW sets in d = 784)
python bench_mnist.py --ns 100 1100 --runs 2 --methods "Random (MC)" "Orthonormal frames"
python bench_mnist.py --replot               # summary and plots from results/mnist/results.csv
```

Outputs in `results/mnist/`:

- `results.csv`
- `reference.csv` and `reference_matrix.npy`
- `summary_scores.csv`
- the plots `rel_error_vs_n.png`, `tsne_ari_vs_n.png`, `mds_ari_vs_n.png` and
  `reference_matrix.png`

### Figures and tables of the paper

```
python make_paper_figures.py                 # figures from results/gaussians and results/shapenet
python make_tables.py                        # LaTeX tables
```

Both write to `results/paper/`, or to another folder with `--out`. Run on the shipped
`results/`, they reproduce the files in `plots/` exactly. `--out ../plots` overwrites the
shipped copies.

### Exporting new point sets

```
python export_points.py --cache-dir path/to/cache
```

This writes every design and Ahrens-Beylkin rule found in a cache folder, and the Riesz and
projective Riesz sets of the paper's (d, n), to `points/`, as described below, and rewrites
`points/index.csv`.

## The `points/` folder

These are the point sets found numerically, as plain text files with one point per line and
space-separated coordinates, written with 17 significant digits so they load back exactly.

- **`designs/design_d{d}_t{t}_N{N}.txt`**: antipodal spherical t-designs with N points on
  S^{d-1} (N lines of d coordinates). The points are ordered [Y; -Y], so line i + N/2 is
  minus line i. The experiments use one point per antipodal pair, which is N/2 directions
  per rotated copy. The designs were found by minimizing the design energy (L-BFGS) and then
  solving the moment equations by Gauss-Newton. All are exact to about 1e-15.
- **`ahrens_beylkin/ahrens_beylkin_N{N}.txt`**: icosahedrally invariant quadratures on S^2,
  exact for all polynomials of degree at most N. Each line is one node with four numbers,
  `x y z weight`, and the weights sum to 1. The rules with an even number of nodes per
  antipodal pair are halved by the code (one node per pair, weight doubled).
- **`riesz/riesz_s1_d{d}_n{n}.txt`**: n points on S^{d-1} minimizing the Riesz energy
  sum_{i != j} 1/|x_i - x_j| (s = 1), one unit vector per line (n lines of d coordinates).
- **`projective_riesz/projriesz_s1_d{d}_n{n}.txt`**: n unit vectors (lines through the
  origin) in R^d minimizing the projective Riesz energy
  sum_{i != j} (1 - <x_i, x_j>^2)^(-1/2) (s = 1), one per line. Each vector stands for the
  line {x, -x}; the sign is arbitrary.

  Both kinds are local minimizers found by L-BFGS from one random start (seed 0). The
  experiments apply an independent Haar rotation to the set in each run. The files cover
  d = 3, 4, 5, 7, 8, 20, 50 with n = 128, 256, 512, 1024, 2048 (Gaussian and ShapeNet
  benches), and d = 3 with n = 10, 21, 25, 30, 100 (color transfer). The projective Riesz
  sets with n = 2048 are also used for the reference values. The MNIST sets (d = 784, about
  0.8 GB) are not included.
- **`index.csv`**: one line per file, with the kind, dimension d, strength t (or degree N),
  number of points, directions per copy, the check error recomputed at export (maximum moment
  error for designs, maximum harmonic error for quadratures, maximum deviation of the norms
  from 1 for Riesz sets), the energy (Riesz sets), and where the set is used. Some
  files are not used in the paper and are kept for completeness. Ahrens-Beylkin rules marked
  "loaded and rejected" are read and found too large for a budget: keep them, otherwise the
  code tries to rebuild them, which can take hours.

The designs used in the paper:

| d | t | Points (directions per copy) | Used as |
|---|---|---|---|
| 3 | 5 | 20 (10) | `design_errors_d3` table only; the experiments use the dodecahedron |
| 3 | 7 | 32 (16) | Rot. 7-design |
| 3 | 11 | 70 (35) | Rot. 11-design |
| 4 | 5 | 32 (16) | Rot. 5-design, `design_errors_d4` table |
| 4 | 7 | 64 (32) | Rot. 7-design |
| 5 | 5 | 44 (22) | Rot. 5-design (labelled "22 dirs/copy" in d = 5) |
| 5 | 7 | 114 (57) | Rot. 7-design |
| 7 | 5 | 82 (41) | Rot. 5-design |
| 7 | 7 | 320 (160) | Rot. 7-design |
| 8 | 5 | 106 (53) | Rot. 5-design |
| 8 | 7 | 502 (251) | Rot. 7-design |
| 20 | 5 | 956 (478) | Rot. 5-design |

The Ahrens-Beylkin rules used are of degree 15, 26, 38, 53 and 76, for L = 128, 256, 512,
1024 and 2048 (46, 252, 512, 972 and 1992 directions).

The classical designs (dodecahedron, icosahedron, D4, D5, E7 and E8 roots) and the Lebedev
rules are generated by the code and are not in `points/`.

To load a set:

```python
import numpy as np
X = np.loadtxt("points/designs/design_d4_t5_N32.txt")             # (32, 4)
A = np.loadtxt("points/ahrens_beylkin/ahrens_beylkin_N53.txt")    # (972, 4)
nodes, weights = A[:, :3], A[:, 3]
R = np.loadtxt("points/projective_riesz/projriesz_s1_d20_n1024.txt")  # (1024, 20)
```

## The `plots/` folder

These are the figures and tables of the paper, at p = 2. They can be regenerated with
`make_paper_figures.py` and `make_tables.py`.

**Gaussian box plots at budget L = 1024** (100 runs):

- `shcv_exact_p2_d{3,4,5,7,8}_n1024.png`: closed-form setting.
- `shcv_sampled_p2_d{20,50}_n1024.png`: 1000 samples per Gaussian.

Each box shows the absolute error |estimate − reference| of SW_2^2 over the runs: median,
quartiles, whiskers at 1.5 IQR, and outliers as circles. The green triangle is the RMSE and
the dashed line is the accuracy of the reference. Two details:

- In d = 3, the Lebedev and Ahrens-Beylkin labels give the rule's degree of exactness
  ("77-des.", "53-des.").
- A note at the bottom lists methods skipped at this budget, such as the 5-design in d = 50.

**Gaussian error against the budget L = 128 ... 2048** (closed form, d = 3, 4, 5, 7, 8):

- `mse_vs_n_p2_d{d}.png`: the MSE, the mean over runs of (estimate − reference)^2.
- `rmse_vs_n_p2_d{d}.png`: the same curves as the RMSE, the square root of the MSE.

**ShapeNet box plots at L = 1024** (20 runs), for the pairs (8, 32), (32, 35) and (8, 35):

- `sw_shapenet_p2_pair{i}-{j}_n1024.png`: relative error |estimate − reference| / reference.
  The triangle is the mean relative error.

**ShapeNet error against L = 256 ... 2048**:

- `mse_vs_n_p2_pair{i}-{j}.png`, `rmse_vs_n_p2_pair{i}-{j}.png`: MSE and RMSE, as for the
  Gaussians.

**`*_icosahedron.png`**: the same d = 3 figures, Gaussian (closed form) and ShapeNet, with
rotated icosahedra (6 directions per copy) in place of the rotated dodecahedra (10 directions
per copy), at the same position and color.

**Tables**:

- `shcv_table_p2_d4-8.tex`, `shcv_table_p2_d4-7.tex`, `shcv_table_p2_d20-50.tex`: MSE of the
  SW_2^2 estimates in the Gaussian bench (not RMSE) at L = 256 and 1024, for the closed-form
  and sampled settings. The best value per column is in bold. "--" marks a 5-design that
  does not fit in the budget.
- `design_errors_d3.tex`, `design_errors_d4.tex`: RMS integration error per degree ℓ of a
  unit-norm degree-ℓ spherical harmonic over random rotations of a point set. The d = 3 table
  compares the icosahedron with the numerical 5-design with 20 points; the d = 4 table
  compares the D4 roots with the numerical 5-design with 32 points. The last row is the
  i.i.d. value N^(-1/2).

## The `results/` folder

These are the raw results behind the paper (p = 2).

- `results/gaussians/{exact,sampled}/`: `results_p2.csv` and `references_p2.csv`. They
  include the `Rot. icosahedra` runs (d = 3, closed form) used by the icosahedron figures.
- `results/shapenet/`: `results_p2.csv` and `references_p2.csv`, for the paper's three pairs,
  with `Rot. icosahedra`.
- `results/mnist/`: results, reference matrix and summary scores.
- `results/style_transfer/s1-to-t1_results.csv`: W_2^2 per budget L, method and seed.

## Notes on reproducibility

- In the Gaussian bench, the d = 3 `SSW` runs were made when the method was called
  "SSW min. (Bonet)". Their run seeds come from that name (`directions.SEED_NAME`), so the
  saved runs are reproduced exactly.
- The method colors reproduce the paper's figures. As a result, `SSW` and the E7 root system
  share the same red in the d = 7 Gaussian plots.
