# Learning-Augmented and Randomized Algorithms for Line Aggregation with Delays

**Tianhang Lu, Runtian Ren, Shengcai Liu, Ke Tang**

Guangdong Provincial Key Laboratory of Brain-Inspired Intelligent Computation, Department of Computer Science and Engineering, Southern University of Science and Technology, Shenzhen 518055, China

Contact: `liusc3@sustech.edu.cn`

[Overview](#overview) · [Key Results](#key-results) · [Repository Structure](#repository-structure) · [Quick Start](#quick-start) · [Reproducibility](#reproducibility) · [Citation](#citation)

---

## Overview

This repository contains the experimental code and results for **[Learning-Augmented and Randomized Algorithms for Line Aggregation with Delays](https://arxiv.org/abs/2607.27807)** (AAAI 2027).

Line Aggregation with Delays (LAD) models requests that arrive over time at positions on a rooted line. A service pays for the length it covers and clears pending requests within that length; requests accumulate delay cost until they are served. The paper studies how predictions and randomization improve online decisions about when to serve and how far to extend each service.

The implementation includes synthetic instance generation, perturbed advice, an offline optimal benchmark, nine online algorithm configurations, computation of average empirical competitive ratios (AECRs), and the six-panel experiment figure.

---

## Key Results

For a trust parameter $\lambda \in (0,1]$, the paper establishes the following guarantees:

| Algorithm | Robustness | Consistency | Classical competitive ratio |
| --- | --- | --- | --- |
| Learning-Augmented Balance (LA-B) | $4/\lambda + 1/\lambda^2$ | $4+\lambda$ | $5$ at $\lambda=1$ |
| Randomized Balance (RB) | — | — | $e+1$ |
| Learning-Augmented Randomized Balance (LA-RB) | $e/\lambda + 1/\lambda^2$ | $e+\lambda$ | $e+1$ at $\lambda=1$ |

The randomized guarantees hold against an oblivious adversary. The paper also establishes a randomized lower bound of $e$ for LAD.

The experiments compare four LA-B settings, four LA-RB settings, and Blind-Following under two spatial distributions and three temporal request-count distributions. At $\lambda=1$, LA-B reduces to Balance and LA-RB reduces to RB.

---

## Repository Structure

```text
.
├── main.py             # Instances, advice, offline benchmark, online algorithms and plots
├── make_hard_instance.py # Hard-instance schematic for Figure 1
├── requirements.txt    # Pinned Python dependencies
├── results/            # Released experiment data and figures
│   ├── config.json
│   ├── raw_results.csv
│   ├── summary_results.csv
│   ├── spatial_pmfs.csv
│   ├── aecr.pdf
│   ├── aecr.png
│   ├── aecr.svg
│   ├── hard_instance.pdf
│   ├── hard_instance.png
│   └── hard_instance.svg
├── .gitignore          # Excludes caches and newly generated run directories
└── README.md
```

`main.py` is self-contained and does not import project-local modules. Its main components are:

| Component | Implementation |
| --- | --- |
| Synthetic instances | `generate_synthetic`, `spatial_probabilities`, `draw_counts` |
| Advice perturbation and repair | `perturb_synthetic`, `repair_advice` |
| Offline optimal benchmark | `offline_optimal` and the sparse MILP construction helpers |
| Online algorithms | `simulate_balance_family`, `evaluate_algorithms` |
| Experiment aggregation | `summarize`, `write_summary` |
| Figure generation | `make_plots`, `save_figure` |

---

## Quick Start

### 1. Environment Setup

The code has been tested with Python 3.9 and the package versions pinned in `requirements.txt`.

```bash
git clone https://github.com/RealInsistWu/Learning-Augmented-LAD.git
cd Learning-Augmented-LAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Plotting requires the Helvetica and Times font families to be installed. The released figures use Helvetica for experiment labels, Times for schematic labels, and Matplotlib’s Computer Modern math fonts for mathematical notation. Plotting uses the non-interactive Agg backend and MathText; no display server or external TeX installation is required.

### 2. Run a Small End-to-End Experiment

```bash
python main.py --quick --milp-time-limit 30 --out-dir results/smoke
```

The quick profile uses 16 time steps, 12 locations, one trial per distribution, and replacement rates $0$, $0.5$ and $1$. It checks the full generation, optimization, evaluation and plotting pipeline. Use the full protocol below for the paper's experimental settings.

### 3. Run the Paper Settings

```bash
python main.py \
  --time-steps 100 \
  --locations 100 \
  --synthetic-trials 100 \
  --spatial-distributions uniform,discrete_normal \
  --distributions poisson,lomax,iterated_poisson \
  --replacement-rates 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 \
  --lambdas 0.4,0.6,0.8,1 \
  --seed 42 \
  --error sd \
  --out-dir results/paper
```

The default configuration matches these settings. The full experiment solves many offline optimization problems and takes substantially longer than the quick profile.

### 4. Recreate Figures from Released Results

The published experiment data are included in `results/`, so both paper figures can be recreated without rerunning the experiments:

```bash
python main.py --plot-only --out-dir results
python make_hard_instance.py --out-dir results
```

The released directory contains:

```text
results/
├── config.json           # Experiment parameters
├── spatial_pmfs.csv      # Spatial probability distributions
├── raw_results.csv       # Per-trial costs and cost ratios to OPT
├── summary_results.csv   # Mean, standard deviation and trial count
├── aecr.png              # Experiment figure preview
├── aecr.pdf              # Experiment figure PDF
├── aecr.svg              # Experiment figure SVG
├── hard_instance.png     # Hard-instance schematic preview
├── hard_instance.pdf     # Hard-instance schematic PDF
└── hard_instance.svg     # Hard-instance schematic SVG
```

The released files above are tracked in this repository. New experiment runs under `results/smoke` and `results/paper` remain local and are ignored by Git. To replot a new full run, use `python main.py --plot-only --out-dir results/paper`. Figure 1 uses a seven-inch canvas with 10 pt main labels. Figure 2 retains the original six-panel layout, two-row legend, uncertainty-fill colors and transparency. Foreground curves use darker shades of the original hues to maintain contrast over the shaded regions. Dash-dot, dotted and dashed method families are retained, with lambda-dependent dash spacing for grayscale reading. Labels use regular Helvetica or Times, with Computer Modern for mathematical notation. Main labels remain at least 9 pt and stroked lines at least 0.5 pt at manuscript width. The legend stays above the panels, clear of the vertical axis title. PDF text is exported as vector outlines, avoiding Type 3 and CID/Identity-H fonts. All recorded mean values and uncertainty ranges remain unchanged.

For all command-line options:

```bash
python main.py --help
```

---

## Reproducibility

### Released Data

| File | Contents |
| --- | --- |
| `results/raw_results.csv` | 59,400 per-trial experiment records |
| `results/summary_results.csv` | 594 aggregated algorithm–distribution–replacement-rate configurations |
| `results/spatial_pmfs.csv` | 200 spatial probability entries for the two spatial distributions |
| `results/config.json` | Parameters used for the released experiment results |
| `results/aecr.pdf`, `results/aecr.png`, `results/aecr.svg` | The paper's six-panel experiment figure |
| `results/hard_instance.pdf`, `results/hard_instance.png`, `results/hard_instance.svg` | The hard-instance schematic generated by `make_hard_instance.py` |

The release contains the recorded experiment results and spatial probabilities. Request-level synthetic instances are generated by the code using the saved configuration and random seed.

### Experiment Settings

| Setting | Paper configuration |
| --- | --- |
| Time horizon and locations | $T=N=100$ |
| Independent trials | 100 per spatial–temporal distribution pair |
| Spatial distributions | Uniform and discrete normal |
| Discrete-normal parameters | $\mu=(N+1)/2$, $\sigma=(N-1)/6$ |
| Temporal distributions | Poisson, Lomax, and 10-times iterated Poisson |
| Request delay rates | Independent $\operatorname{Unif}[0,1]$ samples |
| Advice noise | Independent deletion and insertion at each time–location pair |
| Replacement rates | $0,0.1,\ldots,1$ |
| Trust parameters | $\lambda \in \{0.4,0.6,0.8,1\}$ |
| Reported metric | Average empirical competitive ratio (AECR), the mean of per-trial online/OPT cost ratios |
| Shaded bands | One standard deviation across trials (`--error sd`) |
| Base random seed | 42 |

The offline benchmark uses SciPy's HiGHS-backed mixed-integer solver over services at request-arrival times and request locations. The implementation checks solver success and verifies the extracted schedule against the optimization objective. The default relative MIP gap is $10^{-9}$. An optional `--milp-time-limit` limits each offline solve; an unsuccessful solve raises an error rather than being used as an optimal benchmark.

The summary table stores this metric in the `aecr` column.

Random seeds are derived deterministically from experiment identifiers. `--trial-start` selects the first zero-based trial ID when running separate trial ranges.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{lu2027learning,
  title     = {Learning-Augmented and Randomized Algorithms for Line Aggregation with Delays},
  author    = {Lu, Tianhang and Ren, Runtian and Liu, Shengcai and Tang, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## Acknowledgments

This work was supported in part by the Natural Science Foundation of China under Grant T2495254, Grant 92682123 and Grant 62502192.
