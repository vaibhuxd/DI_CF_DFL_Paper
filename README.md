# Decision-Induced Conformal Feasibility Calibration for Joint Objective-and-Constraint Decision-Focused Learning

**Author:** Vaibhav Shishodia (GR Global Academy, Dadri, Gautam Buddha Nagar, Uttar Pradesh, India)  
**Contact:** `contact@vaibhavshishodia.com`  
**Paper PDF:** [`paper/research_paper.pdf`](paper/research_paper.pdf) (13 pages, IEEE double-column)  
**LaTeX Source & BibTeX:** [`paper/manuscript_ieee.tex`](paper/manuscript_ieee.tex) | [`paper/references.bib`](paper/references.bib) (36 verified references)  
**Repository:** https://github.com/vaibhuxd/DI_CF_DFL_Paper

---

## Overview

This repository provides the complete, 100% open-source implementation, real meteorological dataset, experimental logs, publication figures, automated verification test suite (`23/23` passing), and IEEE manuscript for **`DI-CF-DFL`** and **`Online DI-ACF-DFL`**.

### Key Contributions
1. **Monotone Decision-Induced Feasibility Envelope (Theorem 1):** Discrete MILP vertex switches violate standard Conformal Risk Control monotonicity on **22.6%–27.6%** of calibration trajectories (`NMR`). Our monotone envelope restores exact finite-sample distribution-free joint feasibility across $m$ coupled uncertain constraints without $m$-way Bonferroni blow-up, incurring only **1.56%–2.31%** empirical conservativeness slack.
2. **Top-Clipped Online Shift Control (Theorem 2):** `Online DI-ACF-DFL` proves an unconditional, distribution-free cumulative joint violation upper bound under arbitrary non-stationary distribution shift.
3. **Multi-Benchmark Open-Source Validation:**
   - **Benchmark 1 (`J-MDKP`, 8 seeds, 11 baselines, $m \in \{1,3,5,10\}$):** `DI-CF-DFL` sustains certified `JFR = 0.936–0.953` and `FNV = 0.770–0.785` across all $m$, while joint parameter-space Conformal RO collapses from `0.380` to `0.004` ($p=0.0078$, paired Wilcoxon) and uncalibrated `FA-DFL` degrades from `81.2%` to `59.4%` feasibility.
   - **Benchmark 2 (`India-Grid-Shift`, 610 real days, 5 seeds):** Driven by **1,461 real days (2022–2025)** of Copernicus **ERA5** solar, wind, temperature, cloud, humidity, and precipitation data across Delhi, Jaipur, Bengaluru, and Chennai (Open-Meteo, CC-BY 4.0; SHA-256 `44c9825f93f0ae88...`). Under real Southwest Monsoon shifts, `Online DI-ACF-DFL` ($\gamma=0.05$) sustains **90.1% full** and **91.1% monsoon** joint feasibility strictly below its Theorem 2 upper bound (`0.1048`), with `0.0%` safe fallbacks.
   - **Benchmark 3 (`Solver-Ablation`, 5 seeds):** Verifies solver-agnostic certification across exact `HiGHS` MILP, `LP-Relax + Rounding` (**12.6× faster** at $m=5, d=24$ with **99.1%** exact FNV), and quantum-inspired ballistic Simulated Bifurcation (`bSB`).

---

## Repository Structure

```text
├── data/
│   ├── fetch_openmeteo_india.py         # Fetches real 2022–2025 India ERA5 open dataset (CC-BY 4.0)
│   ├── india_era5_daily_2022_2025.csv   # Archived 1,461-day × 40-column ERA5 dataset
│   └── india_era5_metadata.json         # Source provenance & SHA-256 checksum
├── experiments/
│   ├── solvers.py                       # Exact HiGHS MILP, LP+Rounding, Quantum-Inspired bSB
│   ├── models.py                        # Closed-form Ridge MSE, SPO+, OOF Scale, QSLO, FA-DFL, Post-hoc Penalty
│   ├── conformal.py                     # Algorithm 1 (DI-CF), Algorithm 2 (Online DI-ACF), Param-Conf RO
│   ├── exp1_jmdkp.py                    # Benchmark 1 (Exp 1A scaling, Exp 1B ablation, Exp 1C alpha/n_cal)
│   ├── exp2_india_grid_shift.py         # Benchmark 2 (Real 2024–2025 Indian ERA5 monsoon shift)
│   ├── exp3_solver_ablation.py          # Benchmark 3 (HiGHS vs. LP-Round vs. bSB)
│   ├── summarize_tables.py              # Means, SDs, 5,000-resample 95% bootstrap CIs & Wilcoxon tests
│   ├── generate_figures.py              # Regenerates all 5 300-DPI PNG/PDF figures from JSON logs
│   └── results/                         # Raw JSON experimental logs & verified_summary.txt
├── tests/
│   ├── test_research_suite.py           # 23-case automated verification suite (solvers, proofs, live runs, PDFs)
│   └── test_report.txt                  # Saved full pytest pass report (23/23 passed)
└── paper/
    ├── research_paper.pdf               # Complete compiled 13-page IEEE double-column PDF
    ├── manuscript_ieee.tex              # IEEEtran LaTeX source
    ├── manuscript_complete.md           # Full Markdown manuscript
    ├── references.bib                   # 36 verified OpenAlex/arXiv BibTeX references
    └── figures/                         # Publication-grade 300-DPI PNG & PDF figures
```

---

## Quick Verification & Full Reproduction (100% Open-Source, Zero Paid APIs)

```bash
pip install -r requirements.txt

# 1. Run the 23-test verification suite (SHA-256, solvers, Theorems 1-2, live seed-0 benchmarks, citations)
PYTHONPATH=. pytest tests/test_research_suite.py -v

# 2. Reproduce all full multi-seed benchmarks, statistical tables, and figures from scratch
PYTHONPATH=. python experiments/exp1_jmdkp.py
PYTHONPATH=. python experiments/exp2_india_grid_shift.py
PYTHONPATH=. python experiments/exp3_solver_ablation.py
PYTHONPATH=. python experiments/summarize_tables.py
PYTHONPATH=. python experiments/generate_figures.py
```

---

## License & Data Attribution

- **Code:** MIT License ([`LICENSE`](LICENSE)).
- **Meteorological Data:** Copernicus Climate Change Service (ERA5 Reanalysis) retrieved via Open-Meteo Historical Weather API under **CC-BY 4.0**.
