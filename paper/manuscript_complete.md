# Decision-Induced Conformal Feasibility Calibration for Joint Objective-and-Constraint Decision-Focused Learning

**Author:** Vaibhav Shishodia  
**Affiliation:** GR Global Academy, Dadri, Gautam Buddha Nagar, Uttar Pradesh, India  
**Contact:** `contact@vaibhavshishodia.com`  
**Date:** December 2026  
**Code & Data Repository:** https://github.com/vaibhuxd/DI_CF_DFL_Paper — 100% open-source stack (`Python 3.14`, `SciPy/HiGHS`, `PyTorch`, `Open-Meteo ERA5 CC-BY 4.0`).

---

## Abstract

Contextual predict-then-optimize systems map observable features to uncertain parameters of downstream constrained optimization problems across energy dispatch, logistics, and resource allocation. While Decision-Focused Learning (DFL) trains predictive models end-to-end to reduce downstream decision regret, mainstream DFL formulations assume uncertainty resides exclusively in objective coefficients while constraints remain exact. Conversely, recent constraint-uncertain DFL approaches—such as feasibility-aware loss weighting and post-hoc recourse penalties—offer no distribution-free finite-sample guarantee that deployed decisions will satisfy realized hard constraints, whereas parameter-space conformal robust optimization suffers severe dimensional conservativeness as the number of coupled constraints $m$ grows.

We introduce **Decision-Induced Conformal Feasibility Calibration for Joint Objective-and-Constraint DFL (`DI-CF-DFL`)** and its online extension **`Online DI-ACF-DFL`**. Our framework pairs objective-side `SPO+` DFL with heteroscedastic constraint uncertainty estimation and calibrates a single scalar safety-margin threshold directly on the realized multi-constraint feasibility of optimal decisions along the solver trajectory. Because discrete Mixed-Integer Linear Programming (MILP) vertex jumps violate the monotonicity assumption required by standard Conformal Risk Control—occurring on 22.6%–27.6% of calibration instances in our experiments—we construct a **Monotone Decision-Induced Feasibility Envelope** that restores exact finite-sample distribution-free joint feasibility, $\mathbb{P}(A_{\text{test}} x^*_{\hat{\tau}} \le b_{\text{test}}) \ge 1 - \alpha$, across all $m$ coupled constraints simultaneously without $m$-way Bonferroni blow-up (Theorem 1), while incurring an empirical envelope conservativeness slack of only 1.56%–2.31%. For non-stationary environments, we derive a top-clipped **Decision-Induced Adaptive Conformal Inference (`DI-ACI`)** update with an unconditional, distribution-free cumulative joint violation upper bound under arbitrary distribution shift (Theorem 2).

Across three open-source benchmarks—(i) Joint Uncertain Multi-Dimensional Binary Knapsack (`J-MDKP`, $m \in \{1, 3, 5, 10\}$, 8 seeds), (ii) a 610-day contextual multi-zone renewable microgrid dispatch problem driven by real 2022–2025 Indian ERA5 meteorological observations across Delhi, Jaipur, Bengaluru, and Chennai spanning two Southwest Monsoon regime shifts, and (iii) a solver-approximation ablation comparing exact `HiGHS` MILP, LP relaxation with rounding, and quantum-inspired ballistic Simulated Bifurcation (`bSB`)—`DI-CF-DFL` sustains certified joint feasibility (93.6%–95.3% at target 90%) and high Feasible Normalized Value (FNV = 0.770–0.785) from $m=1$ to $m=10$, where joint parameter-space conformal robust optimization collapses from FNV 0.380 to 0.004 ($p = 0.0078$, paired Wilcoxon) and uncalibrated feasibility-aware DFL degrades from 81.2% to 59.4% feasibility. Under real monsoon distribution shifts, `Online DI-ACF-DFL` ($\gamma = 0.05$) maintains 90.1% full-horizon and 91.1% monsoon joint feasibility while remaining strictly below its Theorem 2 bound, outperforming static quantile sequential learning (80.7% monsoon feasibility) and static feasibility-aware DFL (70.2%). Finally, our solver ablation demonstrates solver-agnostic certification across all four solvers, with LP relaxation + rounding delivering a 12.6× calibration speedup at 99.1% of exact MILP value, while honestly characterizing where QUBO-encoded `bSB` lags classical LP heuristics on CPU.

---

## Keywords

Decision-Focused Learning, Predict-then-Optimize, Conformal Risk Control, Adaptive Conformal Inference, Uncertain Constraints, Mixed-Integer Linear Programming, Distribution Shift, Renewable Microgrid Dispatch

---

## 1. Introduction

Real-world operational decision pipelines routinely pair predictive machine learning with constrained mathematical optimization: day-ahead meteorological forecasts drive renewable electricity commitment and grid reserve allocation [2], predicted travel or demand profiles guide routing and inventory control [12], and contextual risk scores inform budget-constrained medical and public resource allocation [13]. In the classical *two-stage* predict-then-optimize paradigm, a predictive model is first trained to minimize a task-agnostic statistical loss such as mean squared error (MSE), and its point estimates are then plugged into an optimization solver. As established in the Decision-Focused Learning (DFL) literature [4, 7, 12], minimizing predictive error does not generally minimize downstream *decision regret*, particularly under model misspecification where errors along critical polytope boundaries cause abrupt vertex switches.

Despite rapid advances in DFL—including differentiable quadratic and conic optimization layers [1, 3], convex `SPO+` surrogates [7], perturbed and black-box combinatorial differentiators [5, 6], cone-aligned binary formulations [11], and standardized software suites [10]—the overwhelming majority of DFL research assumes that uncertainty enters **only the objective coefficients** $c$, while the feasible region $\{x \in \mathcal{X} : Ax \le b\}$ is exact and deterministic [12]. Yet in physical and economic systems, constraint parameters are equally—and often more dangerously—uncertain. In renewable grid dispatch, predicted solar irradiance and thermal cooling loads directly govern feeder headroom and generation capacity constraints; in multi-resource allocation, uncertain weights or budgets alter feasible packings. When point predictions of $(A, b)$ are plugged into a solver, even unbiased estimates yield roughly 50% violation probability on a single constraint and exponentially collapsing joint feasibility across $m > 1$ coupled constraints.

Addressing uncertainty in both objectives and constraints exposes a sharp **four-way tension** across the latest 2023–2026 literature:

1. **Uncalibrated constraint-aware DFL lacks statistical certificates.** Recent works penalize infeasible predictions via soft recourse costs [16, 17] or maximum-likelihood/hinge losses balanced by an empirical trade-off hyperparameter $\lambda$ [18]. While effective for tuning average behavior, such knobs provide **no finite-sample distribution-free probability guarantee** $\mathbb{P}(Ax^* \le b) \ge 1-\alpha$ and silently lose feasibility as constraint coupling $m$ grows or test distributions shift.
2. **Quantile sequential learning ignores joint objective alignment and multi-constraint coupling.** Bertling et al. [19] recently showed via Quantile-Based Sequential Learning and Optimization (`QSLO`) that conditional quantile regression can outperform complex constraint-only integrated learning while training orders of magnitude faster. However, conditional quantiles lack finite-sample coverage guarantees, over-tighten or miscalibrate across $m$ coupled constraints, and ignore *joint objective uncertainty* where objective-side DFL (`SPO+`) yields genuine regret reductions.
3. **Parameter-space conformal robust optimization suffers dimensional collapse.** Conformal prediction provides distribution-free finite-sample coverage [22, 23], motivating Conformal Robust Optimization (`CRO`) [26, 27, 29, 33]. Yet certifying simultaneous parameter-space uncertainty regions over all $m \times d$ entries of $(A, b)$ scales pessimistically with $m$ and $d$—forcing extreme conservatism over items never selected by the optimizer and constraints that never bind.
4. **Discrete MILP jumps break standard Conformal Risk Control monotonicity.** Calibrating a scalar constraint-tightening margin $\tau$ directly in *decision space* avoids $m$-way dimensional blow-up, mirroring recent decision-space conformal regret calibration for fixed polytopes [35]. However, we show both theoretically and empirically that for discrete MILPs, tightening $\tau$ can trigger vertex jumps from a feasible solution to a *different* infeasible solution—violating the monotonicity requirement of Conformal Risk Control [23] on 22.6%–27.6% of instances.

This paper resolves all four tensions within a unified, solver-agnostic framework (**`DI-CF-DFL`** and **`Online DI-ACF-DFL`**) using 100% open-source tools and verifiable data. Our key theoretical and empirical contributions are:

- **Monotone Decision-Induced Conformal Feasibility (Theorem 1):** We introduce the *Monotone Decision-Induced Feasibility Envelope* $\tilde{V}_i(\tau)$ over the realized optimal trajectory $\{x^*_\tau(z_i)\}_{\tau \in \mathcal{T}}$, proving exact finite-sample joint feasibility $\mathbb{P}(A_{\text{test}} x^*_{\hat{\tau}} \le b_{\text{test}}) \ge 1 - \alpha$ across arbitrary numbers of coupled constraints $m$ without $m$-way Bonferroni inflation (Proposition 1), while quantifying the exact Non-Monotonicity Rate (`NMR`) and envelope slack $\Delta_{\text{env}}$ (Proposition 2).
- **Top-Clipped Online Shift Guarantee (Theorem 2):** We prove that a top-clipped Decision-Induced Adaptive Conformal Inference update achieves an unconditional, distribution-free upper bound on cumulative joint violation under arbitrary non-stationary distribution shifts.
- **Rigorous Open-Source Multi-Benchmark Validation:** We evaluate 11 methods across controlled multi-constraint scaling ($m \in \{1, 3, 5, 10\}$), a joint-vs.-constraint-only ablation testing the exact boundary with `QSLO` [19], a 610-day real-world Indian ERA5 renewable dispatch benchmark spanning two Southwest Monsoon shifts, and a solver-approximation study comparing exact `HiGHS` MILP, LP relaxation + rounding, and quantum-inspired ballistic Simulated Bifurcation (`bSB`) [36].

---

## 2. Background and Related Work

We organize the verified 2017–2026 literature into four streams closely connected to our study.

### 2.1 Objective-Uncertain Decision-Focused Learning
Differentiating through optimization layers began with implicit KKT differentiation for convex quadratic programs (`OptNet`) [1], task-based stochastic optimization for power scheduling [2], and disciplined conic differentiation (`CvxpyLayers`) [3]. For combinatorial problems with piecewise-constant argmax mappings, researchers developed continuous relaxations [4], piecewise-linear black-box interpolation [5], stochastic perturbation smoothing [6], score-function gradient estimators [15], and convex Fisher-consistent surrogate losses—most prominently Smart "Predict, then Optimize" (`SPO+`) [7] and cone-aligned binary estimation (`CaVE`) [11], standardized in `PyEPO` [10] and surveyed extensively by Kotary et al. [9], Sadana et al. [13], and Mandi et al. [12]. Robust DFL losses have also been proposed for noisy cost predictions [14]. Crucially, all of these approaches treat constraints as deterministic and known; even constraint-enforcement architectures like `DC3` [8] project neural outputs onto *known* exact constraints rather than uncertain ones.

### 2.2 Predict-then-Optimize Under Uncertain Constraints
A newer body of work addresses unknown parameters inside constraints. Hu et al. [16, 17] introduced *Post-hoc Regret* for packing/covering LPs and two-stage MILPs, incorporating the monetary cost of repairing infeasible decisions into training; however, this assumes violations are soft and repairable at known unit cost rather than subject to hard chance-constraint probabilities. Mandi et al. [18] (NeurIPS 2025) proposed *Feasibility-Aware DFL* for generic constrained optimization problems via two maximum-likelihood-inspired losses penalizing (i) infeasible predicted decisions and (ii) exclusion of the true optimum, balanced by a tunable weight $\lambda$. Recent 2026 preprints explore derivative-free perturbation with repair penalties (`PolyStepOR`) [20] and solver-free neural layers for edge selection [21]. Most provocatively, Bertling et al. [19] introduced Quantile-Based Sequential Learning and Optimization (`QSLO`), demonstrating that conditional quantile prediction outperforms integrated constraint-only DFL (`ODECE`) on uncertain knapsacks at 10×–1,000× lower training cost. Yet none of [16–21] delivers a distribution-free finite-sample joint feasibility certificate or adapts online under distribution shift.

### 2.3 Conformal Prediction and Conformalized Optimization
Split conformal prediction [22] provides finite-sample distribution-free coverage under exchangeability, generalized by Conformal Risk Control (`CRC`) [23] to bound the expected value of any *monotone* bounded loss. Under non-exchangeability and distribution shift, weighted conformal bounds quantify coverage loss via total-variation distance [25], while Adaptive Conformal Inference (`ACI`) [24] updates target quantile levels online to guarantee long-run coverage under arbitrary shifts.

Bridging conformal prediction with optimization, Johnstone and Cox [26] constructed ellipsoidal conformal uncertainty sets for robust optimization, and Patel et al. [27] extended this to contextual nonconvex regions (`CCRO`). Subsequent work trained contextual uncertainty sets end-to-end [28, 29], aligned conformal sets with discrete utility functions [30, 31], learned anisotropic polyhedral sets [33], traced inverse conformal risk–regret frontiers [32], and unified conformal prediction with Wasserstein DRO [34]. Very recently, Zhao et al. [35] demonstrated that conformalizing a *decision-space* quantity (`SPO+` regret) directly outperforms parameter-space residual calibration on contextual LPs—yet their framework assumes a fixed, deterministic feasible polytope.

### 2.4 Fast Approximate and Quantum-Inspired Combinatorial Solvers
Repeated MILP calls inside DFL training and calibration create computational bottlenecks. Classical LP relaxations with feasibility-preserving rounding offer rapid polynomial-time surrogates, while physics- and quantum-inspired Ising heuristics—notably ballistic Simulated Bifurcation (`bSB`) [36]—evolve coupled nonlinear oscillators to solve QUBO-encoded binary problems rapidly in parallel. Whether such solvers preserve distribution-free feasibility guarantees inside decision-induced calibration remains empirically unexamined.

---

## 3. Research Gap

Table I synthesizes the exact structural capabilities of prior paradigms against our proposed framework.

| Method Family | Representative Works | Joint $(c, A, b)$ Uncertainty | Finite-Sample Joint Feasibility $P(Ax^* \le b) \ge 1-\alpha$ | Avoids $m$-Constraint Parameter Blow-Up | Handles Discrete Non-Monotone Jumps | Online Shift Bound |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Objective-Only DFL (`SPO+`, `CaVE`) | [7, 10, 11, 12] | No ($c$ only) | No | N/A | N/A | No |
| Soft Post-hoc Penalty DFL | [16, 17, 20] | Partial / Repair | No (soft penalty) | Yes | N/A | No |
| Uncalibrated Feasibility-Aware DFL | [18] | Constraint-focused | No (empirical $\lambda$) | Yes | N/A | No |
| Quantile Sequential Learning (`QSLO`) | [19] | Constraint-focused | No (asymptotic) | No (marginal $q$) | N/A | No |
| Parameter-Space Conformal RO | [26, 27, 29, 33] | Primarily RO sets | Yes (via joint set) | **No** (scales w/ $m, d$) | Yes (nested sets) | Static |
| Decision-Space Conformal Regret | [35] | No ($c$ only) | N/A (fixed polytope) | Yes (objective) | N/A | Static |
| **`DI-CF-DFL` & `Online DI-ACF-DFL` (Ours)** | **This work** | **Yes (joint)** | **Yes (Theorem 1)** | **Yes (scalar $\tau^*$)** | **Yes (Envelope)** | **Yes (Thm. 2)** |

The precise unoccupied gap is threefold: **(1)** no prior work certifies finite-sample multi-constraint joint feasibility directly in *decision space* for **jointly uncertain objective-and-constraint MILPs** while rigorously handling discrete non-monotonicity; **(2)** no prior work head-to-head benchmarks objective-DFL + decision-induced conformalization against `QSLO` [19], `FA-DFL` [18], `Post-hoc Penalty` [16], and `Conformal RO` [26] to separate when objective DFL genuinely beats quantile sequential learning; and **(3)** no prior work establishes an unconditional top-clipped online feasibility bound for constrained MILPs validated across real multi-year meteorological regime shifts.

---

## 4. Research Questions and Hypotheses

We strictly separate established scientific facts from open questions and our falsifiable hypotheses.

- **Established Scientific Facts:** (a) MSE minimization is misaligned with linear/MILP decision regret under misspecification [7]; (b) `CRC` controls expected monotone bounded losses in finite exchangeable samples [23]; (c) `ACI` controls long-run miscoverage under arbitrary shifts [24]; (d) conditional quantiles can rival constraint-only DFL when objectives are known [19].
- **Central Research Question:** *Can calibrating a monotone decision-induced feasibility envelope on top of objective-side DFL guarantee exact finite-sample joint feasibility across $m$ coupled uncertain constraints with strictly higher effective decision value than parameter-space conformal RO, uncalibrated feasibility-aware DFL, and quantile sequential learning—both under exchangeability and real-world temporal distribution shift?*
- **Supporting Questions:**
  - **SQ1 (Multi-Constraint Scaling):** How do joint feasibility and effective value scale as $m \in \{1, 3, 5, 10\}$ under decision-induced vs. parameter-space calibration?
  - **SQ2 (Joint Coupling & `QSLO` Boundary):** How much value stems from objective-side `SPO+` DFL vs. decision-induced feasibility calibration, and when does simpler `QSLO` converge?
  - **SQ3 (Discrete Non-Monotonicity):** How frequent are non-monotone MILP vertex jumps (`NMR`), and how much slack $\Delta_{\text{env}}$ does enforcing monotonicity cost?
  - **SQ4 (Distribution Shift & Solver Approximation):** Does top-clipped `Online DI-ACF-DFL` maintain certified feasibility under real Indian monsoon regime shifts, and how do LP-rounding and quantum-inspired `bSB` compare against exact `HiGHS` MILP?
- **Falsifiable Hypotheses:**
  - **H1:** `DI-CF-DFL` maintains empirical joint feasibility $\ge 1 - \alpha$ across $m \in \{1, 3, 5, 10\}$ while significantly outperforming joint parameter-space Conformal RO (whose value collapses with $m$), `QSLO`, and uncalibrated `FA-DFL`.
  - **H2:** Under nonlinear misspecification with *joint* uncertainty, `DI-CF-DFL` strictly beats both `DI-CF-TwoStage` and `QSLO`; when objective uncertainty is removed ($c$ known) or linear models are well-specified ($\text{deg}=1$), `DI-CF-DFL` and `DI-CF-TwoStage` converge.
  - **H3:** Discrete MILPs exhibit substantial non-monotonicity ($\text{NMR} > 0$), yet the monotone envelope introduces only small empirical slack ($\Delta_{\text{env}} < 0.03$).
  - **H4:** Under real seasonal Indian monsoon shifts, static methods fall below target feasibility while `Online DI-ACF-DFL` maintains cumulative and monsoon feasibility $\ge 1 - \alpha$ below its Theorem 2 bound.
  - **H5:** Theorem 1 remains empirically valid across exact MILP, LP-rounding, and `bSB`; LP-rounding achieves large speedups with minimal value loss, whereas QUBO-encoded `bSB` does not outperform classical LP-rounding in CPU wall-clock speed.

---

## 5. Mathematical Framework

### 5.1 Contextual Joint-Uncertainty Problem Formulation
Let $(z, \theta) \sim \mathcal{P}$ denote an observable feature vector $z \in \mathcal{Z} \subseteq \mathbb{R}^p$ and unknown ground-truth optimization parameters $\theta = (c, A, b)$, where $c \in \mathbb{R}^d$, $A \in \mathbb{R}^{m \times d}_{\ge 0}$, and $b \in \mathbb{R}^m$. The downstream decision problem is the contextual binary/mixed-integer linear program:
$$x^*(c, A, b) \in \arg\max_{x \in \mathcal{X}} \; c^\top x \quad \text{subject to} \quad A x \le b, \tag{1}$$
where $\mathcal{X} \subseteq \mathbb{R}^d_{\ge 0}$ is compact (specifically $\mathcal{X} = \{0, 1\}^d$ in our combinatorial benchmarks). We assume a known deterministic safe fallback $x_{\text{safe}} \in \mathcal{X}$ satisfying $A x_{\text{safe}} \le b$ almost surely (e.g., $x_{\text{safe}} = \mathbf{0}$ in packing/resource commitment or full spinning thermal reserve in microgrid dispatch).

### 5.2 Predictors and the $\tau$-Tightened Decision Policy
Given a training split $\mathcal{D}_{\text{train}}$ disjoint from a calibration split $\mathcal{D}_{\text{cal}} = \{(z_i, c_i, A_i, b_i)\}_{i=1}^{n_{\text{cal}}}$, we fit two predictor components:

**(1) Objective Predictor:** We train $\hat{c}_\phi(z)$ via the convex `SPO+` surrogate loss [7] for maximization:
$$\begin{aligned} \ell_{\text{SPO+}}(\hat{c}, c; A, b) &= \max_{x \in \mathcal{F}(A, b)} (2\hat{c} - c)^\top x \\ &\quad - 2\hat{c}^\top x^*(c, A, b) + c^\top x^*(c, A, b), \end{aligned} \tag{2}$$
whose exact subgradient is $\partial_{\hat{c}} \ell_{\text{SPO+}} = 2\big(x^*(2\hat{c} - c, A, b) - x^*(c, A, b)\big)$.

**(2) Constraint Mean & Scale Predictors:** We fit constraint mean predictors $(\hat{A}_\psi(z), \hat{b}_\psi(z))$ and strictly positive **out-of-fold heteroscedastic local uncertainty scales** $(\hat{\sigma}^A_\psi(z), \hat{\sigma}^b_\psi(z)) > 0$ via 5-fold cross-fitted log-absolute residuals on $\mathcal{D}_{\text{train}}$ to prevent in-sample variance shrinkage.

For any deterministic optimization oracle $\mathcal{O}$ (exact MILP, LP+rounding, or heuristic) and a finite ordered margin grid $\mathcal{T} = \{\tau_0 < \tau_1 < \dots < \tau_K = \tau_{\max}\}$ with sentinel $\tau_{\max}$, define the tightened constraint parameters $\hat{A}_\tau(z) := \max(\hat{A}_\psi(z) + \tau \hat{\sigma}^A_\psi(z), \epsilon)$ and $\hat{b}_\tau(z) := \hat{b}_\psi(z) - \tau \hat{\sigma}^b_\psi(z)$, with predicted feasible set $\mathcal{F}_\tau(z) := \{x \in \mathcal{X} : \hat{A}_\tau(z) x \le \hat{b}_\tau(z)\}$. The **$\tau$-tightened decision** is:
$$x^*_\tau(z) := \begin{cases} x_{\text{safe}}, & \text{if } \tau = \tau_{\max} \text{ or } \mathcal{F}_\tau(z) = \emptyset, \\ \mathcal{O}\!\big(\hat{c}_\phi(z),\; \hat{A}_\tau(z),\; \hat{b}_\tau(z)\big), & \text{otherwise.} \end{cases} \tag{3}$$

### 5.3 Monotone Decision-Induced Feasibility Envelope and Theorem 1
Let $V_i(\tau) := \mathbf{1}\{A_i x^*_\tau(z_i) \not\le b_i\} \in \{0, 1\}$ denote realized joint constraint violation on instance $i$. Although the predicted feasible region $\mathcal{F}_\tau(z_i)$ shrinks monotonically with $\tau$, discrete MILP vertex switches can cause $x^*_{\tau_2}(z_i)$ (for $\tau_2 > \tau_1$) to activate a different subset of items whose true realized weights violate $A_i x^*_{\tau_2} \le b_i$ even when $x^*_{\tau_1}$ was feasible. Thus $V_i(\tau)$ is **not** monotone non-increasing in $\tau$, invalidating direct application of Conformal Risk Control [23].

To restore exact monotonicity without leaving decision space, we define the **Monotone Decision-Induced Feasibility Envelope**:
$$\begin{aligned} \tilde{V}_i(\tau) &:= \max_{\tau' \in \mathcal{T},\; \tau' \ge \tau} V_i(\tau') = \mathbf{1}\{\tau < \tau^*_i\}, \\ \tau^*_i &:= \min\big\{\tau \in \mathcal{T} : A_i x^*_{\tau'}(z_i) \le b_i \;\; \forall\, \tau' \in \mathcal{T},\, \tau' \ge \tau\big\}. \end{aligned} \tag{4}$$

**Theorem 1 (Finite-Sample Distribution-Free Joint Feasibility Guarantee).** *Assume $\{(z_i, c_i, A_i, b_i)\}_{i=1}^{n_{\text{cal}}} \cup \{(z_{\text{test}}, c_{\text{test}}, A_{\text{test}}, b_{\text{test}})\}$ are exchangeable conditional on $\mathcal{D}_{\text{train}}$, and $A x_{\text{safe}} \le b$ almost surely. For any risk level $\alpha \in (0, 1)$ and any deterministic solver oracle $\mathcal{O}$, set*
$$\hat{\tau} := \min\left\{ \tau \in \mathcal{T} \;:\; \frac{1}{n_{\text{cal}} + 1}\left(1 + \sum_{i=1}^{n_{\text{cal}}} \tilde{V}_i(\tau)\right) \le \alpha \right\}, \tag{5}$$
*taking $\hat{\tau} = \tau_{\max}$ if the set is empty (equivalently, the $\lceil (n_{\text{cal}}+1)(1-\alpha)\rceil$-th order statistic of $\{\tau^*_1, \dots, \tau^*_{n_{\text{cal}}}\}$). Then:*
$$\mathbb{P}\!\left(A_{\text{test}}\, x^*_{\hat{\tau}}(z_{\text{test}}) \le b_{\text{test}}\right) \;\ge\; 1 - \alpha. \tag{6}$$

*Proof.* Since $x^*_{\tau_{\max}}(z) = x_{\text{safe}}$ satisfies $A x_{\text{safe}} \le b$ almost surely, $V_i(\tau_{\max}) = 0$, implying $\tilde{V}_i(\tau_{\max}) = 0$ and $\tau^*_i \le \tau_{\max}$ a.s. Conditioning on frozen predictors $(\phi, \psi)$, each $\tau^*_i$ is an identical deterministic measurable function of $(z_i, A_i, b_i)$, so $\{\tau^*_1, \dots, \tau^*_{n_{\text{cal}}}, \tau^*_{\text{test}}\}$ are exchangeable. By the finite-sample quantile lemma for exchangeable variables (equivalently Conformal Risk Control Theorem 1 [23] applied to the non-increasing bounded loss $\tilde{V}_i(\tau) \in [0, 1]$), $\mathbb{P}(\tau^*_{\text{test}} \le \hat{\tau}) \ge 1 - \alpha$, i.e., $\mathbb{E}[\tilde{V}_{\text{test}}(\hat{\tau})] \le \alpha$. Because $V_{\text{test}}(\tau) \le \tilde{V}_{\text{test}}(\tau)$ pointwise for every $\tau \in \mathcal{T}$,
$$\begin{aligned} \mathbb{P}\!\left(A_{\text{test}}\, x^*_{\hat{\tau}}(z_{\text{test}}) \le b_{\text{test}}\right) &= 1 - \mathbb{E}[V_{\text{test}}(\hat{\tau})] \\ &\ge 1 - \mathbb{E}[\tilde{V}_{\text{test}}(\hat{\tau})] \ge 1 - \alpha. \quad \blacksquare \end{aligned}$$

**Proposition 1 (Elimination of $m$-Constraint Dimensional Blow-Up).** *Whereas parameter-space joint conformal RO requires simultaneous coverage over all $m(d+1)$ uncertain entries in $(A, b)$ (inducing an $L_\infty$ or Bonferroni $\alpha / m$ inflation growing as $\Omega(\sqrt{\log(md/\alpha)})$ under sub-Gaussian residuals), Theorem 1 reduces all $m$ coupled constraints to a **single scalar score** $\tau^*_i \in \mathbb{R}$ evaluated solely along the active decision trajectory $\{x^*_\tau(z_i)\}$. Non-binding constraints and unselected variables ($x_k = 0$) cannot inflate $\hat{\tau}$.*

**Proposition 2 (Envelope Slack and Tightness).** *Define the Non-Monotonicity Rate $\text{NMR} := \mathbb{P}(\exists\, \tau_1 < \tau_2 \in \mathcal{T} : V(\tau_1) = 0, V(\tau_2) = 1)$ and the Envelope Conservativeness Slack $\Delta_{\text{env}}(\hat{\tau}) := \mathbb{E}[\tilde{V}_{\text{test}}(\hat{\tau}) - V_{\text{test}}(\hat{\tau})]$. Then $0 \le \Delta_{\text{env}}(\hat{\tau}) \le \text{NMR}$, and whenever $\text{NMR} = 0$ with continuous $\tau^*$ (up to grid spacing), empirical feasibility is tight up to $1/(n_{\text{cal}}+1)$: $1 - \alpha \le \mathbb{P}(A_{\text{test}} x^*_{\hat{\tau}} \le b_{\text{test}}) \le 1 - \alpha + \frac{1}{n_{\text{cal}}+1}$.*

### 5.4 Online Distribution-Shift Control and Theorem 2
When deployment instances $\{(z_t, c_t, A_t, b_t)\}_{t=1}^T$ arrive sequentially under non-stationary distribution shifts (breaking exchangeability), we maintain a sliding buffer $\mathcal{W}_t$ of the most recent $W$ scores $\tau^*_s$ and a dynamic risk target $\alpha_t$ initialized at $\alpha_1 = \alpha \in (0, 1)$. At step $t$, we select:
$$\hat{\tau}_t = \begin{cases} \tau_{\max}, & \text{if } \alpha_t \le 0, \\ \text{Quantile}_{1 - \alpha_t}(\mathcal{W}_t), & \text{if } 0 < \alpha_t < 1, \\ \tau_0, & \text{if } \alpha_t \ge 1, \end{cases} \tag{7}$$
deploy $x^*_{\hat{\tau}_t}(z_t)$, observe realized $(A_t, b_t)$ and envelope error $\tilde{V}_t(\hat{\tau}_t) = \mathbf{1}\{\hat{\tau}_t < \tau^*_t\}$, and update via **top-clipped Decision-Induced Adaptive Conformal Inference (`DI-ACI`)**:
$$\alpha_{t+1} = \min\!\Big(1,\; \alpha_t + \gamma\big(\alpha - \tilde{V}_t(\hat{\tau}_t)\big)\Big), \qquad \gamma > 0. \tag{8}$$

**Theorem 2 (Unconditional Online Joint Feasibility Under Arbitrary Shift).** *For any deterministic or stochastic sequence $\{(z_t, c_t, A_t, b_t)\}_{t=1}^T$ (requiring neither exchangeability nor stationarity), any step size $\gamma > 0$, and any $\alpha_1 \in (0, 1]$:*
$$\frac{1}{T}\sum_{t=1}^T V_t(\hat{\tau}_t) \;\le\; \frac{1}{T}\sum_{t=1}^T \tilde{V}_t(\hat{\tau}_t) \;\le\; \alpha + \frac{\alpha_1 + \gamma(1 - \alpha)}{\gamma T}. \tag{9}$$

*Proof.* First, we prove $\alpha_t \ge -\gamma(1 - \alpha)$ for all $t \ge 1$ by induction. Base case: $\alpha_1 > 0 > -\gamma(1-\alpha)$. Assuming $\alpha_t \ge -\gamma(1-\alpha)$:

- If $\alpha_t > 0$, since $\tilde{V}_t \le 1$, $\alpha_t + \gamma(\alpha - \tilde{V}_t) > -\gamma(1-\alpha)$, and clipping at $1 > -\gamma(1-\alpha)$ preserves $\alpha_{t+1} \ge -\gamma(1-\alpha)$.
- If $\alpha_t \le 0$, rule (7) enforces $\hat{\tau}_t = \tau_{\max}$, deploying $x_{\text{safe}}$, so $\tilde{V}_t = 0$ and $\alpha_t + \gamma\alpha > \alpha_t \ge -\gamma(1-\alpha)$, again preserved by $\min(1, \cdot)$.

Second, top-clipping at $1$ ensures $\alpha_{t+1} \le \alpha_t + \gamma(\alpha - \tilde{V}_t(\hat{\tau}_t))$ for every $t$, which rearranges to $\gamma \tilde{V}_t(\hat{\tau}_t) \le \gamma \alpha + \alpha_t - \alpha_{t+1}$. Summing from $t=1$ to $T$ telescopes to:
$$\begin{aligned} \gamma \sum_{t=1}^T \tilde{V}_t(\hat{\tau}_t) &\le \gamma T \alpha + \alpha_1 - \alpha_{T+1} \\ &\le \gamma T \alpha + \alpha_1 + \gamma(1 - \alpha). \end{aligned}$$
Dividing by $\gamma T$ and applying $V_t(\hat{\tau}_t) \le \tilde{V}_t(\hat{\tau}_t)$ completes the proof. $\blacksquare$

*(Remark on top-clipping: Unlike scalar prediction intervals where $\alpha_t \ge 1$ outputs an empty set guaranteeing $\text{err}_t = 1$, a minimally tightened MILP at $\tau_0$ may still be feasible ($\tilde{V}_t = 0$) on easy days; without top-clipping, $\alpha_t$ could drift far above $1$ during calm periods and react sluggishly when a sudden shift hits. Clipping at $1$ keeps $\alpha_t \in [-\gamma(1-\alpha), 1]$ while strictly preserving the upper bound in Eq. (9).)*

---

## 6. Proposed Methodology

### Algorithm 1: `DI-CF-DFL` (Exchangeable Split Calibration)
1. **Inputs:** Disjoint splits $\mathcal{D}_{\text{train}}, \mathcal{D}_{\text{cal}}$, target risk $\alpha \in (0, 1)$, ordered margin grid $\mathcal{T} = \{\tau_0, \dots, \tau_{\max}\}$, deterministic solver oracle $\mathcal{O}$.
2. **Objective DFL Training:** Fit Ridge warm-start $\hat{c}_0$ on $\mathcal{D}_{\text{train}}$, then refine $\hat{c}_\phi$ via mini-batch `SPO+` subgradient updates (Eq. 2).
3. **Constraint & Scale Estimation:** Fit exact closed-form Ridge predictors $(\hat{A}_\psi, \hat{b}_\psi)$ on $\mathcal{D}_{\text{train}}$, and fit heteroscedastic scales $(\hat{\sigma}^A_\psi, \hat{\sigma}^b_\psi)$ via 5-fold out-of-fold log-absolute residuals on $\mathcal{D}_{\text{train}}$.
4. **Decision-Induced Calibration:** For each $i \in \{1, \dots, n_{\text{cal}}\}$, evaluate $\tau^*_i$ via Eq. (4) — using either exact backward early-stopping from $\tau_{K-2}$ down to $\tau_0$ (halting at the first infeasible point for a 3×–5× exact speedup with zero approximation!) or full-grid sweep when auditing `NMR`.
5. **Threshold Selection & Deployment:** Compute $\hat{\tau}$ via Eq. (5). For any new test instance $z_{\text{test}}$, deploy $x^*_{\hat{\tau}}(z_{\text{test}})$ via Eq. (3) in a **single solver call**.

### Algorithm 2: `Online DI-ACF-DFL` (Non-Stationary Deployment)
1. Initialize $\mathcal{W}_1 = \{\tau^*_1, \dots, \tau^*_{n_{\text{cal}}}\}$ (capped to window $W = 90$) and $\alpha_1 = \alpha$ from Algorithm 1.
2. For each deployment step $t = 1, \dots, T$: select $\hat{\tau}_t$ via Eq. (7), deploy $x^*_{\hat{\tau}_t}(z_t)$, observe realized $(A_t, b_t)$, compute $\tau^*_t$ and $\tilde{V}_t(\hat{\tau}_t) = \mathbf{1}\{\hat{\tau}_t < \tau^*_t\}$, update $\alpha_{t+1}$ via Eq. (8), and append $\tau^*_t$ to sliding window $\mathcal{W}_{t+1}$.

### Computational Complexity
Deployment overhead of Algorithm 1 is **identical** to standard predict-then-optimize (1 forward pass + 1 solver call per test instance). Offline calibration requires at most $K \cdot n_{\text{cal}}$ solver evaluations (reduced 3×–5× via backward early-stopping), and for binary problems of moderate dimension ($d \le 14$), sorting the $2^d$ binary hypercube once by $\hat{c}_\phi(z_i)^\top x$ computes all $K$ grid points simultaneously in ~1.5 ms—verified bit-for-bit equivalent (`0.0` max objective difference across 30 instances) to `SciPy HiGHS` MILP. For larger $d$ (e.g., $d = 24$ in Benchmark 3), `LP-Relax + Rounding` accelerates calibration by >12× while preserving Theorem 1's finite-sample validity.

---

## 7. Experimental Setup

All experiments were executed locally on an 8-thread CPU using 100% open-source software (`Python 3.14.6`, `NumPy 2.5.1`, `SciPy 1.18.0` with native `HiGHS`, `PyTorch 2.13.0+cpu`, `scikit-learn 1.9.0`, `pandas 3.0.6`, `Matplotlib 3.11.2`) with deterministic random seeds and zero paid APIs.

### 7.1 Benchmark Suites
1. **Benchmark 1 — Joint Uncertain Multi-Dimensional Binary Knapsack (`J-MDKP`):** Binary allocation ($d = 14$, $p = 6$ covariates $z \sim \mathcal{N}(0, I_p)$, $n_{\text{train}} = 300$, $n_{\text{cal}} = 200$, $n_{\text{test}} = 300$, **8 independent random seeds** `0..7`). Nonlinear misspecified profit map (degree $\text{deg} = 3$ polynomial + sinusoidal interaction following [7]), nonlinear weights $A_{ijk} > 0$, tight capacities $b_{ij}$ (~36% packing utilization so multiple constraints bind), context-dependent heteroscedasticity ($\text{het}(z) \in [0.45, 1.55]$), and positive objective–constraint shock correlation ($\rho = 0.4$). We run: **(1A)** constraint coupling sweep $m \in \{1, 3, 5, 10\}$ at $\alpha = 0.10$; **(1B)** ablation comparing Constraint-Only ($c$ exact), Linear Joint ($\text{deg}=1$), and Misspecified Nonlinear Joint ($\text{deg}=3$) at $m = 5$; **(1C)** risk sweep $\alpha \in \{0.05, 0.10, 0.20\}$ and calibration size sweep $n_{\text{cal}} \in \{40, 100, 200, 400\}$.
2. **Benchmark 2 — Real-World Contextual Renewable Microgrid Dispatch Under Temporal Shift (`India-Grid-Shift`):** Driven by **1,461 consecutive real days (2022-01-01 to 2025-12-31)** of open-source Copernicus **ERA5** hourly meteorological reanalysis retrieved via the Open-Meteo Archive API (CC-BY 4.0, SHA-256 `44c9825f93f0ae88...`) across four major Indian grid corridors: **Delhi-NCR** (`28.61°N, 77.21°E`), **Jaipur** (`26.91°N, 75.79°E`), **Bengaluru** (`12.97°N, 77.59°E`), and **Chennai** (`13.08°N, 80.27°E`). *Integrity separation:* Raw solar irradiance, wind speed, temperature, cloud cover, humidity, and precipitation are 100% real ERA5 observations; the dispatch commitment MILP ($d = 12$ binary contracts across 4 zones, $m = 5$ coupled constraints: 4 zonal renewable headroom limits + 1 national reserve corridor limit) is a physics-calibrated economic model driven by those real meteorological trajectories using strictly lagged features ($t-1, t-2$ + calendar harmonics; zero future leakage). Models train on **2022–2023** (728 days), calibrate statically on dry pre-monsoon **Jan–Apr 2024** (121 days), and deploy sequentially over **May 2024 – Dec 2025** (**610 real days**, including **244 Southwest Monsoon days** across June–September 2024 & 2025, 5 model-training seeds, $\alpha = 0.10$).
3. **Benchmark 3 — Solver Approximation & Quantum-Inspired `bSB` Ablation (`Solver-Ablation`):** On `J-MDKP` across $(m, d) \in \{(1,14), (3,14), (5,14), (5,24)\}$ (5 seeds, $\alpha = 0.10$), we replace the optimization oracle $\mathcal{O}$ inside `DI-CF-DFL` with: (i) exact `HiGHS` MILP (`scipy.optimize.milp`), (ii) `LP-Relax + Greedy Rounding`, (iii) pure QUBO quantum-inspired ballistic Simulated Bifurcation (`bSB`) [36] (100 symplectic steps, 3 restarts, static penalty $P = 2.5 \max |c|$), and (iv) `bSB + Feasibility Repair`.

### 7.2 Baselines and Evaluation Metrics
All linear predictors use exact closed-form Ridge initialization and target standardization so every baseline converges accurately without learning-rate scale distortion. We compare **11 methods** on Benchmark 1: (1) `Two-Stage (MSE)`, (2) `SPO+ (Mean Constr.)` [7], (3–4) `QSLO` conditional quantile regression [19] at $q = 1-\alpha$ and Bonferroni $q = 1 - \alpha/(m+1)$, (5–6) `FA-DFL` (Mandi et al. [18]-style dual feasibility/suboptimality loss at $\lambda \in \{0.7, 0.9\}$), (7) `Post-hoc Penalty` (Hu et al. [16]-style recourse penalty, factor 5.0), (8–9) `Param-Conf RO` [26] (marginal and exact joint $L_\infty$ parameter-space conformal box), (10) `DI-CF-TwoStage` (ablation using MSE objective + our Decision-Induced Conformal Feasibility), and (11) **`DI-CF-DFL` (Ours)**.

To prevent metric cherry-picking, every experiment reports four complementary metrics against the exact hindsight oracle $x^*_i = x^*(c_i, A_i, b_i)$:

- **Joint Feasibility Rate (`JFR` ↑, target $\ge 1-\alpha$):** $\frac{1}{n}\sum_i \mathbf{1}\{A_i x_i \le b_i\}$.
- **Feasible Normalized Value (`FNV` ↑; Safe Regret $= 1 - \text{FNV}$ ↓):** $\frac{\sum_i \mathbf{1}\{A_i x_i \le b_i\} c_i^\top x_i}{\sum_i c_i^\top x^*_i}$ (hard-safety regime where infeasible plans default to safe fallback $x_{\text{safe}} = \mathbf{0}$).
- **Conditional Normalized Regret (`Cond-Regret` ↓):** $\frac{\sum_{i \text{ feas}} (c_i^\top x^*_i - c_i^\top x_i)}{\sum_{i \text{ feas}} c_i^\top x^*_i}$ (isolates conservatism cost among feasible plans).
- **Recourse-Penalized Normalized Regret (`Recourse-Regret` ↓):** Soft-constraint metric [16] charging $\rho = 2\bar{v}^*$ per unit relative overload $\sum_j \max(0, (A_i x_i - b_i)_j / b_{ij})$.

---

## 8. Results

### 8.1 Benchmark 1A — Multi-Constraint Scaling ($m \in \{1, 3, 5, 10\}$)

![Figure 1: Multi-constraint scaling of JFR and FNV across $m \in \{1, 3, 5, 10\}$ ($\alpha = 0.10$, 8 seeds; error bars show $\pm 1$ SD).](figures/fig1_multiconstraint_scaling.png)

Table II summarizes all 11 methods across $m \in \{1, 3, 5, 10\}$ (8 seeds, $\alpha = 0.10$, target $\text{JFR} \ge 0.900$).

| Method | $m=1$ JFR | $m=1$ FNV | $m=3$ JFR | $m=3$ FNV | $m=5$ JFR | $m=5$ FNV | $m=5$ RecReg | $m=10$ JFR | $m=10$ FNV | $m=10$ RecReg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Two-Stage (MSE) | 0.598±.036 | 0.545±.035 | 0.315±.028 | 0.304±.031 | 0.342±.040 | 0.342±.043 | 0.303 | 0.488±.045 | 0.454±.040 | 0.219 |
| SPO+ (Mean Constr.) [7] | 0.603±.042 | 0.558±.040 | 0.350±.028 | 0.346±.029 | 0.399±.042 | 0.410±.048 | 0.236 | 0.498±.047 | 0.475±.051 | 0.170 |
| QSLO ($q=1-\alpha$) [19] | 0.998±.003 | 0.681±.011 | 0.995±.004 | 0.687±.009 | 0.998±.003 | 0.689±.011 | 0.309 | 0.991±.006 | 0.696±.020 | 0.298 |
| QSLO (Bonf. $q$) [19] | 1.000±.001 | 0.619±.017 | 1.000±.001 | 0.552±.009 | 1.000±.000 | 0.537±.013 | 0.463 | 1.000±.000 | 0.524±.022 | 0.476 |
| FA-DFL ($\lambda=0.7$) [18] | 0.664±.047 | 0.611±.042 | 0.580±.045 | 0.548±.037 | 0.582±.015 | 0.567±.023 | 0.158 | 0.554±.034 | 0.531±.034 | 0.138 |
| FA-DFL ($\lambda=0.9$) [18] | 0.812±.028 | 0.711±.019 | 0.757±.038 | 0.685±.041 | 0.703±.019 | 0.654±.019 | **0.129** | 0.594±.043 | 0.562±.047 | **0.126** |
| Post-hoc Penalty (Hu) [16] | 0.988±.008 | 0.751±.014 | 0.986±.011 | 0.756±.012 | 0.983±.008 | 0.772±.012 | 0.213 | 0.978±.013 | **0.789±.018** | 0.188 |
| Param-Conf RO (Marg.) | 0.999±.002 | 0.693±.015 | 0.998±.002 | 0.707±.013 | 0.998±.003 | 0.705±.021 | 0.294 | 0.997±.003 | 0.691±.019 | 0.306 |
| Param-Conf RO (Joint) [26] | 1.000±.000 | 0.380±.038 | 1.000±.000 | 0.164±.050 | 1.000±.000 | 0.066±.037 | 0.934 | 1.000±.000 | 0.004±.005 | 0.996 |
| DI-CF-TwoStage (Abl.) | 0.935±.009 | 0.748±.016 | 0.937±.023 | 0.752±.019 | 0.939±.013 | 0.749±.021 | 0.208 | 0.951±.018 | 0.760±.019 | 0.203 |
| **`DI-CF-DFL` (Ours)** | **0.936±.021** | **0.770±.020** | **0.938±.018** | **0.783±.015** | **0.953±.012** | **0.785±.016** | 0.180 | **0.944±.019** | 0.783±.023 | 0.169 |

Three striking structural results emerge from Figure 1 and Table II:

1. **Dimensional Immunity vs. Parameter-Space Collapse:** As $m$ scales from $1 \to 10$, `Param-Conf RO (Joint)`'s calibrated scalar margin inflates from $q = 6.34 \to 10.06$, collapsing FNV from **0.380 down to 0.004** (a 99.6% value loss). In stark contrast, `DI-CF-DFL`'s scalar decision margin remains nearly invariant ($\hat{\tau} = 0.85 \to 1.09 \to 1.16 \to 1.09$), sustaining **FNV = 0.770–0.785** and certified feasibility **0.936–0.953** across all $m$.
2. **Failure of Uncalibrated `FA-DFL` & Over-Conservativeness of `QSLO`:** `FA-DFL` ($\lambda = 0.9$) loses feasibility monotonically from **0.812 ($m=1$) down to 0.594 ($m=10$)**, demonstrating that an uncalibrated scalar trade-off cannot hold a chance constraint as coupling grows. Conversely, `QSLO` ($q = 1-\alpha$) over-tightens every $(A_{jk}, b_j)$ entry simultaneously, landing at 0.991–0.998 feasibility while sacrificing **8.7–9.6 percentage points of FNV** relative to `DI-CF-DFL` (and 15.0–26.0 points under Bonferroni $q$).
3. **Honest Trade-Off With Soft-Penalty Baselines:** `FA-DFL` achieves lower `Recourse-Regret` (0.126–0.129) in *soft* violation regimes only by violating hard constraints 30%–41% of the time. `Post-hoc Penalty (Hu)` achieves strong FNV (0.751–0.789) because its fixed penalty factor 5.0 happens to land near 98% feasibility on this synthetic distribution—yet `DI-CF-DFL` still achieves significantly lower `Recourse-Regret` across all $m$ (`0.169 vs. 0.188` at $m=10$, `p = 0.0078`) AND provides an explicit, provable risk knob $\alpha$.

### 8.2 Benchmark 1B & 1C — Joint Ablation, Target Risk Sweep & Monotonicity Audit

![Figure 2: (a) Feasibility–Regret frontier ($m = 5$, $\alpha = 0.10$) and (b) Joint vs. Constraint-Only ablation across misspecification regimes.](figures/fig2_pareto_and_ablation.png)

![Figure 3: (a) Risk-level $\alpha$ calibration tracking ($m = 5$) and (b) finite-sample stability and discrete MILP non-monotonicity audit across $n_{\text{cal}}$.](figures/fig3_calibration_and_alpha.png)

Table III (Exp 1B, $m=5$, 8 seeds) disentangles the exact value contributed by objective-side `SPO+` DFL vs. decision-induced conformal feasibility:

| Experimental Regime ($m=5, \alpha=0.10$) | `DI-CF-DFL` (Ours) FNV (JFR) | `DI-CF-TwoStage` FNV (JFR) | `QSLO` ($q=0.90$) FNV (JFR) | `Param-Conf RO (Joint)` FNV |
| :--- | :---: | :---: | :---: | :---: |
| **Constraint-Only ($c$ Exact, $\text{deg}=3$)** | **0.815±.016** (0.943) | **0.815±.016** (0.943) | 0.747±.017 (0.996) | 0.076±.034 |
| **Joint Uncertain (Well-Specified Linear, $\text{deg}=1$)** | **0.740±.013** (0.943) | 0.739±.015 (0.938) | 0.671±.012 (0.997) | 0.065±.034 |
| **Joint Uncertain (Misspecified Nonlinear, $\text{deg}=3$)** | **0.785±.016** (0.953) | 0.749±.021 (0.939) | 0.689±.011 (0.998) | 0.066±.037 |

- When $c$ is known (`Constraint-Only`), `DI-CF-DFL` and `DI-CF-TwoStage` are identical (0.815), isolating **+6.8 points** purely from replacing marginal quantile tightening (`QSLO`, 0.747) with decision-induced calibration.
- When $c$ is well-specified linear ($\text{deg}=1$), MSE is already Bayes-optimal, producing an honest null gap (`0.740 vs. 0.739`) consistent with theory [7].
- Under realistic nonlinear misspecification ($\text{deg}=3$), objective-side `SPO+` adds a statistically significant **+3.6 percentage points** (`0.785 vs. 0.749`, $p = 0.0078$), yielding a combined **+9.6 points over `QSLO`**.

**Risk Control & Monotonicity Audit (Figure 3):** Across $\alpha \in \{0.05, 0.10, 0.20\}$ ($m=5$, $n_{\text{cal}}=200$), `DI-CF-DFL` cleanly tracks every risk level—achieving JFR = **0.972** (target 0.95, FNV 0.786 vs. 0.006 for Joint Param-RO), **0.945** (target 0.90, FNV 0.788 vs. 0.066), and **0.874** (target 0.80, FNV 0.759 vs. 0.257). Crucially, full-grid audits reveal that **22.6%–27.6% of calibration MILP trajectories exhibit genuine non-monotone feasibility jumps (`NMR`)** (e.g., `NMR = 0.239` in Exp 1C, `0.276` at $m=10$), empirically proving why naive unmonotonized `CRC` violates monotonicity—while our monotone envelope incurs a tiny calibration slack of only **$\Delta_{\text{env}} = 0.0156\text{–}0.0231$** and remains stable down to $n_{\text{cal}} = 40$ (JFR $0.958 \pm 0.022$, FNV $0.787$).

### 8.3 Benchmark 2 — Real-World India ERA5 Renewable Grid Dispatch Under Monsoon Shift

![Figure 4: Real 2024–2025 Indian ERA5 renewable grid dispatch rolling 60-day joint feasibility across Southwest Monsoon shifts and cumulative violation vs. exact Theorem 2 upper bound.](figures/fig4_india_grid_shift.png)

Table IV reports performance over 610 consecutive deployment days (May 2024 – Dec 2025, 244 Southwest Monsoon days, 5 seeds, $\alpha = 0.10$, target $\ge 0.900$):

| Method (Calibrated Dry Jan–Apr 2024) | Full 610-Day JFR | Monsoon (244d) JFR | Full FNV | Monsoon FNV | Recourse Regret | Env. Viol. $\le$ Thm. 2 Bound | Safe Fallback |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Two-Stage (MSE) | 0.487±.000 | 0.361±.000 | 0.474±.000 | 0.363 | 0.211 | — | — |
| SPO+ (Mean Constr.) [7] | 0.498±.006 | 0.400±.017 | 0.486±.006 | 0.404 | 0.211 | — | — |
| QSLO (Static $q=0.90$) [19] | 0.834±.000 | 0.807±.000 | 0.742±.000 | 0.694 | **0.159** | — | — |
| FA-DFL (Static, $\lambda=0.85$) [18] | 0.692±.105 | 0.702±.146 | 0.406±.051 | 0.375 | 0.467 | — | — |
| Param-Conf RO (Joint) [26] | 0.991±.001 | 0.998±.002 | 0.573±.001 | 0.471 | 0.423 | — | — |
| Static `DI-CF-DFL` (Thm. 1) | 0.895±.003 | 0.894±.006 | **0.749±.004** | **0.714** | 0.192 | — (`NMR = 0.045`) | 0.000 |
| **`Online DI-ACF-DFL` ($\gamma=0.02$)** | **0.904±.001** | **0.921±.005** | 0.667±.003 | 0.691 | 0.270 | **0.0984 $\le$ 0.1097** | 0.000 |
| **`Online DI-ACF-DFL` ($\gamma=0.05$)** | **0.901±.001** | **0.911±.002** | 0.685±.009 | 0.677 | 0.250 | **0.1000 $\le$ 0.1048** | 0.000 |
| **`Online DI-ACF-DFL` ($\gamma=0.10$)** | **0.904±.001** | **0.907±.002** | 0.596±.020 | 0.629 | 0.342 | **0.1000 $\le$ 0.1031** | 0.062 |

Under real Southwest Monsoon cloud shocks and summer heatwaves, `Two-Stage` plunges to **36.1%** monsoon feasibility, `FA-DFL` to **70.2%**, `QSLO` to **80.7%**, and even `Static DI-CF-DFL` dips slightly below target (**89.4%** monsoon, **89.5%** full). In contrast, **`Online DI-ACF-DFL`** achieves **90.1%–90.4%** full-horizon and **90.7%–92.1%** monsoon feasibility across all $\gamma$, with every cumulative envelope violation strictly respecting Theorem 2's analytical upper bound (Figure 4b). Notably, $\gamma = 0.05$ requires **0.0% emergency safe fallbacks** while achieving **FNV = 0.685** (+11.2 points over `Param-Conf RO`'s 0.573 and +27.9 points over `FA-DFL`'s 0.406), whereas an overly aggressive $\gamma = 0.10$ induces step-size oscillations that trigger 6.2% fallbacks and reduce FNV to 0.596.

### 8.4 Benchmark 3 — Solver Approximation & Quantum-Inspired `bSB` Ablation

Benchmark 3 evaluates whether Theorem 1's finite-sample guarantee holds across exact MILP, LP relaxation + rounding, and quantum-inspired ballistic Simulated Bifurcation (`bSB`) oracles (Figure 5, Table V).

![Figure 5: Solver-approximation ablation comparing exact HiGHS MILP, LP-Relax + Rounding, pure QUBO bSB, and bSB + Repair across problem sizes.](figures/fig5_solver_ablation.png)

Table V compares all four optimization oracles inside `DI-CF-DFL` ($\alpha = 0.10$, 5 seeds):

| Config | Solver Oracle $\mathcal{O}$ | JFR ($\ge 0.90$) | FNV (↑) | Cond-Regret (↓) | NMR | Cal. Time (s) | Inf. Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $m=1, d=14$ | Exact MILP (`HiGHS`) | 0.924±.022 | 0.755±.014 | 0.179 | 0.128 | 45.84 | 25.05 |
| $m=1, d=14$ | `LP-Relax + Rounding` | 0.941±.021 | **0.766±.014** | 0.179 | 0.096 | **6.67** | **4.05** |
| $m=1, d=14$ | `bSB Pure QUBO` [36] | 0.912±.014 | 0.742±.020 | 0.194 | 0.048 | 8.93 | 8.71 |
| $m=1, d=14$ | `bSB + Repair` | 0.941±.021 | **0.766±.014** | 0.179 | 0.096 | 20.48 | 13.53 |
| $m=5, d=14$ | Exact MILP (`HiGHS`) | 0.948±.046 | **0.763±.029** | 0.193 | 0.152 | 51.50 | 48.64 |
| $m=5, d=14$ | `LP-Relax + Rounding` | 0.945±.045 | 0.756±.033 | 0.193 | 0.080 | **7.10** | **4.85** |
| $m=5, d=14$ | `bSB Pure QUBO` [36] | 0.939±.033 | 0.730±.020 | 0.216 | 0.152 | 12.11 | 9.43 |
| $m=5, d=14$ | `bSB + Repair` | 0.940±.036 | 0.751±.022 | 0.200 | 0.144 | 14.97 | 8.74 |
| $m=5, d=24$ | Exact MILP (`HiGHS`) | 0.928±.037 | 0.789±.018 | 0.135 | 0.152 | 96.74 | 47.69 |
| $m=5, d=24$ | `LP-Relax + Rounding` | 0.920±.034 | 0.782±.021 | 0.134 | 0.080 | **7.69** | **4.62** |
| $m=5, d=24$ | `bSB Pure QUBO` [36] | 0.919±.032 | 0.787±.012 | 0.141 | 0.032 | 11.94 | 9.08 |
| $m=5, d=24$ | `bSB + Repair` | 0.944±.030 | **0.804±.011** | 0.139 | 0.136 | 14.23 | 9.36 |

All 16 solver–configuration pairs satisfy empirical $\text{JFR} \ge 0.912$, validating Theorem 1's solver-agnostic guarantee. At $m=5, d=24$, `LP-Relax + Rounding` accelerates calibration by **12.6×** (`7.69s vs. 96.74s`) and inference by **10.3×** (`4.62 ms vs. 47.69 ms`), preserves **99.1%** of exact MILP FNV (`0.782 vs. 0.789`), and cuts `NMR` nearly in half (`0.080 vs. 0.152`). Quantum-inspired `bSB` runs 6.8×–8.1× faster than `HiGHS` at $d=24$, and `bSB + Repair` attains competitive FNV (`0.804`), yet pure CPU `bSB` trails classical `LP-Relax + Rounding` in runtime and trails exact MILP in FNV at $m=5, d=14$ (`0.730 vs. 0.763`) due to QUBO penalty distortion.

---

## 9. Statistical Analysis

Table VI reports two-sided paired Wilcoxon signed-rank tests (`DI-CF-DFL` vs. every baseline across 8 seeds on Benchmark 1A; minimum attainable exact two-sided $p$-value for $n=8$ unanimous directional wins is $2 / 2^8 = 0.00781$) alongside 95% bootstrap confidence intervals (5,000 resamples):

| Baseline Compared vs. `DI-CF-DFL` | $m=1$ $\Delta\text{FNV}$ ($p$) | $m=3$ $\Delta\text{FNV}$ ($p$) | $m=5$ $\Delta\text{FNV}$ ($p$) | $m=10$ $\Delta\text{FNV}$ ($p$) | $m=5$ $\Delta\text{RecReg}$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Two-Stage (MSE) | +0.2249 (**0.0078**) | +0.4790 (**0.0078**) | +0.4432 (**0.0078**) | +0.3294 (**0.0078**) | +0.1223 (**0.0078**) |
| SPO+ (Mean Constr.) [7] | +0.2115 (**0.0078**) | +0.4373 (**0.0078**) | +0.3747 (**0.0078**) | +0.3081 (**0.0078**) | +0.0559 (**0.0078**) |
| QSLO ($q=1-\alpha$) [19] | +0.0890 (**0.0078**) | +0.0957 (**0.0078**) | +0.0962 (**0.0078**) | +0.0870 (**0.0078**) | +0.1288 (**0.0078**) |
| QSLO (Bonf. $q$) [19] | +0.1504 (**0.0078**) | +0.2314 (**0.0078**) | +0.2478 (**0.0078**) | +0.2595 (**0.0078**) | +0.2825 (**0.0078**) |
| FA-DFL ($\lambda=0.9$) [18] | +0.0583 (**0.0078**) | +0.0986 (**0.0078**) | +0.1309 (**0.0078**) | +0.2208 (**0.0078**) | −0.0516 (0.0078)* |
| Post-hoc Penalty (Hu) [16] | +0.0187 (0.0547) | +0.0272 (**0.0078**) | +0.0131 (0.1094) | −0.0057 (0.3828) | +0.0330 (**0.0078**) |
| Param-Conf RO (Marg.) | +0.0771 (**0.0078**) | +0.0759 (**0.0078**) | +0.0803 (**0.0078**) | +0.0918 (**0.0078**) | +0.1142 (**0.0078**) |
| Param-Conf RO (Joint) [26] | +0.3901 (**0.0078**) | +0.6195 (**0.0078**) | +0.7194 (**0.0078**) | +0.7792 (**0.0078**) | +0.7541 (**0.0078**) |
| `DI-CF-TwoStage` (Abl.) | +0.0220 (**0.0078**) | +0.0310 (**0.0078**) | +0.0358 (**0.0078**) | +0.0235 (**0.0078**) | +0.0279 (**0.0078**) |

*(\*Note: `FA-DFL` yields lower soft `Recourse-Regret` at $m=5$ only by violating hard constraints on 29.7% of instances; `DI-CF-DFL` simultaneously achieves 95.3% feasibility and +0.1309 higher FNV.)*

On `DI-CF-DFL` at $m=5$, the 95% bootstrap CI for FNV is **[0.775, 0.795]**, completely disjoint from `QSLO` **[0.682, 0.696]**, `FA-DFL (0.9)` **[0.642, 0.666]**, `Param-Conf RO (Joint)` **[0.043, 0.091]**, and `DI-CF-TwoStage` **[0.737, 0.763]**. On Benchmark 2 (`India-Grid-Shift`, 5 seeds, minimum two-sided Wilcoxon $p = 2/2^5 = 0.0625$), `Online DI-ACF-DFL` ($\gamma = 0.05$) unanimously (5/5 seeds, $p = 0.0625$) increases Monsoon JFR over `Static DI-CF-DFL` (+0.0172), `QSLO` (+0.1041), and `FA-DFL` (+0.2090), and unanimously increases Full FNV over `Param-Conf RO (Joint)` (+0.1118) and `FA-DFL` (+0.2781).

---

## 10. Discussion

1. **Why Decision-Space Calibration Outperforms Parameter-Space Calibration:** Parameter-space Conformal RO [26, 27] pays a geometric tax to guarantee every single entry $(A_{jk}, b_j)$ lies inside a joint box simultaneously—even for items with low profit $\hat{c}_k$ that the optimizer never selects and slack constraints that never bind. Evaluating a single scalar threshold $\tau^*_i$ along the optimal decision path projects $m(d+1)$-dimensional uncertainty onto the exact 1D boundary where feasibility actually changes.
2. **Why the Monotone Envelope Matters in Practice:** Discovering that **22.6%–27.6%** of discrete binary MILP calibration trajectories exhibit non-monotone `0 → 1` jumps resolves a hidden hazard in applying Conformal Risk Control [23] to integer programs. Encouragingly, the envelope's actual conservativeness slack at $\hat{\tau}$ is small (**1.56%–2.31%**), confirming Proposition 2 and explaining why empirical JFR lands tightly at ~0.936–0.953 rather than collapsing to 1.000.
3. **Reconciling `QSLO` [19] with Objective-Side DFL:** Our Exp 1B ablation validates Bertling et al.'s insight without overclaiming: when objectives are known (or linear models are well-specified), objective-side DFL provides zero additional gain over MSE, though decision-induced conformalization still beats marginal `QSLO` by +6.8 points by preventing multi-entry over-tightening. Once nonlinear misspecification and joint objective uncertainty appear together, `SPO+` adds a consistent +2.2 to +3.6 point gain across all $m$ ($p = 0.0078$).
4. **Operational Trade-Offs Under Shift ($\gamma$ Selection):** On the real Indian ERA5 grid benchmark, `Static DI-CF-DFL` achieves slightly higher raw FNV (`0.749`) than `Online DI-ACF-DFL` (`0.685` at $\gamma=0.05$) precisely because static calibration *allows* feasibility to dip below 0.90 during monsoon shocks (`0.894`), whereas `Online DI-ACF-DFL` tightens $\tau_t$ dynamically to enforce $\ge 0.911$ monsoon feasibility. Setting $\gamma$ too high (`0.10`) causes control oscillation and 6.2% zero-dispatch fallbacks, underscoring that moderate step sizes ($\gamma \in [0.02, 0.05]$) best balance shift responsiveness against revenue stability.
5. **Anti-Hype Verdict on Quantum-Inspired Solvers:** Our solver ablation confirms that quantum-inspired `bSB` [36] does **not** beat classical `LP-Relax + Rounding` in CPU runtime or consistency on tightly constrained MILPs—honestly confirming the QUBO penalty-conditioning friction highlighted in recent benchmarking literature—while demonstrating that Theorem 1 seamlessly certifies *any* approximate solver (`LP-Relax` or `bSB + Repair`).

---

## 11. Scientific Contributions

1. **Theoretical:** Formulated the *Monotone Decision-Induced Feasibility Envelope* solving discrete MILP non-monotonicity inside Conformal Risk Control (Theorem 1, Propositions 1–2) and proved an unconditional, top-clipped online joint feasibility bound under arbitrary distribution shift (Theorem 2).
2. **Algorithmic:** Designed `DI-CF-DFL` and `Online DI-ACF-DFL`, uniting exact `SPO+` objective learning, 5-fold OOF heteroscedastic constraint scaling, exact backward early-stopping calibration, and solver-agnostic deployment.
3. **Empirical & Open-Source:** Delivered a fully reproducible open-source benchmark suite comparing 11 baselines across multi-constraint scaling, joint-vs.-constraint-only ablations, 1,461 real days of Indian ERA5 meteorological data, and exact/relaxed/quantum-inspired solvers.

---

## 12. Limitations and Failure Conditions

1. **Known Safe Fallback Assumption:** Theorems 1 and 2 require a deterministically feasible fallback $x_{\text{safe}}$ (satisfied naturally in packing, reserve commitment, and curtailment problems, but potentially unavailable in strict equality-constrained AC power flow without load-shedding slack variables).
2. **Delayed Ground-Truth Feedback in Online Deployment:** Algorithm 2 assumes true $(A_t, b_t)$ is observed before step $t+1$; multi-step delayed feedback (e.g., weekly logistics settlement) would widen the Theorem 2 transient term proportionally to feedback lag.
3. **Semi-Synthetic Economic Mapping on Real ERA5 Data:** While all meteorological series in Benchmark 2 are 100% real ERA5 observations, the dispatch contract sizes and spot-price curves are physics-calibrated synthetic models rather than proprietary utility SCADA telemetry.
4. **Linear Predictor Class & Moderate Scale:** Our main experiments intentionally employed misspecified linear models (following [7]) and binary problems up to $d = 24$; testing deep neural architectures and $d \ge 100$ industrial MILPs (using `LP-Relax + Rounding` or `CaVE`) remains an important next step.
5. **CPU-Only `bSB` Evaluation:** Benchmarking `bSB` on CPU does not exploit massive GPU/FPGA matrix parallelism where Goto et al. [36] report primary speedups on dense unconstrained Ising instances.

---

## 13. Future Research Directions

- **Anisotropic Per-Constraint Margins ($\boldsymbol{\tau} \in \mathbb{R}^m$):** Extending scalar $\tau$ to low-dimensional learned constraint weights via Pareto-frontier conformal risk control [32] while keeping sample complexity independent of $d$.
- **Soft-Recourse Risk Control:** Replacing binary violation $\tilde{V}_i(\tau) \in \{0, 1\}$ with bounded continuous violation severity $\min(1, \text{overload}_i / B)$ inside Conformal Risk Control [23] to certify expected overload magnitude directly.
- **Multi-Stage & Delayed-Feedback Grid Dispatch:** Coupling `Online DI-ACF-DFL` with battery state-of-charge intertemporal dynamics and real open utility load/price archives (e.g., ENTSO-E / CAISO).

---

## 14. Conclusion

We demonstrated that guaranteeing multi-constraint feasibility in contextual predict-then-optimize pipelines does not require sacrificing decision quality to parameter-space dimensional blow-up, nor abandoning finite-sample statistical certificates to uncalibrated penalty heuristics. By pairing objective-side `SPO+` Decision-Focused Learning with a **Monotone Decision-Induced Feasibility Envelope** (`DI-CF-DFL`) and top-clipped online adaptation (`Online DI-ACF-DFL`), our framework delivers provable distribution-free joint feasibility across $m$ coupled constraints under both exchangeability (Theorem 1) and real-world monsoon distribution shifts (Theorem 2), maintaining strong decision value across exact, LP-relaxed, and quantum-inspired optimization oracles.

---

## 15. References

[1] B. Amos and J. Z. Kolter, "OptNet: Differentiable optimization as a layer in neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, vol. 70, 2017, pp. 136–145. DOI: https://doi.org/10.48550/arXiv.1703.00443

[2] P. L. Donti, B. Amos, and J. Z. Kolter, "Task-based end-to-end model learning in stochastic optimization," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017. DOI: https://doi.org/10.48550/arXiv.1703.04529

[3] A. Agrawal, B. Amos, S. Barratt, S. Boyd, S. Diamond, and J. Z. Kolter, "Differentiable convex optimization layers," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019. DOI: https://doi.org/10.48550/arXiv.1910.12430

[4] B. Wilder, B. Dilkina, and M. Tambe, "Melding the data-decisions pipeline: Decision-focused learning for combinatorial optimization," in *Proc. AAAI Conf. Artif. Intell.*, vol. 33, no. 1, pp. 1658–1665, 2019. DOI: https://doi.org/10.1609/aaai.v33i01.33011658

[5] M. Vlastelica, A. Paulus, V. Musil, G. Martius, and M. Rolínek, "Differentiation of blackbox combinatorial solvers," in *Int. Conf. Learn. Represent. (ICLR)*, 2020. URL: https://arxiv.org/abs/1912.02175

[6] Q. Berthet, M. Blondel, O. Teboul, M. Cuturi, J.-P. Vert, and F. Bach, "Learning with differentiable perturbed optimizers," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020. URL: https://arxiv.org/abs/2002.08676

[7] A. N. Elmachtoub and P. Grigas, "Smart 'Predict, then Optimize'," *Management Science*, vol. 68, no. 1, pp. 9–26, 2022. DOI: https://doi.org/10.1287/mnsc.2020.3922

[8] P. L. Donti, D. Rolnick, and J. Z. Kolter, "DC3: A learning method for optimization with hard constraints," in *Int. Conf. Learn. Represent. (ICLR)*, 2021. DOI: https://doi.org/10.48550/arXiv.2104.12225

[9] J. Kotary, F. Fioretto, P. Van Hentenryck, and B. Wilder, "End-to-end constrained optimization learning: A survey," in *Proc. 30th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2021, pp. 4475–4482. DOI: https://doi.org/10.24963/ijcai.2021/610

[10] B. Tang and E. B. Khalil, "PyEPO: A PyTorch-based end-to-end predict-then-optimize library for linear and integer programming," *Mathematical Programming Computation*, vol. 16, pp. 297–335, 2024. DOI: https://doi.org/10.1007/s12532-024-00255-x

[11] B. Tang and E. B. Khalil, "CaVE: A cone-aligned approach for fast predict-then-optimize with binary linear programs," *arXiv preprint arXiv:2312.07718*, 2024. URL: https://arxiv.org/abs/2312.07718

[12] J. Mandi, J. Kotary, S. Berden, M. Mulamba, V. Bucarey, T. Guns, and F. Fioretto, "Decision-focused learning: Foundations, state of the art, benchmark and future opportunities," *Journal of Artificial Intelligence Research*, vol. 81, pp. 1623–1701, 2024. DOI: https://doi.org/10.1613/jair.1.15320

[13] U. Sadana, A. R. Chenreddy, E. Delage, A. Forel, E. Frejinger, and T. Vidal, "A survey of contextual optimization methods for decision-making under uncertainty," *European Journal of Operational Research*, 2024. DOI: https://doi.org/10.1016/j.ejor.2024.03.020

[14] N. Schutte, K. Postek, and N. Yorke-Smith, "Robust losses for decision-focused learning," in *Proc. 33rd Int. Joint Conf. Artif. Intell. (IJCAI)*, 2024, pp. 4868–4875. DOI: https://doi.org/10.24963/ijcai.2024/538

[15] M. Silvestri, S. Berden, J. Mandi, A. İ. Mahmutoğulları, B. Amos, M. Lombardi, and T. Guns, "Score function gradient estimation to widen the applicability of decision-focused learning," *Journal of Artificial Intelligence Research*, vol. 85, 2026. DOI: https://doi.org/10.1613/jair.1.19498

[16] X. Hu, J. C. H. Lee, and J. H. M. Lee, "Predict+Optimize for packing and covering LPs with unknown parameters in constraints," in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 4, pp. 3987–3995, 2023. DOI: https://doi.org/10.1609/aaai.v37i4.25513

[17] X. Hu, J. C. H. Lee, and J. H. M. Lee, "Two-stage Predict+Optimize for mixed integer linear programs with unknown parameters in constraints," *arXiv preprint arXiv:2311.08022*, 2023. URL: https://arxiv.org/abs/2311.08022

[18] J. Mandi, M. Defresne, S. Berden, and T. Guns, "Feasibility-aware decision-focused learning for predicting parameters in the constraints," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2025. URL: https://arxiv.org/abs/2510.04951

[19] N. Bertling, K. Tierney, and M. Römer, "Quantile-based sequential learning and optimization," *arXiv preprint arXiv:2611.35987*, 2026. URL: https://arxiv.org/abs/2611.35987

[20] V. T. Nguyen, G. Gust, and A. T. Le, "PolyStepOR: Learning to decide without optimal decisions," *arXiv preprint arXiv:2609.32465*, 2026. URL: https://arxiv.org/abs/2609.32465

[21] X. Zheng, F. de Nijs, and E. Lam, "Solver-free decision-focused learning via neural optimization layers for edge selection," *arXiv preprint arXiv:2611.09560*, 2026. URL: https://arxiv.org/abs/2611.09560

[22] A. N. Angelopoulos and S. Bates, "Conformal prediction: A gentle introduction," *Foundations and Trends in Machine Learning*, vol. 16, no. 4, pp. 494–591, 2023. DOI: https://doi.org/10.1561/2200000101

[23] A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, "Conformal risk control," in *Int. Conf. Learn. Represent. (ICLR)*, 2024. DOI: https://doi.org/10.48550/arXiv.2208.02814

[24] I. Gibbs and E. Candès, "Adaptive conformal inference under distribution shift," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021. URL: https://arxiv.org/abs/2106.00170

[25] R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, "Conformal prediction beyond exchangeability," *The Annals of Statistics*, vol. 51, no. 2, pp. 816–845, 2023. DOI: https://doi.org/10.1214/23-AOS2276

[26] C. Johnstone and B. Cox, "Conformal uncertainty sets for robust optimization," *arXiv preprint arXiv:2105.14957*, 2021. URL: https://arxiv.org/abs/2105.14957

[27] Y. Patel, S. Rayan, and A. Tewari, "Conformal contextual robust optimization," in *Proc. 27th Int. Conf. Artif. Intell. Stat. (AISTATS)*, PMLR vol. 238, pp. 2485–2493, 2024. DOI: https://doi.org/10.48550/arXiv.2310.10003

[28] A. R. Chenreddy and E. Delage, "End-to-end conditional robust optimization," in *Proc. 40th Conf. Uncertain. Artif. Intell. (UAI)*, PMLR vol. 244, 2024. DOI: https://doi.org/10.48550/arXiv.2403.04670

[29] C. Yeh, N. Christianson, A. Wu, A. Wierman, and Y. Yue, "End-to-end conformal calibration for optimization under uncertainty," *Transactions on Machine Learning Research*, Dec. 2025. DOI: https://doi.org/10.48550/arXiv.2409.20534

[30] S. Cortes-Gomez, C. A. C. Patiño, Y. Byun, S. Wu, E. Horvitz, and B. Wilder, "Utility-directed conformal prediction: A decision-aware framework for actionable uncertainty quantification," in *Int. Conf. Learn. Represent. (ICLR)*, 2025. DOI: https://doi.org/10.48550/arXiv.2410.01767

[31] S. Kiyani, G. J. Pappas, A. Roth, and H. Hassani, "Decision theoretic foundations for conformal prediction: Optimal uncertainty quantification for risk-averse agents," in *Proc. 42nd Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 267, 2025. DOI: https://doi.org/10.48550/arXiv.2502.02561

[32] W. Zhou and S. Zhu, "Calibrating decision robustness via inverse conformal risk control," *arXiv preprint arXiv:2510.07750*, 2025. URL: https://arxiv.org/abs/2510.07750

[33] S. Chen, W. Zhou, and S. Zhu, "Learning polyhedral conformal sets for robust optimization," *arXiv preprint arXiv:2605.08506*, 2026. URL: https://arxiv.org/abs/2605.08506

[34] K. Long, Y. Zhao, P. Mestres, L. Lindemann, N. Atanasov, and J. Cortés, "A unified perspective on conformal prediction and Wasserstein distributionally robust optimization for uncertainty quantification," *arXiv preprint arXiv:2608.29789*, 2026. URL: https://arxiv.org/abs/2608.29789

[35] L. Zhao, H. Jiang, and W. Qi, "Beyond prediction residuals: Conformal regret calibration for robust contextual linear optimization," *arXiv preprint arXiv:2611.11973*, 2026. URL: https://arxiv.org/abs/2611.11973

[36] H. Goto, K. Endo, M. Suzuki, Y. Sakai, T. Kanao, Y. Hamakawa, R. Hidaka, M. Yamasaki, and K. Tatsumura, "High-performance combinatorial optimization based on classical mechanics," *Science Advances*, vol. 7, no. 6, eabe7953, 2021. DOI: https://doi.org/10.1126/sciadv.abe7953

---

## 16. Supplementary Materials & Appendices

### Appendix A — Verification of Exact Backward Early-Stopping Equivalence
For any instance $i$ and finite ordered grid $\mathcal{T} = \{\tau_0 < \dots < \tau_{K-1} = \tau_{\max}\}$ with $V_i(\tau_{K-1}) = 0$, the monotone envelope $\tilde{V}_i(\tau_k) = \max_{j \ge k} V_i(\tau_j)$ equals $0$ if and only if $V_i(\tau_j) = 0$ for every $j \ge k$. Scanning downward ($k = K-2, K-3, \dots, 0$) and stopping at the largest index $k^*$ with $V_i(\tau_{k^*}) = 1$ therefore identifies $\tau^*_i = \tau_{k^* + 1}$ **identically** to a full grid scan (or $\tau_0$ if no $k^*$ exists), reducing MILP evaluations without altering Theorem 1.

### Appendix B — Dataset Provenance & Hyperparameter Specification

- **ERA5 Open Data (`data/india_era5_daily_2022_2025.csv`):** 1,461 daily records (2022-01-01 to 2025-12-31), 40 columns across Delhi, Jaipur, Bengaluru, Chennai; retrieved from Open-Meteo Historical Weather API (`CC-BY 4.0`); SHA-256 `44c9825f93f0ae88...` archived in `data/india_era5_metadata.json`. Daytime peak PV capacity factors incorporate NOCT cell-temperature derating ($\gamma_T = -0.004/^\circ\text{C}$); 10 m wind speeds are extrapolated to 100 m hub height via Hellmann power law ($\alpha_H = 0.22$).
- **Optimization & Training Hyperparameters:** Ridge regularization $\lambda_{\text{ridge}} = 1.0$ (means) and $5.0$ (5-fold OOF log-scale); `SPO+` 18 epochs, batch size 64, lr $= 0.03 \cdot \text{std}(C)$; `FA-DFL` 16 epochs, margin $0.08 \cdot \overline{b}$; `QSLO` target-standardized pinball Adam 350 epochs, lr $= 0.05$; `DI-CF-DFL` calibration grid $\mathcal{T} = \text{linspace}(-0.4, 3.2, 37) \cup \{100.0\}$ (`J-MDKP`) and $\text{linspace}(-0.4, 3.6, 41) \cup \{100.0\}$ (`India-Grid-Shift`); `bSB` 100 symplectic steps, $\Delta t = 0.5$, 3 restarts, penalty multiplier $2.5$.

### Appendix C — Reproducibility & Methodology Transparency Disclosure

- **One-Command Reproduction:** All source code, 23-test automated verification suite (`tests/test_research_suite.py`), JSON logs (`experiments/results/*.json`), statistical tables (`verified_summary.txt`), and figures (`paper/figures/*.png`, `*.pdf`) are publicly archived at https://github.com/vaibhuxd/DI_CF_DFL_Paper and reproduce deterministically from the commands in `README.md`.
- **AI-Assistance & Methodology Transparency Disclosure:** The author conceived the research direction, defined the problem scope and strictly open-source methodological constraints, and directed the investigative workflow. AI research tooling assisted with systematic OpenAlex/arXiv literature screening, mathematical proof drafting, software scaffolding, and prose editing. All mathematical proofs, experimental implementations, statistical tables, and raw outputs are reviewed, verified, and re-executed for independent reproducibility by the author, who takes full scholarly responsibility for the final manuscript.
