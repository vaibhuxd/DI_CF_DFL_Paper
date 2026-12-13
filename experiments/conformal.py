"""
Conformal calibration engines:
1. Algorithm 1 (DI-CF): Monotone Decision-Induced Conformal Feasibility Calibration (Theorem 1)
2. Algorithm 2 (Online DI-ACF): Top-Clipped Decision-Induced Adaptive Conformal Inference (Theorem 2)
3. Parameter-Space Split Conformal RO Baselines (Marginal and Bonferroni alpha/m)
"""
import numpy as np
from experiments.solvers import solve_mdkp_milp, solve_mdkp_exact_tau_sweep


def tightened_decision(c_hat, A_hat, b_hat, sig_A, sig_b, tau, solver_fn, tau_max):
    """
    Evaluates x*_tau(z) with safe sentinel at tau >= tau_max.
    """
    if tau >= tau_max - 1e-12:
        return np.zeros_like(c_hat, dtype=np.float64)
    A_tight = np.maximum(A_hat + tau * sig_A, 1e-6)
    b_tight = b_hat - tau * sig_b
    return solver_fn(c_hat, A_tight, b_tight)


def is_jointly_feasible(A_true: np.ndarray, b_true: np.ndarray, x: np.ndarray, tol: float = 1e-6) -> bool:
    return bool(np.all(A_true @ x <= b_true + tol))


def compute_decision_induced_score(
    c_hat, A_hat, b_hat, sig_A, sig_b, A_true, b_true, tau_grid, solver_fn, check_full_nmr: bool = False
):
    """
    Computes exact minimal certifying margin tau_star on ordered grid tau_grid = [tau_0, ..., tau_K = tau_max]:
        tau_star = min{ tau in tau_grid : A_true @ x*_tau' <= b_true for ALL tau' >= tau }.
    When solver_fn is solve_mdkp_milp and d <= 14, uses vectorized exact hypercube tau-sweep
    (100% exact global MILP optima + full NMR audit across ALL K grid points in ~1.5 ms!).
    """
    tau_max = float(tau_grid[-1])
    K = len(tau_grid)

    if solver_fn is solve_mdkp_milp and c_hat.shape[0] <= 14:
        X_traj = solve_mdkp_exact_tau_sweep(c_hat, A_hat, b_hat, sig_A, sig_b, tau_grid)  # (K, d)
        # Check feasibility of all K trajectory decisions simultaneously: (K, m) <= (1, m)
        usage_true = X_traj @ A_true.T  # (K, m)
        feas_vec = np.all(usage_true <= b_true[None, :] + 1e-6, axis=1)
        viol = (~feas_vec).astype(np.int8)
        # Non-monotonicity detection
        seen_feas = False
        non_monotone = False
        for k in range(K):
            if viol[k] == 0:
                seen_feas = True
            elif seen_feas and viol[k] == 1:
                non_monotone = True
                break
        env = np.maximum.accumulate(viol[::-1])[::-1]
        feas_idxs = np.where(env == 0)[0]
        tau_star = float(tau_grid[feas_idxs[0]]) if len(feas_idxs) > 0 else tau_max
        return tau_star, non_monotone, viol, env

    if not check_full_nmr:
        for k in range(K - 2, -1, -1):
            x_tau = tightened_decision(c_hat, A_hat, b_hat, sig_A, sig_b, float(tau_grid[k]), solver_fn, tau_max)
            if not is_jointly_feasible(A_true, b_true, x_tau):
                return float(tau_grid[k + 1]), False, None, None
        return float(tau_grid[0]), False, None, None

    viol = np.zeros(K, dtype=np.int8)
    for k, tau in enumerate(tau_grid):
        x_tau = tightened_decision(c_hat, A_hat, b_hat, sig_A, sig_b, float(tau), solver_fn, tau_max)
        viol[k] = 0 if is_jointly_feasible(A_true, b_true, x_tau) else 1

    seen_feas = False
    non_monotone = False
    for k in range(K):
        if viol[k] == 0:
            seen_feas = True
        elif seen_feas and viol[k] == 1:
            non_monotone = True
            break

    env = np.maximum.accumulate(viol[::-1])[::-1]
    feas_idxs = np.where(env == 0)[0]
    tau_star = float(tau_grid[feas_idxs[0]]) if len(feas_idxs) > 0 else tau_max
    return tau_star, non_monotone, viol, env


def calibrate_decision_induced(
    C_hat_cal, A_hat_cal, b_hat_cal, sigA_cal, sigb_cal,
    A_true_cal, b_true_cal, tau_grid, solver_fn, alpha: float,
    nmr_audit_count: int = 50
):
    """
    Algorithm 1: Split-Calibrated Monotone Decision-Induced Conformal Feasibility (Theorem 1).
    Uses exact backward early-stopping on non-audit instances (100% identical tau_star!) and
    full grid sweep on `nmr_audit_count` calibration instances to measure exact NMR & envelope slack.
    """
    n_cal = len(C_hat_cal)
    tau_stars = np.zeros(n_cal, dtype=np.float64)
    nmr_flags = []
    viols = []
    envs = []

    for i in range(n_cal):
        do_full = i < min(nmr_audit_count, n_cal)
        ts, nm, v, e = compute_decision_induced_score(
            C_hat_cal[i], A_hat_cal[i], b_hat_cal[i],
            sigA_cal[i], sigb_cal[i],
            A_true_cal[i], b_true_cal[i],
            tau_grid, solver_fn, check_full_nmr=do_full
        )
        tau_stars[i] = ts
        if do_full:
            nmr_flags.append(1 if nm else 0)
            viols.append(v)
            envs.append(e)

    # Exact finite-sample Theorem 1 quantile: ceil((n_cal + 1)*(1 - alpha)) / n_cal
    rank = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
    if rank > n_cal:
        tau_hat = float(tau_grid[-1])
    else:
        tau_hat = float(np.sort(tau_stars)[rank - 1])

    k_hat = min(int(np.searchsorted(tau_grid, tau_hat)), len(tau_grid) - 1)
    viols_arr = np.array(viols)
    envs_arr = np.array(envs)
    cal_env_slack = float(np.mean(envs_arr[:, k_hat] - viols_arr[:, k_hat])) if len(viols) > 0 else 0.0

    return {
        "tau_hat": tau_hat,
        "tau_stars": tau_stars,
        "nmr": float(np.mean(nmr_flags)) if len(nmr_flags) > 0 else 0.0,
        "cal_env_slack": cal_env_slack,
    }


def calibrate_parameter_conformal(
    A_hat_cal, b_hat_cal, sigA_cal, sigb_cal,
    A_true_cal, b_true_cal, alpha: float, mode: str = "bonferroni"
):
    """
    Parameter-space split conformal calibration for uncertain constraints (A, b):
      - For each calibration sample i and constraint j, compute standardized worst-case
        one-sided parameter score s_{ij} covering both A_{ij} underestimation and b_{ij} overestimation.
      - mode == 'marginal': calibrates per-constraint quantile at (1 - alpha) -> ignores m-way coupling.
      - mode == 'bonferroni': calibrates L_inf max over all m constraints & d items at (1 - alpha)
        (exact parameter-space joint coverage guarantee P(A_test <= A_u, b_test >= b_l) >= 1 - alpha).
    """
    n_cal, m, d = A_true_cal.shape
    # One-sided normalized residuals:
    # A_true <= A_hat + q * sig_A  <=>  (A_true - A_hat) / sig_A <= q
    # b_true >= b_hat - q * sig_b  <=>  (b_hat - b_true) / sig_b <= q
    rA = (A_true_cal - A_hat_cal) / np.maximum(sigA_cal, 1e-6)  # (n, m, d)
    rb = (b_hat_cal - b_true_cal) / np.maximum(sigb_cal, 1e-6)  # (n, m)

    if mode == "marginal":
        # Per-entry marginal 1-alpha quantile (what naive independent conformal intervals yield)
        all_scores = np.concatenate([rA.reshape(n_cal, -1), rb], axis=1)
        # Take pooled marginal quantile at 1 - alpha
        rank = min(n_cal, int(np.ceil((n_cal + 1) * (1.0 - alpha))))
        q_per_entry = np.sort(all_scores, axis=0)[rank - 1]
        q_A = q_per_entry[: m * d].reshape(m, d)
        q_b = q_per_entry[m * d :]
        return {"q_A": np.maximum(q_A, 0.0), "q_b": np.maximum(q_b, 0.0), "q_scalar": float(np.mean(np.maximum(q_per_entry, 0.0)))}

    elif mode == "bonferroni":
        # Exact finite-sample joint parameter-space coverage over all m constraints & d items:
        # s_i = max( max_{j,k} rA_{i,j,k}, max_j rb_{i,j} )
        s_joint = np.maximum(np.max(rA, axis=(1, 2)), np.max(rb, axis=1))
        rank = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
        q_joint = float(np.sort(s_joint)[rank - 1]) if rank <= n_cal else float(np.max(s_joint) * 1.5)
        q_joint = max(q_joint, 0.0)
        return {
            "q_A": np.full((m, d), q_joint, dtype=np.float64),
            "q_b": np.full((m,), q_joint, dtype=np.float64),
            "q_scalar": q_joint,
        }

    elif mode == "row_bonferroni":
        # Row-wise L2/box conformalized constraint-wise (tighter than entrywise when b dominates,
        # using Bonferroni alpha / m across the m coupled constraints)
        alpha_row = alpha / m
        rank = int(np.ceil((n_cal + 1) * (1.0 - alpha_row)))
        q_A = np.zeros((m, d), dtype=np.float64)
        q_b = np.zeros(m, dtype=np.float64)
        for j in range(m):
            s_j = np.maximum(np.max(rA[:, j, :], axis=1), rb[:, j])
            q_j = float(np.sort(s_j)[rank - 1]) if rank <= n_cal else float(np.max(s_j) * 1.5)
            q_j = max(q_j, 0.0)
            q_A[j, :] = q_j
            q_b[j] = q_j
        return {"q_A": q_A, "q_b": q_b, "q_scalar": float(np.mean(q_b))}

    raise ValueError(f"Unknown mode: {mode}")


def run_online_di_aci(
    C_hat_stream, A_hat_stream, b_hat_stream, sigA_stream, sigb_stream,
    C_true_stream, A_true_stream, b_true_stream,
    init_tau_stars, tau_grid, solver_fn,
    alpha: float = 0.10, gamma: float = 0.05, window: int = 120,
    precomputed_tau_stars_stream=None,
    precomputed_opt_vals=None,
):
    """
    Algorithm 2: Top-Clipped Decision-Induced Adaptive Conformal Inference (Theorem 2).
    Guarantees cumulative violation <= alpha + (alpha_1 + gamma*(1 - alpha)) / (gamma * T)
    under arbitrary distribution shift.
    """
    T = len(C_hat_stream)
    tau_max = float(tau_grid[-1])
    tau_min = float(tau_grid[0])

    score_buf = list(init_tau_stars[-window:])
    alpha_t = float(alpha)

    taus_used = np.zeros(T, dtype=np.float64)
    alphas_track = np.zeros(T, dtype=np.float64)
    viols_actual = np.zeros(T, dtype=np.int8)
    viols_env = np.zeros(T, dtype=np.int8)
    realized_vals = np.zeros(T, dtype=np.float64)
    opt_vals = np.zeros(T, dtype=np.float64)
    safe_fallbacks = np.zeros(T, dtype=np.int8)
    X_pred_list = []

    for t in range(T):
        alphas_track[t] = alpha_t
        if alpha_t <= 0.0:
            tau_t = tau_max
            safe_fallbacks[t] = 1
        elif alpha_t >= 1.0:
            tau_t = tau_min
        else:
            q_level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
            tau_t = float(np.quantile(score_buf, q_level, method="higher"))

        taus_used[t] = tau_t
        x_t = tightened_decision(
            C_hat_stream[t], A_hat_stream[t], b_hat_stream[t],
            sigA_stream[t], sigb_stream[t], tau_t, solver_fn, tau_max
        )
        X_pred_list.append(x_t)
        if precomputed_opt_vals is not None:
            opt_vals[t] = float(precomputed_opt_vals[t])
        else:
            x_opt = solver_fn(C_true_stream[t], A_true_stream[t], b_true_stream[t])
            opt_vals[t] = float(C_true_stream[t] @ x_opt)
        realized_vals[t] = float(C_true_stream[t] @ x_t)

        feas_t = is_jointly_feasible(A_true_stream[t], b_true_stream[t], x_t)
        viols_actual[t] = 0 if feas_t else 1

        if precomputed_tau_stars_stream is not None:
            tau_star_t = float(precomputed_tau_stars_stream[t])
        else:
            tau_star_t, _, _, _ = compute_decision_induced_score(
                C_hat_stream[t], A_hat_stream[t], b_hat_stream[t],
                sigA_stream[t], sigb_stream[t],
                A_true_stream[t], b_true_stream[t],
                tau_grid, solver_fn,
            )
        v_tilde_t = 0 if (tau_t >= tau_star_t - 1e-12 or tau_t >= tau_max - 1e-12) else 1
        viols_env[t] = v_tilde_t

        # Exact Theorem 2 top-clipped update:
        alpha_t = min(1.0, alpha_t + gamma * (alpha - float(v_tilde_t)))
        score_buf.append(tau_star_t)
        if len(score_buf) > window:
            score_buf.pop(0)

    return {
        "taus_used": taus_used,
        "alphas_track": alphas_track,
        "viols_actual": viols_actual,
        "viols_env": viols_env,
        "realized_vals": realized_vals,
        "opt_vals": opt_vals,
        "safe_fallbacks": safe_fallbacks,
        "X_pred": np.array(X_pred_list),
    }
