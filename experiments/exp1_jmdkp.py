"""
Benchmark 1 (J-MDKP): Joint Uncertain Multi-Dimensional Knapsack Experiments.
Covers:
  - Exp 1A: Multi-constraint scaling (m in {1, 3, 5, 10}) across all 9 methods & 8 seeds
  - Exp 1B: Objective-uncertainty & misspecification ablation (Joint vs. Constraint-Only, QSLO showdown)
  - Exp 1C: Finite-sample calibration size (n_cal in {30, 50, 100, 200, 400}) & risk level alpha sweep
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.solvers import solve_mdkp_milp
from experiments.models import (
    train_mse_model,
    train_pinball_model,
    train_heteroscedastic_scale,
    predict_scale,
    train_spo_plus_objective,
    train_feasibility_aware_dfl_constraints,
    train_posthoc_penalty_constraints,
)
from experiments.conformal import (
    calibrate_decision_induced,
    calibrate_parameter_conformal,
    tightened_decision,
    is_jointly_feasible,
)


def generate_jmdkp_data(
    n_samples: int,
    m: int,
    d: int = 20,
    p: int = 6,
    deg: int = 3,
    joint_obj_uncertain: bool = True,
    corr_rho: float = 0.4,
    seed: int = 0,
):
    """
    Generates contextual multi-dimensional knapsack instances with:
      - Nonlinear misspecified feature-to-parameter map (degree `deg`, following Elmachtoub & Grigas 2021)
      - Heteroscedastic context-dependent constraint uncertainty
      - Correlated objective and constraint shocks (corr_rho)
    """
    rng = np.random.default_rng(seed)
    # Fixed ground-truth linear projection matrices per problem instance family
    W_c = rng.normal(0.0, 1.0 / np.sqrt(p), size=(p, d))
    W_A = rng.normal(0.0, 1.0 / np.sqrt(p), size=(p, m, d))
    W_b = rng.normal(0.0, 1.0 / np.sqrt(p), size=(p, m))
    v_het = rng.normal(0.0, 1.0 / np.sqrt(p), size=(p,))

    Z = rng.normal(0.0, 1.0, size=(n_samples, p))
    # Context-dependent heteroscedasticity multiplier in [0.45, 1.55]
    het = 0.45 + 1.10 / (1.0 + np.exp(-1.5 * (Z @ v_het)))  # (n,)

    # Shared latent factor driving positive correlation between high profits & heavier weights
    shared = rng.normal(0.0, 1.0, size=(n_samples, d))

    # Objective c_i
    lin_c = Z @ W_c  # (n, d)
    if deg == 1:
        base_c = 3.0 + 1.4 * lin_c
    else:
        # Nonlinear polynomial + interaction distortion (misspecified for linear predictor!)
        base_c = 2.0 + 0.55 * (np.abs(lin_c + 0.6) ** min(deg, 3)) + 0.8 * np.sin(1.4 * lin_c)
    if joint_obj_uncertain:
        eps_c = (corr_rho * shared + np.sqrt(max(1.0 - corr_rho ** 2, 0.0)) * rng.normal(0.0, 1.0, size=(n_samples, d)))
        C = np.maximum(0.25, base_c + 0.55 * het[:, None] * eps_c)
    else:
        # Known exact objective (to isolate Bertling et al. 2026 constraint-only regime!)
        C = np.maximum(0.25, base_c)

    # Constraint weights A_i (n, m, d) > 0
    lin_A = np.tensordot(Z, W_A, axes=([1], [0]))  # (n, m, d)
    base_A = 1.6 + 0.45 * np.tanh(lin_A) + 0.25 * (lin_A ** 2)
    eps_A_ind = rng.normal(0.0, 1.0, size=(n_samples, m, d))
    eps_A = corr_rho * shared[:, None, :] + np.sqrt(max(1.0 - corr_rho ** 2, 0.0)) * eps_A_ind
    A = np.maximum(0.20, base_A + 0.32 * het[:, None, None] * eps_A)

    # Constraint capacities b_i (n, m) > 0 — ~38% packing utilization so multiple constraints actively bind
    lin_b = Z @ W_b  # (n, m)
    mean_row_sum = np.sum(base_A, axis=2)  # (n, m)
    base_b = 0.36 * mean_row_sum + 0.45 * np.tanh(lin_b)
    eps_b = rng.normal(0.0, 1.0, size=(n_samples, m))
    b = np.maximum(1.5, base_b + 0.65 * het[:, None] * eps_b)

    return Z, C, A, b


def evaluate_decisions(X_pred, C_true, A_true, b_true, X_opt):
    """
    Computes all 4 strict evaluation metrics:
      - jfr: Joint Feasibility Rate
      - fnv: Feasible Normalized Value (Safe Effective Value; 1 - Safe Regret)
      - safe_regret: 1 - fnv
      - cond_regret: Conditional Normalized Regret on feasible instances
      - recourse_regret: Hu et al. (2023) soft recourse-penalized normalized regret
    """
    n = len(C_true)
    opt_vals = np.sum(C_true * X_opt, axis=1)
    pred_vals = np.sum(C_true * X_pred, axis=1)
    feas = np.zeros(n, dtype=bool)
    norm_viol = np.zeros(n, dtype=np.float64)

    for i in range(n):
        slack = A_true[i] @ X_pred[i] - b_true[i]
        feas[i] = bool(np.all(slack <= 1e-6))
        norm_viol[i] = float(np.sum(np.maximum(0.0, slack) / np.maximum(b_true[i], 1e-6)))

    total_opt = float(np.sum(opt_vals)) + 1e-9
    jfr = float(np.mean(feas))
    fnv = float(np.sum(pred_vals[feas]) / total_opt)
    safe_regret = 1.0 - fnv

    if np.any(feas):
        cond_regret = float(np.sum(opt_vals[feas] - pred_vals[feas]) / (np.sum(opt_vals[feas]) + 1e-9))
    else:
        cond_regret = 1.0

    # Recourse penalty = 2.0 * mean(opt_val) per unit relative constraint overload
    rho = 2.0 * float(np.mean(opt_vals))
    net_vals = pred_vals - rho * norm_viol
    recourse_regret = float(1.0 - np.sum(net_vals) / total_opt)

    return {
        "jfr": jfr,
        "fnv": fnv,
        "safe_regret": safe_regret,
        "cond_regret": cond_regret,
        "recourse_regret": recourse_regret,
    }


def run_single_seed_jmdkp(
    m: int,
    seed: int,
    alpha: float = 0.10,
    d: int = 14,
    deg: int = 3,
    n_train: int = 300,
    n_cal: int = 200,
    n_test: int = 300,
    joint_obj_uncertain: bool = True,
    model_type: str = "linear",
):
    torch.set_num_threads(1)
    n_total = n_train + n_cal + n_test
    Z, C, A, b = generate_jmdkp_data(
        n_total, m=m, d=d, deg=deg, joint_obj_uncertain=joint_obj_uncertain, seed=seed
    )

    # Split strictly disjoint train / cal / test
    Z_tr, C_tr, A_tr, b_tr = Z[:n_train], C[:n_train], A[:n_train], b[:n_train]
    Z_cal, C_cal, A_cal, b_cal = (
        Z[n_train : n_train + n_cal],
        C[n_train : n_train + n_cal],
        A[n_train : n_train + n_cal],
        b[n_train : n_train + n_cal],
    )
    Z_te, C_te, A_te, b_te = Z[n_train + n_cal :], C[n_train + n_cal :], A[n_train + n_cal :], b[n_train + n_cal :]

    # Standardize covariates using training statistics only
    z_mean = Z_tr.mean(axis=0, keepdims=True)
    z_std = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr_s = (Z_tr - z_mean) / z_std
    Z_cal_s = (Z_cal - z_mean) / z_std
    Z_te_s = (Z_te - z_mean) / z_std

    # Compute exact oracle optimal decisions on test set
    X_opt_te = np.array([solve_mdkp_milp(C_te[i], A_te[i], b_te[i]) for i in range(n_test)])

    # 1. Objective predictors: MSE vs SPO+
    if joint_obj_uncertain:
        t0 = time.perf_counter()
        c_mse_model = train_mse_model(Z_tr_s, C_tr, model_type=model_type, epochs=250, seed=seed)
        t_c_mse = time.perf_counter() - t0

        t0 = time.perf_counter()
        c_spo_model = train_spo_plus_objective(
            Z_tr_s, C_tr, A_tr, b_tr, model_type=model_type, epochs=18, seed=seed
        )
        t_c_spo = time.perf_counter() - t0

        with torch.no_grad():
            C_hat_cal_mse = c_mse_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
            C_hat_te_mse = c_mse_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
            C_hat_cal_spo = c_spo_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
            C_hat_te_spo = c_spo_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
    else:
        t_c_mse = 0.0
        t_c_spo = 0.0
        c_mse_model = None
        c_spo_model = None
        C_hat_cal_mse = C_cal.copy()
        C_hat_te_mse = C_te.copy()
        C_hat_cal_spo = C_cal.copy()
        C_hat_te_spo = C_te.copy()

    # 2. Mean constraint predictors + heteroscedastic local scales
    A_tr_flat = A_tr.reshape(n_train, m * d)
    A_mse_model = train_mse_model(Z_tr_s, A_tr_flat, model_type=model_type, epochs=250, seed=seed + 1)
    b_mse_model = train_mse_model(Z_tr_s, b_tr, model_type=model_type, epochs=250, seed=seed + 2)
    sigA_model = train_heteroscedastic_scale(Z_tr_s, A_tr_flat, A_mse_model, model_type=model_type, seed=seed + 3)
    sigb_model = train_heteroscedastic_scale(Z_tr_s, b_tr, b_mse_model, model_type=model_type, seed=seed + 4)

    with torch.no_grad():
        A_hat_cal = np.maximum(A_mse_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().reshape(n_cal, m, d), 1e-4)
        b_hat_cal = b_mse_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        A_hat_te = np.maximum(A_mse_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
        b_hat_te = b_mse_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)

    sigA_cal = predict_scale(sigA_model, Z_cal_s).reshape(n_cal, m, d)
    sigb_cal = predict_scale(sigb_model, Z_cal_s)
    sigA_te = predict_scale(sigA_model, Z_te_s).reshape(n_test, m, d)
    sigb_te = predict_scale(sigb_model, Z_te_s)

    results = {}

    # Method 1: Two-Stage (MSE)
    X_ts = np.array([solve_mdkp_milp(C_hat_te_mse[i], A_hat_te[i], b_hat_te[i]) for i in range(n_test)])
    results["Two-Stage (MSE)"] = evaluate_decisions(X_ts, C_te, A_te, b_te, X_opt_te)

    # Method 2: SPO+ (Objective DFL only, mean constraints)
    X_spo = np.array([solve_mdkp_milp(C_hat_te_spo[i], A_hat_te[i], b_hat_te[i]) for i in range(n_test)])
    results["SPO+ (Mean Constr.)"] = evaluate_decisions(X_spo, C_te, A_te, b_te, X_opt_te)

    # Method 3: QSLO (Bertling et al., Nov 2026) — conditional quantile q = 1 - alpha (marginal) and q_bonf = 1 - alpha/m
    for q_tag, q_val in [("QSLO (q=1-a)", 1.0 - alpha), ("QSLO (Bonf. q)", 1.0 - alpha / (m + 1))]:
        A_q_model = train_pinball_model(Z_tr_s, A_tr_flat, quantile=q_val, model_type=model_type, seed=seed + 10)
        b_q_model = train_pinball_model(Z_tr_s, b_tr, quantile=1.0 - q_val, model_type=model_type, seed=seed + 11)
        with torch.no_grad():
            A_q_te = np.maximum(A_q_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
            b_q_te = b_q_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        X_q = np.array([solve_mdkp_milp(C_hat_te_mse[i], A_q_te[i], b_q_te[i]) for i in range(n_test)])
        results[q_tag] = evaluate_decisions(X_q, C_te, A_te, b_te, X_opt_te)

    # Method 4: FA-DFL (Mandi et al., NeurIPS 2025 style) at lam=0.7 & lam=0.9
    if joint_obj_uncertain:
        c_ref = c_spo_model
    else:
        # Constant wrapper returning true C for constraint-only ablation
        class _ExactC(torch.nn.Module):
            def __init__(self, C_arr):
                super().__init__()
                self.C_arr = C_arr
            def forward(self, x):
                return torch.tensor(self.C_arr, dtype=torch.float32)
        c_ref = _ExactC(C_tr)

    for lam_val in [0.7, 0.9]:
        A_fa_m, b_fa_m = train_feasibility_aware_dfl_constraints(
            Z_tr_s, C_tr, A_tr, b_tr, c_ref, lam=lam_val, model_type=model_type, epochs=16, seed=seed + 20
        )
        with torch.no_grad():
            A_fa_te = np.maximum(A_fa_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
            b_fa_te = b_fa_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        X_fa = np.array([solve_mdkp_milp(C_hat_te_spo[i], A_fa_te[i], b_fa_te[i]) for i in range(n_test)])
        results[f"FA-DFL (lam={lam_val})"] = evaluate_decisions(X_fa, C_te, A_te, b_te, X_opt_te)

    # Method 5: Post-hoc Recourse Penalty (Hu et al., AAAI 2023 style)
    A_hu_m, b_hu_m = train_posthoc_penalty_constraints(
        Z_tr_s, C_tr, A_tr, b_tr, c_ref, penalty_factor=5.0, model_type=model_type, epochs=16, seed=seed + 30
    )
    with torch.no_grad():
        A_hu_te = np.maximum(A_hu_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
        b_hu_te = b_hu_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
    X_hu = np.array([solve_mdkp_milp(C_hat_te_spo[i], A_hu_te[i], b_hu_te[i]) for i in range(n_test)])
    results["Post-hoc Penalty (Hu)"] = evaluate_decisions(X_hu, C_te, A_te, b_te, X_opt_te)

    # Method 6 & 7: Parameter-Space Split Conformal RO (Marginal & Joint Bonferroni)
    for pmode, pname in [("marginal", "Param-Conf RO (Marg.)"), ("bonferroni", "Param-Conf RO (Joint)")]:
        pcal = calibrate_parameter_conformal(A_hat_cal, b_hat_cal, sigA_cal, sigb_cal, A_cal, b_cal, alpha=alpha, mode=pmode)
        X_p = []
        for i in range(n_test):
            A_u = np.maximum(A_hat_te[i] + pcal["q_A"] * sigA_te[i], 1e-4)
            b_l = b_hat_te[i] - pcal["q_b"] * sigb_te[i]
            X_p.append(solve_mdkp_milp(C_hat_te_spo[i], A_u, b_l))
        res_p = evaluate_decisions(np.array(X_p), C_te, A_te, b_te, X_opt_te)
        res_p["q_scalar"] = pcal["q_scalar"]
        results[pname] = res_p

    # Method 8 & 9: Decision-Induced Conformal Feasibility (Ablation w/ MSE obj vs. Full DI-CF-DFL w/ SPO+ obj)
    tau_grid = np.concatenate([np.linspace(-0.4, 3.2, 37), np.array([100.0])])
    tau_max = float(tau_grid[-1])

    for cname, C_cal_use, C_te_use in [
        ("DI-CF-TwoStage (Abl.)", C_hat_cal_mse, C_hat_te_mse),
        ("DI-CF-DFL (Ours)", C_hat_cal_spo, C_hat_te_spo),
    ]:
        t0 = time.perf_counter()
        cal_out = calibrate_decision_induced(
            C_cal_use, A_hat_cal, b_hat_cal, sigA_cal, sigb_cal,
            A_cal, b_cal, tau_grid, solve_mdkp_milp, alpha=alpha, nmr_audit_count=n_cal
        )
        t_cal = time.perf_counter() - t0
        tau_hat = cal_out["tau_hat"]

        X_di = np.array([
            tightened_decision(C_te_use[i], A_hat_te[i], b_hat_te[i], sigA_te[i], sigb_te[i], tau_hat, solve_mdkp_milp, tau_max)
            for i in range(n_test)
        ])
        res_di = evaluate_decisions(X_di, C_te, A_te, b_te, X_opt_te)
        res_di["tau_hat"] = tau_hat
        res_di["nmr"] = cal_out["nmr"]
        res_di["cal_env_slack"] = cal_out["cal_env_slack"]
        res_di["cal_time_s"] = t_cal
        results[cname] = res_di

    return results


def aggregate_seeds(seed_results_list):
    methods = list(seed_results_list[0].keys())
    summary = {}
    for meth in methods:
        metrics = list(seed_results_list[0][meth].keys())
        summary[meth] = {}
        for met in metrics:
            vals = np.array([r[meth][met] for r in seed_results_list], dtype=np.float64)
            summary[meth][met] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": [float(v) for v in vals],
            }
    return summary


def run_exp1c_single_seed(seed: int, m: int = 5, d: int = 14, deg: int = 3):
    """
    Trains m=5 predictors ONCE on n_train=300, calibrates on n_cal_max=400 ONCE, and evaluates:
      - alpha in {0.05, 0.10, 0.20} (at n_cal=200)
      - n_cal in {40, 100, 200, 400} (at alpha=0.10)
    with zero redundant model training or MILP calibration calls.
    """
    torch.set_num_threads(1)
    n_train, n_cal_max, n_test = 300, 400, 300
    Z, C, A, b = generate_jmdkp_data(n_train + n_cal_max + n_test, m=m, d=d, deg=deg, joint_obj_uncertain=True, seed=seed)
    Z_tr, C_tr, A_tr, b_tr = Z[:n_train], C[:n_train], A[:n_train], b[:n_train]
    Z_cal, C_cal, A_cal, b_cal = (
        Z[n_train : n_train + n_cal_max],
        C[n_train : n_train + n_cal_max],
        A[n_train : n_train + n_cal_max],
        b[n_train : n_train + n_cal_max],
    )
    Z_te, C_te, A_te, b_te = Z[n_train + n_cal_max :], C[n_train + n_cal_max :], A[n_train + n_cal_max :], b[n_train + n_cal_max :]

    z_mean = Z_tr.mean(axis=0, keepdims=True)
    z_std = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr_s, Z_cal_s, Z_te_s = (Z_tr - z_mean) / z_std, (Z_cal - z_mean) / z_std, (Z_te - z_mean) / z_std
    X_opt_te = np.array([solve_mdkp_milp(C_te[i], A_te[i], b_te[i]) for i in range(n_test)])

    c_mse_m = train_mse_model(Z_tr_s, C_tr, epochs=220, seed=seed)
    c_spo_m = train_spo_plus_objective(Z_tr_s, C_tr, A_tr, b_tr, epochs=18, seed=seed)
    A_mse_m = train_mse_model(Z_tr_s, A_tr.reshape(n_train, m * d), epochs=220, seed=seed + 1)
    b_mse_m = train_mse_model(Z_tr_s, b_tr, epochs=220, seed=seed + 2)
    sigA_m = train_heteroscedastic_scale(Z_tr_s, A_tr.reshape(n_train, m * d), A_mse_m, seed=seed + 3)
    sigb_m = train_heteroscedastic_scale(Z_tr_s, b_tr, b_mse_m, seed=seed + 4)

    with torch.no_grad():
        C_hat_te_mse = c_mse_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        C_hat_cal_spo = c_spo_m(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        C_hat_te_spo = c_spo_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        A_hat_cal = np.maximum(A_mse_m(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().reshape(n_cal_max, m, d), 1e-4)
        b_hat_cal = b_mse_m(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        A_hat_te = np.maximum(A_mse_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
        b_hat_te = b_mse_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)

    sigA_cal = predict_scale(sigA_m, Z_cal_s).reshape(n_cal_max, m, d)
    sigb_cal = predict_scale(sigb_m, Z_cal_s)
    sigA_te = predict_scale(sigA_m, Z_te_s).reshape(n_test, m, d)
    sigb_te = predict_scale(sigb_m, Z_te_s)

    tau_grid = np.concatenate([np.linspace(-0.4, 3.2, 37), np.array([100.0])])
    tau_max = float(tau_grid[-1])

    # Compute full calibration vector ONCE across all 400 cal points (100% audited for NMR & slack)
    cal_full = calibrate_decision_induced(
        C_hat_cal_spo, A_hat_cal, b_hat_cal, sigA_cal, sigb_cal,
        A_cal, b_cal, tau_grid, solve_mdkp_milp, alpha=0.10, nmr_audit_count=n_cal_max
    )
    tau_stars_all = cal_full["tau_stars"]

    # Alpha sweep at n_cal = 200
    alpha_out = {}
    for alpha in [0.05, 0.10, 0.20]:
        sub_ts = tau_stars_all[:200]
        rank = int(np.ceil((200 + 1) * (1.0 - alpha)))
        tau_hat = float(np.sort(sub_ts)[rank - 1]) if rank <= 200 else tau_max
        X_di = np.array([
            tightened_decision(C_hat_te_spo[i], A_hat_te[i], b_hat_te[i], sigA_te[i], sigb_te[i], tau_hat, solve_mdkp_milp, tau_max)
            for i in range(n_test)
        ])
        res_di = evaluate_decisions(X_di, C_te, A_te, b_te, X_opt_te)
        res_di["tau_hat"] = tau_hat

        pcal = calibrate_parameter_conformal(A_hat_cal[:200], b_hat_cal[:200], sigA_cal[:200], sigb_cal[:200], A_cal[:200], b_cal[:200], alpha=alpha, mode="bonferroni")
        X_pj = np.array([
            solve_mdkp_milp(C_hat_te_spo[i], np.maximum(A_hat_te[i] + pcal["q_A"] * sigA_te[i], 1e-4), b_hat_te[i] - pcal["q_b"] * sigb_te[i])
            for i in range(n_test)
        ])
        res_pj = evaluate_decisions(X_pj, C_te, A_te, b_te, X_opt_te)

        A_qm = train_pinball_model(Z_tr_s, A_tr.reshape(n_train, m * d), quantile=1.0 - alpha, seed=seed + 10)
        b_qm = train_pinball_model(Z_tr_s, b_tr, quantile=alpha, seed=seed + 11)
        with torch.no_grad():
            A_qte = np.maximum(A_qm(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
            b_qte = b_qm(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        X_q = np.array([solve_mdkp_milp(C_hat_te_mse[i], A_qte[i], b_qte[i]) for i in range(n_test)])
        res_q = evaluate_decisions(X_q, C_te, A_te, b_te, X_opt_te)

        alpha_out[str(alpha)] = {
            "DI-CF-DFL (Ours)": res_di,
            "Param-Conf RO (Joint)": res_pj,
            "QSLO (q=1-a)": res_q,
        }

    # n_cal sweep at alpha = 0.10 using exact prefixes of tau_stars_all
    ncal_out = {}
    for nc in [40, 100, 200, 400]:
        sub_ts = tau_stars_all[:nc]
        rank = int(np.ceil((nc + 1) * (1.0 - 0.10)))
        tau_hat = float(np.sort(sub_ts)[rank - 1]) if rank <= nc else tau_max
        X_di = np.array([
            tightened_decision(C_hat_te_spo[i], A_hat_te[i], b_hat_te[i], sigA_te[i], sigb_te[i], tau_hat, solve_mdkp_milp, tau_max)
            for i in range(n_test)
        ])
        res_di = evaluate_decisions(X_di, C_te, A_te, b_te, X_opt_te)
        res_di["tau_hat"] = tau_hat
        res_di["nmr"] = cal_full["nmr"]
        res_di["cal_env_slack"] = cal_full["cal_env_slack"]
        ncal_out[str(nc)] = {"DI-CF-DFL (Ours)": res_di}

    return alpha_out, ncal_out


def _worker_jmdkp(kwargs):
    return run_single_seed_jmdkp(**kwargs)


def _worker_exp1c(seed):
    return run_exp1c_single_seed(seed=seed)


def run_parallel_seeds(pool, kwargs_list):
    return list(pool.map(_worker_jmdkp, kwargs_list))


def main():
    os.makedirs("experiments/results", exist_ok=True)
    seeds = list(range(8))  # 8 deterministic seeds (min two-sided Wilcoxon p = 0.0078 < 0.01)

    with ProcessPoolExecutor(max_workers=6) as pool:
        print("=== Running Exp 1A: Multi-Constraint Scaling (m in {1, 3, 5, 10}, alpha=0.10, 8 seeds) ===", flush=True)
        exp1a = {}
        for m in [1, 3, 5, 10]:
            t0 = time.perf_counter()
            runs = run_parallel_seeds(pool, [{"m": m, "seed": s, "alpha": 0.10} for s in seeds])
            exp1a[str(m)] = aggregate_seeds(runs)
            elapsed = time.perf_counter() - t0
            ours = exp1a[str(m)]["DI-CF-DFL (Ours)"]
            pjoint = exp1a[str(m)]["Param-Conf RO (Joint)"]
            qslo = exp1a[str(m)]["QSLO (q=1-a)"]
            fadfl = exp1a[str(m)]["FA-DFL (lam=0.9)"]
            print(
                f"  m={m:2d} ({elapsed:.1f}s) | "
                f"Ours JFR={ours['jfr']['mean']:.3f} FNV={ours['fnv']['mean']:.3f} tau={ours['tau_hat']['mean']:.2f} NMR={ours['nmr']['mean']:.3f} | "
                f"ParamJoint JFR={pjoint['jfr']['mean']:.3f} FNV={pjoint['fnv']['mean']:.3f} | "
                f"QSLO JFR={qslo['jfr']['mean']:.3f} FNV={qslo['fnv']['mean']:.3f} | "
                f"FA-DFL(.9) JFR={fadfl['jfr']['mean']:.3f} FNV={fadfl['fnv']['mean']:.3f}",
                flush=True,
            )

        print("\n=== Running Exp 1B: Joint vs. Constraint-Only & Misspecification Ablation (m=5, 8 seeds) ===", flush=True)
        exp1b = {}
        for label, joint_flag, deg in [
            ("ConstraintOnly_deg3", False, 3),
            ("Joint_deg1_Linear", True, 1),
        ]:
            t0 = time.perf_counter()
            runs = run_parallel_seeds(
                pool,
                [{"m": 5, "seed": s, "alpha": 0.10, "deg": deg, "joint_obj_uncertain": joint_flag} for s in seeds],
            )
            exp1b[label] = aggregate_seeds(runs)
            ours = exp1b[label]["DI-CF-DFL (Ours)"]
            abl = exp1b[label]["DI-CF-TwoStage (Abl.)"]
            qslo = exp1b[label]["QSLO (q=1-a)"]
            print(
                f"  {label:20s} ({time.perf_counter()-t0:.1f}s) | Ours FNV={ours['fnv']['mean']:.3f} (JFR={ours['jfr']['mean']:.3f}) | "
                f"DI-CF-TS FNV={abl['fnv']['mean']:.3f} (JFR={abl['jfr']['mean']:.3f}) | "
                f"QSLO FNV={qslo['fnv']['mean']:.3f} (JFR={qslo['jfr']['mean']:.3f})",
                flush=True,
            )
        # Reuse exact identical Exp 1A (m=5, deg=3, joint=True)
        exp1b["Joint_deg3_Nonlin"] = exp1a["5"]
        ours = exp1b["Joint_deg3_Nonlin"]["DI-CF-DFL (Ours)"]
        abl = exp1b["Joint_deg3_Nonlin"]["DI-CF-TwoStage (Abl.)"]
        qslo = exp1b["Joint_deg3_Nonlin"]["QSLO (q=1-a)"]
        print(
            f"  {'Joint_deg3_Nonlin':20s} (reused) | Ours FNV={ours['fnv']['mean']:.3f} (JFR={ours['jfr']['mean']:.3f}) | "
            f"DI-CF-TS FNV={abl['fnv']['mean']:.3f} (JFR={abl['jfr']['mean']:.3f}) | "
            f"QSLO FNV={qslo['fnv']['mean']:.3f} (JFR={qslo['jfr']['mean']:.3f})",
            flush=True,
        )

        print("\n=== Running Exp 1C: Target Risk alpha Sweep & Calibration Size n_cal Sweep (m=5, 8 seeds) ===", flush=True)
        t0 = time.perf_counter()
        c_runs = list(pool.map(_worker_exp1c, seeds))
        exp1c_alpha = {}
        for alpha in [0.05, 0.10, 0.20]:
            exp1c_alpha[str(alpha)] = aggregate_seeds([r[0][str(alpha)] for r in c_runs])
            ours = exp1c_alpha[str(alpha)]["DI-CF-DFL (Ours)"]
            pjoint = exp1c_alpha[str(alpha)]["Param-Conf RO (Joint)"]
            print(
                f"  alpha={alpha:.2f} | Ours JFR={ours['jfr']['mean']:.3f} FNV={ours['fnv']['mean']:.3f} | "
                f"ParamJoint JFR={pjoint['jfr']['mean']:.3f} FNV={pjoint['fnv']['mean']:.3f}",
                flush=True,
            )
        exp1c_ncal = {}
        for nc in [40, 100, 200, 400]:
            exp1c_ncal[str(nc)] = aggregate_seeds([r[1][str(nc)] for r in c_runs])
            ours = exp1c_ncal[str(nc)]["DI-CF-DFL (Ours)"]
            print(
                f"  n_cal={nc:3d} | Ours JFR={ours['jfr']['mean']:.3f}+/-{ours['jfr']['std']:.3f} "
                f"FNV={ours['fnv']['mean']:.3f} NMR={ours['nmr']['mean']:.3f} slack={ours['cal_env_slack']['mean']:.4f}",
                flush=True,
            )
        print(f"  Exp 1C finished in {time.perf_counter()-t0:.1f}s", flush=True)

    # Paired Wilcoxon statistical significance tests on Exp 1A (m=5 and m=10)
    stats_out = {}
    for m_str in ["1", "3", "5", "10"]:
        stats_out[m_str] = {}
        ours_fnv = np.array(exp1a[m_str]["DI-CF-DFL (Ours)"]["fnv"]["values"])
        ours_rec = np.array(exp1a[m_str]["DI-CF-DFL (Ours)"]["recourse_regret"]["values"])
        for comp in [
            "Two-Stage (MSE)",
            "SPO+ (Mean Constr.)",
            "QSLO (q=1-a)",
            "QSLO (Bonf. q)",
            "FA-DFL (lam=0.7)",
            "FA-DFL (lam=0.9)",
            "Post-hoc Penalty (Hu)",
            "Param-Conf RO (Marg.)",
            "Param-Conf RO (Joint)",
            "DI-CF-TwoStage (Abl.)",
        ]:
            comp_fnv = np.array(exp1a[m_str][comp]["fnv"]["values"])
            comp_rec = np.array(exp1a[m_str][comp]["recourse_regret"]["values"])
            diff_fnv = ours_fnv - comp_fnv
            diff_rec = comp_rec - ours_rec
            p_fnv = float(wilcoxon(diff_fnv).pvalue) if np.any(np.abs(diff_fnv) > 1e-12) else 1.0
            p_rec = float(wilcoxon(diff_rec).pvalue) if np.any(np.abs(diff_rec) > 1e-12) else 1.0
            stats_out[m_str][comp] = {
                "fnv_diff_mean": float(np.mean(diff_fnv)),
                "fnv_wilcoxon_p": p_fnv,
                "recourse_regret_reduction_mean": float(np.mean(diff_rec)),
                "recourse_wilcoxon_p": p_rec,
            }

    payload = {
        "exp1a_scaling": exp1a,
        "exp1b_ablation": exp1b,
        "exp1c_alpha": exp1c_alpha,
        "exp1c_ncal": exp1c_ncal,
        "wilcoxon_tests": stats_out,
    }
    out_path = "experiments/results/exp1_jmdkp_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete Exp 1 results to {out_path}")


if __name__ == "__main__":
    main()
