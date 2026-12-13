"""
Benchmark 3 (Solver-Ablation):
Evaluates exact MILP (HiGHS) vs. Fast LP Relaxation + Greedy Rounding vs.
Quantum-Inspired Ballistic Simulated Bifurcation (bSB; Goto et al., Sci. Adv. 2021)
both pure QUBO and bSB + Feasibility Repair inside DI-CF-DFL on J-MDKP.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from experiments.solvers import solve_mdkp_milp, solve_mdkp_highs, solve_mdkp_lp_round, solve_mdkp_bsb
from experiments.models import (
    train_mse_model,
    train_heteroscedastic_scale,
    predict_scale,
    train_spo_plus_objective,
)
from experiments.conformal import calibrate_decision_induced, tightened_decision
from experiments.exp1_jmdkp import generate_jmdkp_data, evaluate_decisions


def run_solver_ablation_seed(m: int, d: int, seed: int, alpha: float = 0.10):
    torch.set_num_threads(1)
    n_train, n_cal, n_test = 200, 80, 150
    Z, C, A, b = generate_jmdkp_data(
        n_train + n_cal + n_test, m=m, d=d, deg=3, joint_obj_uncertain=True, seed=seed
    )
    Z_tr, C_tr, A_tr, b_tr = Z[:n_train], C[:n_train], A[:n_train], b[:n_train]
    Z_cal, C_cal, A_cal, b_cal = (
        Z[n_train : n_train + n_cal],
        C[n_train : n_train + n_cal],
        A[n_train : n_train + n_cal],
        b[n_train : n_train + n_cal],
    )
    Z_te, C_te, A_te, b_te = Z[n_train + n_cal :], C[n_train + n_cal :], A[n_train + n_cal :], b[n_train + n_cal :]

    z_mean = Z_tr.mean(axis=0, keepdims=True)
    z_std = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr_s = (Z_tr - z_mean) / z_std
    Z_cal_s = (Z_cal - z_mean) / z_std
    Z_te_s = (Z_te - z_mean) / z_std

    # Exact MILP ground-truth oracle
    X_opt_te = np.array([solve_mdkp_milp(C_te[i], A_te[i], b_te[i]) for i in range(n_test)])

    # Train shared SPO+ objective predictor & heteroscedastic constraint predictors
    c_spo_model = train_spo_plus_objective(Z_tr_s, C_tr, A_tr, b_tr, epochs=30, seed=seed)
    A_mse_model = train_mse_model(Z_tr_s, A_tr.reshape(n_train, m * d), epochs=220, seed=seed + 1)
    b_mse_model = train_mse_model(Z_tr_s, b_tr, epochs=220, seed=seed + 2)
    sigA_model = train_heteroscedastic_scale(Z_tr_s, A_tr.reshape(n_train, m * d), A_mse_model, seed=seed + 3)
    sigb_model = train_heteroscedastic_scale(Z_tr_s, b_tr, b_mse_model, seed=seed + 4)

    with torch.no_grad():
        C_hat_cal = c_spo_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        C_hat_te = c_spo_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        A_hat_cal = np.maximum(A_mse_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().reshape(n_cal, m, d), 1e-4)
        b_hat_cal = b_mse_model(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        A_hat_te = np.maximum(A_mse_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_test, m, d), 1e-4)
        b_hat_te = b_mse_model(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)

    sigA_cal = predict_scale(sigA_model, Z_cal_s).reshape(n_cal, m, d)
    sigb_cal = predict_scale(sigb_model, Z_cal_s)
    sigA_te = predict_scale(sigA_model, Z_te_s).reshape(n_test, m, d)
    sigb_te = predict_scale(sigb_model, Z_te_s)

    tau_grid = np.concatenate([np.linspace(-0.4, 2.8, 21), np.array([100.0])])
    tau_max = float(tau_grid[-1])

    solvers_map = {
        "Exact MILP (HiGHS)": solve_mdkp_highs,
        "LP-Relax + Rounding": solve_mdkp_lp_round,
        "bSB Pure QUBO (Goto 2021)": lambda c, A_, b_: solve_mdkp_bsb(
            c, A_, b_, penalty_mult=2.5, n_steps=100, n_restarts=3, repair=False, seed=seed
        ),
        "bSB + Feasibility Repair": lambda c, A_, b_: solve_mdkp_bsb(
            c, A_, b_, penalty_mult=2.5, n_steps=100, n_restarts=3, repair=True, seed=seed
        ),
    }

    out = {}
    for sname, sfn in solvers_map.items():
        t0 = time.perf_counter()
        cal_out = calibrate_decision_induced(
            C_hat_cal, A_hat_cal, b_hat_cal, sigA_cal, sigb_cal,
            A_cal, b_cal, tau_grid, sfn, alpha=alpha, nmr_audit_count=25
        )
        t_cal = time.perf_counter() - t0
        tau_hat = cal_out["tau_hat"]

        t1 = time.perf_counter()
        X_te = np.array([
            tightened_decision(C_hat_te[i], A_hat_te[i], b_hat_te[i], sigA_te[i], sigb_te[i], tau_hat, sfn, tau_max)
            for i in range(n_test)
        ])
        t_inf = time.perf_counter() - t1

        metrics = evaluate_decisions(X_te, C_te, A_te, b_te, X_opt_te)
        metrics["tau_hat"] = tau_hat
        metrics["nmr"] = cal_out["nmr"]
        metrics["cal_time_s"] = t_cal
        metrics["inf_ms_per_inst"] = 1000.0 * t_inf / n_test
        out[sname] = metrics

    return out


def _worker_solver(args):
    return run_solver_ablation_seed(*args)


def main():
    os.makedirs("experiments/results", exist_ok=True)
    seeds = list(range(5))
    configs = [(1, 14), (3, 14), (5, 14), (5, 24)]
    all_res = {}

    print("=== Running Exp 3: Solver Approximation & Quantum-Inspired bSB Ablation (5 seeds) ===", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for m, d in configs:
            key = f"m{m}_d{d}"
            runs = list(pool.map(_worker_solver, [(m, d, s, 0.10) for s in seeds]))
            summary = {}
            for sname in runs[0].keys():
                summary[sname] = {}
                for met in runs[0][sname].keys():
                    vals = np.array([r[sname][met] for r in runs], dtype=np.float64)
                    summary[sname][met] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "values": [float(v) for v in vals],
                    }
            all_res[key] = summary
            print(f"\n  Config {key}:", flush=True)
            for sname, sm in summary.items():
                print(
                    f"    {sname:26s} | JFR={sm['jfr']['mean']:.3f} | FNV={sm['fnv']['mean']:.3f} | "
                    f"NMR={sm['nmr']['mean']:.3f} | cal={sm['cal_time_s']['mean']:.2f}s | inf={sm['inf_ms_per_inst']['mean']:.2f}ms",
                    flush=True,
                )

    out_path = "experiments/results/exp3_solver_ablation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved Exp 3 results to {out_path}")


if __name__ == "__main__":
    main()
