"""
Benchmark 2 (India-Grid-Shift):
Real 2022-2025 Open-Meteo ERA5 Meteorological Dataset (4 Indian Grid Zones:
Delhi, Jaipur, Bengaluru, Chennai) driving a Contextual Multi-Zone Renewable
Microgrid Dispatch MILP (d=16 binary contracts, m=5 coupled uncertain constraints)
under authentic seasonal heatwave & Southwest Monsoon temporal distribution shift.

Explicit Integrity Separation:
  - Raw daily solar radiation, wind speed, temperature, cloud cover, humidity,
    and precipitation are 100% real ERA5 reanalysis observations (CC-BY 4.0).
  - The dispatch commitment MILP (contract sizes, cooling-load elasticity, and
    displaced thermal margin curves) is a transparently documented physics-calibrated
    economic formulation driven by those real meteorological trajectories.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch

from experiments.solvers import solve_mdkp_milp
from experiments.models import (
    train_mse_model,
    train_pinball_model,
    train_heteroscedastic_scale,
    predict_scale,
    train_spo_plus_objective,
    train_feasibility_aware_dfl_constraints,
)
from experiments.conformal import (
    calibrate_decision_induced,
    calibrate_parameter_conformal,
    compute_decision_induced_score,
    tightened_decision,
    run_online_di_aci,
)
from experiments.exp1_jmdkp import evaluate_decisions

ZONES = ["delhi", "jaipur", "bengaluru", "chennai"]


def build_india_grid_dataset(csv_path: str = "data/india_era5_daily_2022_2025.csv"):
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()

    # Extrapolate 10m ERA5 wind to 100m hub height (Hellmann alpha=0.22 -> factor ~1.66)
    for z in ZONES:
        v100 = df[f"{z}_wind_ms_mean"].clip(lower=0.0) * (10.0 ** 0.22)
        wcf = np.where(v100 < 3.0, 0.0, np.where(v100 < 11.0, ((v100 - 3.0) / 8.0) ** 3, 1.0))
        df[f"{z}_wind100_cf"] = wcf

    # Strictly LAGGED features (t-1 and t-2) + calendar harmonics (zero future leakage)
    feat_cols = []
    for lag in [1, 2]:
        for z in ZONES:
            for col in ["pv_cf_peak", "wind100_cf", "temp_max", "cloud_mean", "precip_sum"]:
                cname = f"{z}_{col}_lag{lag}"
                df[cname] = df[f"{z}_{col}"].shift(lag)
                feat_cols.append(cname)

    doy = df.index.dayofyear.values
    df["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
    feat_cols += ["sin_doy", "cos_doy"]

    df = df.dropna().copy()
    dates = df.index
    n = len(df)
    Z = df[feat_cols].values.astype(np.float64)

    d = 12
    m = 5
    base_mw = np.array([15.0, 21.0, 28.0], dtype=np.float64)
    cooling_sens = np.array([0.08, 0.16, 0.28], dtype=np.float64)
    margin_mult = np.array([1.00, 1.24, 1.52], dtype=np.float64)

    C = np.zeros((n, d), dtype=np.float64)
    A = np.zeros((n, m, d), dtype=np.float64)
    b = np.zeros((n, m), dtype=np.float64)

    pv_mw = {"delhi": 95.0, "jaipur": 105.0, "bengaluru": 90.0, "chennai": 95.0}
    wind_mw = {"delhi": 25.0, "jaipur": 30.0, "bengaluru": 40.0, "chennai": 40.0}

    for zi, z in enumerate(ZONES):
        pv = df[f"{z}_pv_cf_peak"].values
        wind = df[f"{z}_wind100_cf"].values
        tmax = df[f"{z}_temp_max"].values
        rh = df[f"{z}_rh_mean"].values
        cloud = df[f"{z}_cloud_mean"].values / 100.0

        cdd = np.maximum(0.0, tmax - 26.0)
        ren_gen = pv_mw[z] * pv + wind_mw[z] * wind + 18.0
        headroom = np.maximum(8.0, ren_gen - 0.65 * cdd - 0.06 * np.maximum(rh - 60.0, 0.0))
        b[:, zi] = headroom

        for ci in range(3):
            idx = zi * 3 + ci
            draw = base_mw[ci] * (1.0 + cooling_sens[ci] * (cdd / 15.0) + 0.08 * cloud)
            A[:, zi, idx] = draw
            A[:, 4, idx] = 0.65 * draw

            scarcity = np.maximum(0.0, 0.65 - pv)
            spot_price = 2.5 + 0.14 * (cdd ** 1.3) + 2.8 * (scarcity ** 1.5) + 0.02 * rh
            C[:, idx] = margin_mult[ci] * (base_mw[ci] / 20.0) * spot_price

    b[:, 4] = np.maximum(25.0, 0.56 * np.sum(b[:, :4], axis=1))
    return dates, Z, C, A, b


def _run_seed_india(args):
    seed, alpha, data_bundle = args
    torch.set_num_threads(1)
    Z_tr_s, C_tr, A_tr, b_tr, Z_cal_s, C_cal, A_cal, b_cal, Z_te_s, C_te, A_te, b_te, X_opt_te, monsoon_mask = data_bundle
    n_tr, m, d = A_tr.shape
    n_cal, n_te = len(Z_cal_s), len(Z_te_s)
    opt_vals_te = np.sum(C_te * X_opt_te, axis=1)

    tau_grid = np.concatenate([np.linspace(-0.4, 3.6, 41), np.array([100.0])])
    tau_max = float(tau_grid[-1])

    t0 = time.perf_counter()
    c_mse_m = train_mse_model(Z_tr_s, C_tr, model_type="linear", epochs=220, seed=seed)
    c_spo_m = train_spo_plus_objective(Z_tr_s, C_tr, A_tr, b_tr, model_type="linear", epochs=18, seed=seed)

    A_mse_m = train_mse_model(Z_tr_s, A_tr.reshape(n_tr, m * d), model_type="linear", epochs=220, seed=seed + 1)
    b_mse_m = train_mse_model(Z_tr_s, b_tr, model_type="linear", epochs=220, seed=seed + 2)
    sigA_m = train_heteroscedastic_scale(Z_tr_s, A_tr.reshape(n_tr, m * d), A_mse_m, model_type="linear", seed=seed + 3)
    sigb_m = train_heteroscedastic_scale(Z_tr_s, b_tr, b_mse_m, model_type="linear", seed=seed + 4)

    with torch.no_grad():
        C_hat_te_mse = c_mse_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
        C_hat_cal_spo = c_spo_m(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        C_hat_te_spo = c_spo_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)

        A_hat_cal = np.maximum(A_mse_m(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().reshape(n_cal, m, d), 1e-4)
        b_hat_cal = b_mse_m(torch.tensor(Z_cal_s, dtype=torch.float32)).numpy().astype(np.float64)
        A_hat_te = np.maximum(A_mse_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_te, m, d), 1e-4)
        b_hat_te = b_mse_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)

    sigA_cal = predict_scale(sigA_m, Z_cal_s).reshape(n_cal, m, d)
    sigb_cal = predict_scale(sigb_m, Z_cal_s)
    sigA_te = predict_scale(sigA_m, Z_te_s).reshape(n_te, m, d)
    sigb_te = predict_scale(sigb_m, Z_te_s)

    res = {}
    trajs = {}

    def _eval_and_record(name, X_pred):
        full_m = evaluate_decisions(X_pred, C_te, A_te, b_te, X_opt_te)
        mon_m = evaluate_decisions(X_pred[monsoon_mask], C_te[monsoon_mask], A_te[monsoon_mask], b_te[monsoon_mask], X_opt_te[monsoon_mask])
        full_m["monsoon_jfr"] = mon_m["jfr"]
        full_m["monsoon_fnv"] = mon_m["fnv"]
        res[name] = full_m
        if seed == 0:
            feas_vec = np.array([1 if np.all(A_te[i] @ X_pred[i] <= b_te[i] + 1e-6) else 0 for i in range(n_te)])
            trajs[name] = {"feas": feas_vec.tolist()}

    # 1. Two-Stage (MSE)
    X_ts = np.array([solve_mdkp_milp(C_hat_te_mse[i], A_hat_te[i], b_hat_te[i]) for i in range(n_te)])
    _eval_and_record("Two-Stage (MSE)", X_ts)

    # 2. SPO+ (Mean Constr.)
    X_spo = np.array([solve_mdkp_milp(C_hat_te_spo[i], A_hat_te[i], b_hat_te[i]) for i in range(n_te)])
    _eval_and_record("SPO+ (Mean Constr.)", X_spo)

    # 3. Static QSLO (q = 1 - alpha)
    A_q_m = train_pinball_model(Z_tr_s, A_tr.reshape(n_tr, m * d), quantile=1.0 - alpha, seed=seed + 10)
    b_q_m = train_pinball_model(Z_tr_s, b_tr, quantile=alpha, seed=seed + 11)
    with torch.no_grad():
        A_q_te = np.maximum(A_q_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_te, m, d), 1e-4)
        b_q_te = b_q_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
    X_q = np.array([solve_mdkp_milp(C_hat_te_mse[i], A_q_te[i], b_q_te[i]) for i in range(n_te)])
    _eval_and_record("QSLO (Static q=0.90)", X_q)

    # 4. Static FA-DFL (Mandi et al. 2025 style, lam=0.85)
    A_fa_m, b_fa_m = train_feasibility_aware_dfl_constraints(
        Z_tr_s, C_tr, A_tr, b_tr, c_spo_m, lam=0.85, epochs=16, seed=seed + 20
    )
    with torch.no_grad():
        A_fa_te = np.maximum(A_fa_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().reshape(n_te, m, d), 1e-4)
        b_fa_te = b_fa_m(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
    X_fa = np.array([solve_mdkp_milp(C_hat_te_spo[i], A_fa_te[i], b_fa_te[i]) for i in range(n_te)])
    _eval_and_record("FA-DFL (Static, lam=0.85)", X_fa)

    # 5. Static Param-Conf RO (Joint Bonferroni)
    pcal = calibrate_parameter_conformal(A_hat_cal, b_hat_cal, sigA_cal, sigb_cal, A_cal, b_cal, alpha=alpha, mode="bonferroni")
    X_pj = np.array([
        solve_mdkp_milp(C_hat_te_spo[i], np.maximum(A_hat_te[i] + pcal["q_A"] * sigA_te[i], 1e-4), b_hat_te[i] - pcal["q_b"] * sigb_te[i])
        for i in range(n_te)
    ])
    _eval_and_record("Param-Conf RO (Joint)", X_pj)

    # 6. Static DI-CF-DFL (calibrated on dry Jan-Apr 2024)
    cal_di = calibrate_decision_induced(
        C_hat_cal_spo, A_hat_cal, b_hat_cal, sigA_cal, sigb_cal,
        A_cal, b_cal, tau_grid, solve_mdkp_milp, alpha=alpha, nmr_audit_count=40
    )
    X_static_di = np.array([
        tightened_decision(C_hat_te_spo[i], A_hat_te[i], b_hat_te[i], sigA_te[i], sigb_te[i], cal_di["tau_hat"], solve_mdkp_milp, tau_max)
        for i in range(n_te)
    ])
    _eval_and_record("Static DI-CF-DFL", X_static_di)
    res["Static DI-CF-DFL"]["init_tau_hat"] = cal_di["tau_hat"]
    res["Static DI-CF-DFL"]["nmr"] = cal_di["nmr"]

    # Precompute stream tau_star_t ONCE per seed (independent of gamma -> 3x exact speedup!)
    tau_stars_te = np.zeros(n_te, dtype=np.float64)
    for t in range(n_te):
        ts_t, _, _, _ = compute_decision_induced_score(
            C_hat_te_spo[t], A_hat_te[t], b_hat_te[t], sigA_te[t], sigb_te[t],
            A_te[t], b_te[t], tau_grid, solve_mdkp_milp, check_full_nmr=False
        )
        tau_stars_te[t] = ts_t

    # 7. Online DI-ACF-DFL (Theorem 2) across gamma in {0.02, 0.05, 0.10}
    for gam in [0.02, 0.05, 0.10]:
        aci = run_online_di_aci(
            C_hat_te_spo, A_hat_te, b_hat_te, sigA_te, sigb_te,
            C_te, A_te, b_te,
            cal_di["tau_stars"], tau_grid, solve_mdkp_milp,
            alpha=alpha, gamma=gam, window=90,
            precomputed_tau_stars_stream=tau_stars_te,
            precomputed_opt_vals=opt_vals_te,
        )
        name = f"Online DI-ACF-DFL (g={gam:.2f})"
        _eval_and_record(name, aci["X_pred"])
        thm2_bound = alpha + (alpha + gam * (1.0 - alpha)) / (gam * n_te)
        res[name]["cum_viol_actual"] = float(np.mean(aci["viols_actual"]))
        res[name]["cum_viol_env"] = float(np.mean(aci["viols_env"]))
        res[name]["thm2_upper_bound"] = float(thm2_bound)
        res[name]["safe_fallback_rate"] = float(np.mean(aci["safe_fallbacks"]))
        if seed == 0:
            trajs[name]["taus"] = aci["taus_used"].tolist()
            trajs[name]["alphas"] = aci["alphas_track"].tolist()
            trajs[name]["viols_env"] = aci["viols_env"].tolist()

    print(
        f"  India-Grid-Shift seed {seed} done in {time.perf_counter()-t0:.1f}s | "
        f"Static JFR={res['Static DI-CF-DFL']['jfr']:.3f} (Mon={res['Static DI-CF-DFL']['monsoon_jfr']:.3f}) | "
        f"Online(0.05) JFR={res['Online DI-ACF-DFL (g=0.05)']['jfr']:.3f} (Mon={res['Online DI-ACF-DFL (g=0.05)']['monsoon_jfr']:.3f})",
        flush=True,
    )
    return seed, res, trajs


def run_india_grid_experiment(seeds=(0, 1, 2, 3, 4), alpha: float = 0.10):
    dates, Z, C, A, b = build_india_grid_dataset()

    tr_mask = dates <= pd.Timestamp("2023-12-31")
    cal_mask = (dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2024-04-30"))
    te_mask = dates >= pd.Timestamp("2024-05-01")

    Z_tr, C_tr, A_tr, b_tr = Z[tr_mask], C[tr_mask], A[tr_mask], b[tr_mask]
    Z_cal, C_cal, A_cal, b_cal = Z[cal_mask], C[cal_mask], A[cal_mask], b[cal_mask]
    Z_te, C_te, A_te, b_te = Z[te_mask], C[te_mask], A[te_mask], b[te_mask]
    te_dates = dates[te_mask]
    monsoon_mask = np.array(te_dates.month.isin([6, 7, 8, 9]), dtype=bool)

    print(
        f"India-Grid-Shift Split | Train: {len(Z_tr)}d | Cal (Dry Jan-Apr 24): {len(Z_cal)}d | "
        f"Test Stream (May 24-Dec 25): {len(Z_te)}d (Monsoon days: {int(monsoon_mask.sum())})",
        flush=True,
    )

    z_mean = Z_tr.mean(axis=0, keepdims=True)
    z_std = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr_s, Z_cal_s, Z_te_s = (Z_tr - z_mean) / z_std, (Z_cal - z_mean) / z_std, (Z_te - z_mean) / z_std

    X_opt_te = np.array([solve_mdkp_milp(C_te[i], A_te[i], b_te[i]) for i in range(len(Z_te))])
    bundle = (Z_tr_s, C_tr, A_tr, b_tr, Z_cal_s, C_cal, A_cal, b_cal, Z_te_s, C_te, A_te, b_te, X_opt_te, monsoon_mask)

    with ProcessPoolExecutor(max_workers=5) as pool:
        outputs = list(pool.map(_run_seed_india, [(s, alpha, bundle) for s in seeds]))

    seed_summaries = [o[1] for o in outputs]
    trajectories_seed0 = next(o[2] for o in outputs if o[0] == 0)

    methods = list(seed_summaries[0].keys())
    agg = {}
    for meth in methods:
        agg[meth] = {}
        for met in seed_summaries[0][meth].keys():
            vals = np.array([r[meth][met] for r in seed_summaries], dtype=np.float64)
            agg[meth][met] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": [float(v) for v in vals],
            }

    print("\n=== India-Grid-Shift Summary (May 2024 - Dec 2025, 610 Real Days, 5 Seeds, alpha=0.10) ===", flush=True)
    for meth, sm in agg.items():
        extra = ""
        if "thm2_upper_bound" in sm:
            extra = f" | Thm2_Bound<={sm['thm2_upper_bound']['mean']:.3f} (EnvViol={sm['cum_viol_env']['mean']:.3f})"
        print(
            f"  {meth:28s} | Full JFR={sm['jfr']['mean']:.3f} | Monsoon JFR={sm['monsoon_jfr']['mean']:.3f} | "
            f"FNV={sm['fnv']['mean']:.3f} | RecourseReg={sm['recourse_regret']['mean']:.3f}{extra}",
            flush=True,
        )

    payload = {
        "dates_test": [str(d.date()) for d in te_dates],
        "monsoon_mask": [bool(x) for x in monsoon_mask],
        "n_train": int(len(Z_tr)),
        "n_cal": int(len(Z_cal)),
        "n_test": int(len(Z_te)),
        "alpha": alpha,
        "summary": agg,
        "trajectories_seed0": trajectories_seed0,
    }
    os.makedirs("experiments/results", exist_ok=True)
    out_path = "experiments/results/exp2_india_grid_shift_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 2 results to {out_path}", flush=True)


if __name__ == "__main__":
    run_india_grid_experiment()
