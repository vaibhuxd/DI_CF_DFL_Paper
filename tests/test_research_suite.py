"""
Independent Verification & Reproducibility Test Suite for:
"Decision-Induced Conformal Feasibility Calibration for Joint Objective-and-Constraint
Decision-Focused Learning" (DI-CF-DFL & Online DI-ACF-DFL)

Run inside an isolated test environment via:
    uv run --python C:\\Python314\\python.exe --with pytest --with pymupdf pytest tests/test_research_suite.py -v
"""
import hashlib
import json
import os
import re
import subprocess
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from experiments.solvers import (
    solve_mdkp_highs,
    solve_mdkp_milp,
    solve_mdkp_exact_tau_sweep,
    solve_mdkp_lp_round,
    solve_mdkp_bsb,
)
from experiments.conformal import (
    compute_decision_induced_score,
    calibrate_decision_induced,
    run_online_di_aci,
    tightened_decision,
    is_jointly_feasible,
)
from experiments.models import (
    _fit_ridge_closed_form,
    train_mse_model,
    train_heteroscedastic_scale,
    predict_scale,
    train_spo_plus_objective,
)
from experiments.exp1_jmdkp import (
    generate_jmdkp_data,
    run_single_seed_jmdkp,
    evaluate_decisions,
)
from experiments.exp2_india_grid_shift import (
    build_india_grid_dataset,
    _run_seed_india,
)
from experiments.exp3_solver_ablation import run_solver_ablation_seed


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# =============================================================================
# 1. DATA PROVENANCE & ZERO-LEAKAGE TESTS
# =============================================================================
class TestDataIntegrity:
    def test_era5_csv_sha256_and_schema(self):
        csv_path = os.path.join(ROOT, "data", "india_era5_daily_2022_2025.csv")
        meta_path = os.path.join(ROOT, "data", "india_era5_metadata.json")
        assert os.path.exists(csv_path)
        assert os.path.exists(meta_path)

        meta = json.load(open(meta_path, encoding="utf-8"))
        actual_sha = hashlib.sha256(open(csv_path, "rb").read()).hexdigest()
        assert actual_sha == meta["sha256"], f"SHA-256 mismatch: {actual_sha} != {meta['sha256']}"

        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        assert len(df) == 1461
        assert len(df.columns) == 40
        assert str(df.index.min().date()) == "2022-01-01"
        assert str(df.index.max().date()) == "2025-12-31"
        assert df.isna().sum().sum() == 0

        # Physical sanity bounds across all 4 cities
        for city in ["delhi", "jaipur", "bengaluru", "chennai"]:
            assert (df[f"{city}_pv_cf_peak"] >= 0.0).all()
            assert (df[f"{city}_pv_cf_peak"] <= 1.05).all()
            assert (df[f"{city}_wind_cf_mean"] >= 0.0).all()
            assert (df[f"{city}_wind_cf_mean"] <= 1.05).all()

    def test_no_future_leakage_in_india_features(self):
        csv_path = os.path.join(ROOT, "data", "india_era5_daily_2022_2025.csv")
        dates, Z, C, A, b = build_india_grid_dataset(csv_path)
        # 2 lag days dropped from 1461 -> 1459 usable days
        assert len(dates) == 1459
        assert dates.is_monotonic_increasing
        assert Z.shape == (1459, 42)  # 2 lags * 4 zones * 5 vars + 2 calendar harmonics
        assert C.shape == (1459, 12)
        assert A.shape == (1459, 5, 12)
        assert b.shape == (1459, 5)
        assert np.all(np.isfinite(Z)) and np.all(A >= 0.0) and np.all(b > 0.0)

        tr_mask = dates <= pd.Timestamp("2023-12-31")
        cal_mask = (dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2024-04-30"))
        te_mask = dates >= pd.Timestamp("2024-05-01")
        monsoon_mask = dates[te_mask].month.isin([6, 7, 8, 9])

        assert int(tr_mask.sum()) == 728
        assert int(cal_mask.sum()) == 121
        assert int(te_mask.sum()) == 610
        assert int(monsoon_mask.sum()) == 244
        assert dates[tr_mask].max() < dates[cal_mask].min()
        assert dates[cal_mask].max() < dates[te_mask].min()


# =============================================================================
# 2. SOLVER EXACTNESS & APPROXIMATION ORACLE TESTS
# =============================================================================
class TestSolvers:
    @pytest.mark.parametrize("m,d", [(1, 8), (3, 10), (5, 14), (10, 14)])
    def test_vectorized_hypercube_matches_highs_exactly(self, m, d):
        rng = np.random.default_rng(100 + m * 17 + d)
        max_obj_diff = 0.0
        for _ in range(10):
            c = rng.uniform(0.5, 10.0, size=d)
            A = rng.uniform(0.5, 4.0, size=(m, d))
            b = 0.36 * np.sum(A, axis=1)
            x_vec = solve_mdkp_milp(c, A, b, force_highs=False)
            x_highs = solve_mdkp_highs(c, A, b)
            assert np.all(A @ x_vec <= b + 1e-5)
            assert np.all(A @ x_highs <= b + 1e-5)
            diff = abs(float(c @ x_vec) - float(c @ x_highs))
            max_obj_diff = max(max_obj_diff, diff)
        assert max_obj_diff < 1e-4, f"Objective mismatch vs HiGHS: {max_obj_diff}"

    def test_exact_tau_sweep_matches_pointwise_highs(self):
        rng = np.random.default_rng(2026)
        m, d = 5, 12
        tau_grid = np.concatenate([np.linspace(-0.4, 3.2, 19), np.array([100.0])])
        tau_max = float(tau_grid[-1])
        for _ in range(10):
            c_hat = rng.uniform(1.0, 12.0, size=d)
            A_hat = rng.uniform(1.0, 4.0, size=(m, d))
            b_hat = 0.38 * np.sum(A_hat, axis=1)
            sig_A = rng.uniform(0.1, 0.5, size=(m, d))
            sig_b = rng.uniform(0.2, 1.0, size=m)

            X_sweep = solve_mdkp_exact_tau_sweep(c_hat, A_hat, b_hat, sig_A, sig_b, tau_grid)
            assert X_sweep.shape == (len(tau_grid), d)
            assert np.all(X_sweep[-1] == 0.0)  # Safe fallback sentinel at tau_max

            for k, tau in enumerate(tau_grid):
                x_hi = tightened_decision(c_hat, A_hat, b_hat, sig_A, sig_b, float(tau), solve_mdkp_highs, tau_max)
                assert abs(float(c_hat @ X_sweep[k]) - float(c_hat @ x_hi)) < 1e-4

    def test_lp_round_and_bsb_repair_respect_predicted_constraints(self):
        rng = np.random.default_rng(77)
        for _ in range(15):
            m, d = 5, 16
            c = rng.uniform(1.0, 10.0, size=d)
            A = rng.uniform(0.5, 4.0, size=(m, d))
            b = 0.36 * np.sum(A, axis=1)

            x_lp = solve_mdkp_lp_round(c, A, b)
            x_bsb = solve_mdkp_bsb(c, A, b, penalty_mult=2.5, n_steps=100, n_restarts=3, repair=True, seed=0)
            for x in (x_lp, x_bsb):
                assert np.all(np.isin(x, [0.0, 1.0]))
                assert np.all(A @ x <= b + 1e-6)

        # Negative capacity must cleanly return safe fallback x = 0
        c = np.ones(10)
        A = np.ones((3, 10))
        b_neg = np.array([5.0, -0.5, 5.0])
        assert np.all(solve_mdkp_milp(c, A, b_neg) == 0.0)
        assert np.all(solve_mdkp_lp_round(c, A, b_neg) == 0.0)
        assert np.all(solve_mdkp_bsb(c, A, b_neg, repair=True) == 0.0)

    def test_highs_handles_large_d24(self):
        rng = np.random.default_rng(42)
        m, d = 5, 24
        c = rng.uniform(1.0, 10.0, size=d)
        A = rng.uniform(0.5, 3.0, size=(m, d))
        b = 0.36 * np.sum(A, axis=1)
        x_opt = solve_mdkp_highs(c, A, b)
        x_lp = solve_mdkp_lp_round(c, A, b)
        assert np.all(A @ x_opt <= b + 1e-6)
        assert float(c @ x_opt) >= float(c @ x_lp) - 1e-6


# =============================================================================
# 3. THEOREMS 1 & 2, PROPOSITION 2, AND HAND-WORKED COUNTEREXAMPLE TESTS
# =============================================================================
class TestTheoryAndAlgorithms:
    def test_ch3_hand_worked_nonmonotonicity_example(self):
        """Exact verification of the 2-item, 2-constraint non-monotonicity example in Study Guide Ch. 3."""
        c_hat = np.array([10.0, 9.0])
        A_true = np.array([[5.0, 6.2], [5.5, 4.0]])
        b_true = np.array([6.0, 6.0])
        A_hat = np.array([[4.8, 5.2], [5.2, 4.0]])
        b_hat = np.array([6.0, 6.0])
        sig_A = np.array([[0.6, 0.2], [1.0, 0.2]])
        sig_b = np.array([0.0, 0.0])
        tau_grid = np.array([0.5, 1.0, 4.5, 100.0])

        tau_star, non_monotone, viol, env = compute_decision_induced_score(
            c_hat, A_hat, b_hat, sig_A, sig_b, A_true, b_true,
            tau_grid, solve_mdkp_milp, check_full_nmr=True
        )
        assert list(viol) == [0, 1, 0, 0], f"Expected V=[0,1,0,0], got {list(viol)}"
        assert non_monotone is True
        assert list(env) == [1, 1, 0, 0], f"Expected V_tilde=[1,1,0,0], got {list(env)}"
        assert tau_star == pytest.approx(4.5)

    def test_backward_early_stopping_exact_equivalence(self):
        """Verifies Appendix A: backward early-stopping gives identical tau* to full-grid sweep."""
        rng = np.random.default_rng(1234)
        m, d = 5, 14
        tau_grid = np.concatenate([np.linspace(-0.4, 3.2, 25), np.array([100.0])])
        for _ in range(30):
            c_hat = rng.uniform(1.0, 10.0, size=d)
            A_hat = rng.uniform(1.0, 4.0, size=(m, d))
            b_hat = 0.36 * np.sum(A_hat, axis=1)
            sig_A = rng.uniform(0.15, 0.45, size=(m, d))
            sig_b = rng.uniform(0.3, 0.9, size=m)
            A_true = np.maximum(A_hat + rng.normal(0.0, 1.0, size=(m, d)) * sig_A, 0.1)
            b_true = np.maximum(b_hat + rng.normal(0.0, 1.0, size=m) * sig_b, 0.5)

            ts_fast, _, _, _ = compute_decision_induced_score(
                c_hat, A_hat, b_hat, sig_A, sig_b, A_true, b_true,
                tau_grid, solve_mdkp_lp_round, check_full_nmr=False
            )
            ts_full, _, _, _ = compute_decision_induced_score(
                c_hat, A_hat, b_hat, sig_A, sig_b, A_true, b_true,
                tau_grid, solve_mdkp_lp_round, check_full_nmr=True
            )
            assert ts_fast == pytest.approx(ts_full)

    def test_theorem1_exchangeable_finite_sample_coverage(self):
        """Independent Monte Carlo validation of Theorem 1 & Proposition 2 across alpha in {0.05, 0.10, 0.20}."""
        m, d = 5, 10
        Z, C, A, b = generate_jmdkp_data(800, m=m, d=d, deg=3, joint_obj_uncertain=True, seed=99)
        Z_tr, C_tr, A_tr, b_tr = Z[:200], C[:200], A[:200], b[:200]
        Z_pool, C_pool, A_pool, b_pool = Z[200:], C[200:], A[200:], b[200:]

        zm, zs = Z_tr.mean(0, keepdims=True), Z_tr.std(0, keepdims=True) + 1e-6
        Z_tr_s, Z_pool_s = (Z_tr - zm) / zs, (Z_pool - zm) / zs

        c_m = train_mse_model(Z_tr_s, C_tr, seed=1)
        A_m = train_mse_model(Z_tr_s, A_tr.reshape(200, m * d), seed=2)
        b_m = train_mse_model(Z_tr_s, b_tr, seed=3)
        sA_m = train_heteroscedastic_scale(Z_tr_s, A_tr.reshape(200, m * d), A_m, seed=4)
        sb_m = train_heteroscedastic_scale(Z_tr_s, b_tr, b_m, seed=5)

        import torch
        with torch.no_grad():
            C_hat = c_m(torch.tensor(Z_pool_s, dtype=torch.float32)).numpy().astype(np.float64)
            A_hat = np.maximum(A_m(torch.tensor(Z_pool_s, dtype=torch.float32)).numpy().reshape(600, m, d), 1e-4)
            b_hat = b_m(torch.tensor(Z_pool_s, dtype=torch.float32)).numpy().astype(np.float64)
        sigA = predict_scale(sA_m, Z_pool_s).reshape(600, m, d)
        sigb = predict_scale(sb_m, Z_pool_s)

        tau_grid = np.concatenate([np.linspace(-0.4, 3.2, 37), np.array([100.0])])
        tau_stars = np.zeros(600)
        viols = np.zeros((600, len(tau_grid)), dtype=np.int8)
        envs = np.zeros((600, len(tau_grid)), dtype=np.int8)
        nmrs = np.zeros(600)
        for i in range(600):
            ts, nm, v, e = compute_decision_induced_score(
                C_hat[i], A_hat[i], b_hat[i], sigA[i], sigb[i],
                A_pool[i], b_pool[i], tau_grid, solve_mdkp_milp, check_full_nmr=True
            )
            tau_stars[i] = ts
            viols[i] = v
            envs[i] = e
            nmrs[i] = 1.0 if nm else 0.0

        rng = np.random.default_rng(2026)
        for alpha in [0.05, 0.10, 0.20]:
            jfrs = []
            slacks = []
            for _ in range(200):
                perm = rng.permutation(600)
                cal_idx, te_idx = perm[:200], perm[200:]
                rank = int(np.ceil((200 + 1) * (1.0 - alpha)))
                tau_hat = float(np.sort(tau_stars[cal_idx])[rank - 1])
                k_hat = int(np.searchsorted(tau_grid, tau_hat))
                jfrs.append(1.0 - float(np.mean(viols[te_idx, k_hat])))
                slacks.append(float(np.mean(envs[te_idx, k_hat] - viols[te_idx, k_hat])))
            mean_jfr = float(np.mean(jfrs))
            mean_slack = float(np.mean(slacks))
            assert mean_jfr >= (1.0 - alpha) - 0.005, f"Theorem 1 violated at alpha={alpha}: {mean_jfr}"
            assert 0.0 <= mean_slack <= float(np.mean(nmrs)) + 1e-9

    @pytest.mark.parametrize("gamma", [0.02, 0.05, 0.10])
    def test_theorem2_adversarial_shift_and_top_clipping(self, gamma):
        """Stress-tests Theorem 2 under an abrupt adversarial shift (150 calm days -> 250 severe shock days)."""
        rng = np.random.default_rng(314)
        T = 400
        m, d = 3, 8
        alpha = 0.10
        tau_grid = np.concatenate([np.linspace(-0.4, 3.6, 21), np.array([100.0])])

        C_hat = rng.uniform(2.0, 8.0, size=(T, d))
        A_hat = rng.uniform(1.0, 3.0, size=(T, m, d))
        b_hat = 0.40 * np.sum(A_hat, axis=2)
        sig_A = np.full((T, m, d), 0.25)
        sig_b = np.full((T, m), 0.50)

        # First 150 steps: ultra-calm (tests top-clipping at alpha_t <= 1.0!)
        # Next 250 steps: severe adversarial capacity drop + weight surge!
        A_true = A_hat.copy()
        b_true = b_hat.copy()
        A_true[:150] = A_hat[:150] * 0.70
        b_true[:150] = b_hat[:150] * 1.40
        A_true[150:] = A_hat[150:] + rng.uniform(0.3, 1.2, size=(250, m, d))
        b_true[150:] = np.maximum(0.5, b_hat[150:] - rng.uniform(0.5, 2.5, size=(250, m)))

        init_scores = np.zeros(50, dtype=np.float64)
        out = run_online_di_aci(
            C_hat, A_hat, b_hat, sig_A, sig_b,
            C_hat, A_true, b_true,
            init_scores, tau_grid, solve_mdkp_milp,
            alpha=alpha, gamma=gamma, window=60,
        )

        # Check all Theorem 2 invariants strictly
        alphas = out["alphas_track"]
        assert float(np.min(alphas)) >= -gamma * (1.0 - alpha) - 1e-12
        assert float(np.max(alphas)) <= 1.0 + 1e-12
        assert np.all(out["viols_actual"] <= out["viols_env"])

        cum_actual = float(np.mean(out["viols_actual"]))
        cum_env = float(np.mean(out["viols_env"]))
        thm2_bound = alpha + (alpha + gamma * (1.0 - alpha)) / (gamma * T)
        assert cum_actual <= cum_env + 1e-12
        assert cum_env <= thm2_bound + 1e-12, f"Theorem 2 violated: {cum_env} > {thm2_bound}"


# =============================================================================
# 4. PREDICTOR CONVERGENCE & SPO+ ALIGNMENT TESTS
# =============================================================================
class TestModels:
    def test_ridge_closed_form_and_oof_scale_positivity(self):
        rng = np.random.default_rng(7)
        Z = rng.normal(size=(250, 8))
        # Large unscaled 60-120 MW targets (the regime that broke naive Adam!)
        true_W = rng.normal(0, 5.0, size=(8, 4))
        true_b = np.array([75.0, 90.0, 110.0, 125.0])
        Y = Z @ true_W + true_b + rng.normal(0, 2.0, size=(250, 4))

        W_cf, b_cf = _fit_ridge_closed_form(Z, Y, ridge_alpha=1.0)
        sk = Ridge(alpha=1.0, fit_intercept=True).fit(Z, Y)
        assert np.max(np.abs(W_cf - sk.coef_)) < 1e-6
        assert np.max(np.abs(b_cf - sk.intercept_)) < 1e-6

        mse_m = train_mse_model(Z, Y, model_type="linear", seed=0)
        sc_m = train_heteroscedastic_scale(Z, Y, mse_m, model_type="linear", seed=1)
        scales = predict_scale(sc_m, rng.normal(size=(50, 8)))
        assert scales.shape == (50, 4)
        assert np.all(scales > 0.0) and np.all(np.isfinite(scales))

    def test_spo_plus_improves_nonlinear_misspecified_regret(self):
        m, d = 3, 10
        Z, C, A, b = generate_jmdkp_data(500, m=m, d=d, deg=3, joint_obj_uncertain=True, seed=5)
        Z_tr, C_tr, A_tr, b_tr = Z[:300], C[:300], A[:300], b[:300]
        Z_te, C_te, A_te, b_te = Z[300:], C[300:], A[300:], b[300:]
        zm, zs = Z_tr.mean(0, keepdims=True), Z_tr.std(0, keepdims=True) + 1e-6
        Z_tr_s, Z_te_s = (Z_tr - zm) / zs, (Z_te - zm) / zs

        c_mse = train_mse_model(Z_tr_s, C_tr, seed=5)
        c_spo = train_spo_plus_objective(Z_tr_s, C_tr, A_tr, b_tr, epochs=18, seed=5)

        import torch
        with torch.no_grad():
            C_hat_mse = c_mse(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)
            C_hat_spo = c_spo(torch.tensor(Z_te_s, dtype=torch.float32)).numpy().astype(np.float64)

        # Evaluate pure objective decision quality on true constraints
        val_mse = sum(float(C_te[i] @ solve_mdkp_milp(C_hat_mse[i], A_te[i], b_te[i])) for i in range(200))
        val_spo = sum(float(C_te[i] @ solve_mdkp_milp(C_hat_spo[i], A_te[i], b_te[i])) for i in range(200))
        assert val_spo > val_mse, f"SPO+ ({val_spo:.2f}) should beat MSE ({val_mse:.2f}) under deg=3 misspecification"


# =============================================================================
# 5. LIVE ISOLATED END-TO-END REPRODUCIBILITY TESTS (IN-MEMORY, ZERO OVERWRITE)
# =============================================================================
class TestEndToEndReproducibility:
    def test_live_exp1_seed0_matches_archived_results(self):
        archived = json.load(open(os.path.join(ROOT, "experiments", "results", "exp1_jmdkp_results.json"), encoding="utf-8"))
        live = run_single_seed_jmdkp(m=5, seed=0, alpha=0.10, d=14, deg=3)
        ref_m5 = archived["exp1a_scaling"]["5"]

        for method in ["DI-CF-DFL (Ours)", "DI-CF-TwoStage (Abl.)", "QSLO (q=1-a)", "Param-Conf RO (Joint)", "Two-Stage (MSE)"]:
            assert live[method]["jfr"] == pytest.approx(ref_m5[method]["jfr"]["values"][0], abs=1e-4)
            assert live[method]["fnv"] == pytest.approx(ref_m5[method]["fnv"]["values"][0], abs=1e-4)
        assert live["DI-CF-DFL (Ours)"]["jfr"] >= 0.90
        assert live["DI-CF-DFL (Ours)"]["fnv"] > live["QSLO (q=1-a)"]["fnv"] + 0.05
        assert live["DI-CF-DFL (Ours)"]["fnv"] > live["Param-Conf RO (Joint)"]["fnv"] + 0.50

    def test_live_exp2_seed0_matches_archived_results(self):
        archived = json.load(open(os.path.join(ROOT, "experiments", "results", "exp2_india_grid_shift_results.json"), encoding="utf-8"))
        dates, Z, C, A, b = build_india_grid_dataset(os.path.join(ROOT, "data", "india_era5_daily_2022_2025.csv"))
        tr_mask = dates <= pd.Timestamp("2023-12-31")
        cal_mask = (dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2024-04-30"))
        te_mask = dates >= pd.Timestamp("2024-05-01")
        Z_tr, C_tr, A_tr, b_tr = Z[tr_mask], C[tr_mask], A[tr_mask], b[tr_mask]
        Z_cal, C_cal, A_cal, b_cal = Z[cal_mask], C[cal_mask], A[cal_mask], b[cal_mask]
        Z_te, C_te, A_te, b_te = Z[te_mask], C[te_mask], A[te_mask], b[te_mask]
        monsoon_mask = np.array(dates[te_mask].month.isin([6, 7, 8, 9]), dtype=bool)
        zm, zs = Z_tr.mean(0, keepdims=True), Z_tr.std(0, keepdims=True) + 1e-6
        X_opt_te = np.array([solve_mdkp_milp(C_te[i], A_te[i], b_te[i]) for i in range(len(Z_te))])
        bundle = ((Z_tr - zm) / zs, C_tr, A_tr, b_tr, (Z_cal - zm) / zs, C_cal, A_cal, b_cal, (Z_te - zm) / zs, C_te, A_te, b_te, X_opt_te, monsoon_mask)

        seed_out, live_summary, _ = _run_seed_india((0, 0.10, bundle))
        assert seed_out == 0
        ref = archived["summary"]
        for method in ["Two-Stage (MSE)", "Static DI-CF-DFL", "Online DI-ACF-DFL (g=0.05)"]:
            assert live_summary[method]["jfr"] == pytest.approx(ref[method]["jfr"]["values"][0], abs=1e-4)
            assert live_summary[method]["monsoon_jfr"] == pytest.approx(ref[method]["monsoon_jfr"]["values"][0], abs=1e-4)
            assert live_summary[method]["fnv"] == pytest.approx(ref[method]["fnv"]["values"][0], abs=1e-4)
        assert live_summary["Online DI-ACF-DFL (g=0.05)"]["cum_viol_env"] <= live_summary["Online DI-ACF-DFL (g=0.05)"]["thm2_upper_bound"]

    def test_live_exp3_seed0_d14_matches_archived_results(self):
        archived = json.load(open(os.path.join(ROOT, "experiments", "results", "exp3_solver_ablation_results.json"), encoding="utf-8"))
        live = run_solver_ablation_seed(m=1, d=14, seed=0, alpha=0.10)
        ref = archived["m1_d14"]
        for solver_name in ["Exact MILP (HiGHS)", "LP-Relax + Rounding", "bSB Pure QUBO (Goto 2021)", "bSB + Feasibility Repair"]:
            assert live[solver_name]["jfr"] == pytest.approx(ref[solver_name]["jfr"]["values"][0], abs=1e-4)
            assert live[solver_name]["fnv"] == pytest.approx(ref[solver_name]["fnv"]["values"][0], abs=1e-4)
            assert live[solver_name]["jfr"] >= 0.89  # Single-seed finite-sample fluctuation around >= 0.90


# =============================================================================
# 6. MANUSCRIPT, BIBTEX & FINAL PDF INTEGRITY AUDITS
# =============================================================================
class TestDeliverablesAudit:
    def test_all_36_citations_valid_and_synced(self):
        bib = open(os.path.join(ROOT, "paper", "references.bib"), encoding="utf-8").read()
        tex = open(os.path.join(ROOT, "paper", "manuscript_ieee.tex"), encoding="utf-8").read()
        bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
        cite_keys = set()
        for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
            for k in grp.split(","):
                cite_keys.add(k.strip())

        assert len(bib_keys) == 36
        assert cite_keys - bib_keys == set(), f"Missing BibTeX keys: {cite_keys - bib_keys}"
        assert bib_keys - cite_keys == set(), f"Uncited BibTeX keys: {bib_keys - cite_keys}"
        # Every entry must have a doi or url field
        entries = re.split(r"(?=@\w+\{)", bib)
        entries = [e for e in entries if e.strip().startswith("@")]
        assert len(entries) == 36
        for entry in entries:
            assert ("doi" in entry.lower()) or ("url" in entry.lower())

    def test_manuscript_tables_match_raw_json_logs(self):
        e1 = json.load(open(os.path.join(ROOT, "experiments", "results", "exp1_jmdkp_results.json"), encoding="utf-8"))
        e2 = json.load(open(os.path.join(ROOT, "experiments", "results", "exp2_india_grid_shift_results.json"), encoding="utf-8"))
        e3 = json.load(open(os.path.join(ROOT, "experiments", "results", "exp3_solver_ablation_results.json"), encoding="utf-8"))
        md = open(os.path.join(ROOT, "paper", "manuscript_complete.md"), encoding="utf-8").read()
        tex = open(os.path.join(ROOT, "paper", "manuscript_ieee.tex"), encoding="utf-8").read()

        checks = [
            f"{e1['exp1a_scaling']['5']['DI-CF-DFL (Ours)']['fnv']['mean']:.3f}",
            f"{e1['exp1a_scaling']['10']['Param-Conf RO (Joint)']['fnv']['mean']:.3f}",
            f"{e1['exp1a_scaling']['10']['FA-DFL (lam=0.9)']['jfr']['mean']:.3f}",
            f"{e1['exp1b_ablation']['ConstraintOnly_deg3']['DI-CF-DFL (Ours)']['fnv']['mean']:.3f}",
            f"{e1['exp1b_ablation']['Joint_deg1_Linear']['DI-CF-DFL (Ours)']['fnv']['mean']:.3f}",
            f"{e1['exp1b_ablation']['Joint_deg3_Nonlin']['DI-CF-DFL (Ours)']['fnv']['mean']:.3f}",
            f"{e2['summary']['Online DI-ACF-DFL (g=0.05)']['jfr']['mean']:.3f}",
            f"{e2['summary']['Online DI-ACF-DFL (g=0.05)']['monsoon_jfr']['mean']:.3f}",
            f"{e2['summary']['Online DI-ACF-DFL (g=0.05)']['fnv']['mean']:.3f}",
            f"{e3['m5_d24']['LP-Relax + Rounding']['fnv']['mean']:.3f}",
            f"{e3['m5_d24']['Exact MILP (HiGHS)']['fnv']['mean']:.3f}",
        ]
        for token in checks:
            assert token in md, f"Verified token {token} missing from manuscript_complete.md"
            assert token in tex, f"Verified token {token} missing from manuscript_ieee.tex"

    def test_zero_fill_placeholders_and_valid_pdfs(self):
        required_docs = ["paper/manuscript_complete.md", "paper/manuscript_ieee.tex"]
        optional_docs = ["paper/personal_study_guide.md"]
        for rel in required_docs + [p for p in optional_docs if os.path.exists(os.path.join(ROOT, p))]:
            txt = open(os.path.join(ROOT, rel), encoding="utf-8").read()
            assert "[FILL" not in txt, f"Unfilled placeholder remains in {rel}"

        paper_pdf = os.path.join(ROOT, "paper", "research_paper.pdf")
        guide_pdf = os.path.join(ROOT, "paper", "personal_study_guide.pdf")
        has_guide = os.path.exists(guide_pdf)

        # Inspect PDFs via pymupdf (or isolated uv pymupdf helper if not installed globally)
        pdf_inspect_code = (
            "import json, os, pymupdf; "
            "d1 = pymupdf.open(r'paper/research_paper.pdf'); "
            "out = {'p_pages': len(d1), 'p1': d1[0].get_text(), 'plast': d1[-1].get_text()}; "
            "d2 = pymupdf.open(r'paper/personal_study_guide.pdf') if os.path.exists(r'paper/personal_study_guide.pdf') else None; "
            "out.update({'g_pages': len(d2), 'g1': d2[0].get_text()} if d2 else {}); "
            "print(json.dumps(out))"
        )
        try:
            import pymupdf
            d1 = pymupdf.open(paper_pdf)
            info = {"p_pages": len(d1), "p1": d1[0].get_text(), "plast": d1[-1].get_text()}
            d1.close()
            if has_guide:
                d2 = pymupdf.open(guide_pdf)
                info["g_pages"] = len(d2)
                info["g1"] = d2[0].get_text()
                d2.close()
        except ImportError:
            res = subprocess.run(
                ["uv", "run", "--python", r"C:\Python314\python.exe", "--with", "pymupdf", "python", "-c", pdf_inspect_code],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            info = json.loads(res.stdout.strip().splitlines()[-1])

        assert info["p_pages"] == 13
        assert "Vaibhav Shishodia" in info["p1"]
        assert "GR Global Academy" in info["p1"]
        assert "contact@vaibhavshishodia.com" in info["p1"]
        assert "github.com/vaibhuxd/DI_CF_DFL_Paper" in info["p1"]
        assert "AI-Assistance & Methodology Transparency Disclosure" in info["plast"]
        if has_guide:
            assert info["g_pages"] == 14
            assert "Vaibhav Shishodia" in info["g1"]
            assert "GR Global Academy" in info["g1"]
