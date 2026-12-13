"""
Predictive models for objective and constraint parameters (with exact closed-form
Ridge initialization and target standardization so ALL baselines and proposed models
converge accurately without learning-rate scale distortion):
1. Two-Stage MSE (exact Ridge for linear; standardized Adam for MLP)
2. Objective-Side Decision-Focused Learning via exact SPO+ subgradients (Elmachtoub & Grigas 2021)
3. Out-of-Fold Heteroscedastic Residual Scale Estimator (for context-adaptive safety margins)
4. Conditional Quantile Predictor via Target-Standardized Pinball Loss (QSLO; Bertling et al. 2026)
5. Feasibility-Aware DFL (Mandi, Defresne, Berden, & Guns, NeurIPS 2025 style MLE/hinge trade-off)
6. Post-hoc Penalty / Recourse Training (Hu, Lee, & Lee, AAAI 2023 style)
"""
import numpy as np
import torch
import torch.nn as nn
from experiments.solvers import solve_mdkp_lp, solve_mdkp_milp


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class LinearPredictor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.net(x)


class MLPPredictor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def make_model(in_dim: int, out_dim: int, model_type: str = "linear", hidden: int = 32) -> nn.Module:
    if model_type == "linear":
        return LinearPredictor(in_dim, out_dim)
    return MLPPredictor(in_dim, out_dim, hidden=hidden)


def _fit_ridge_closed_form(Z: np.ndarray, Y: np.ndarray, ridge_alpha: float = 1.0):
    """Exact closed-form Ridge regression (Z @ W.T + b = Y) to machine precision."""
    n, p = Z.shape
    Z_aug = np.hstack([Z, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(p + 1, dtype=np.float64) * ridge_alpha
    reg[-1, -1] = 0.0  # do not penalize intercept
    theta = np.linalg.solve(Z_aug.T @ Z_aug + reg, Z_aug.T @ Y)  # (p+1, out_dim)
    W = theta[:-1, :].T  # (out_dim, p)
    bias = theta[-1, :]  # (out_dim,)
    return W, bias


def train_mse_model(
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    model_type: str = "linear",
    epochs: int = 250,
    lr: float = 2e-2,
    wd: float = 1e-4,
    seed: int = 0,
    ridge_alpha: float = 1.0,
) -> nn.Module:
    set_seed(seed)
    if model_type == "linear":
        W, bias = _fit_ridge_closed_form(Z_tr.astype(np.float64), Y_tr.astype(np.float64), ridge_alpha=ridge_alpha)
        model = LinearPredictor(Z_tr.shape[1], Y_tr.shape[1])
        with torch.no_grad():
            model.net.weight.copy_(torch.tensor(W, dtype=torch.float32))
            model.net.bias.copy_(torch.tensor(bias, dtype=torch.float32))
        return model

    # Target-standardized training for MLP
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    y_std = Y_tr.std(axis=0, keepdims=True) + 1e-6
    Y_norm = (Y_tr - y_mean) / y_std
    Z_t = torch.tensor(Z_tr, dtype=torch.float32)
    Y_t = torch.tensor(Y_norm, dtype=torch.float32)
    model = MLPPredictor(Z_tr.shape[1], Y_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(Z_t), Y_t)
        loss.backward()
        opt.step()
    # Fold un-standardization into final linear layer
    with torch.no_grad():
        scale_t = torch.tensor(y_std.squeeze(0), dtype=torch.float32)
        shift_t = torch.tensor(y_mean.squeeze(0), dtype=torch.float32)
        model.net[-1].weight.mul_(scale_t.unsqueeze(1))
        model.net[-1].bias.mul_(scale_t).add_(shift_t)
    return model


def train_pinball_model(
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    quantile: float,
    model_type: str = "linear",
    epochs: int = 350,
    lr: float = 5e-2,
    wd: float = 1e-4,
    seed: int = 0,
) -> nn.Module:
    """
    Target-standardized conditional quantile regression trained with exact pinball loss
    (QSLO, Bertling et al., Nov 2026). Warm-started from exact Ridge + folded back to original scale
    so conditional quantiles converge accurately regardless of target magnitude.
    """
    set_seed(seed)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    y_std = Y_tr.std(axis=0, keepdims=True) + 1e-6
    Y_norm = (Y_tr - y_mean) / y_std

    Z_t = torch.tensor(Z_tr, dtype=torch.float32)
    Y_t = torch.tensor(Y_norm, dtype=torch.float32)
    model = make_model(Z_tr.shape[1], Y_tr.shape[1], model_type=model_type)

    if model_type == "linear":
        W, bias = _fit_ridge_closed_form(Z_tr.astype(np.float64), Y_norm.astype(np.float64), ridge_alpha=1.0)
        with torch.no_grad():
            model.net.weight.copy_(torch.tensor(W, dtype=torch.float32))
            model.net.bias.copy_(torch.tensor(bias, dtype=torch.float32))

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        err = Y_t - model(Z_t)
        loss = torch.maximum(quantile * err, (quantile - 1.0) * err).mean()
        loss.backward()
        opt.step()

    # Un-standardize exactly back into original target units
    with torch.no_grad():
        scale_t = torch.tensor(y_std.squeeze(0), dtype=torch.float32)
        shift_t = torch.tensor(y_mean.squeeze(0), dtype=torch.float32)
        if model_type == "linear":
            model.net.weight.mul_(scale_t.unsqueeze(1))
            model.net.bias.mul_(scale_t).add_(shift_t)
        else:
            model.net[-1].weight.mul_(scale_t.unsqueeze(1))
            model.net[-1].bias.mul_(scale_t).add_(shift_t)
    return model


def train_heteroscedastic_scale(
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    mean_model: nn.Module,
    model_type: str = "linear",
    epochs: int = 200,
    lr: float = 3e-2,
    seed: int = 0,
) -> nn.Module:
    """
    Estimates strictly positive local uncertainty scale sigma(z) > 0 via 5-fold out-of-fold
    absolute residuals (avoiding in-sample residual shrinkage) and closed-form Ridge in log space.
    """
    set_seed(seed + 101)
    n = Z_tr.shape[0]
    oof_pred = np.zeros_like(Y_tr, dtype=np.float64)
    n_folds = 5
    fold_ids = np.arange(n) % n_folds
    for f in range(n_folds):
        tr_m = fold_ids != f
        va_m = fold_ids == f
        W_f, b_f = _fit_ridge_closed_form(Z_tr[tr_m].astype(np.float64), Y_tr[tr_m].astype(np.float64), ridge_alpha=1.0)
        oof_pred[va_m] = Z_tr[va_m] @ W_f.T + b_f

    resid = np.abs(Y_tr - oof_pred)
    floor = np.maximum(np.std(Y_tr, axis=0) * 0.08, 1e-3)
    log_target = np.log(np.maximum(resid, floor))
    # Exact Ridge fit for log local scale (fast, unbiased, guaranteed convergence!)
    return train_mse_model(Z_tr, log_target, model_type=model_type, epochs=epochs, lr=lr, seed=seed + 101, ridge_alpha=5.0)


def predict_scale(scale_model: nn.Module, Z: np.ndarray, min_scale: float = 1e-3) -> np.ndarray:
    with torch.no_grad():
        log_s = scale_model(torch.tensor(Z, dtype=torch.float32)).numpy()
    return np.maximum(np.exp(np.clip(log_s, -6.0, 5.0)), min_scale)


def train_spo_plus_objective(
    Z_tr: np.ndarray,
    C_tr: np.ndarray,
    A_tr: np.ndarray,
    b_tr: np.ndarray,
    model_type: str = "linear",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-2,
    wd: float = 1e-4,
    use_lp_relaxation: bool = True,
    seed: int = 0,
) -> nn.Module:
    """
    Objective-side Decision-Focused Learning via exact SPO+ subgradients (Elmachtoub & Grigas 2021)
    for maximization max c^T x s.t. A x <= b:
        d L_SPO+ / d c_hat = 2 * (x*(2*c_hat - c) - x*(c)).
    Warm-started from exact Ridge MSE and scaled by c_scale for consistent optimization across tasks.
    """
    model = train_mse_model(Z_tr, C_tr, model_type=model_type, seed=seed)
    set_seed(seed)
    solver = solve_mdkp_milp if C_tr.shape[1] <= 14 else (solve_mdkp_lp if use_lp_relaxation else solve_mdkp_milp)

    n = Z_tr.shape[0]
    c_scale = float(np.std(C_tr)) + 1e-6
    X_true = np.zeros_like(C_tr, dtype=np.float64)
    for i in range(n):
        X_true[i] = solver(C_tr[i], A_tr[i], b_tr[i])

    opt = torch.optim.Adam(model.parameters(), lr=lr * c_scale, weight_decay=wd)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            Z_b = torch.tensor(Z_tr[idx], dtype=torch.float32)
            opt.zero_grad()
            c_hat_t = model(Z_b)
            c_hat_np = c_hat_t.detach().numpy().astype(np.float64)

            grad_np = np.zeros_like(c_hat_np)
            for k, i in enumerate(idx):
                c_spo = 2.0 * c_hat_np[k] - C_tr[i]
                x_spo = solver(c_spo, A_tr[i], b_tr[i])
                grad_np[k] = 2.0 * (x_spo - X_true[i])

            grad_t = torch.tensor(grad_np / len(idx), dtype=torch.float32)
            surrogate = (c_hat_t * grad_t).sum()
            surrogate.backward()
            opt.step()

    return model


def train_feasibility_aware_dfl_constraints(
    Z_tr: np.ndarray,
    C_tr: np.ndarray,
    A_tr: np.ndarray,
    b_tr: np.ndarray,
    c_model: nn.Module,
    lam: float = 0.7,
    model_type: str = "linear",
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-2,
    wd: float = 1e-4,
    seed: int = 0,
):
    """
    Mandi, Defresne, Berden, & Guns (NeurIPS 2025, arXiv:2510.04951) style
    Feasibility-Aware DFL for uncertain constraint parameters (A, b), warm-started from
    exact Ridge MSE and scale-normalized by constraint capacity scale b_scale:
      - Loss 1 (Infeasibility avoidance, weight lam): pushes predicted (A_hat, b_hat)
        to forbid infeasible x_hat whenever A_i x_hat > b_i.
      - Loss 2 (Suboptimality avoidance, weight 1 - lam): pushes predicted (A_hat, b_hat)
        to keep true optimum x_true feasible (A_hat x_true <= b_hat).
    """
    n, m, d = A_tr.shape
    A_flat = A_tr.reshape(n, m * d)
    A_model = train_mse_model(Z_tr, A_flat, model_type=model_type, seed=seed + 11)
    b_model = train_mse_model(Z_tr, b_tr, model_type=model_type, seed=seed + 22)

    a_scale = float(np.std(A_tr)) + 1e-6
    b_scale = float(np.std(b_tr)) + 1e-6
    slack_scale = float(np.mean(b_tr)) + 1e-6
    inner_solver = solve_mdkp_milp if d <= 14 else solve_mdkp_lp

    inner_solver = solve_mdkp_milp if d <= 14 else solve_mdkp_lp
    X_true = np.zeros((n, d), dtype=np.float64)
    for i in range(n):
        X_true[i] = inner_solver(C_tr[i], A_tr[i], b_tr[i])
    with torch.no_grad():
        C_hat_all = c_model(torch.tensor(Z_tr, dtype=torch.float32)).numpy().astype(np.float64)

    opt = torch.optim.Adam([
        {"params": A_model.parameters(), "lr": lr * a_scale},
        {"params": b_model.parameters(), "lr": lr * b_scale},
    ], weight_decay=wd)
    rng = np.random.default_rng(seed + 33)
    margin = 0.08 * slack_scale

    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            Z_b = torch.tensor(Z_tr[idx], dtype=torch.float32)
            A_true_b = torch.tensor(A_tr[idx], dtype=torch.float32)
            b_true_b = torch.tensor(b_tr[idx], dtype=torch.float32)
            X_true_b = torch.tensor(X_true[idx], dtype=torch.float32)

            opt.zero_grad()
            A_hat_t = A_model(Z_b).view(-1, m, d)
            b_hat_t = b_model(Z_b)

            A_hat_np = np.maximum(A_hat_t.detach().numpy().astype(np.float64), 1e-4)
            b_hat_np = b_hat_t.detach().numpy().astype(np.float64)

            X_hat_list = []
            infeas_mask = []
            for k, i in enumerate(idx):
                xh = inner_solver(C_hat_all[i], A_hat_np[k], b_hat_np[k])
                X_hat_list.append(xh)
                viol_j = (A_tr[i] @ xh > b_tr[i] + 1e-5).astype(np.float32)
                infeas_mask.append(viol_j)

            X_hat_b = torch.tensor(np.array(X_hat_list), dtype=torch.float32)
            viol_mask_b = torch.tensor(np.array(infeas_mask), dtype=torch.float32)

            pred_slack_xhat = (torch.bmm(A_hat_t, X_hat_b.unsqueeze(-1)).squeeze(-1) - b_hat_t) / slack_scale
            loss_infeas = (viol_mask_b * torch.relu(margin / slack_scale - pred_slack_xhat)).mean()

            pred_slack_xtrue = (torch.bmm(A_hat_t, X_true_b.unsqueeze(-1)).squeeze(-1) - b_hat_t) / slack_scale
            loss_subopt = torch.relu(pred_slack_xtrue).mean()

            loss_mse = 0.05 * (
                nn.MSELoss()(A_hat_t / a_scale, A_true_b / a_scale)
                + nn.MSELoss()(b_hat_t / b_scale, b_true_b / b_scale)
            )
            loss = lam * loss_infeas + (1.0 - lam) * loss_subopt + loss_mse
            loss.backward()
            opt.step()

    return A_model, b_model


def train_posthoc_penalty_constraints(
    Z_tr: np.ndarray,
    C_tr: np.ndarray,
    A_tr: np.ndarray,
    b_tr: np.ndarray,
    c_model: nn.Module,
    penalty_factor: float = 5.0,
    model_type: str = "linear",
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 2e-2,
    wd: float = 1e-4,
    seed: int = 0,
):
    """
    Hu, Lee, & Lee (AAAI 2023) style soft post-hoc correction / recourse penalty training,
    warm-started from exact Ridge MSE and properly scale-normalized.
    """
    n, m, d = A_tr.shape
    A_flat = A_tr.reshape(n, m * d)
    A_model = train_mse_model(Z_tr, A_flat, model_type=model_type, seed=seed + 41)
    b_model = train_mse_model(Z_tr, b_tr, model_type=model_type, seed=seed + 52)

    a_scale = float(np.std(A_tr)) + 1e-6
    b_scale = float(np.std(b_tr)) + 1e-6
    slack_scale = float(np.mean(b_tr)) + 1e-6
    inner_solver = solve_mdkp_milp if d <= 14 else solve_mdkp_lp

    with torch.no_grad():
        C_hat_all = c_model(torch.tensor(Z_tr, dtype=torch.float32)).numpy().astype(np.float64)

    opt = torch.optim.Adam([
        {"params": A_model.parameters(), "lr": lr * a_scale},
        {"params": b_model.parameters(), "lr": lr * b_scale},
    ], weight_decay=wd)
    rng = np.random.default_rng(seed + 63)

    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            Z_b = torch.tensor(Z_tr[idx], dtype=torch.float32)
            A_true_b = torch.tensor(A_tr[idx], dtype=torch.float32)
            b_true_b = torch.tensor(b_tr[idx], dtype=torch.float32)

            opt.zero_grad()
            A_hat_t = A_model(Z_b).view(-1, m, d)
            b_hat_t = b_model(Z_b)

            A_hat_np = np.maximum(A_hat_t.detach().numpy().astype(np.float64), 1e-4)
            b_hat_np = b_hat_t.detach().numpy().astype(np.float64)

            X_hat_list = []
            viol_mag_list = []
            for k, i in enumerate(idx):
                xh = inner_solver(C_hat_all[i], A_hat_np[k], b_hat_np[k])
                X_hat_list.append(xh)
                vm = (np.maximum(0.0, A_tr[i] @ xh - b_tr[i]) / slack_scale).astype(np.float32)
                viol_mag_list.append(vm)

            X_hat_b = torch.tensor(np.array(X_hat_list), dtype=torch.float32)
            viol_mag_b = torch.tensor(np.array(viol_mag_list), dtype=torch.float32)

            pred_slack = (torch.bmm(A_hat_t, X_hat_b.unsqueeze(-1)).squeeze(-1) - b_hat_t) / slack_scale
            loss_recourse = (viol_mag_b * torch.relu(0.1 - pred_slack)).mean()
            loss_asym_A = (penalty_factor * torch.relu((A_true_b - A_hat_t) / a_scale) + torch.relu((A_hat_t - A_true_b) / a_scale)).mean()
            loss_asym_b = (penalty_factor * torch.relu((b_hat_t - b_true_b) / b_scale) + torch.relu((b_true_b - b_hat_t) / b_scale)).mean()

            loss = penalty_factor * loss_recourse + 0.25 * (loss_asym_A + loss_asym_b)
            loss.backward()
            opt.step()

    return A_model, b_model
