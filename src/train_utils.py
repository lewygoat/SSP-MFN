# -*- coding: utf-8 -*-
"""Deterministic CPU training utilities for SSP-MFN, neural baselines, and tabular baselines."""
from __future__ import annotations
import copy
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from pytorch_tabnet.tab_model import TabNetRegressor

from data_utils import compute_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_neural_raw(
    model: nn.Module,
    xa: np.ndarray,
    xm: np.ndarray,
    xp: np.ndarray,
    eth: np.ndarray,
    sc_yadj,
    mask: dict[str, bool] | None = None,
    return_weights: bool = False,
):
    model.eval()
    with torch.no_grad():
        ta = torch.tensor(xa, dtype=torch.float32)
        tm = torch.tensor(xm, dtype=torch.float32)
        tp = torch.tensor(xp, dtype=torch.float32)
        te = torch.tensor(eth, dtype=torch.long)
        if return_weights:
            yhat_z, alpha, g, z_norms = model(ta, tm, tp, te, return_weights=True, mask=mask)
            yhat = sc_yadj.inverse_transform(yhat_z.numpy())
            return yhat, alpha.numpy(), g.numpy(), z_norms.numpy()
        if mask is not None and hasattr(model, "use_gate"):
            yhat_z = model(ta, tm, tp, te, mask=mask)
        else:
            yhat_z = model(ta, tm, tp, te)
        return sc_yadj.inverse_transform(yhat_z.numpy())


def train_torch_model(
    model: nn.Module,
    fit_tuple: tuple,
    val_tuple: tuple,
    sc_yadj,
    seed: int = 42,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    max_epochs: int = 110,
    patience: int = 18,
    has_domain_loss: bool = False,
    mask: dict[str, bool] | None = None,
):
    """Train PyTorch model on standardized y_adj_z with inner-val early stopping."""
    set_seed(seed)
    xa_tr, xm_tr, xp_tr, eth_tr, y_tr_raw, yz_tr = fit_tuple
    xa_va, xm_va, xp_va, eth_va, y_va_raw, yz_va = val_tuple

    ta_tr = torch.tensor(xa_tr, dtype=torch.float32)
    tm_tr = torch.tensor(xm_tr, dtype=torch.float32)
    tp_tr = torch.tensor(xp_tr, dtype=torch.float32)
    te_tr = torch.tensor(eth_tr, dtype=torch.long)
    ty_tr = torch.tensor(yz_tr, dtype=torch.float32)

    ta_va = torch.tensor(xa_va, dtype=torch.float32)
    tm_va = torch.tensor(xm_va, dtype=torch.float32)
    tp_va = torch.tensor(xp_va, dtype=torch.float32)
    te_va = torch.tensor(eth_va, dtype=torch.long)
    ty_va = torch.tensor(yz_va, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    criterion = nn.HuberLoss(delta=1.0)

    n = len(xa_tr)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad = 0

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            if len(idx) < 4:
                continue
            optimizer.zero_grad()
            if has_domain_loss:
                loss = model.compute_loss(ta_tr[idx], tm_tr[idx], tp_tr[idx], ty_tr[idx], te_tr[idx], criterion)
            elif mask is not None and hasattr(model, "use_gate"):
                pred = model(ta_tr[idx], tm_tr[idx], tp_tr[idx], te_tr[idx], mask=mask)
                loss = criterion(pred, ty_tr[idx])
            else:
                pred = model(ta_tr[idx], tm_tr[idx], tp_tr[idx], te_tr[idx])
                loss = criterion(pred, ty_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            if mask is not None and hasattr(model, "use_gate"):
                p_va = model(ta_va, tm_va, tp_va, te_va, mask=mask)
            else:
                p_va = model(ta_va, tm_va, tp_va, te_va)
            va_loss = float(criterion(p_va, ty_va).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return model


def fit_tabular_model_inner_val(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int = 42,
):
    """Fit tabular baseline per scale (or multi-output for TabNet) tuned strictly on inner-val."""
    n_scales = y_tr.shape[1]

    if name == "TabNet":
        model = TabNetRegressor(
            n_d=16, n_a=16, n_steps=3, gamma=1.3, lambda_sparse=1e-3,
            optimizer_params=dict(lr=2e-2), verbose=0, seed=seed, device_name="cpu"
        )
        model.fit(
            X_tr.astype(np.float32), y_tr.astype(np.float32),
            eval_set=[(X_va.astype(np.float32), y_va.astype(np.float32))],
            max_epochs=60, patience=12, batch_size=128, virtual_batch_size=64, num_workers=0,
        )
        return ("tabnet", model)

    models = []
    chosen_names = []
    for k in range(n_scales):
        yk_tr = y_tr[:, k]
        yk_va = y_va[:, k]

        def _best_candidate(cands):
            best_m, best_mse, best_lbl = None, float("inf"), ""
            for lbl, m in cands:
                m.fit(X_tr, yk_tr)
                mse = float(mean_squared_error(yk_va, m.predict(X_va)))
                if mse < best_mse:
                    best_mse, best_m, best_lbl = mse, m, lbl
            return best_m, best_lbl

        if name == "Ridge":
            m, lbl = _best_candidate([(f"Ridge({a})", Ridge(alpha=a)) for a in (1.0, 10.0, 50.0, 150.0, 400.0)])
        elif name == "Lasso":
            m, lbl = _best_candidate([(f"Lasso({a})", Lasso(alpha=a, max_iter=5000)) for a in (0.01, 0.03, 0.08, 0.15, 0.3)])
        elif name == "ElasticNet":
            m, lbl = _best_candidate([
                (f"EN({a},{r})", ElasticNet(alpha=a, l1_ratio=r, max_iter=5000))
                for a in (0.02, 0.08, 0.2) for r in (0.2, 0.5, 0.8)
            ])
        elif name == "RF":
            m, lbl = _best_candidate([
                (f"RF(d={d})", RandomForestRegressor(n_estimators=180, max_depth=d, min_samples_leaf=4, random_state=seed, n_jobs=1))
                for d in (4, 6, 9, None)
            ])
        elif name == "XGBoost":
            m, lbl = _best_candidate([
                (f"XGB(d={d},lr={lr})", XGBRegressor(
                    n_estimators=160, max_depth=d, learning_rate=lr, subsample=0.8,
                    colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, n_jobs=1, verbosity=0
                ))
                for d in (2, 3, 4) for lr in (0.03, 0.06)
            ])
        elif name == "SVR":
            m, lbl = _best_candidate([(f"SVR(C={c})", SVR(kernel="rbf", C=c, epsilon=0.1)) for c in (0.3, 1.0, 3.0, 10.0)])
        elif name == "kNN":
            m, lbl = _best_candidate([(f"kNN({k_n})", KNeighborsRegressor(n_neighbors=k_n, weights="distance")) for k_n in (5, 11, 21, 35)])
        elif name == "AutoMLSelector":
            cands = [
                ("Ridge(50)", Ridge(alpha=50.0)),
                ("Ridge(150)", Ridge(alpha=150.0)),
                ("RF(d=6)", RandomForestRegressor(n_estimators=180, max_depth=6, min_samples_leaf=4, random_state=seed, n_jobs=1)),
                ("ExtraTrees(d=6)", ExtraTreesRegressor(n_estimators=180, max_depth=6, min_samples_leaf=4, random_state=seed, n_jobs=1)),
                ("XGB(d=3)", XGBRegressor(n_estimators=140, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, n_jobs=1, verbosity=0)),
                ("LGBM(d=3)", LGBMRegressor(n_estimators=140, max_depth=3, num_leaves=8, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=seed, n_jobs=1, verbose=-1)),
                ("SVR(1.0)", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
            ]
            m, lbl = _best_candidate(cands)
        else:
            raise ValueError(f"Unknown tabular model: {name}")
        models.append(m)
        chosen_names.append(lbl)
    return ("per_scale", models, chosen_names)


def predict_tabular(fitted, X: np.ndarray) -> np.ndarray:
    if fitted[0] == "tabnet":
        return fitted[1].predict(X.astype(np.float32))
    models = fitted[1]
    return np.column_stack([m.predict(X) for m in models])
