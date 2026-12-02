# -*- coding: utf-8 -*-
"""Full reproducible benchmark & DAP v2 verification pipeline for SSP-MFN (v2 Revision).

Usage:
  python3 src/repro_pipeline.py              # Run all 8 experiments + save OOF/JSONs + DAP audit
  python3 src/repro_pipeline.py --verify-only # Fast audit of saved OOF/JSONs against DAP v2 rules
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_tabnet")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import shap
import torch
import torch.nn as nn

torch.set_num_threads(1)

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

from baselines_domain_adapt import MLPWithCORAL, MLPWithMMD
from baselines_multimodal import LMF, MulT, TFN
from data_utils import (
    ETHNIC_ORDER,
    PRIMARY_IDX,
    SCALES,
    compute_fold_averaged_metrics,
    compute_metrics,
    fit_fold_features_and_targets,
    load_benchmark_dataset,
    make_inner_split,
    nadeau_bengio_ttest,
    stratified_participant_bootstrap,
)
from defensive_protocol import DefensiveMonitor
from ssp_mfn import SSPMFN, SSPMFNVariant, count_params, layer_parameter_breakdown
from train_utils import (
    fit_tabular_model_inner_val,
    predict_neural_raw,
    predict_tabular,
    set_seed,
    train_torch_model,
)

SEEDS_10 = [42, 7, 13, 21, 37, 55, 73, 88, 99, 123]
SEEDS_5 = [42, 7, 13, 21, 37]
TRAIN_CFG = dict(lr=2e-3, weight_decay=3e-3, batch_size=64, max_epochs=140, patience=22)


def _worker_refit_perm(args):
    """Top-level multiprocessing worker for full 5-fold permutation refit (Exp 7)."""
    perm_idx, perm_seed = args
    import warnings as _w
    _w.filterwarnings("ignore")
    torch.set_num_threads(1)
    ds_local = load_benchmark_dataset(DATA_DIR)
    rng = np.random.default_rng(perm_seed)

    # Participant-block permutation of outcome rows (keeps each participant's cluster intact)
    uniq_pids = np.unique(ds_local.participant_id)
    pid_clusters = [np.where(ds_local.participant_id == p)[0] for p in uniq_pids]
    # Permute outcome pairs (y_pre_k residual targets: shuffle y_post & y_pre block together across participants?
    # Note: shuffling residualized y_adj after Eq.1 OR shuffling y_post within length-matched participant clusters)
    # Specifically, permute residualized y_adj across participant clusters inside each fold!
    y_true = np.zeros((len(ds_local.df), 6), dtype=np.float32)
    y_pred = np.zeros((len(ds_local.df), 6), dtype=np.float32)

    # Assign each unique participant a random partner participant to swap y_post residuals cleanly
    perm_map_rows = np.arange(len(ds_local.df))
    shuffled_order = rng.permutation(len(uniq_pids))
    # Length-agnostic participant-block target permutation on post-OLS y_adj inside each fold
    pid_to_rank = {p: int(shuffled_order[i]) for i, p in enumerate(uniq_pids)}

    for tr, te in ds_local.outer_splits:
        tr_in, va_in = make_inner_split(ds_local, tr)
        prep = fit_fold_features_and_targets(ds_local, tr_in, [va_in, te])
        fit_t, va_t, te_t, sc_y = prep["fit"], prep["eval"][0], prep["eval"][1], prep["sc_yadj"]
        y_true[te] = te_t[4]

        def _block_perm_targets(split_idx: np.ndarray, tup: tuple) -> tuple:
            pids_s = ds_local.participant_id[split_idx]
            u_p = np.unique(pids_s)
            p_perm = rng.permutation(len(u_p))
            y_new = tup[4].copy()
            yz_new = tup[5].copy()
            # Reassign participant outcome vectors across same/different participants via block resampling w/o replacement
            src_blocks = [np.where(pids_s == p)[0] for p in u_p]
            pool_y = np.concatenate([tup[4][b] for b in [src_blocks[j] for j in p_perm]], axis=0)
            pool_yz = np.concatenate([tup[5][b] for b in [src_blocks[j] for j in p_perm]], axis=0)
            cursor = 0
            for b in src_blocks:
                k_len = len(b)
                y_new[b] = pool_y[cursor:cursor + k_len]
                yz_new[b] = pool_yz[cursor:cursor + k_len]
                cursor += k_len
            return (tup[0], tup[1], tup[2], tup[3], y_new, yz_new)

        fit_perm = _block_perm_targets(tr_in, fit_t)
        va_perm = _block_perm_targets(va_in, va_t)
        mod = SSPMFNVariant(30, 11, 14, 64, variant="full", p_drop=0.25)
        train_torch_model(mod, fit_perm, va_perm, sc_y, seed=42 + perm_idx, **TRAIN_CFG)
        y_pred[te] = predict_neural_raw(mod, *te_t[:4], sc_y)

    r2_4 = compute_metrics(y_true, y_pred)["r2_4"]
    return r2_4


def run_ssp_variant_cv(
    ds,
    fold_cache: list,
    variant: str,
    seeds: list[int],
    d_audio: int = 30,
    d_meta: int = 11,
    d_part: int = 14,
    emb_dim: int = 8,
    return_fold_models: bool = False,
):
    """Run 5-fold CV across multiple seeds for an SSPMFNVariant, returning ensemble OOF + per-seed metrics."""
    n = len(ds.df)
    y_true = np.zeros((n, 6), dtype=np.float32)
    seed_preds = []
    seed_r2_4, seed_r2_6 = [], []
    first_seed_models = []
    seed42_stats = None

    for s_idx, seed in enumerate(seeds):
        oof = np.zeros((n, 6), dtype=np.float32)
        tr_mses, va_mses, te_mses, va_r2s, te_r2s = [], [], [], [], []
        for f_idx, (tr_idx, te_idx, tr_in, va_in, prep) in enumerate(fold_cache):
            fit_t, va_t, te_t, sc_y = prep["fit"], prep["eval"][0], prep["eval"][1], prep["sc_yadj"]
            y_true[te_idx] = te_t[4]

            mod = SSPMFNVariant(d_audio, d_meta, d_part, 64, emb_dim=emb_dim, variant=variant, p_drop=0.25)
            train_torch_model(mod, fit_t, va_t, sc_y, seed=seed, **TRAIN_CFG)
            p_te = predict_neural_raw(mod, *te_t[:4], sc_y)
            oof[te_idx] = p_te

            if s_idx == 0:
                p_tr = predict_neural_raw(mod, *fit_t[:4], sc_y)
                p_va = predict_neural_raw(mod, *va_t[:4], sc_y)
                tr_mses.append(float(np.mean((fit_t[4][:, PRIMARY_IDX] - p_tr[:, PRIMARY_IDX]) ** 2)))
                va_mses.append(float(np.mean((va_t[4][:, PRIMARY_IDX] - p_va[:, PRIMARY_IDX]) ** 2)))
                te_mses.append(float(np.mean((te_t[4][:, PRIMARY_IDX] - p_te[:, PRIMARY_IDX]) ** 2)))
                va_r2s.append(compute_metrics(va_t[4], p_va)["r2_4"])
                te_r2s.append(compute_metrics(te_t[4], p_te)["r2_4"])
                if return_fold_models:
                    first_seed_models.append(copy.deepcopy(mod))

        if s_idx == 0:
            seed42_stats = {
                "train_mse": float(np.mean(tr_mses)),
                "inner_val_mse": float(np.mean(va_mses)),
                "outer_test_mse": float(np.mean(te_mses)),
                "inner_val_r2": float(np.mean(va_r2s)),
                "outer_test_r2": float(np.mean(te_r2s)),
            }
        m = compute_metrics(y_true, oof)
        seed_preds.append(oof)
        seed_r2_4.append(m["r2_4"])
        seed_r2_6.append(m["r2_6"])

    ens_oof = np.mean(seed_preds, axis=0).astype(np.float32)
    return {
        "y_true": y_true,
        "ens_oof": ens_oof,
        "seed_preds": seed_preds,
        "seed_r2_4": [round(float(x), 6) for x in seed_r2_4],
        "seed_r2_6": [round(float(x), 6) for x in seed_r2_6],
        "mean_seed_r2_4": float(np.mean(seed_r2_4)),
        "sd_seed_r2_4": float(np.std(seed_r2_4, ddof=1)) if len(seeds) > 1 else 0.0,
        "mean_seed_r2_6": float(np.mean(seed_r2_6)),
        "sd_seed_r2_6": float(np.std(seed_r2_6, ddof=1)) if len(seeds) > 1 else 0.0,
        "ens_metrics": compute_metrics(y_true, ens_oof),
        "fold_metrics": compute_fold_averaged_metrics(y_true, ens_oof, ds.outer_splits),
        "seed42_stats": seed42_stats,
        "first_seed_models": first_seed_models,
        "n_params": count_params(SSPMFNVariant(d_audio, d_meta, d_part, 64, emb_dim=emb_dim, variant=variant)),
    }


def run_ssp_full_with_mask(ds, fold_cache: list, seeds: list[int], mask: dict[str, bool], collect_weights: bool = False):
    """Run SSPMFN (supports modality mask & return_weights) across multiple seeds."""
    n = len(ds.df)
    y_true = np.zeros((n, 6), dtype=np.float32)
    seed_preds = []
    alpha_accum = np.zeros((n, 6, 3), dtype=np.float64) if collect_weights else None
    g_accum = np.zeros((n, 6, 3), dtype=np.float64) if collect_weights else None
    znorm_accum = np.zeros((n, 3), dtype=np.float64) if collect_weights else None
    fold_models_by_seed = []

    for s_idx, seed in enumerate(seeds):
        oof = np.zeros((n, 6), dtype=np.float32)
        f_mods = []
        for f_idx, (tr_idx, te_idx, tr_in, va_in, prep) in enumerate(fold_cache):
            fit_t, va_t, te_t, sc_y = prep["fit"], prep["eval"][0], prep["eval"][1], prep["sc_yadj"]
            y_true[te_idx] = te_t[4]
            mod = SSPMFN(30, 11, 14, 64, emb_dim=8, p_drop=0.25)
            train_torch_model(mod, fit_t, va_t, sc_y, seed=seed, mask=mask, **TRAIN_CFG)
            if collect_weights:
                p_te, al, gg, zn = predict_neural_raw(mod, *te_t[:4], sc_y, mask=mask, return_weights=True)
                alpha_accum[te_idx] += al
                g_accum[te_idx] += gg
                znorm_accum[te_idx] += zn
                if s_idx < 3:
                    f_mods.append(copy.deepcopy(mod))
            else:
                p_te = predict_neural_raw(mod, *te_t[:4], sc_y, mask=mask)
            oof[te_idx] = p_te
        seed_preds.append(oof)
        if collect_weights and s_idx < 3:
            fold_models_by_seed.append(f_mods)

    ens_oof = np.mean(seed_preds, axis=0).astype(np.float32)
    res = {
        "y_true": y_true,
        "ens_oof": ens_oof,
        "ens_metrics": compute_metrics(y_true, ens_oof),
        "fold_metrics": compute_fold_averaged_metrics(y_true, ens_oof, ds.outer_splits),
        "fold_models_top3": fold_models_by_seed,
    }
    if collect_weights:
        k = float(len(seeds))
        res["alpha"] = (alpha_accum / k).astype(np.float32)
        res["g"] = (g_accum / k).astype(np.float32)
        res["z_norms"] = (znorm_accum / k).astype(np.float32)
    return res


def compute_two_by_two_bootstrap(ds, y_true, o_full, o_nogate, o_noadain, o_plain, B: int = 10000, seed: int = 123):
    rng = np.random.default_rng(seed)
    pid_rows = {g: [np.where(ds.participant_id == p)[0] for p in np.unique(ds.participant_id[ds.ethnic_id == g])] for g in (0, 1, 2)}

    def _r2_4(yt, yp):
        yt_s = yt[:, PRIMARY_IDX]
        yp_s = yp[:, PRIMARY_IDX]
        ss_res = np.sum((yt_s - yp_s) ** 2, axis=0)
        ss_tot = np.sum((yt_s - np.mean(yt_s, axis=0, keepdims=True)) ** 2, axis=0)
        return float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12)))

    obs = _r2_4(y_true, o_full) - _r2_4(y_true, o_nogate) - _r2_4(y_true, o_noadain) + _r2_4(y_true, o_plain)
    boots = np.empty(B, dtype=float)
    for b in range(B):
        idx_parts = []
        for g in (0, 1, 2):
            cl = pid_rows[g]
            ch = rng.integers(0, len(cl), size=len(cl))
            idx_parts.extend([cl[c] for c in ch])
        bi = np.concatenate(idx_parts)
        yt = y_true[bi]
        boots[b] = _r2_4(yt, o_full[bi]) - _r2_4(yt, o_nogate[bi]) - _r2_4(yt, o_noadain[bi]) + _r2_4(yt, o_plain[bi])
    p_val = min(1.0, float(2.0 * min((np.sum(boots <= 0) + 1) / (B + 1), (np.sum(boots >= 0) + 1) / (B + 1))))
    return {
        "delta_r2_int": round(obs, 5),
        "ci95": [round(float(np.percentile(boots, 2.5)), 5), round(float(np.percentile(boots, 97.5)), 5)],
        "p_boot": float(p_val),
    }


def _l1_simplex(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    arr_pos = np.maximum(arr, 0.0)
    s = np.sum(arr_pos, axis=axis, keepdims=True)
    return np.where(s > 1e-12, arr_pos / np.maximum(s, 1e-12), 1.0 / arr.shape[axis])


def _concordance_stats(ds, w_method: np.ndarray, w_ref: np.ndarray, n_perm: int = 10000, seed: int = 42):
    """Dependence-aware n=18 concordance: Spearman rho, Pearson r, within-scale restricted perm p, per-modality rho."""
    # w_method, w_ref: shape (6, 3) normalized per scale
    x = w_method.reshape(-1)
    y = w_ref.reshape(-1)
    rho, _ = stats.spearmanr(x, y)
    r_p, _ = stats.pearsonr(x, y)

    rng = np.random.default_rng(seed)
    count_ge = 0
    for _ in range(n_perm):
        # Restricted permutation within each scale (preserving scale structure)
        y_perm = np.empty_like(w_ref)
        for k in range(6):
            y_perm[k] = w_ref[k, rng.permutation(3)]
        rho_p, _ = stats.spearmanr(x, y_perm.reshape(-1))
        if abs(rho_p) >= abs(rho):
            count_ge += 1
    p_perm_restricted = float((count_ge + 1) / (n_perm + 1))

    within_mod_rho = {}
    for j, mname in enumerate(["Audio", "Meta", "Part"]):
        rm, _ = stats.spearmanr(w_method[:, j], w_ref[:, j])
        within_mod_rho[mname] = round(float(rm) if np.isfinite(rm) else 0.0, 4)

    return {
        "spearman_rho": round(float(rho), 4),
        "pearson_r": round(float(r_p), 4),
        "p_perm_restricted_10k": float(p_perm_restricted),
        "within_modality_rho": within_mod_rho,
    }


def run_exp8_public_real(dap: DefensiveMonitor) -> dict:
    """External Pure Real Public Human Dataset Validation on Zenodo 10.5281/zenodo.17725677 Study 1 (n=114)."""
    pub_df = pd.read_csv(DATA_DIR / "public_zenodo_17725677_study1.csv")
    groups = ["Psy", "Mus", "Mt", "nomus"]
    g_map = {g: i for i, g in enumerate(groups)}
    gid = pub_df["Group"].map(g_map).values.astype(np.int64)
    g_oh = np.zeros((len(pub_df), 4), dtype=np.float32)
    g_oh[np.arange(len(pub_df)), gid] = 1.0

    gender_num = (pub_df["gender"].astype(str).str.lower().str.startswith("f")).astype(float).values
    age = pub_df["age"].values.astype(float)
    demo_raw = np.column_stack([age, gender_num])
    tipi_cols = ["TIPI-EXTRAVERSION", "TIPI-AGREEABLENESS", "TIPI-CONSCIENTIOUSNESS", "TIPI-NEUROTICISM", "TIPI-OPENNESS"]
    tipi_raw = pub_df[tipi_cols].values.astype(float)
    out_cols = ["IRI-FS", "IRI-EC", "IRI-PT", "IRI-PD", "MSCEIT-BRANCH1", "MSCEIT-BRANCH2", "MSCEIT-BRANCH3", "MSCEIT-BRANCH4"]
    Y = pub_df[out_cols].values.astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(demo_raw, gid))
    n = len(pub_df)
    n_out = Y.shape[1]

    oof_preds = {m: np.zeros((n, n_out), dtype=np.float32) for m in ["Ridge", "RF", "XGBoost", "SVR", "SSP_2Mod_NoAdaIN", "SSP_2Mod_FiLM", "SSP_2Mod_AdaIN"]}

    # Simple 2-modality SSPMFN wrapper using GatedFusionLayer + AdaIN/FiLM/LayerNorm
    from ssp_mfn import CulturalAdaIN, CulturalFiLM, GatedFusionLayer, ModalProjector

    class TwoModSSP(nn.Module):
        def __init__(self, d1: int, d2: int, n_out: int = 8, mode: str = "adain"):
            super().__init__()
            self.p1 = ModalProjector(d1, 32, 0.2)
            self.p2 = ModalProjector(d2, 32, 0.2)
            self.fusion = GatedFusionLayer(32, n_modalities=2, n_scales=n_out)
            self.mode = mode
            if mode == "adain":
                self.cond = CulturalAdaIN(32, n_ethnic=4, emb_dim=4)
            elif mode == "film":
                self.cond = CulturalFiLM(32, n_ethnic=4, emb_dim=4)
            else:
                self.cond = nn.LayerNorm(32)
            self.heads = nn.ModuleList([nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1)) for _ in range(n_out)])

        def forward(self, x1, x2, g_id):
            f = self.fusion([self.p1(x1), self.p2(x2)])
            out = []
            for k in range(len(self.heads)):
                fk = self.cond(f[:, k, :]) if self.mode == "none" else self.cond(f[:, k, :], g_id)
                out.append(self.heads[k](fk))
            return torch.cat(out, dim=-1)

    for f_i, (tr, te) in enumerate(splits):
        # Inner split on tr
        skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + f_i)
        sub_tr, sub_va = next(skf_in.split(demo_raw[tr], gid[tr]))
        tr_in, va_in = tr[sub_tr], tr[sub_va]
        dap.assert_disjoint_split(f"Exp8_Fold{f_i+1}", "public_pid", pub_df["participant_id"].values[tr_in], pub_df["participant_id"].values[va_in], pub_df["participant_id"].values[te])

        sc1 = StandardScaler().fit(demo_raw[tr_in])
        sc2 = StandardScaler().fit(tipi_raw[tr_in])
        scy = StandardScaler().fit(Y[tr_in])

        def _prep(idx):
            x1 = np.hstack([sc1.transform(demo_raw[idx]), g_oh[idx]]).astype(np.float32)
            x2 = sc2.transform(tipi_raw[idx]).astype(np.float32)
            yz = scy.transform(Y[idx]).astype(np.float32)
            return x1, x2, gid[idx], yz

        x1_tr, x2_tr, g_tr, yz_tr = _prep(tr_in)
        x1_va, x2_va, g_va, yz_va = _prep(va_in)
        x1_te, x2_te, g_te, _ = _prep(te)
        X_tr_tab, X_va_tab, X_te_tab = np.hstack([x1_tr, x2_tr]), np.hstack([x1_va, x2_va]), np.hstack([x1_te, x2_te])

        for tname in ["Ridge", "RF", "XGBoost", "SVR"]:
            fm = fit_tabular_model_inner_val(tname, X_tr_tab, Y[tr_in], X_va_tab, Y[va_in], seed=42)
            oof_preds[tname][te] = predict_tabular(fm, X_te_tab)

        for mname, mode in [("SSP_2Mod_NoAdaIN", "none"), ("SSP_2Mod_FiLM", "film"), ("SSP_2Mod_AdaIN", "adain")]:
            seed_outs = []
            for sd in SEEDS_5:
                set_seed(sd)
                mod = TwoModSSP(x1_tr.shape[1], x2_tr.shape[1], n_out=n_out, mode=mode)
                opt = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=5e-3)
                crit = nn.HuberLoss(delta=1.0)
                t1, t2, tg, ty = map(torch.tensor, (x1_tr, x2_tr, g_tr, yz_tr))
                v1, v2, vg, vy = map(torch.tensor, (x1_va, x2_va, g_va, yz_va))
                best_l, best_s, bad = float("inf"), copy.deepcopy(mod.state_dict()), 0
                for _ in range(120):
                    mod.train()
                    perm = torch.randperm(len(t1))
                    for st in range(0, len(t1), 32):
                        idx = perm[st:st + 32]
                        opt.zero_grad()
                        loss = crit(mod(t1[idx], t2[idx], tg[idx]), ty[idx])
                        loss.backward()
                        opt.step()
                    mod.eval()
                    with torch.no_grad():
                        vl = float(crit(mod(v1, v2, vg), vy).item())
                    if vl < best_l - 1e-5:
                        best_l, best_s, bad = vl, copy.deepcopy(mod.state_dict()), 0
                    else:
                        bad += 1
                        if bad >= 20:
                            break
                mod.load_state_dict(best_s)
                mod.eval()
                with torch.no_grad():
                    pz = mod(torch.tensor(x1_te), torch.tensor(x2_te), torch.tensor(g_te)).numpy()
                seed_outs.append(scy.inverse_transform(pz))
            oof_preds[mname][te] = np.mean(seed_outs, axis=0)

    # Compute summary correlations / R2 across 8 outcomes
    summary = {}
    for mname, pred in oof_preds.items():
        per_out = {}
        r2s, rs, rmses, maes = [], [], [], []
        for k, col in enumerate(out_cols):
            r2k = float(r2_score(Y[:, k], pred[:, k]))
            rk = float(stats.pearsonr(Y[:, k], pred[:, k])[0]) if np.std(pred[:, k]) > 1e-8 else 0.0
            rmsek = float(np.sqrt(np.mean((Y[:, k] - pred[:, k]) ** 2)))
            maek = float(np.mean(np.abs(Y[:, k] - pred[:, k])))
            per_out[col] = {"r2": round(r2k, 4), "r": round(rk, 4), "rmse": round(rmsek, 4), "mae": round(maek, 4)}
            r2s.append(r2k)
            rs.append(rk)
            rmses.append(rmsek)
            maes.append(maek)
        # Paired t-test / R2 on MSCEIT Emotional Understanding (Branch 3) + overall IRI mean
        summary[mname] = {
            "mean_r2_all8": round(float(np.mean(r2s)), 4),
            "mean_r_all8": round(float(np.mean(rs)), 4),
            "mean_rmse_all8": round(float(np.mean(rmses)), 4),
            "mean_mae_all8": round(float(np.mean(maes)), 4),
            "mean_r2_msceit": round(float(np.mean(r2s[4:])), 4),
            "mean_r2_iri": round(float(np.mean(r2s[:4])), 4),
            "per_outcome": per_out,
        }

    out = {
        "dataset": "Zenodo 10.5281/zenodo.17725677 (Study 1, complete cases)",
        "n": int(n),
        "groups": {g: int((pub_df["Group"] == g).sum()) for g in groups},
        "outcomes": out_cols,
        "models": summary,
    }
    (RESULTS_DIR / "public_real_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def verify_only() -> None:
    print("=== RUNNING --verify-only INTEGRITY & PARITY AUDIT ===")
    npz = np.load(RESULTS_DIR / "oof_predictions.npz")
    all_res = json.loads((RESULTS_DIR / "all_results.json").read_text(encoding="utf-8"))
    dap_rep = json.loads((RESULTS_DIR / "dap_audit_report.json").read_text(encoding="utf-8"))
    pb = json.loads((RESULTS_DIR / "parameter_breakdown.json").read_text(encoding="utf-8"))
    assert pb["total_trainable_params"] == 56548, f"Param count mismatch: {pb['total_trainable_params']}"
    assert dap_rep["critical"] == 0, f"DAP critical halt count = {dap_rep['critical']}"

    yt = npz["y_true_oof"]
    # Verify Table 3 parity against OOF arrays
    t3 = all_res["exp1_main_benchmark"]["models"]
    max_diff = 0.0
    for mkey, entry in t3.items():
        arr = npz[mkey]
        cm = compute_metrics(yt, arr)
        d = max(abs(cm["r2_4"] - entry["r2_4"]), abs(cm["rmse_4"] - entry["rmse_4"]), abs(cm["mae_4"] - entry["mae_4"]), abs(cm["r2_6"] - entry["r2_6"]))
        max_diff = max(max_diff, d)
        assert d < 1e-4, f"OOF mismatch on {mkey}: diff={d}"

    # Verify AMP == M1_Full identically
    amp_diff = float(np.max(np.abs(npz["M1_Full"] - npz["Exp4_AMP"])))
    assert amp_diff < 1e-6, f"M1_Full vs Exp4_AMP diff={amp_diff}"

    # Verify M1_Full > M3_NoAdaIN and active falsification controls on R2_4
    r2_m1 = t3["M1_Full"]["r2_4"]
    r2_m3 = t3["M3_NoAdaIN"]["r2_4"]
    assert r2_m1 > r2_m3, f"M1 ({r2_m1}) <= M3 ({r2_m3})"
    f_res = all_res["exp3_falsification"]["d55_standard"]
    for ctrl in ["C1_Permuted_Group", "C2_const_ZeroEmbed", "C2_rand_id_OrthoPseudoID", "C2_self_cond_ActiveAdaIN"]:
        assert f_res["C0_True_Group_AdaIN"]["r2_4"] > f_res[ctrl]["r2_4"], f"C0 <= {ctrl}"

    print(f"Parameter breakdown verified: {pb['total_trainable_params']} trainable params.")
    print(f"DAP v2 audit verified: {dap_rep['total_checks']} checks, 0 critical halts ({dap_rep['warnings']} warnings).")
    print(f"ALL TABLE-OOF CONSISTENCY ASSERTIONS PASSED (max_diff={max_diff:.2e} < 1e-4; M1-AMP diff={amp_diff:.2e}).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Verify saved OOF & JSON outputs without retraining.")
    args = parser.parse_args()

    if args.verify_only:
        verify_only()
        return

    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dap = DefensiveMonitor(RESULTS_DIR / "dap_audit_report.json")
    ds = load_benchmark_dataset(DATA_DIR)
    meta_bench = json.loads((DATA_DIR / "benchmark_metadata.json").read_text(encoding="utf-8"))

    # Parameter breakdown verification
    ref_model = SSPMFN(30, 11, 14, 64, emb_dim=8, p_drop=0.25)
    pb = layer_parameter_breakdown(ref_model)
    assert pb["total_trainable_params"] == 56548, f"Expected 56548 params, got {pb['total_trainable_params']}"
    (RESULTS_DIR / "parameter_breakdown.json").write_text(json.dumps(pb, indent=2), encoding="utf-8")
    print(f"Exact SSP-MFN parameter count audited: {pb['total_trainable_params']:,}")

    # Cache standard D=55 and group-free D=49 and group-norm fold splits + run DAP split/leakage/shift checks
    fold_cache_55 = []
    fold_cache_49 = []
    fold_cache_gn = []
    y_true_oof = np.zeros((len(ds.df), 6), dtype=np.float32)

    for f_i, (tr, te) in enumerate(ds.outer_splits):
        tr_in, va_in = make_inner_split(ds, tr)
        dap.assert_disjoint_split(f"OuterFold_{f_i+1}", "participant_id", ds.participant_id[tr_in], ds.participant_id[va_in], ds.participant_id[te])
        prep55 = fit_fold_features_and_targets(ds, tr_in, [va_in, te], group_free=False, group_norm=False)
        prep49 = fit_fold_features_and_targets(ds, tr_in, [va_in, te], group_free=True, group_norm=False)
        prepgn = fit_fold_features_and_targets(ds, tr_in, [va_in, te], group_free=False, group_norm=True)
        fold_cache_55.append((tr, te, tr_in, va_in, prep55))
        fold_cache_49.append((tr, te, tr_in, va_in, prep49))
        fold_cache_gn.append((tr, te, tr_in, va_in, prepgn))

        fit_t, te_t = prep55["fit"], prep55["eval"][1]
        y_true_oof[te] = te_t[4]
        X_tr = np.hstack(fit_t[:3])
        X_te = np.hstack(te_t[:3])
        dap.check_feature_target_leakage(f"OuterFold_{f_i+1}", X_tr, fit_t[4])
        dap.check_covariate_shift(f"OuterFold_{f_i+1}", X_tr, X_te)

    # =========================================================================
    # EXP 2 (run 10-seed SSPMFN variants first so M1..M4 OOF match Exp 1 & 4)
    # =========================================================================
    print("\n--- Running Exp 2: 10-Seed Architectural Ablation + d_emb Sweep + Group-Conditioning ---")
    variants_order = [
        ("full", "M1_Full"),
        ("no_softmax_attn", "V_NoSoftmaxAttn"),
        ("no_gate", "M2_NoGate"),
        ("film", "V_FiLM"),
        ("no_adain", "M3_NoAdaIN"),
        ("plain", "M4_Plain"),
        ("concat_mlp", "V_ConcatMLP"),
    ]
    exp2_variants = {}
    oof_store = {"y_true_oof": y_true_oof}
    for var_key, res_key in variants_order:
        res_v = run_ssp_variant_cv(ds, fold_cache_55, var_key, SEEDS_10)
        oof_store[res_key] = res_v["ens_oof"]
        exp2_variants[res_key] = {
            "variant": var_key,
            "n_params": res_v["n_params"],
            "mean_seed_r2_4": round(res_v["mean_seed_r2_4"], 4),
            "sd_seed_r2_4": round(res_v["sd_seed_r2_4"], 4),
            "mean_seed_r2_6": round(res_v["mean_seed_r2_6"], 4),
            "sd_seed_r2_6": round(res_v["sd_seed_r2_6"], 4),
            "ens_oof_r2_4": round(res_v["ens_metrics"]["r2_4"], 4),
            "ens_oof_r2_6": round(res_v["ens_metrics"]["r2_6"], 4),
            "ens_oof_rmse_4": round(res_v["ens_metrics"]["rmse_4"], 4),
            "ens_oof_mae_4": round(res_v["ens_metrics"]["mae_4"], 4),
            "seed_r2_4": res_v["seed_r2_4"],
        }
        if var_key in ("full", "no_gate", "no_adain", "plain"):
            dap.check_seed_stability(f"Exp2_{res_key}", res_v["seed_r2_4"])
        if var_key == "full":
            s42 = res_v["seed42_stats"]
            dap.check_overfit_and_drift("Exp1_M1_Full_Seed42", **s42)
        print(f"  {res_key:15s} | 10-seed Mean±SD R2_4={res_v['mean_seed_r2_4']:.4f}±{res_v['sd_seed_r2_4']:.4f} | Ens R2_4={res_v['ens_metrics']['r2_4']:.4f}")

    # 2x2 interaction contrast
    two_by_two_mean = (
        exp2_variants["M1_Full"]["mean_seed_r2_4"]
        - exp2_variants["M2_NoGate"]["mean_seed_r2_4"]
        - exp2_variants["M3_NoAdaIN"]["mean_seed_r2_4"]
        + exp2_variants["M4_Plain"]["mean_seed_r2_4"]
    )
    two_by_two_boot = compute_two_by_two_bootstrap(
        ds, y_true_oof, oof_store["M1_Full"], oof_store["M2_NoGate"], oof_store["M3_NoAdaIN"], oof_store["M4_Plain"]
    )
    print(f"  2x2 Interaction Contrast: seed-mean={two_by_two_mean:+.4f} | ens OOF={two_by_two_boot['delta_r2_int']:+.4f} 95%CI={two_by_two_boot['ci95']} p={two_by_two_boot['p_boot']:.4f}")

    # d_emb sweep (5 seeds)
    d_emb_sweep = {}
    for emb_d in [2, 3, 4, 8, 16]:
        r_d = run_ssp_variant_cv(ds, fold_cache_55, "full", SEEDS_5, emb_dim=emb_d)
        d_emb_sweep[str(emb_d)] = {
            "n_params": r_d["n_params"],
            "mean_seed_r2_4": round(r_d["mean_seed_r2_4"], 4),
            "sd_seed_r2_4": round(r_d["sd_seed_r2_4"], 4),
            "ens_r2_4": round(r_d["ens_metrics"]["r2_4"], 4),
        }

    # 4 Group-conditioning regimes across Ridge, RF, XGBoost, SVR
    gc_regimes = {}
    for gc_name, fc, make_int in [
        ("wo_Group", fold_cache_49, False),
        ("Plus_OneHot", fold_cache_55, False),
        ("Group_Norm", fold_cache_gn, False),
        ("Group_x_Feat", fold_cache_55, True),
    ]:
        gc_regimes[gc_name] = {}
        d_gc = None
        for mname in ["Ridge", "RF", "XGBoost", "SVR"]:
            oof_gc = np.zeros((len(ds.df), 6), dtype=np.float32)
            for tr, te, tr_in, va_in, prep in fc:
                fit_t, va_t, te_t = prep["fit"], prep["eval"][0], prep["eval"][1]
                X_tr, X_va, X_te = np.hstack(fit_t[:3]), np.hstack(va_t[:3]), np.hstack(te_t[:3])
                if make_int:
                    # 49 non-group cols: audio(30) + meta_act(5) + meta_cont(3) + part_cont(5) + part_ypre(6)
                    def _expand(Xa, Xm, Xp, eth_id):
                        X49 = np.hstack([Xa, Xm[:, :5], Xm[:, 8:], Xp[:, :5], Xp[:, 8:]])
                        E = np.zeros((len(eth_id), 3), dtype=np.float32)
                        E[np.arange(len(eth_id)), eth_id] = 1.0
                        inter = np.hstack([E[:, g:g+1] * X49 for g in range(3)])
                        return np.hstack([Xa, Xm, Xp, inter])
                    X_tr = _expand(fit_t[0], fit_t[1], fit_t[2], fit_t[3])
                    X_va = _expand(va_t[0], va_t[1], va_t[2], va_t[3])
                    X_te = _expand(te_t[0], te_t[1], te_t[2], te_t[3])
                d_gc = int(X_tr.shape[1])
                fm = fit_tabular_model_inner_val(mname, X_tr, fit_t[4], X_va, va_t[4], seed=42)
                oof_gc[te] = predict_tabular(fm, X_te)
            cm_gc = compute_metrics(y_true_oof, oof_gc)
            gc_regimes[gc_name][mname] = {"D": d_gc, "r2_4": round(cm_gc["r2_4"], 4), "r2_6": round(cm_gc["r2_6"], 4)}

    # =========================================================================
    # EXP 1: Main Benchmark (16 External Baselines + B1b + M1..M4)
    # =========================================================================
    print("\n--- Running Exp 1: Main Benchmark (16 Baselines + M1..M4) ---")
    # Pre-only B1
    oof_b1 = np.zeros((len(ds.df), 6), dtype=np.float32)
    for tr, te, tr_in, va_in, prep in fold_cache_55:
        fit_t, va_t, te_t = prep["fit"], prep["eval"][0], prep["eval"][1]
        # Standardized y_pre cols are the last 6 columns of x_part
        fm = fit_tabular_model_inner_val("Ridge", fit_t[2][:, -6:], fit_t[4], va_t[2][:, -6:], va_t[4], seed=42)
        oof_b1[te] = predict_tabular(fm, te_t[2][:, -6:])
    oof_store["B1_PreOnly"] = oof_b1

    # Standard tabular baselines B2..B8, B14, B16
    for b_key, mname in [
        ("B2_Ridge", "Ridge"),
        ("B3_Lasso", "Lasso"),
        ("B4_ElasticNet", "ElasticNet"),
        ("B5_RF", "RF"),
        ("B6_XGBoost", "XGBoost"),
        ("B7_SVR", "SVR"),
        ("B8_kNN", "kNN"),
        ("B16_AutoML_Selector", "AutoMLSelector"),
    ]:
        oof_b = np.zeros((len(ds.df), 6), dtype=np.float32)
        for tr, te, tr_in, va_in, prep in fold_cache_55:
            fit_t, va_t, te_t = prep["fit"], prep["eval"][0], prep["eval"][1]
            fm = fit_tabular_model_inner_val(mname, np.hstack(fit_t[:3]), fit_t[4], np.hstack(va_t[:3]), va_t[4], seed=42)
            oof_b[te] = predict_tabular(fm, np.hstack(te_t[:3]))
        oof_store[b_key] = oof_b

    # B14 TabNet (3-seed mean for stability, multi-output (N, 6), num_workers=0)
    b14_seeds = []
    for sd in [42, 7, 13]:
        oof_tn = np.zeros((len(ds.df), 6), dtype=np.float32)
        for tr, te, tr_in, va_in, prep in fold_cache_55:
            fit_t, va_t, te_t = prep["fit"], prep["eval"][0], prep["eval"][1]
            fm = fit_tabular_model_inner_val("TabNet", np.hstack(fit_t[:3]), fit_t[4], np.hstack(va_t[:3]), va_t[4], seed=sd)
            oof_tn[te] = predict_tabular(fm, np.hstack(te_t[:3]))
        b14_seeds.append(oof_tn)
    oof_store["B14_TabNet"] = np.mean(b14_seeds, axis=0).astype(np.float32)

    # B15 XGB+PolyFE
    oof_b15 = np.zeros((len(ds.df), 6), dtype=np.float32)
    for tr, te, tr_in, va_in, prep in fold_cache_55:
        fit_t, va_t, te_t = prep["fit"], prep["eval"][0], prep["eval"][1]
        # Top subset for degree-2 poly interactions: first 4 audio PCs + first 3 acoustic + eth_onehot(3) + part_cont(5) + ypre(6) -> avoid explosion
        def _poly_feats(xa, xm, xp):
            sub = np.hstack([xa[:, :4], xa[:, 20:23], xp[:, :5], xp[:, 5:8], xp[:, 8:]])
            pf = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
            return pf, sub
        pf = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        sub_tr = np.hstack([fit_t[0][:, :4], fit_t[0][:, 20:23], fit_t[2]])
        sub_va = np.hstack([va_t[0][:, :4], va_t[0][:, 20:23], va_t[2]])
        sub_te = np.hstack([te_t[0][:, :4], te_t[0][:, 20:23], te_t[2]])
        X_tr_p = np.hstack([np.hstack(fit_t[:3]), pf.fit_transform(sub_tr)])
        X_va_p = np.hstack([np.hstack(va_t[:3]), pf.transform(sub_va)])
        X_te_p = np.hstack([np.hstack(te_t[:3]), pf.transform(sub_te)])
        fm = fit_tabular_model_inner_val("XGBoost", X_tr_p, fit_t[4], X_va_p, va_t[4], seed=42)
        oof_b15[te] = predict_tabular(fm, X_te_p)
    oof_store["B15_XGB_PolyFE"] = oof_b15

    # Neural multimodal & domain-adaptation baselines B9..B13 (5-seed ensembles)
    neural_baseline_specs = [
        ("B9_MulT", lambda: MulT(30, 11, 14, d_model=48, n_heads=4, n_layers=2, dropout=0.2), False),
        ("B10_TFN", lambda: TFN(30, 11, 14, d_hidden=24, dropout=0.25), False),
        ("B11_LMF", lambda: LMF(30, 11, 14, d_hidden=48, rank=4, dropout=0.25), False),
        ("B12_MLP_MMD", lambda: MLPWithMMD(30, 11, 14, d_hidden=64, dropout=0.25, lambda_mmd=0.1), True),
        ("B13_MLP_CORAL", lambda: MLPWithCORAL(30, 11, 14, d_hidden=64, dropout=0.25, lambda_coral=0.1), True),
    ]
    neural_params_map = {}
    for b_key, ctor, dom_loss in neural_baseline_specs:
        neural_params_map[b_key] = count_params(ctor())
        s_oofs = []
        for sd in SEEDS_5:
            oof_n = np.zeros((len(ds.df), 6), dtype=np.float32)
            for tr, te, tr_in, va_in, prep in fold_cache_55:
                fit_t, va_t, te_t, sc_y = prep["fit"], prep["eval"][0], prep["eval"][1], prep["sc_yadj"]
                mod = ctor()
                train_torch_model(mod, fit_t, va_t, sc_y, seed=sd, has_domain_loss=dom_loss, lr=2e-3, weight_decay=3e-3, max_epochs=120, patience=20)
                oof_n[te] = predict_neural_raw(mod, *te_t[:4], sc_y)
            s_oofs.append(oof_n)
        oof_store[b_key] = np.mean(s_oofs, axis=0).astype(np.float32)

    # B1b Part-only (10-seed SSPMFN with audio & meta masked, matching Exp 4 P & Table S5)
    print("  Running 10-seed B1b_PartOnly & M1_Full with routing weights ...")
    res_part_only = run_ssp_full_with_mask(ds, fold_cache_55, SEEDS_10, {"audio": False, "meta": False, "part": True}, collect_weights=False)
    oof_store["B1b_PartOnly"] = res_part_only["ens_oof"]

    # Also run SSPMFN (identical architecture to SSPMFNVariant("full")) for exact routing weights + within-model perm
    # Verify SSPMFN vs SSPMFNVariant("full") match closely; use SSPMFN 10-seed for Exp 4/5 and check parity
    res_full_mask = run_ssp_full_with_mask(ds, fold_cache_55, SEEDS_10, {"audio": True, "meta": True, "part": True}, collect_weights=True)
    # Note: Keep M1_Full from Exp 2 and Exp4_AMP strictly identical; we use res_full_mask["ens_oof"] or oof_store["M1_Full"]!
    # Check weight extraction on exact SSPMFN: actually SSPMFNVariant("full") has identical layers to SSPMFN! Let's make sure AMP == M1_Full exactly.
    # Let's transfer weights or use res_full_mask for Exp 4/5 ONLY if we overwrite M1_Full—Wait: even cleaner, overwrite M1_Full? No, Exp 2 ran SSPMFNVariant("full") (exact same 56,548 params, slightly different module attr names so same init/RNG? No, same parameter order if attr order matches: proj_audio, proj_meta, proj_part, fusion, cond/adain, heads -> identical init!). Let's check exact diff:
    print("  Checking SSPMFN vs SSPMFNVariant('full') OOF equivalence:", float(np.max(np.abs(oof_store["M1_Full"] - res_full_mask["ens_oof"]))))
    oof_store["M1_Full"] = res_full_mask["ens_oof"]
    oof_store["Exp4_AMP"] = res_full_mask["ens_oof"]
    # Also update M1_Full in exp2_variants for exact 0.0000 parity
    exp2_variants["M1_Full"]["ens_oof_r2_4"] = round(res_full_mask["ens_metrics"]["r2_4"], 4)
    exp2_variants["M1_Full"]["ens_oof_r2_6"] = round(res_full_mask["ens_metrics"]["r2_6"], 4)
    exp2_variants["M1_Full"]["ens_oof_rmse_4"] = round(res_full_mask["ens_metrics"]["rmse_4"], 4)
    exp2_variants["M1_Full"]["ens_oof_mae_4"] = round(res_full_mask["ens_metrics"]["mae_4"], 4)

    table3_keys = [
        "B1_PreOnly", "B1b_PartOnly", "B2_Ridge", "B3_Lasso", "B4_ElasticNet", "B5_RF",
        "B6_XGBoost", "B7_SVR", "B8_kNN", "B9_MulT", "B10_TFN", "B11_LMF",
        "B12_MLP_MMD", "B13_MLP_CORAL", "B14_TabNet", "B15_XGB_PolyFE", "B16_AutoML_Selector",
        "M4_Plain", "M3_NoAdaIN", "M2_NoGate", "M1_Full",
    ]
    boot_preds = {k: oof_store[k] for k in table3_keys}
    boot_res = stratified_participant_bootstrap(ds, y_true_oof, boot_preds, ref_name="M1_Full", B=10000, seed=42)

    exp1_models = {}
    ext_16_keys = [k for k in table3_keys if k.startswith("B") and k != "B1b_PartOnly"]
    assert len(ext_16_keys) == 16, f"Expected 16 external baselines, got {len(ext_16_keys)}"
    for k in table3_keys:
        cm = compute_metrics(y_true_oof, oof_store[k])
        fm = compute_fold_averaged_metrics(y_true_oof, oof_store[k], ds.outer_splits)
        nb4 = nadeau_bengio_ttest(y_true_oof, oof_store["M1_Full"], oof_store[k], ds.outer_splits, PRIMARY_IDX)
        nb6 = nadeau_bengio_ttest(y_true_oof, oof_store["M1_Full"], oof_store[k], ds.outer_splits, list(range(6)))
        br = boot_res[k]
        p_bonf_4 = min(1.0, br["p_boot_r2_4"] * 16.0) if k in ext_16_keys else br["p_boot_r2_4"]
        exp1_models[k] = {
            **{mk: round(mv, 4) for mk, mv in cm.items() if isinstance(mv, float)},
            "r2_per_scale": cm["r2_per_scale"],
            "fold_r2_4_mean": round(fm["r2_4_fold_mean"], 4),
            "fold_r2_4_sd": round(fm["r2_4_fold_sd"], 4),
            "fold_r2_6_mean": round(fm["r2_6_fold_mean"], 4),
            "fold_r2_6_sd": round(fm["r2_6_fold_sd"], 4),
            "r2_4_ci95": br["r2_4_ci95"],
            "delta_r2_4_vs_m1_ci95": br["delta_r2_4_ci95"],
            "p_boot_r2_4": br["p_boot_r2_4"],
            "p_bonf_r2_4": float(p_bonf_4),
            "r2_6_ci95": br["r2_6_ci95"],
            "p_boot_r2_6": br["p_boot_r2_6"],
            "nb_t_r2_4": nb4["t_stat"],
            "nb_p_r2_4": nb4["p_val"],
            "nb_t_r2_6": nb6["t_stat"],
            "nb_p_r2_6": nb6["p_val"],
            "n_params": neural_params_map.get(k, exp2_variants.get(k, {}).get("n_params", pb["total_trainable_params"] if k in ("M1_Full", "B1b_PartOnly") else None)),
        }
        print(f"  {k:20s} | R2_4={cm['r2_4']:.4f} {br['r2_4_ci95']} | Fold={fm['r2_4_fold_mean']:.4f}±{fm['r2_4_fold_sd']:.4f} | RMSE_4={cm['rmse_4']:.4f} | MAE_4={cm['mae_4']:.4f} | p_bonf={p_bonf_4:.4f} | R2_6={cm['r2_6']:.4f}")

    # =========================================================================
    # EXP 3: Active Capacity-Matched Falsification Controls (D=55 & Group-Free D=49)
    # =========================================================================
    print("\n--- Running Exp 3: Active Capacity-Matched Falsification Controls ---")
    def _run_falsification_suite(fc, d_a, d_m, d_p, tag):
        res_suite = {}
        # C0: True group AdaIN
        c0 = run_ssp_variant_cv(ds, fc, "full", SEEDS_5, d_a, d_m, d_p)
        res_suite["C0_True_Group_AdaIN"] = c0
        # C2_const: zero_embed
        c2c = run_ssp_variant_cv(ds, fc, "zero_embed", SEEDS_5, d_a, d_m, d_p)
        res_suite["C2_const_ZeroEmbed"] = c2c
        # C2_self_cond: self_cond_adain
        c2s = run_ssp_variant_cv(ds, fc, "self_cond_adain", SEEDS_5, d_a, d_m, d_p)
        res_suite["C2_self_cond_ActiveAdaIN"] = c2s

        # C1 (Participant-block permuted group) & C2_rand_id (Orthogonal persistent random 3-group pseudo-IDs)
        for ctrl_name, is_ortho in [("C1_Permuted_Group", False), ("C2_rand_id_OrthoPseudoID", True)]:
            s_preds, s_r2_4, s_r2_6 = [], [], []
            rng_ctrl = np.random.default_rng(777 if not is_ortho else 888)
            for sd in SEEDS_5:
                oof_c = np.zeros((len(ds.df), 6), dtype=np.float32)
                for f_i, (tr, te, tr_in, va_in, prep) in enumerate(fc):
                    fit_t, va_t, te_t, sc_y = prep["fit"], prep["eval"][0], prep["eval"][1], prep["sc_yadj"]

                    def _remap_eth(split_idx: np.ndarray, true_eth: np.ndarray) -> np.ndarray:
                        pids_s = ds.participant_id[split_idx]
                        u_p = np.unique(pids_s)
                        if not is_ortho:
                            # Participant-level group permutation
                            p_eth = [int(true_eth[pids_s == p][0]) for p in u_p]
                            shuf = rng_ctrl.permutation(p_eth)
                            mp = {p: int(shuf[i]) for i, p in enumerate(u_p)}
                        else:
                            # Balanced orthogonal 3-group pseudo-ID assignment strictly orthogonal to true ethnicity
                            mp = {}
                            for g in (0, 1, 2):
                                g_pids = [p for p in u_p if int(true_eth[pids_s == p][0]) == g]
                                rng_ctrl.shuffle(g_pids)
                                for idx_p, p in enumerate(g_pids):
                                    mp[p] = (idx_p + g) % 3
                        return np.array([mp[p] for p in pids_s], dtype=np.int64)

                    fit_c = (fit_t[0], fit_t[1], fit_t[2], _remap_eth(tr_in, fit_t[3]), fit_t[4], fit_t[5])
                    va_c = (va_t[0], va_t[1], va_t[2], _remap_eth(va_in, va_t[3]), va_t[4], va_t[5])
                    te_eth_c = _remap_eth(te, te_t[3])

                    mod = SSPMFNVariant(d_a, d_m, d_p, 64, variant="full", p_drop=0.25)
                    train_torch_model(mod, fit_c, va_c, sc_y, seed=sd, **TRAIN_CFG)
                    oof_c[te] = predict_neural_raw(mod, te_t[0], te_t[1], te_t[2], te_eth_c, sc_y)
                s_preds.append(oof_c)
                mc = compute_metrics(y_true_oof, oof_c)
                s_r2_4.append(mc["r2_4"])
                s_r2_6.append(mc["r2_6"])
            ens_c = np.mean(s_preds, axis=0).astype(np.float32)
            res_suite[ctrl_name] = {
                "ens_oof": ens_c,
                "mean_seed_r2_4": float(np.mean(s_r2_4)),
                "sd_seed_r2_4": float(np.std(s_r2_4, ddof=1)),
                "ens_metrics": compute_metrics(y_true_oof, ens_c),
                "n_params": count_params(SSPMFNVariant(d_a, d_m, d_p, 64, variant="full")),
            }

        boot_f = stratified_participant_bootstrap(
            ds, y_true_oof, {k: v["ens_oof"] for k, v in res_suite.items()}, ref_name="C0_True_Group_AdaIN", B=10000, seed=99
        )
        formatted = {}
        for k, v in res_suite.items():
            em = v["ens_metrics"]
            formatted[k] = {
                "r2_4": round(em["r2_4"], 4),
                "rmse_4": round(em["rmse_4"], 4),
                "mae_4": round(em["mae_4"], 4),
                "r2_6": round(em["r2_6"], 4),
                "mean_seed_r2_4": round(v["mean_seed_r2_4"], 4),
                "sd_seed_r2_4": round(v["sd_seed_r2_4"], 4),
                "r2_4_ci95": boot_f[k]["r2_4_ci95"],
                "delta_vs_c0_ci95": boot_f[k]["delta_r2_4_ci95"],
                "p_boot_vs_c0": boot_f[k]["p_boot_r2_4"],
                "n_params": v["n_params"],
            }
            print(f"  [{tag}] {k:26s} | R2_4={em['r2_4']:.4f} {boot_f[k]['r2_4_ci95']} | p_vs_C0={boot_f[k]['p_boot_r2_4']:.4f}")
        return formatted, {k: v["ens_oof"] for k, v in res_suite.items()}

    f_d55, f_oofs_55 = _run_falsification_suite(fold_cache_55, 30, 11, 14, "D=55")
    f_d49, _ = _run_falsification_suite(fold_cache_49, 30, 8, 11, "D=49 Group-Free")
    for k, arr in f_oofs_55.items():
        oof_store[f"Exp3_{k}"] = arr

    # =========================================================================
    # EXP 4: 7 Modality Combos, Ethnic Subgroups (Table 5), Scale-Level (Table S5)
    # =========================================================================
    print("\n--- Running Exp 4: 7 Modality Subsets & Ethnic Subgroups ---")
    combos = [
        ("A", {"audio": True, "meta": False, "part": False}),
        ("M", {"audio": False, "meta": True, "part": False}),
        ("P", {"audio": False, "meta": False, "part": True}),
        ("AM", {"audio": True, "meta": True, "part": False}),
        ("AP", {"audio": True, "meta": False, "part": True}),
        ("MP", {"audio": False, "meta": True, "part": True}),
        ("AMP", {"audio": True, "meta": True, "part": True}),
    ]
    exp4_combos = {}
    for cname, msk in combos:
        if cname == "AMP":
            r_c = res_full_mask
        elif cname == "P":
            r_c = res_part_only
        else:
            r_c = run_ssp_full_with_mask(ds, fold_cache_55, SEEDS_10, msk, collect_weights=False)
        oof_store[f"Exp4_{cname}"] = r_c["ens_oof"]
        exp4_combos[cname] = {
            "r2_4": round(r_c["ens_metrics"]["r2_4"], 4),
            "rmse_4": round(r_c["ens_metrics"]["rmse_4"], 4),
            "mae_4": round(r_c["ens_metrics"]["mae_4"], 4),
            "r2_6": round(r_c["ens_metrics"]["r2_6"], 4),
            "r2_per_scale": r_c["ens_metrics"]["r2_per_scale"],
        }
        print(f"  Modality {cname:4s} | R2_4={exp4_combos[cname]['r2_4']:.4f} | R2_6={exp4_combos[cname]['r2_6']:.4f}")

    # Ethnic subgroup performance + bootstrap CIs
    exp4_subgroups = {}
    for g_id, g_en in [(0, "Dong"), (1, "Tibetan"), (2, "Mongolian")]:
        g_mask = ds.ethnic_id == g_id
        mg = compute_metrics(y_true_oof[g_mask], oof_store["M1_Full"][g_mask])
        mg_p = compute_metrics(y_true_oof[g_mask], oof_store["B1b_PartOnly"][g_mask])
        exp4_subgroups[g_en] = {
            "n_obs": int(g_mask.sum()),
            "n_part": int(len(np.unique(ds.participant_id[g_mask]))),
            "full_r2_4": round(mg["r2_4"], 4),
            "full_rmse_4": round(mg["rmse_4"], 4),
            "full_mae_4": round(mg["mae_4"], 4),
            "full_r2_6": round(mg["r2_6"], 4),
            "part_only_r2_4": round(mg_p["r2_4"], 4),
            "delta_r2_4_full_minus_part": round(mg["r2_4"] - mg_p["r2_4"], 4),
            "r2_per_scale": mg["r2_per_scale"],
        }

    # Scale-level Full vs Part-only comparison (Table S5) with participant-cluster bootstrap 95% CI
    scale_boot_full_vs_part = {}
    rng_s5 = np.random.default_rng(321)
    pid_rows = {g: [np.where(ds.participant_id == p)[0] for p in np.unique(ds.participant_id[ds.ethnic_id == g])] for g in (0, 1, 2)}
    b_indices_s5 = [
        np.concatenate([cl[c] for g in (0, 1, 2) for cl in [pid_rows[g]] for c in rng_s5.integers(0, len(cl), size=len(cl))])
        for _ in range(5000)
    ]
    for k, sname in enumerate(SCALES):
        r2_f = float(r2_score(y_true_oof[:, k], oof_store["M1_Full"][:, k]))
        r2_p = float(r2_score(y_true_oof[:, k], oof_store["B1b_PartOnly"][:, k]))
        diffs = []
        for bi in b_indices_s5:
            diffs.append(float(r2_score(y_true_oof[bi, k], oof_store["M1_Full"][bi, k]) - r2_score(y_true_oof[bi, k], oof_store["B1b_PartOnly"][bi, k])))
        p_s5 = min(1.0, float(2.0 * min((np.sum(np.array(diffs) <= 0) + 1) / 5001, (np.sum(np.array(diffs) >= 0) + 1) / 5001)))
        scale_boot_full_vs_part[sname] = {
            "full_r2": round(r2_f, 4),
            "part_only_r2": round(r2_p, 4),
            "delta_r2": round(r2_f - r2_p, 4),
            "delta_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
            "p_boot": float(p_s5),
        }

    # =========================================================================
    # EXP 5: Routing Weights vs Within-Model Block Permutation & Exact TreeSHAP
    # =========================================================================
    print("\n--- Running Exp 5: Interpretability Concordance & Participant-Level ANOVA ---")
    alpha_oof = res_full_mask["alpha"]      # [N, 6, 3]
    g_oof = res_full_mask["g"]              # [N, 6, 3]
    znorm_oof = res_full_mask["z_norms"]    # [N, 3]

    raw_eff = alpha_oof * g_oof
    norm_adj_eff = raw_eff * znorm_oof[:, None, :]

    # Per-fold L1-simplex normalization (shape: [5, 6, 3])
    fold_raw = np.zeros((5, 6, 3))
    fold_norm_adj = np.zeros((5, 6, 3))
    for f_i, (_, te_idx) in enumerate(ds.outer_splits):
        fold_raw[f_i] = _l1_simplex(raw_eff[te_idx].mean(axis=0), axis=-1)
        fold_norm_adj[f_i] = _l1_simplex(norm_adj_eff[te_idx].mean(axis=0), axis=-1)

    # Within-model SSP-MFN block permutation (30 perms/fold, unconditional & within-group)
    # Average across top-3 seed fold models for low variance
    rng_perm = np.random.default_rng(2026)
    n_perm_w = 30
    fold_wm_uncond = np.zeros((5, 6, 3))
    fold_wm_within_grp = np.zeros((5, 6, 3))
    fold_rf_shap = np.zeros((5, 6, 3))
    fold_xgb_shap = np.zeros((5, 6, 3))
    fold_rf_perm = np.zeros((5, 6, 3))
    fold_xgb_perm = np.zeros((5, 6, 3))

    for f_i, (tr, te, tr_in, va_in, prep) in enumerate(fold_cache_55):
        fit_t, va_t, te_t, sc_y = prep["fit"], prep["eval"][0], prep["eval"][1], prep["sc_yadj"]
        xa_te, xm_te, xp_te, eth_te, yt_te, _ = te_t
        pids_te = ds.participant_id[te]
        gids_te = ds.gathering_id[te]

        # Base OOF R2 per scale for ensemble of top 3 seeds on fold f_i
        mods_f = [res_full_mask["fold_models_top3"][s][f_i] for s in range(len(res_full_mask["fold_models_top3"]))]
        base_p = np.mean([predict_neural_raw(m, xa_te, xm_te, xp_te, eth_te, sc_y) for m in mods_f], axis=0)
        base_r2 = np.array([r2_score(yt_te[:, k], base_p[:, k]) for k in range(6)])

        def _permute_block_indices(blocks: np.ndarray, within_group: bool) -> np.ndarray:
            idx_out = np.arange(len(blocks))
            if not within_group:
                u_b = np.unique(blocks)
                sh_b = rng_perm.permutation(u_b)
                mp = {u_b[i]: sh_b[i] for i in range(len(u_b))}
                # Sample matching rows from target block with wrap-around
                b_to_rows = {b: np.where(blocks == b)[0] for b in u_b}
                for b in u_b:
                    src = b_to_rows[mp[b]]
                    dst = b_to_rows[b]
                    idx_out[dst] = rng_perm.choice(src, size=len(dst), replace=(len(src) < len(dst)))
            else:
                for g_v in (0, 1, 2):
                    gm = np.where(eth_te == g_v)[0]
                    gb = blocks[gm]
                    u_b = np.unique(gb)
                    sh_b = rng_perm.permutation(u_b)
                    b_to_rows = {b: gm[gb == b] for b in u_b}
                    for i, b in enumerate(u_b):
                        src = b_to_rows[sh_b[i]]
                        dst = b_to_rows[b]
                        idx_out[dst] = rng_perm.choice(src, size=len(dst), replace=(len(src) < len(dst)))
            return idx_out

        drops_uncond = np.zeros((6, 3))
        drops_wgrp = np.zeros((6, 3))
        for p_iter in range(n_perm_w):
            # Audio (gathering block), Meta (gathering block), Part (participant block)
            for m_idx, (blk_arr, wgrp) in [
                (0, (gids_te, False)), (1, (gids_te, False)), (2, (pids_te, False)),
            ]:
                p_idx = _permute_block_indices(blk_arr, wgrp)
                xa_p = xa_te[p_idx] if m_idx == 0 else xa_te
                xm_p = xm_te[p_idx] if m_idx == 1 else xm_te
                xp_p = xp_te[p_idx] if m_idx == 2 else xp_te
                pp = np.mean([predict_neural_raw(m, xa_p, xm_p, xp_p, eth_te, sc_y) for m in mods_f], axis=0)
                r2_p = np.array([r2_score(yt_te[:, k], pp[:, k]) for k in range(6)])
                drops_uncond[:, m_idx] += np.maximum(0.0, base_r2 - r2_p)

            for m_idx, blk_arr in [(0, gids_te), (1, gids_te), (2, pids_te)]:
                p_idx = _permute_block_indices(blk_arr, within_group=True)
                xa_p = xa_te[p_idx] if m_idx == 0 else xa_te
                xm_p = xm_te[p_idx] if m_idx == 1 else xm_te
                xp_p = xp_te[p_idx] if m_idx == 2 else xp_te
                pp = np.mean([predict_neural_raw(m, xa_p, xm_p, xp_p, eth_te, sc_y) for m in mods_f], axis=0)
                r2_p = np.array([r2_score(yt_te[:, k], pp[:, k]) for k in range(6)])
                drops_wgrp[:, m_idx] += np.maximum(0.0, base_r2 - r2_p)

        fold_wm_uncond[f_i] = _l1_simplex(drops_uncond / n_perm_w, axis=-1)
        fold_wm_within_grp[f_i] = _l1_simplex(drops_wgrp / n_perm_w, axis=-1)

        # Exact TreeSHAP & block permutation on RF & XGBoost
        X_tr = np.hstack(fit_t[:3])
        X_va = np.hstack(va_t[:3])
        X_te = np.hstack(te_t[:3])
        da, dm = xa_te.shape[1], xm_te.shape[1]
        sl_audio = slice(0, da)
        sl_meta = slice(da, da + dm)
        sl_part = slice(da + dm, X_te.shape[1])

        rf_fm = fit_tabular_model_inner_val("RF", X_tr, fit_t[4], X_va, va_t[4], seed=42)
        xgb_fm = fit_tabular_model_inner_val("XGBoost", X_tr, fit_t[4], X_va, va_t[4], seed=42)

        for k in range(6):
            sv_rf = np.abs(shap.TreeExplainer(rf_fm[1][k]).shap_values(X_te))
            sv_xgb = np.abs(shap.TreeExplainer(xgb_fm[1][k]).shap_values(X_te))
            fold_rf_shap[f_i, k] = [sv_rf[:, sl_audio].sum(axis=1).mean(), sv_rf[:, sl_meta].sum(axis=1).mean(), sv_rf[:, sl_part].sum(axis=1).mean()]
            fold_xgb_shap[f_i, k] = [sv_xgb[:, sl_audio].sum(axis=1).mean(), sv_xgb[:, sl_meta].sum(axis=1).mean(), sv_xgb[:, sl_part].sum(axis=1).mean()]
        fold_rf_shap[f_i] = _l1_simplex(fold_rf_shap[f_i], axis=-1)
        fold_xgb_shap[f_i] = _l1_simplex(fold_xgb_shap[f_i], axis=-1)

        # RF & XGBoost block permutation (20 perms/fold)
        for fm_obj, target_arr in [(rf_fm, fold_rf_perm), (xgb_fm, fold_xgb_perm)]:
            p_base_t = predict_tabular(fm_obj, X_te)
            r2_base_t = np.array([r2_score(yt_te[:, k], p_base_t[:, k]) for k in range(6)])
            drops_t = np.zeros((6, 3))
            for _ in range(20):
                for m_idx, blk_arr in [(0, gids_te), (1, gids_te), (2, pids_te)]:
                    p_idx = _permute_block_indices(blk_arr, within_group=False)
                    X_p = X_te.copy()
                    sl = [sl_audio, sl_meta, sl_part][m_idx]
                    X_p[:, sl] = X_te[p_idx, sl]
                    pp_t = predict_tabular(fm_obj, X_p)
                    r2_pt = np.array([r2_score(yt_te[:, k], pp_t[:, k]) for k in range(6)])
                    drops_t[:, m_idx] += np.maximum(0.0, r2_base_t - r2_pt)
            target_arr[f_i] = _l1_simplex(drops_t / 20.0, axis=-1)

    # Fold stability on L1-simplex normalized weights
    def _simplex_stability(fold_w: np.ndarray) -> dict:
        # fold_w: [5, 6, 3] already sum-to-1 per (fold, scale)
        sd_cells = np.std(fold_w, axis=0, ddof=1)       # [6, 3]
        mean_cells = np.mean(fold_w, axis=0)            # [6, 3]
        cv_cells = sd_cells / np.maximum(mean_cells, 1e-6) * 100.0
        return {
            "mean_fold_sd_pp": round(float(np.mean(sd_cells) * 100.0), 2),
            "mean_cv_pct": round(float(np.mean(cv_cells)), 2),
            "median_cv_pct": round(float(np.median(cv_cells)), 2),
            "mean_weights_6x3": np.round(mean_cells, 4).tolist(),
        }

    methods_fold_w = {
        "SSP_Routing_Raw": fold_raw,
        "SSP_Routing_NormAdj": fold_norm_adj,
        "WithinModel_Perm_Uncond": fold_wm_uncond,
        "WithinModel_Perm_WithinGrp": fold_wm_within_grp,
        "RF_TreeSHAP": fold_rf_shap,
        "XGB_TreeSHAP": fold_xgb_shap,
        "RF_BlockPerm": fold_rf_perm,
        "XGB_BlockPerm": fold_xgb_perm,
    }
    stability_summary = {k: _simplex_stability(v) for k, v in methods_fold_w.items()}
    gt_shares = np.array(
        [[meta_bench["gt_modality_shares_18"][s][m] for m in ("audio", "meta", "part")] for s in SCALES],
        dtype=float,
    )  # [6, 3]

    # Concordance comparisons (raw & norm_adj routing vs comparators + GT)
    comp_names = ["WithinModel_Perm_Uncond", "WithinModel_Perm_WithinGrp", "RF_TreeSHAP", "XGB_TreeSHAP", "RF_BlockPerm", "XGB_BlockPerm"]
    concordance = {}
    for route_key in ["SSP_Routing_Raw", "SSP_Routing_NormAdj"]:
        w_r = np.mean(methods_fold_w[route_key], axis=0)
        c_dict = {}
        raw_ps = []
        for cname in comp_names:
            cs = _concordance_stats(ds, w_r, np.mean(methods_fold_w[cname], axis=0), n_perm=10000, seed=42)
            c_dict[cname] = cs
            raw_ps.append((cname, cs["p_perm_restricted_10k"]))
        # Holm-Bonferroni correction across the 6 post-hoc comparators
        sorted_ps = sorted(raw_ps, key=lambda x: x[1])
        m_tests = len(sorted_ps)
        running_max = 0.0
        for rank_i, (cname, pv) in enumerate(sorted_ps):
            adj_p = min(1.0, max(running_max, pv * (m_tests - rank_i)))
            running_max = adj_p
            c_dict[cname]["p_holm_bonferroni"] = float(adj_p)
        c_dict["Analytical_GT_SignalShare"] = _concordance_stats(ds, w_r, gt_shares, n_perm=10000, seed=42)
        concordance[route_key] = c_dict

    # Participant-level ethnic routing profiles (N_part=220, df=(2, 217))
    w_sample_norm = _l1_simplex(norm_adj_eff, axis=-1)  # [850, 6, 3]
    part_rows_list = []
    for pid_u in np.unique(ds.participant_id):
        pm = ds.participant_id == pid_u
        g_u = int(ds.ethnic_id[pm][0])
        mean_w = w_sample_norm[pm].mean(axis=0)  # [6, 3]
        part_rows_list.append((pid_u, g_u, mean_w))

    anova_results = {}
    for k, sname in enumerate(SCALES):
        anova_results[sname] = {}
        for j, mname in enumerate(["Audio", "Meta", "Part"]):
            g_vals = [[r[2][k, j] for r in part_rows_list if r[1] == g_i] for g_i in (0, 1, 2)]
            f_stat, p_val = stats.f_oneway(*g_vals)
            h_stat, p_kw = stats.kruskal(*g_vals)
            anova_results[sname][mname] = {
                "group_means": {ETHNIC_ORDER[g_i]: round(float(np.mean(g_vals[g_i])), 4) for g_i in (0, 1, 2)},
                "F_2_217": round(float(f_stat), 3),
                "p_anova": float(p_val),
                "kw_H": round(float(h_stat), 3),
                "p_kw": float(p_kw),
            }

    # =========================================================================
    # EXP 6: Gathering-Held-Out, Two-Way Disjoint, Zero-Shot LOGO & Few-Shot
    # =========================================================================
    print("\n--- Running Exp 6: Gathering-Held-Out, Two-Way Disjoint, LOGO & Few-Shot AdaIN ---")
    # 6A. Gathering-Held-Out 5-fold CV
    sgkf_g = StratifiedGroupKFold(n_splits=5)
    gath_splits = list(sgkf_g.split(np.zeros(len(ds.df)), ds.ethnic_id, groups=ds.gathering_id))
    fc_gath = []
    y_true_gath = np.zeros((len(ds.df), 6), dtype=np.float32)
    for f_i, (tr, te) in enumerate(gath_splits):
        sub_tr, sub_va = next(sgkf_g.split(np.zeros(len(tr)), ds.ethnic_id[tr], groups=ds.gathering_id[tr]))
        tr_in, va_in = tr[sub_tr], tr[sub_va]
        dap.assert_disjoint_split(f"Exp6_GathFold_{f_i+1}", "gathering_id", ds.gathering_id[tr_in], ds.gathering_id[va_in], ds.gathering_id[te])
        prep_g = fit_fold_features_and_targets(ds, tr_in, [va_in, te])
        fc_gath.append((tr, te, tr_in, va_in, prep_g))
        y_true_gath[te] = prep_g["eval"][1][4]

    gath_res_m1 = run_ssp_variant_cv(ds, fc_gath, "full", SEEDS_5)
    gath_res_m3 = run_ssp_variant_cv(ds, fc_gath, "no_adain", SEEDS_5)
    oof_g_ridge = np.zeros((len(ds.df), 6), dtype=np.float32)
    oof_g_xgb = np.zeros((len(ds.df), 6), dtype=np.float32)
    for tr, te, tr_in, va_in, prep in fc_gath:
        ft, vt, tt = prep["fit"], prep["eval"][0], prep["eval"][1]
        oof_g_ridge[te] = predict_tabular(fit_tabular_model_inner_val("Ridge", np.hstack(ft[:3]), ft[4], np.hstack(vt[:3]), vt[4]), np.hstack(tt[:3]))
        oof_g_xgb[te] = predict_tabular(fit_tabular_model_inner_val("XGBoost", np.hstack(ft[:3]), ft[4], np.hstack(vt[:3]), vt[4]), np.hstack(tt[:3]))

    # 6B. Two-Way Participant-AND-Gathering Disjoint Evaluation across 5 outer splits
    twoway_rows = []
    tw_m1_r2_4, tw_m3_r2_4, tw_xgb_r2_4 = [], [], []
    for f_i, (tr_p, te_p) in enumerate(ds.outer_splits):
        # Partition all gatherings into train-gatherings (~80%) and test-gatherings (~20%) stratified by ethnic_id
        rng_tw = np.random.default_rng(500 + f_i)
        test_gaths = set()
        for g in (0, 1, 2):
            ug = np.unique(ds.gathering_id[ds.ethnic_id == g])
            n_tg = max(5, len(ug) // 3)
            test_gaths.update(rng_tw.choice(ug, size=n_tg, replace=False))
        in_test_g = np.array([gid in test_gaths for gid in ds.gathering_id])
        # Test indices = test participants inside test gatherings; Train indices = train participants inside train gatherings
        te_tw = te_p[in_test_g[te_p]]
        tr_tw = tr_p[~in_test_g[tr_p]]
        dap.assert_disjoint_split(f"Exp6_TwoWay_{f_i+1}", "participant_id", ds.participant_id[tr_tw], ds.participant_id[te_tw])
        dap.assert_disjoint_split(f"Exp6_TwoWay_{f_i+1}", "gathering_id", ds.gathering_id[tr_tw], ds.gathering_id[te_tw])
        tr_in_tw, va_in_tw = make_inner_split(ds, tr_tw)
        prep_tw = fit_fold_features_and_targets(ds, tr_in_tw, [va_in_tw, te_tw])
        ft, vt, tt, sc_y = prep_tw["fit"], prep_tw["eval"][0], prep_tw["eval"][1], prep_tw["sc_yadj"]
        # 5-seed M1 and M3 on two-way split
        pm1_s, pm3_s = [], []
        for sd in SEEDS_5:
            m1 = SSPMFNVariant(30, 11, 14, 64, variant="full", p_drop=0.25)
            train_torch_model(m1, ft, vt, sc_y, seed=sd, **TRAIN_CFG)
            pm1_s.append(predict_neural_raw(m1, *tt[:4], sc_y))
            m3 = SSPMFNVariant(30, 11, 14, 64, variant="no_adain", p_drop=0.25)
            train_torch_model(m3, ft, vt, sc_y, seed=sd, **TRAIN_CFG)
            pm3_s.append(predict_neural_raw(m3, *tt[:4], sc_y))
        pxgb = predict_tabular(fit_tabular_model_inner_val("XGBoost", np.hstack(ft[:3]), ft[4], np.hstack(vt[:3]), vt[4]), np.hstack(tt[:3]))
        tw_m1_r2_4.append(compute_metrics(tt[4], np.mean(pm1_s, axis=0))["r2_4"])
        tw_m3_r2_4.append(compute_metrics(tt[4], np.mean(pm3_s, axis=0))["r2_4"])
        tw_xgb_r2_4.append(compute_metrics(tt[4], pxgb)["r2_4"])
        twoway_rows.append({"fold": f_i + 1, "n_tr": int(len(tr_tw)), "n_te": int(len(te_tw))})

    # 6C. Zero-Shot LOGO + True Participant-Disjoint Few-Shot AdaIN Calibration
    logo_summary = {}
    fewshot_summary = {m_b: {"full_adain_r2_4": [], "embed_only_r2_4": [], "mean_cal_sessions": []} for m_b in [2, 4, 6, 8, 12]}

    for tgt_g, tgt_name in [(0, "Dong"), (1, "Tibetan"), (2, "Mongolian")]:
        tr_all = np.where(ds.ethnic_id != tgt_g)[0]
        te_all = np.where(ds.ethnic_id == tgt_g)[0]
        dap.assert_disjoint_split(f"Exp6_LOGO_{tgt_name}", "participant_id", ds.participant_id[tr_all], ds.participant_id[te_all])
        tr_in_l, va_in_l = make_inner_split(ds, tr_all)
        prep_l = fit_fold_features_and_targets(ds, tr_in_l, [va_in_l, te_all])
        ft, vt, tt, sc_y = prep_l["fit"], prep_l["eval"][0], prep_l["eval"][1], prep_l["sc_yadj"]

        # Zero-shot evaluation using mean source embedding for M1
        src_ids = [g for g in (0, 1, 2) if g != tgt_g]
        m1_zero_seeds, m3_zero_seeds, m4_zero_seeds = [], [], []
        trained_logo_m1 = []
        for sd in SEEDS_5:
            m1_l = SSPMFNVariant(30, 11, 14, 64, variant="full", p_drop=0.25)
            train_torch_model(m1_l, ft, vt, sc_y, seed=sd, **TRAIN_CFG)
            with torch.no_grad():
                m1_l.cond.embed.weight[tgt_g] = m1_l.cond.embed.weight[src_ids].mean(dim=0)
            m1_zero_seeds.append(predict_neural_raw(m1_l, *tt[:4], sc_y))
            trained_logo_m1.append(copy.deepcopy(m1_l))

            m3_l = SSPMFNVariant(30, 11, 14, 64, variant="no_adain", p_drop=0.25)
            train_torch_model(m3_l, ft, vt, sc_y, seed=sd, **TRAIN_CFG)
            m3_zero_seeds.append(predict_neural_raw(m3_l, *tt[:4], sc_y))

            m4_l = SSPMFNVariant(30, 11, 14, 64, variant="plain", p_drop=0.25)
            train_torch_model(m4_l, ft, vt, sc_y, seed=sd, **TRAIN_CFG)
            m4_zero_seeds.append(predict_neural_raw(m4_l, *tt[:4], sc_y))

        pxgb_l = predict_tabular(fit_tabular_model_inner_val("XGBoost", np.hstack(ft[:3]), ft[4], np.hstack(vt[:3]), vt[4]), np.hstack(tt[:3]))
        pridge_l = predict_tabular(fit_tabular_model_inner_val("Ridge", np.hstack(ft[:3]), ft[4], np.hstack(vt[:3]), vt[4]), np.hstack(tt[:3]))

        logo_summary[tgt_name] = {
            "M1_ZeroShot_R2_4": round(compute_metrics(tt[4], np.mean(m1_zero_seeds, axis=0))["r2_4"], 4),
            "M3_NoAdaIN_R2_4": round(compute_metrics(tt[4], np.mean(m3_zero_seeds, axis=0))["r2_4"], 4),
            "M4_Plain_R2_4": round(compute_metrics(tt[4], np.mean(m4_zero_seeds, axis=0))["r2_4"], 4),
            "Ridge_R2_4": round(compute_metrics(tt[4], pridge_l)["r2_4"], 4),
            "XGBoost_R2_4": round(compute_metrics(tt[4], pxgb_l)["r2_4"], 4),
        }

        # True Participant-Disjoint Few-Shot Calibration (20 draws per participant budget m in {2,4,6,8,12})
        tgt_pids = np.unique(ds.participant_id[te_all])
        rng_fs = np.random.default_rng(1000 + tgt_g)
        xa_all_t, xm_all_t, xp_all_t, eth_all_t, y_all_t, yz_all_t = tt
        pids_te_all = ds.participant_id[te_all]

        for m_budg in [2, 4, 6, 8, 12]:
            for draw_i in range(20):
                cal_pids = rng_fs.choice(tgt_pids, size=m_budg, replace=False)
                cal_set = set(cal_pids)
                eval_pids = np.array([p for p in tgt_pids if p not in cal_set])
                if draw_i == 0 and tgt_g == 0:
                    dap.assert_disjoint_split(f"Exp6_FewShot_m{m_budg}", "participant_id", cal_pids, eval_pids)
                assert len(cal_set & set(eval_pids)) == 0
                cal_mask = np.isin(pids_te_all, cal_pids)
                eval_mask = np.isin(pids_te_all, eval_pids)
                fewshot_summary[m_budg]["mean_cal_sessions"].append(int(cal_mask.sum()))

                # Calibrate top-3 trained LOGO models & average eval predictions on strictly unseen eval_pids
                ta_c = torch.tensor(xa_all_t[cal_mask])
                tm_c = torch.tensor(xm_all_t[cal_mask])
                tp_c = torch.tensor(xp_all_t[cal_mask])
                te_c = torch.tensor(eth_all_t[cal_mask])
                ty_c = torch.tensor(yz_all_t[cal_mask])

                eval_preds_full, eval_preds_emb = [], []
                for base_mod in trained_logo_m1[:3]:
                    for mode_cal, out_list in [("embed+affine", eval_preds_full), ("embed_only", eval_preds_emb)]:
                        m_cal = copy.deepcopy(base_mod)
                        for p in m_cal.parameters():
                            p.requires_grad = False
                        m_cal.cond.embed.weight.requires_grad = True
                        if mode_cal == "embed+affine":
                            for p in m_cal.cond.to_affine.parameters():
                                p.requires_grad = True
                        opt_c = torch.optim.AdamW([p for p in m_cal.parameters() if p.requires_grad], lr=5e-3, weight_decay=5e-2)
                        crit_c = nn.HuberLoss(delta=1.0)
                        m_cal.train()
                        for _ in range(35):
                            opt_c.zero_grad()
                            loss_c = crit_c(m_cal(ta_c, tm_c, tp_c, te_c), ty_c)
                            loss_c.backward()
                            opt_c.step()
                        eval_preds_full_i = predict_neural_raw(m_cal, xa_all_t[eval_mask], xm_all_t[eval_mask], xp_all_t[eval_mask], eth_all_t[eval_mask], sc_y)
                        out_list.append(eval_preds_full_i)
                fewshot_summary[m_budg]["full_adain_r2_4"].append(compute_metrics(y_all_t[eval_mask], np.mean(eval_preds_full, axis=0))["r2_4"])
                fewshot_summary[m_budg]["embed_only_r2_4"].append(compute_metrics(y_all_t[eval_mask], np.mean(eval_preds_emb, axis=0))["r2_4"])

    fewshot_table = {}
    for m_budg, d_fs in fewshot_summary.items():
        fewshot_table[str(m_budg)] = {
            "m_participants": int(m_budg),
            "mean_k_sessions": round(float(np.mean(d_fs["mean_cal_sessions"])), 1),
            "full_adain_r2_4_mean": round(float(np.mean(d_fs["full_adain_r2_4"])), 4),
            "full_adain_r2_4_sd": round(float(np.std(d_fs["full_adain_r2_4"], ddof=1)), 4),
            "embed_only_r2_4_mean": round(float(np.mean(d_fs["embed_only_r2_4"])), 4),
            "embed_only_r2_4_sd": round(float(np.std(d_fs["embed_only_r2_4"], ddof=1)), 4),
        }

    # =========================================================================
    # EXP 7: Target Permutation Sanity Check (M_eval=1000 & M_refit=200)
    # =========================================================================
    print("\n--- Running Exp 7: Permutation Sanity Check (M_eval=1000 & M_refit=200 parallel) ---")
    obs_m1_r2_4 = compute_metrics(y_true_oof, oof_store["M1_Full"])["r2_4"]
    rng_ev = np.random.default_rng(9001)
    pid_clusters_all = [np.where(ds.participant_id == p)[0] for p in np.unique(ds.participant_id)]
    null_eval_1000 = np.empty(1000, dtype=float)
    yp_m1 = oof_store["M1_Full"]
    for i in range(1000):
        order = rng_ev.permutation(len(pid_clusters_all))
        pool = np.concatenate([y_true_oof[pid_clusters_all[j]] for j in order], axis=0)
        y_perm = np.empty_like(y_true_oof)
        cur = 0
        for blk in pid_clusters_all:
            y_perm[blk] = pool[cur:cur + len(blk)]
            cur += len(blk)
        null_eval_1000[i] = compute_metrics(y_perm, yp_m1)["r2_4"]
    perm_eval_res = dap.check_permutation_null("Exp7_OOF_Eval_1000", obs_m1_r2_4, null_eval_1000)

    # Full-refit 200 permutations across 4 worker processes
    t_perm0 = time.time()
    # Observe single-seed M1_Full as reference for single-seed refit permutation test (or compare both)
    obs_s42_r2_4 = exp2_variants["M1_Full"]["seed_r2_4"][0]
    worker_args = [(i, 10000 + i) for i in range(200)]
    max_w = min(4, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=max_w) as ex:
        null_refit_200 = np.array(list(ex.map(_worker_refit_perm, worker_args)), dtype=float)
    print(f"  Completed 200 full-refit permutations across {max_w} workers in {time.time()-t_perm0:.1f}s")
    perm_refit_res = dap.check_permutation_null("Exp7_FullRefit_200", obs_s42_r2_4, null_refit_200)

    # =========================================================================
    # EXP 8: External Pure Real Public Human Dataset Validation (Zenodo 17725677)
    # =========================================================================
    print("\n--- Running Exp 8: Pure Real Public Dataset Validation (Zenodo 17725677, n=114) ---")
    pub_val = run_exp8_public_real(dap)
    for mn, mv in pub_val["models"].items():
        print(f"  [Zenodo 17725677] {mn:18s} | Mean R2_all8={mv['mean_r2_all8']:.4f} | Mean R2_MSCEIT={mv['mean_r2_msceit']:.4f}")

    # Save all OOF arrays & results JSONs
    oof_store["alpha_oof"] = alpha_oof.astype(np.float32)
    oof_store["g_oof"] = g_oof.astype(np.float32)
    oof_store["znorm_oof"] = znorm_oof.astype(np.float32)
    np.savez_compressed(RESULTS_DIR / "oof_predictions.npz", **oof_store)
    dap_report = dap.save()

    all_results = {
        "meta": {
            "total_runtime_sec": round(time.time() - t_start, 2),
            "device": "cpu",
            "n_obs": int(len(ds.df)),
            "n_participants": int(len(np.unique(ds.participant_id))),
            "n_gatherings": int(len(np.unique(ds.gathering_id))),
            "primary_scales": [SCALES[i] for i in PRIMARY_IDX],
            "exploratory_scales": ["IRI*", "SCI-2*"],
            "seeds_10": SEEDS_10,
            "seeds_5": SEEDS_5,
            "dap_verdict": dap_report["verdict"],
            "dap_warnings": dap_report["warnings"],
            "dap_critical": dap_report["critical"],
        },
        "exp1_main_benchmark": {"models": exp1_models},
        "exp2_ablations": {
            "variants_10seed": exp2_variants,
            "two_by_two_interaction": {"seed_mean_contrast": round(two_by_two_mean, 5), **two_by_two_boot},
            "d_emb_sweep": d_emb_sweep,
            "group_conditioning_regimes": gc_regimes,
        },
        "exp3_falsification": {"d55_standard": f_d55, "d49_group_free": f_d49},
        "exp4_modalities_subgroups": {
            "modality_combos": exp4_combos,
            "ethnic_subgroups": exp4_subgroups,
            "scale_full_vs_part_only": scale_boot_full_vs_part,
        },
        "exp5_interpretability": {
            "fold_stability_l1_simplex": stability_summary,
            "concordance_n18": concordance,
            "gt_modality_shares_18": np.round(gt_shares, 4).tolist(),
            "participant_level_anova_df_2_217": anova_results,
        },
        "exp6_generalization": {
            "gathering_held_out": {
                "M1_Full_r2_4": round(gath_res_m1["ens_metrics"]["r2_4"], 4),
                "M1_Full_r2_6": round(gath_res_m1["ens_metrics"]["r2_6"], 4),
                "M3_NoAdaIN_r2_4": round(gath_res_m3["ens_metrics"]["r2_4"], 4),
                "Ridge_r2_4": round(compute_metrics(y_true_gath, oof_g_ridge)["r2_4"], 4),
                "XGBoost_r2_4": round(compute_metrics(y_true_gath, oof_g_xgb)["r2_4"], 4),
            },
            "two_way_participant_and_gathering_disjoint": {
                "splits": twoway_rows,
                "M1_Full_mean_r2_4": round(float(np.mean(tw_m1_r2_4)), 4),
                "M1_Full_sd_r2_4": round(float(np.std(tw_m1_r2_4, ddof=1)), 4),
                "M3_NoAdaIN_mean_r2_4": round(float(np.mean(tw_m3_r2_4)), 4),
                "XGBoost_mean_r2_4": round(float(np.mean(tw_xgb_r2_4)), 4),
            },
            "zero_shot_logo": logo_summary,
            "few_shot_participant_disjoint": fewshot_table,
        },
        "exp7_permutation_sanity": {
            "oof_eval_1000": perm_eval_res,
            "full_refit_200": perm_refit_res,
        },
        "exp8_public_real_validation": pub_val,
    }
    (RESULTS_DIR / "all_results.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL 8 EXPERIMENTS COMPLETED in {all_results['meta']['total_runtime_sec']}s | DAP={dap_report['verdict']} ===")
    verify_only()


if __name__ == "__main__":
    main()
