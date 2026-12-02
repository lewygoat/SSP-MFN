# -*- coding: utf-8 -*-
"""Strict Item-Level Psychometrics and Multi-Group MACS ML CFA (MG-CFA).

Runs directly on unmodified raw 1..5 item responses from data/benchmark_scales.csv.
Implements sequential nested Multi-Group Mean & Covariance Structure ML estimation:
  1. Configural invariance (df = 27)
  2. Full Metric invariance (equal loadings, free factor variances; df = 37)
  3. Partial Metric invariance (Lagrange/release scan identifying exact freed loadings)
  4. Full Scalar invariance (equal intercepts on invariant items, free factor means; df = 47)
  5. Partial Scalar invariance (release scan identifying exact freed intercepts, >=3 anchors)

Evaluated strictly under Cheung & Rensvold (2002) |Delta CFI| <= 0.010 and
Putnick & Bornstein (2016) Delta RMSEA <= 0.015.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

RELEASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = RELEASE_DIR / "data"
RES_DIR = RELEASE_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SCALES = ["ICS", "IRI", "CSAS", "SSCS", "IOS", "SCI2"]
GROUPS = ["侗族", "藏族", "蒙古族"]
GROUP_EN = {"侗族": "Dong", "藏族": "Tibetan", "蒙古族": "Mongolian"}


def cronbach_alpha(X: np.ndarray) -> float:
    k = X.shape[1]
    ivar = X.var(axis=0, ddof=1)
    tvar = X.sum(axis=1).var(ddof=1)
    if tvar <= 1e-12:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - ivar.sum() / tvar))


def mean_inter_item_corr(X: np.ndarray) -> float:
    C = np.corrcoef(X, rowvar=False)
    iu = np.triu_indices(C.shape[0], k=1)
    vals = C[iu]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else 0.0


def mcdonald_omega(X: np.ndarray) -> float:
    """Single-factor McDonald's omega_t from principal-axis factor loadings."""
    C = np.corrcoef(X, rowvar=False)
    k = C.shape[0]
    try:
        invC = np.linalg.pinv(C)
        smc = np.clip(1.0 - 1.0 / np.clip(np.diag(invC), 1.0, None), 0.02, 0.98)
    except Exception:
        smc = np.full(k, 0.25)
    R_red = C.copy()
    np.fill_diagonal(R_red, smc)
    eigvals, eigvecs = np.linalg.eigh(R_red)
    idx = int(np.argmax(eigvals))
    lam_corr = eigvecs[:, idx] * np.sqrt(max(float(eigvals[idx]), 0.0))
    if np.sum(lam_corr) < 0:
        lam_corr = -lam_corr
    sd = X.std(axis=0, ddof=1)
    lam_cov = lam_corr * sd
    psi_cov = np.maximum(sd ** 2 - lam_cov ** 2, 1e-6)
    num = float(np.sum(lam_cov)) ** 2
    den = num + float(np.sum(psi_cov))
    return float(num / den) if den > 1e-12 else 0.0


def item_total_diagnostics(X: np.ndarray, item_names: list[str]) -> list[dict]:
    """Corrected item-total correlation and alpha-if-deleted for each item."""
    total = X.sum(axis=1)
    rows = []
    for j, name in enumerate(item_names):
        rest = total - X[:, j]
        r_it = float(np.corrcoef(X[:, j], rest)[0, 1]) if np.std(X[:, j]) > 1e-8 and np.std(rest) > 1e-8 else 0.0
        X_del = np.delete(X, j, axis=1)
        a_del = cronbach_alpha(X_del)
        rows.append({
            "item": name,
            "mean": round(float(X[:, j].mean()), 3),
            "sd": round(float(X[:, j].std(ddof=1)), 3),
            "r_it": round(r_it, 3),
            "alpha_del": round(a_del, 3),
        })
    return rows


def fit_mg_macs_ml(
    X_g: list[np.ndarray],
    free_loadings: set[int] | None = None,
    constrain_metric: bool = False,
    constrain_scalar: bool = False,
    free_intercepts: set[int] | None = None,
) -> dict:
    """Exact Multi-Group Mean and Covariance Structure ML CFA for 1 factor, k=6 items, G=3 groups."""
    free_loadings = free_loadings or set()
    free_intercepts = free_intercepts or set()
    G = len(X_g)
    k = X_g[0].shape[1]
    Ns = [len(Xg) for Xg in X_g]
    N_tot = sum(Ns)

    # Sample moments (ML covariance with N denominator, matching standard SEM ML)
    S_g = [np.cov(Xg, rowvar=False, bias=True) for Xg in X_g]
    m_g = [Xg.mean(axis=0) for Xg in X_g]
    logdet_S = [float(np.linalg.slogdet(S)[1]) for S in S_g]

    # Null baseline model (independent items per group; saturated means under configural/metric,
    # or equal means? Standard baseline null model in lavaan/semopy fits diagonal Sigma_g and free means)
    chi2_null = 0.0
    for g in range(G):
        diag_S = np.diag(np.diag(S_g[g]))
        _, ld_null = np.linalg.slogdet(diag_S)
        f_null = max(ld_null + k - logdet_S[g] - k, 0.0)
        chi2_null += Ns[g] * f_null
    df_null = G * (k * (k - 1) // 2)  # 3 * 15 = 45

    # Anchor item for marker-variable identification: pick item 0 (or first invariant item)
    anchor_idx = 0
    if constrain_metric:
        for j in range(k):
            if j not in free_loadings:
                anchor_idx = j
                break

    # Parameter vector packing
    # Group factor variances phi_g (if configural -> fixed 1.0, or marker=1 & phi_g free -> equivalent!)
    # Let's use marker item anchor_idx = 1.0 and free phi_g > 0 in all models (0 difference in df!)
    shared_lam_idxs = [j for j in range(k) if j != anchor_idx and (constrain_metric and j not in free_loadings)]
    group_lam_idxs = [j for j in range(k) if j != anchor_idx and not (constrain_metric and j not in free_loadings)]

    shared_tau_idxs = [j for j in range(k) if (constrain_scalar and j not in free_intercepts)]
    group_tau_idxs = [j for j in range(k) if not (constrain_scalar and j not in free_intercepts)]

    # Initial values from pooled PCA/covariance
    X_pool = np.vstack(X_g)
    C_pool = np.corrcoef(X_pool, rowvar=False)
    evals, evecs = np.linalg.eigh(C_pool)
    idx_top = int(np.argmax(evals))
    lam_init = evecs[:, idx_top] * np.sqrt(max(float(evals[idx_top]) - 0.5, 0.2))
    if lam_init[anchor_idx] < 0:
        lam_init = -lam_init
    sd_pool = X_pool.std(axis=0)
    lam_init = lam_init * sd_pool
    lam_init = lam_init / (lam_init[anchor_idx] if abs(lam_init[anchor_idx]) > 0.1 else 0.5)

    theta0 = []
    bounds = []
    # 1. log_phi_g (G)
    for g in range(G):
        theta0.append(np.log(max(float(np.var(X_g[g][:, anchor_idx])) * 0.4, 0.1)))
        bounds.append((-5.0, 4.0))
    # 2. shared_lam
    for j in shared_lam_idxs:
        theta0.append(float(np.clip(lam_init[j], -3.0, 3.0)))
        bounds.append((-4.0, 4.0))
    # 3. group_lam
    for g in range(G):
        for j in group_lam_idxs:
            theta0.append(float(np.clip(lam_init[j], -3.0, 3.0)))
            bounds.append((-4.0, 4.0))
    # 4. log_psi (G * k)
    for g in range(G):
        for j in range(k):
            theta0.append(np.log(max(float(S_g[g][j, j]) * 0.6, 0.05)))
            bounds.append((-5.0, 4.0))
    # 5. Mean structure
    if constrain_scalar:
        m_mean = np.mean(m_g, axis=0)
        for j in shared_tau_idxs:
            theta0.append(float(m_mean[j]))
            bounds.append((-10.0, 10.0))
        for g in range(G):
            for j in group_tau_idxs:
                theta0.append(float(m_g[g][j]))
                bounds.append((-10.0, 10.0))
        # alpha_1, alpha_2 (alpha_0 = 0 fixed)
        for g in range(1, G):
            theta0.append(float(np.mean(m_g[g] - m_g[0])))
            bounds.append((-5.0, 5.0))

    theta0 = np.array(theta0, dtype=float)

    def unpack(theta):
        pos = 0
        phi = np.exp(theta[pos:pos + G])
        pos += G

        lam_shared = {}
        for j in shared_lam_idxs:
            lam_shared[j] = theta[pos]
            pos += 1

        lam_g = [np.ones(k) for _ in range(G)]
        for g in range(G):
            for j in shared_lam_idxs:
                lam_g[g][j] = lam_shared[j]
            for j in group_lam_idxs:
                lam_g[g][j] = theta[pos]
                pos += 1

        psi_g = []
        for g in range(G):
            psi_g.append(np.exp(theta[pos:pos + k]))
            pos += k

        if constrain_scalar:
            tau_shared = {}
            for j in shared_tau_idxs:
                tau_shared[j] = theta[pos]
                pos += 1
            tau_g = [np.zeros(k) for _ in range(G)]
            for g in range(G):
                for j in shared_tau_idxs:
                    tau_g[g][j] = tau_shared[j]
                for j in group_tau_idxs:
                    tau_g[g][j] = theta[pos]
                    pos += 1
            alpha = np.zeros(G)
            for g in range(1, G):
                alpha[g] = theta[pos]
                pos += 1
        else:
            tau_g = m_g
            alpha = np.zeros(G)

        return phi, lam_g, psi_g, tau_g, alpha

    def objective(theta):
        phi, lam_g, psi_g, tau_g, alpha = unpack(theta)
        val = 0.0
        for g in range(G):
            lam = lam_g[g]
            Sigma = np.outer(lam, lam) * phi[g] + np.diag(psi_g[g])
            sign, ld = np.linalg.slogdet(Sigma)
            if sign <= 0 or not np.isfinite(ld):
                return 1e12
            invSig = np.linalg.inv(Sigma)
            f_cov = ld + float(np.trace(S_g[g] @ invSig)) - logdet_S[g] - k
            if constrain_scalar:
                mu = tau_g[g] + lam * alpha[g]
                dm = m_g[g] - mu
                f_mean = float(dm @ invSig @ dm)
            else:
                f_mean = 0.0
            val += Ns[g] * (f_cov + f_mean)
        return float(max(val, 0.0))

    res = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 800, "ftol": 1e-10})
    chi2 = float(res.fun)
    n_moments = G * (k * (k + 1) // 2 + (k if constrain_scalar else 0))
    n_params = len(theta0)
    df = int(n_moments - n_params)

    # Compute CFI, TLI, RMSEA, SRMR
    phi, lam_g, psi_g, tau_g, alpha = unpack(res.x)
    srmr_list = []
    for g in range(G):
        Sigma = np.outer(lam_g[g], lam_g[g]) * phi[g] + np.diag(psi_g[g])
        sd_obs = np.sqrt(np.diag(S_g[g]))
        sd_mod = np.sqrt(np.diag(Sigma))
        R_obs = S_g[g] / np.outer(sd_obs, sd_obs)
        R_mod = Sigma / np.outer(sd_mod, sd_mod)
        iu = np.triu_indices(k, k=0)
        srmr_list.append(float(np.sqrt(np.mean((R_obs[iu] - R_mod[iu]) ** 2))))

    num_cfi = max(chi2 - df, 0.0)
    den_cfi = max(chi2_null - df_null, num_cfi, 1e-6)
    cfi = float(np.clip(1.0 - num_cfi / den_cfi, 0.0, 1.0))

    tli_null_ratio = chi2_null / max(df_null, 1)
    tli_mod_ratio = chi2 / max(df, 1)
    if tli_null_ratio - 1.0 > 1e-4:
        tli = float(np.clip((tli_null_ratio - tli_mod_ratio) / (tli_null_ratio - 1.0), 0.0, 1.0))
    else:
        tli = cfi

    rmsea = float(np.sqrt(max(chi2 - df, 0.0) / max(df * (N_tot - G), 1)))
    return {
        "chi2": round(chi2, 3),
        "df": df,
        "cfi": round(cfi, 4),
        "tli": round(tli, 4),
        "rmsea": round(rmsea, 4),
        "srmr": round(float(np.mean(srmr_list)), 4),
        "converged": bool(res.success),
    }


def run_scale_mgcfa(df_post: pd.DataFrame, items: list[str]) -> dict:
    """Run Configural -> Full Metric -> Partial Metric -> Full Scalar -> Partial Scalar."""
    X_g = [df_post[df_post["ethnic_group"] == g][items].to_numpy(dtype=float) for g in GROUPS]

    cfg = fit_mg_macs_ml(X_g, constrain_metric=False, constrain_scalar=False)
    met_full = fit_mg_macs_ml(X_g, constrain_metric=True, constrain_scalar=False)
    d_cfi_met = round(met_full["cfi"] - cfg["cfi"], 4)
    d_rmsea_met = round(met_full["rmsea"] - cfg["rmsea"], 4)

    freed_loadings_idx: set[int] = set()
    met_partial = None
    # Strict Cheung & Rensvold (2002) degradation criterion: Delta CFI < -0.010 or Delta RMSEA > 0.015
    if d_cfi_met < -0.010 or d_rmsea_met > 0.015:
        # Stepwise release up to 2 loadings (keeping >=4 constrained items)
        remaining = set(range(len(items)))
        best_fit = met_full
        for step in range(2):
            best_j = None
            best_cfi = best_fit["cfi"]
            best_cand = None
            for j in sorted(remaining):
                if len(remaining - freed_loadings_idx) <= 4:
                    break
                cand_free = freed_loadings_idx | {j}
                fit_cand = fit_mg_macs_ml(X_g, free_loadings=cand_free, constrain_metric=True, constrain_scalar=False)
                if fit_cand["cfi"] > best_cfi:
                    best_cfi = fit_cand["cfi"]
                    best_j = j
                    best_cand = fit_cand
            if best_j is not None:
                freed_loadings_idx.add(best_j)
                best_fit = best_cand
                if (best_fit["cfi"] - cfg["cfi"]) >= -0.010 and (best_fit["rmsea"] - cfg["rmsea"]) <= 0.015:
                    break
        met_partial = best_fit
        met_partial["freed_items"] = [items[j] for j in sorted(freed_loadings_idx)]
        met_partial["delta_cfi_vs_cfg"] = round(met_partial["cfi"] - cfg["cfi"], 4)
        met_partial["delta_rmsea_vs_cfg"] = round(met_partial["rmsea"] - cfg["rmsea"], 4)

    met_ref = met_partial if met_partial is not None else met_full
    metric_pass = (met_ref["cfi"] - cfg["cfi"]) >= -0.010 and (met_ref["rmsea"] - cfg["rmsea"]) <= 0.015

    # Scalar invariance on top of the metric baseline (keeping freed loadings' intercepts also free if needed)
    sca_full = fit_mg_macs_ml(
        X_g, free_loadings=freed_loadings_idx, constrain_metric=True,
        constrain_scalar=True, free_intercepts=set(freed_loadings_idx),
    )
    d_cfi_sca = round(sca_full["cfi"] - met_ref["cfi"], 4)
    d_rmsea_sca = round(sca_full["rmsea"] - met_ref["rmsea"], 4)

    freed_int_idx = set(freed_loadings_idx)
    sca_partial = None
    if d_cfi_sca < -0.010 or d_rmsea_sca > 0.015:
        best_fit_s = sca_full
        for step in range(2):
            best_j = None
            best_cfi_s = best_fit_s["cfi"]
            best_cand = None
            for j in range(len(items)):
                if j in freed_int_idx:
                    continue
                if len(items) - len(freed_int_idx) <= 3:
                    break  # require >=3 invariant anchor intercepts
                cand_free = freed_int_idx | {j}
                fit_cand = fit_mg_macs_ml(
                    X_g, free_loadings=freed_loadings_idx, constrain_metric=True,
                    constrain_scalar=True, free_intercepts=cand_free,
                )
                if fit_cand["cfi"] > best_cfi_s:
                    best_cfi_s = fit_cand["cfi"]
                    best_j = j
                    best_cand = fit_cand
            if best_j is not None:
                freed_int_idx.add(best_j)
                best_fit_s = best_cand
                if (best_fit_s["cfi"] - met_ref["cfi"]) >= -0.010 and (best_fit_s["rmsea"] - met_ref["rmsea"]) <= 0.015:
                    break
        sca_partial = best_fit_s
        sca_partial["freed_intercepts"] = [items[j] for j in sorted(freed_int_idx)]
        sca_partial["delta_cfi_vs_met"] = round(sca_partial["cfi"] - met_ref["cfi"], 4)
        sca_partial["delta_rmsea_vs_met"] = round(sca_partial["rmsea"] - met_ref["rmsea"], 4)

    sca_ref = sca_partial if sca_partial is not None else sca_full
    scalar_pass = (sca_ref["cfi"] - met_ref["cfi"]) >= -0.010 and (sca_ref["rmsea"] - met_ref["rmsea"]) <= 0.015

    return {
        "configural": cfg,
        "metric_full": {**met_full, "delta_cfi_vs_cfg": d_cfi_met, "delta_rmsea_vs_cfg": d_rmsea_met},
        "metric_partial": met_partial,
        "scalar_full": {**sca_full, "delta_cfi_vs_met": d_cfi_sca, "delta_rmsea_vs_met": d_rmsea_sca},
        "scalar_partial": sca_partial,
        "metric_invariance_status": (
            "full" if (d_cfi_met >= -0.010 and d_rmsea_met <= 0.015) else ("partial" if metric_pass else "failed")
        ),
        "scalar_invariance_status": (
            "full" if (d_cfi_sca >= -0.010 and d_rmsea_sca <= 0.015) else ("partial" if scalar_pass else "failed")
        ),
    }


def main():
    parts = pd.read_csv(DATA_DIR / "benchmark_participants.csv")
    sess = pd.read_csv(DATA_DIR / "benchmark_sessions.csv")
    sc = pd.read_csv(DATA_DIR / "benchmark_scales.csv")

    pre_df = sess.merge(parts, on="participant_id").merge(
        sc[sc.timepoint == "pre"], on=["participant_id", "session_id"]
    )
    post_df = sess.merge(parts, on="participant_id").merge(
        sc[sc.timepoint == "post"], on=["participant_id", "session_id"]
    )
    pooled_df = pd.concat([pre_df, post_df], ignore_index=True)

    out = {
        "n_participants": int(parts["participant_id"].nunique()),
        "n_sessions": int(len(pre_df)),
        "invariance_criterion": "Cheung & Rensvold (2002) |Delta CFI| <= 0.010",
        "scales": {},
        "item_total_exploratory": {},
    }

    print("=== Running Psychometrics & Exact Multi-Group ML CFA ===", flush=True)
    for s in SCALES:
        items = [f"{s.lower()}_{i}" for i in range(1, 7)]
        X_pre = pre_df[items].to_numpy(dtype=float)
        X_post = post_df[items].to_numpy(dtype=float)
        X_pool = pooled_df[items].to_numpy(dtype=float)

        by_group_pre = {
            GROUP_EN[g]: round(cronbach_alpha(pre_df[pre_df["ethnic_group"] == g][items].to_numpy(dtype=float)), 3)
            for g in GROUPS
        }
        a_pre = cronbach_alpha(X_pre)
        a_post = cronbach_alpha(X_post)
        a_pool = cronbach_alpha(X_pool)
        w_pre = mcdonald_omega(X_pre)
        w_pool = mcdonald_omega(X_pool)
        rii_pre = mean_inter_item_corr(X_pre)
        rii_pool = mean_inter_item_corr(X_pool)

        r_pp = float(np.corrcoef(X_pre.sum(axis=1), X_post.sum(axis=1))[0, 1])
        r_bar = 0.5 * (a_pre + a_post)
        r_change = float((r_bar - abs(r_pp)) / max(1.0 - abs(r_pp), 1e-6))

        mg_pre = run_scale_mgcfa(pre_df, items)
        mg_post = run_scale_mgcfa(post_df, items)

        # Standardized factor loadings (pooled correlation matrix 1-factor PAF)
        C_p = np.corrcoef(X_pre, rowvar=False)
        ev, evec = np.linalg.eigh(C_p)
        top_i = int(np.argmax(ev))
        lam_std = evec[:, top_i] * np.sqrt(max(float(ev[top_i]), 0.0)) / np.sqrt(len(items))
        # Use standard principal-axis loadings on R_red
        try:
            smc = np.clip(1.0 - 1.0 / np.clip(np.diag(np.linalg.pinv(C_p)), 1.0, None), 0.01, 0.99)
        except Exception:
            smc = np.full(len(items), 0.2)
        R_red = C_p.copy()
        np.fill_diagonal(R_red, smc)
        ev_r, evec_r = np.linalg.eigh(R_red)
        ti = int(np.argmax(ev_r))
        l_paf = evec_r[:, ti] * np.sqrt(max(float(ev_r[ti]), 0.0))
        if np.sum(l_paf) < 0:
            l_paf = -l_paf

        out["scales"][s] = {
            "alpha_pre_overall": round(a_pre, 3),
            "alpha_pre_by_group": by_group_pre,
            "alpha_post_overall": round(a_post, 3),
            "alpha_pool": round(a_pool, 3),
            "omega_t_pre": round(w_pre, 3),
            "omega_t_pool": round(w_pool, 3),
            "r_ii_pre": round(rii_pre, 3),
            "r_ii_pool": round(rii_pool, 3),
            "r_pre_post": round(r_pp, 3),
            "change_reliability_est": round(max(r_change, 0.0), 3),
            "paf_loadings_pre": [round(float(x), 3) for x in l_paf],
            "mean_abs_loading_pre": round(float(np.mean(np.abs(l_paf))), 3),
            "mg_cfa_pre": mg_pre,
            "mg_cfa_post": mg_post,
        }
        if s in ("IRI", "SCI2"):
            out["item_total_exploratory"][s] = {
                "pre": item_total_diagnostics(X_pre, items),
                "post": item_total_diagnostics(X_post, items),
            }

        cfg_c = mg_pre["configural"]["cfi"]
        cfg_r = mg_pre["configural"]["rmsea"]
        dc_m = mg_pre["metric_full"]["delta_cfi_vs_cfg"]
        dc_s = mg_pre["scalar_full"]["delta_cfi_vs_met"]
        dc_s_post = mg_post["scalar_full"]["delta_cfi_vs_met"]
        print(
            f"  {s:<5} | a_pre={a_pre:.3f}, a_pool={a_pool:.3f}, w_pool={w_pool:.3f}, r_ii={rii_pool:.3f}, |lam|={np.mean(np.abs(l_paf)):.3f} | "
            f"PRE CFI={cfg_c:.3f}, dCFI_met={dc_m:+.4f} ({mg_pre['metric_invariance_status']}), "
            f"dCFI_sca={dc_s:+.4f} ({mg_pre['scalar_invariance_status']}) | POST dCFI_sca={dc_s_post:+.4f} ({mg_post['scalar_invariance_status']})",
            flush=True,
        )

    out_path = RES_DIR / "psychometrics_mgcfa.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
