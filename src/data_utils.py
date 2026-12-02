# -*- coding: utf-8 -*-
"""Data loading, leakage-free fold preprocessing, metrics, and statistical tests.

Implements:
  - Exact D=55 multimodal feature matrix (audio=30, meta=11, part=14) and
    group-free D=49 variant (audio=30, meta=8, part=11)
  - Fold-exclusive PCA(20), StandardScaler, and Eq. 1 OLS residualization
  - Primary 4-scale (ICS, CSAS, SSCS, IOS) and secondary 6-scale metrics
  - Participant-cluster stratified paired bootstrap (B=10,000)
  - Exact Nadeau-Bengio (2003) corrected resampled CV t-test
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

SCALES = ["ICS", "IRI", "CSAS", "SSCS", "IOS", "SCI2"]
PRIMARY_IDX = [0, 2, 3, 4]  # ICS, CSAS, SSCS, IOS
EXPLORATORY_IDX = [1, 5]    # IRI*, SCI-2*
ETHNIC_ORDER = ["侗族", "藏族", "蒙古族"]
ACTIVITY_ORDER = ["共同聆听", "合唱跟唱", "小组分享", "歌词讨论", "民族音乐学习"]
LOCATION_ORDER = ["内蒙古锡林郭勒", "四川甘孜", "贵州黎平"]
EDU_MAP = {"大专在读": 0.0, "本科在读": 1.0, "硕士在读": 2.0}
MANDARIN_MAP = {"基础": 0.0, "一般": 1.0, "流利": 2.0}
GENDER_MAP = {"女": 0.0, "男": 1.0}


@dataclass
class RawDataset:
    df: pd.DataFrame
    mert768: np.ndarray
    acoustic10: np.ndarray
    act_onehot: np.ndarray
    loc_onehot: np.ndarray
    meta_cont: np.ndarray
    part_cont: np.ndarray
    eth_onehot: np.ndarray
    y_pre: np.ndarray
    y_post: np.ndarray
    eq1_covs: np.ndarray
    ethnic_id: np.ndarray
    participant_id: np.ndarray
    gathering_id: np.ndarray
    session_number: np.ndarray
    outer_splits: list[tuple[np.ndarray, np.ndarray]]


def load_benchmark_dataset(data_dir: Path) -> RawDataset:
    parts = pd.read_csv(data_dir / "benchmark_participants.csv")
    sess = pd.read_csv(data_dir / "benchmark_sessions.csv")
    scales = pd.read_csv(data_dir / "benchmark_scales.csv")
    npz = np.load(data_dir / "real_dtm_audio_clips.npz", allow_pickle=True)

    clip_uids = [str(x) for x in npz["clip_uid"]]
    uid_to_idx = {u: i for i, u in enumerate(clip_uids)}
    mert_all = npz["mert768"].astype(np.float64)
    ac_all = npz["acoustic10"].astype(np.float64)

    gath_sizes = sess["gathering_id"].value_counts().to_dict()
    sess["gathering_size"] = sess["gathering_id"].map(gath_sizes).astype(float)

    pre = scales[scales["timepoint"] == "pre"].copy()
    post = scales[scales["timepoint"] == "post"].copy()
    pre_cols = [f"{s.lower()}_total" for s in SCALES]
    post_cols = [f"{s.lower()}_total" for s in SCALES]

    df = (
        sess.sort_values("session_id")
        .merge(parts, on="participant_id", how="left")
        .merge(pre[["session_id"] + pre_cols], on="session_id", how="left")
        .merge(
            post[["session_id"] + post_cols].rename(
                columns={c: f"post_{c}" for c in post_cols}
            ),
            on="session_id",
            how="left",
        )
        .reset_index(drop=True)
    )

    clip_idx = np.array([uid_to_idx[str(u)] for u in df["clip_uid"]], dtype=int)
    mert768 = mert_all[clip_idx]
    acoustic10 = ac_all[clip_idx]

    act_onehot = np.zeros((len(df), len(ACTIVITY_ORDER)), dtype=np.float32)
    for i, a in enumerate(df["activity_type"]):
        act_onehot[i, ACTIVITY_ORDER.index(str(a))] = 1.0

    loc_onehot = np.zeros((len(df), len(LOCATION_ORDER)), dtype=np.float32)
    for i, loc in enumerate(df["location"]):
        loc_onehot[i, LOCATION_ORDER.index(str(loc))] = 1.0

    meta_cont = df[["session_number", "duration_minutes", "gathering_size"]].values.astype(np.float64)

    part_cont = np.column_stack([
        df["age"].values.astype(np.float64),
        df["gender"].map(GENDER_MAP).values.astype(np.float64),
        df["education"].map(EDU_MAP).values.astype(np.float64),
        df["music_experience_years"].values.astype(np.float64),
        df["mandarin_proficiency"].map(MANDARIN_MAP).values.astype(np.float64),
    ]).astype(np.float64)

    eth_map = {e: i for i, e in enumerate(ETHNIC_ORDER)}
    ethnic_id = df["ethnic_group"].map(eth_map).values.astype(np.int64)
    eth_onehot = np.zeros((len(df), 3), dtype=np.float32)
    eth_onehot[np.arange(len(df)), ethnic_id] = 1.0

    y_pre = df[pre_cols].values.astype(np.float64)
    y_post = df[[f"post_{c}" for c in post_cols]].values.astype(np.float64)
    eq1_covs = part_cont[:, :4].copy()  # age, gender, education, music_experience_years

    participant_id = df["participant_id"].values.astype(str)
    gathering_id = df["gathering_id"].values.astype(str)
    session_number = df["session_number"].values.astype(int)

    sgkf = StratifiedGroupKFold(n_splits=5)
    outer_splits = [
        (tr_idx, te_idx)
        for tr_idx, te_idx in sgkf.split(np.zeros(len(df)), ethnic_id, groups=participant_id)
    ]

    return RawDataset(
        df=df,
        mert768=mert768,
        acoustic10=acoustic10,
        act_onehot=act_onehot,
        loc_onehot=loc_onehot,
        meta_cont=meta_cont,
        part_cont=part_cont,
        eth_onehot=eth_onehot,
        y_pre=y_pre,
        y_post=y_post,
        eq1_covs=eq1_covs,
        ethnic_id=ethnic_id,
        participant_id=participant_id,
        gathering_id=gathering_id,
        session_number=session_number,
        outer_splits=outer_splits,
    )


def make_inner_split(ds: RawDataset, tr_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split outer-train indices into participant-disjoint ~80% inner-train and ~20% inner-val."""
    sgkf = StratifiedGroupKFold(n_splits=5)
    sub_tr, sub_va = next(
        sgkf.split(np.zeros(len(tr_idx)), ds.ethnic_id[tr_idx], groups=ds.participant_id[tr_idx])
    )
    return tr_idx[sub_tr], tr_idx[sub_va]


def fit_fold_features_and_targets(
    ds: RawDataset,
    fit_idx: np.ndarray,
    eval_idxs: list[np.ndarray],
    group_free: bool = False,
    group_norm: bool = False,
    pca_dim: int = 20,
) -> dict:
    """Fit PCA, StandardScalers, and Eq. 1 OLS residualization strictly on fit_idx."""
    pca = PCA(n_components=pca_dim, random_state=42)
    mert_fit = pca.fit_transform(ds.mert768[fit_idx])
    sc_mert = StandardScaler().fit(mert_fit)
    sc_ac = StandardScaler().fit(ds.acoustic10[fit_idx])
    sc_mcont = StandardScaler().fit(ds.meta_cont[fit_idx])
    sc_pcont = StandardScaler().fit(ds.part_cont[fit_idx])
    sc_ypre = StandardScaler().fit(ds.y_pre[fit_idx])
    sc_cov = StandardScaler().fit(ds.eq1_covs[fit_idx])

    # Eq. 1 OLS residualization per scale (strictly on fit_idx; excludes ethnic_group)
    cov_fit = sc_cov.transform(ds.eq1_covs[fit_idx])
    ols_betas = []
    y_adj_fit = np.zeros_like(ds.y_post[fit_idx], dtype=np.float64)
    for k in range(6):
        Xk = np.column_stack([np.ones(len(fit_idx)), ds.y_pre[fit_idx, k], cov_fit])
        yk = ds.y_post[fit_idx, k]
        beta, _, _, _ = np.linalg.lstsq(Xk, yk, rcond=None)
        ols_betas.append(beta)
        y_adj_fit[:, k] = yk - (Xk @ beta)

    sc_yadj = StandardScaler().fit(y_adj_fit)

    def _transform(idxs: np.ndarray, precomputed_y_adj: np.ndarray | None = None):
        mert_t = sc_mert.transform(pca.transform(ds.mert768[idxs]))
        ac_t = sc_ac.transform(ds.acoustic10[idxs])
        xa = np.hstack([mert_t, ac_t]).astype(np.float32)

        mc_t = sc_mcont.transform(ds.meta_cont[idxs])
        if group_free:
            xm = np.hstack([ds.act_onehot[idxs], mc_t]).astype(np.float32)
        else:
            xm = np.hstack([ds.act_onehot[idxs], ds.loc_onehot[idxs], mc_t]).astype(np.float32)

        pc_t = sc_pcont.transform(ds.part_cont[idxs])
        yp_t = sc_ypre.transform(ds.y_pre[idxs])
        if group_free:
            xp = np.hstack([pc_t, yp_t]).astype(np.float32)
        else:
            xp = np.hstack([pc_t, ds.eth_onehot[idxs], yp_t]).astype(np.float32)

        if precomputed_y_adj is not None:
            y_adj = precomputed_y_adj
        else:
            cov_t = sc_cov.transform(ds.eq1_covs[idxs])
            y_adj = np.zeros_like(ds.y_post[idxs], dtype=np.float32)
            for k in range(6):
                Xk = np.column_stack([np.ones(len(idxs)), ds.y_pre[idxs, k], cov_t])
                y_adj[:, k] = ds.y_post[idxs, k] - (Xk @ ols_betas[k])

        y_adj_z = sc_yadj.transform(y_adj).astype(np.float32)
        return xa, xm, xp, ds.ethnic_id[idxs], y_adj.astype(np.float32), y_adj_z

    out = {"fit": _transform(fit_idx, y_adj_fit), "eval": [], "sc_yadj": sc_yadj}
    for e_idx in eval_idxs:
        out["eval"].append(_transform(e_idx))

    if group_norm:
        # Within-ethnic-group standardization fit strictly on fit_idx
        xa_f, xm_f, xp_f, eth_f, y_f, yz_f = out["fit"]
        X_f = np.hstack([xa_f, xm_f, xp_f])
        means, stds = {}, {}
        for g in (0, 1, 2):
            m_g = eth_f == g
            means[g] = X_f[m_g].mean(axis=0)
            stds[g] = np.where(X_f[m_g].std(axis=0) > 1e-6, X_f[m_g].std(axis=0), 1.0)
            X_f[m_g] = (X_f[m_g] - means[g]) / stds[g]
        da, dm = xa_f.shape[1], xm_f.shape[1]
        out["fit"] = (X_f[:, :da], X_f[:, da:da + dm], X_f[:, da + dm:], eth_f, y_f, yz_f)
        new_eval = []
        for xa_e, xm_e, xp_e, eth_e, y_e, yz_e in out["eval"]:
            X_e = np.hstack([xa_e, xm_e, xp_e])
            for g in (0, 1, 2):
                m_g = eth_e == g
                if np.any(m_g):
                    X_e[m_g] = (X_e[m_g] - means[g]) / stds[g]
            new_eval.append((X_e[:, :da], X_e[:, da:da + dm], X_e[:, da + dm:], eth_e, y_e, yz_e))
        out["eval"] = new_eval

    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute per-scale, primary R2_4, and secondary R2_6 metrics in raw residual units."""
    r2_per = [float(r2_score(y_true[:, k], y_pred[:, k])) for k in range(6)]
    rmse_per = [float(root_mean_squared_error(y_true[:, k], y_pred[:, k])) for k in range(6)]
    mae_per = [float(mean_absolute_error(y_true[:, k], y_pred[:, k])) for k in range(6)]
    for k in range(6):
        assert mae_per[k] <= rmse_per[k] + 1e-9, f"MAE > RMSE anomaly at scale {k}"

    return {
        "r2_4": float(np.mean([r2_per[k] for k in PRIMARY_IDX])),
        "rmse_4": float(np.mean([rmse_per[k] for k in PRIMARY_IDX])),
        "mae_4": float(np.mean([mae_per[k] for k in PRIMARY_IDX])),
        "r2_6": float(np.mean(r2_per)),
        "rmse_6": float(np.mean(rmse_per)),
        "mae_6": float(np.mean(mae_per)),
        "r2_per_scale": {SCALES[k]: round(r2_per[k], 6) for k in range(6)},
        "rmse_per_scale": {SCALES[k]: round(rmse_per[k], 6) for k in range(6)},
        "mae_per_scale": {SCALES[k]: round(mae_per[k], 6) for k in range(6)},
    }


def compute_fold_averaged_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, outer_splits: list[tuple[np.ndarray, np.ndarray]]
) -> dict:
    fold_r2_4, fold_r2_6, fold_rmse_4, fold_mae_4 = [], [], [], []
    for _, te_idx in outer_splits:
        m = compute_metrics(y_true[te_idx], y_pred[te_idx])
        fold_r2_4.append(m["r2_4"])
        fold_r2_6.append(m["r2_6"])
        fold_rmse_4.append(m["rmse_4"])
        fold_mae_4.append(m["mae_4"])
    return {
        "r2_4_fold_mean": float(np.mean(fold_r2_4)),
        "r2_4_fold_sd": float(np.std(fold_r2_4, ddof=1)),
        "r2_6_fold_mean": float(np.mean(fold_r2_6)),
        "r2_6_fold_sd": float(np.std(fold_r2_6, ddof=1)),
        "rmse_4_fold_mean": float(np.mean(fold_rmse_4)),
        "rmse_4_fold_sd": float(np.std(fold_rmse_4, ddof=1)),
        "mae_4_fold_mean": float(np.mean(fold_mae_4)),
        "mae_4_fold_sd": float(np.std(fold_mae_4, ddof=1)),
        "fold_r2_4": [float(x) for x in fold_r2_4],
        "fold_r2_6": [float(x) for x in fold_r2_6],
    }


def nadeau_bengio_ttest(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    scale_idxs: list[int],
) -> dict:
    """Exact Nadeau & Bengio (2003) corrected resampled CV t-test on fold MSE diffs."""
    diffs = []
    ratios = []
    for tr_idx, te_idx in outer_splits:
        mse_a = float(np.mean((y_true[te_idx][:, scale_idxs] - pred_a[te_idx][:, scale_idxs]) ** 2))
        mse_b = float(np.mean((y_true[te_idx][:, scale_idxs] - pred_b[te_idx][:, scale_idxs]) ** 2))
        diffs.append(mse_b - mse_a)  # positive means A has lower error than B
        ratios.append(len(te_idx) / len(tr_idx))
    K = len(diffs)
    mean_d = float(np.mean(diffs))
    s2 = float(np.var(diffs, ddof=1))
    corr_var = (1.0 / K + float(np.mean(ratios))) * s2
    if corr_var <= 0.0:
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat = mean_d / float(np.sqrt(corr_var))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=K - 1))
    return {"t_stat": round(t_stat, 4), "p_val": float(p_val), "mean_mse_diff": round(mean_d, 6)}


def stratified_participant_bootstrap(
    ds: RawDataset,
    y_true: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    ref_name: str,
    B: int = 10000,
    seed: int = 42,
) -> dict:
    """Participant-cluster stratified paired bootstrap across B resamples."""
    rng = np.random.default_rng(seed)
    pid_rows = {}
    for g in (0, 1, 2):
        g_pids = np.unique(ds.participant_id[ds.ethnic_id == g])
        pid_rows[g] = [np.where(ds.participant_id == p)[0] for p in g_pids]

    # Pre-build index arrays of participant clusters per stratum
    boot_indices = []
    for _ in range(B):
        idx_parts = []
        for g in (0, 1, 2):
            clusters = pid_rows[g]
            chosen = rng.integers(0, len(clusters), size=len(clusters))
            idx_parts.extend([clusters[c] for c in chosen])
        boot_indices.append(np.concatenate(idx_parts))

    def _r2_vec(yt: np.ndarray, yp: np.ndarray, idxs: list[int]) -> float:
        yt_s = yt[:, idxs]
        yp_s = yp[:, idxs]
        ss_res = np.sum((yt_s - yp_s) ** 2, axis=0)
        ss_tot = np.sum((yt_s - np.mean(yt_s, axis=0, keepdims=True)) ** 2, axis=0)
        return float(np.mean(1.0 - ss_res / np.maximum(ss_tot, 1e-12)))

    out = {}
    ref_r2_4_arr = np.empty(B, dtype=float)
    ref_r2_6_arr = np.empty(B, dtype=float)
    yt_ref = y_true
    yp_ref = preds_dict[ref_name]
    for b, b_idx in enumerate(boot_indices):
        yt_b = yt_ref[b_idx]
        yp_b = yp_ref[b_idx]
        ref_r2_4_arr[b] = _r2_vec(yt_b, yp_b, PRIMARY_IDX)
        ref_r2_6_arr[b] = _r2_vec(yt_b, yp_b, list(range(6)))

    for name, yp in preds_dict.items():
        r2_4_arr = np.empty(B, dtype=float)
        r2_6_arr = np.empty(B, dtype=float)
        if name == ref_name:
            r2_4_arr = ref_r2_4_arr
            r2_6_arr = ref_r2_6_arr
        else:
            for b, b_idx in enumerate(boot_indices):
                yt_b = yt_ref[b_idx]
                yp_b = yp[b_idx]
                r2_4_arr[b] = _r2_vec(yt_b, yp_b, PRIMARY_IDX)
                r2_6_arr[b] = _r2_vec(yt_b, yp_b, list(range(6)))

        d4 = ref_r2_4_arr - r2_4_arr
        d6 = ref_r2_6_arr - r2_6_arr
        # Two-sided paired bootstrap p-value with +1 Laplace continuity bound
        p4 = float(2.0 * min((np.sum(d4 <= 0) + 1) / (B + 1), (np.sum(d4 >= 0) + 1) / (B + 1)))
        p6 = float(2.0 * min((np.sum(d6 <= 0) + 1) / (B + 1), (np.sum(d6 >= 0) + 1) / (B + 1)))
        p4 = min(1.0, p4)
        p6 = min(1.0, p6)
        out[name] = {
            "r2_4_ci95": [round(float(np.percentile(r2_4_arr, 2.5)), 4), round(float(np.percentile(r2_4_arr, 97.5)), 4)],
            "r2_6_ci95": [round(float(np.percentile(r2_6_arr, 2.5)), 4), round(float(np.percentile(r2_6_arr, 97.5)), 4)],
            "delta_r2_4_ci95": [round(float(np.percentile(d4, 2.5)), 4), round(float(np.percentile(d4, 97.5)), 4)],
            "delta_r2_6_ci95": [round(float(np.percentile(d6, 2.5)), 4), round(float(np.percentile(d6, 97.5)), 4)],
            "p_boot_r2_4": float(p4),
            "p_boot_r2_6": float(p6),
        }
    return out
