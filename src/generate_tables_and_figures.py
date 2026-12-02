# -*- coding: utf-8 -*-
"""Programmatic Table & Figure Generator + OOF Parity Assertions.

Reads ONLY verified outputs in results/ and data/:
  - Re-verifies OOF predictions against all_results.json (max_diff < 1e-4)
  - Emits LaTeX table fragments into ../manuscript/tables/
  - Emits 600 DPI Type-42 PDF + PNG figures into figures/ and ../manuscript/figures/
"""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
})

SRC_DIR = Path(__file__).resolve().parent
REL_DIR = SRC_DIR.parent
DATA_DIR = REL_DIR / "data"
RES_DIR = REL_DIR / "results"
FIG_REL_DIR = REL_DIR / "figures"
MS_DIR = REL_DIR.parent / "manuscript"
TAB_DIR = MS_DIR / "tables"
FIG_MS_DIR = MS_DIR / "figures"

sys.path.insert(0, str(SRC_DIR))
from data_utils import PRIMARY_IDX, SCALES, compute_metrics

PALETTE = {
    "blue": "#1f77b4",
    "teal": "#008080",
    "orange": "#d95f02",
    "purple": "#7570b3",
    "green": "#1b9e77",
    "red": "#c0392b",
    "gray": "#6c757d",
    "slate": "#2c3e50",
    "gold": "#e6ab02",
}


def save_fig(fig, stem: str) -> None:
    FIG_REL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_MS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_REL_DIR / f"{stem}.pdf"
    png_p = FIG_REL_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=600, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.06)
    shutil.copy2(pdf_p, FIG_MS_DIR / f"{stem}.pdf")
    shutil.copy2(png_p, FIG_MS_DIR / f"{stem}.png")
    plt.close(fig)


def run_oof_consistency_audit(all_res: dict, npz: np.lib.npyio.NpzFile) -> None:
    yt = npz["y_true_oof"]
    max_diff = 0.0
    # 1. Table 3
    for k, row in all_res["exp1_main_benchmark"]["models"].items():
        cm = compute_metrics(yt, npz[k])
        max_diff = max(
            max_diff,
            abs(cm["r2_4"] - row["r2_4"]),
            abs(cm["rmse_4"] - row["rmse_4"]),
            abs(cm["mae_4"] - row["mae_4"]),
            abs(cm["r2_6"] - row["r2_6"]),
        )
    # 2. AMP == M1_Full
    amp_diff = float(np.max(np.abs(npz["M1_Full"] - npz["Exp4_AMP"])))
    max_diff = max(max_diff, amp_diff)
    # 3. Exp 4 combos & Table S5
    for cname, cd in all_res["exp4_modalities_subgroups"]["modality_combos"].items():
        cm = compute_metrics(yt, npz[f"Exp4_{cname}"])
        max_diff = max(max_diff, abs(cm["r2_4"] - cd["r2_4"]), abs(cm["r2_6"] - cd["r2_6"]))
    for s_idx, sname in enumerate(SCALES):
        s_row = all_res["exp4_modalities_subgroups"]["scale_full_vs_part_only"][sname]
        r2f = float(r2_score(yt[:, s_idx], npz["M1_Full"][:, s_idx]))
        r2p = float(r2_score(yt[:, s_idx], npz["B1b_PartOnly"][:, s_idx]))
        max_diff = max(max_diff, abs(r2f - s_row["full_r2"]), abs(r2p - s_row["part_only_r2"]))

    assert max_diff < 1e-4, f"OOF consistency failure: max_diff={max_diff}"
    print(f"ALL TABLE-OOF CONSISTENCY ASSERTIONS PASSED (max_diff < 1e-4, observed={max_diff:.2e})")


def _fmt_p(p: float) -> str:
    if p < 0.0001:
        return "$<0.0001$"
    return f"${p:.4f}$"


def generate_tables(all_res: dict, psych: dict, pb: dict, pub_val: dict, dap: dict, npz) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DATA_DIR / "benchmark_metadata.json").read_text(encoding="utf-8"))

    # --- Table 1: Benchmark Summary ---
    t1 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Summary of \textit{SyncEthMu-220-Bench} structure and external public validation cohort.}",
        r"\label{tab:benchmark_summary}",
        r"\small",
        r"\begin{tabular}{llp{7.5cm}}",
        r"\toprule",
        r"\textbf{Component} & \textbf{Count / Scope} & \textbf{Empirical Source \& Provenance} \\",
        r"\midrule",
        rf"Anchored Participants ($N_{{\text{{part}}}}$) & {meta['n_participants']} (Dong 71, Tibetan 69, Mongolian 80) & Demographic/experience profiles paired with baseline scale anchors from Zenodo 14748430 ($n=1,973$) \& 17725677 ($n=263$). \\",
        rf"Participant-Session Records ($N_{{\text{{obs}}}}$) & {meta['n_participant_sessions']} (3--5/participant; 2,550 timepoints) & Chronological repeated measures (pre/post/delayed) with Eq.~1 covariate residualization. \\",
        rf"Multi-Participant Gatherings ($N_{{\text{{gath}}}}$) & {meta['n_unique_gatherings']} (50 per cultural setting) & Shared gathering context across 3 regional settings and 5 structured activity types. \\",
        rf"Real Ethnic Music Clips & 514 pool ({meta['n_unique_clips']} assigned from {meta['n_unique_source_recordings']} sources) & 30-s real WAV excerpts: real 768-D MERT-v1-95M Layer-12 embeddings (PCA-20/fold) + 10 librosa descriptors. \\",
        rf"External Real Validation ($n$) & {pub_val['n']} complete cases (Psy 33, Mus 31, Mt 30, nomus 20) & Pure real human dataset (Zenodo 10.5281/zenodo.17725677 Study 1; zero synthetic components). \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab1_benchmark_summary.tex").write_text("\n".join(t1), encoding="utf-8")

    # --- Table 2: Psychometrics Summary ---
    t2 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Item-level reliability and Multi-Group MACS ML CFA measurement invariance across primary and exploratory scales ($N_{\text{part}}=220$, $N_{\text{obs}}=850$).}",
        r"\label{tab:psychometrics}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\textbf{Scale} & \textbf{Role} & $\alpha_{\text{pre}}$ & $\alpha_{\text{pool}}$ & $\omega_t$ & $\bar{r}_{ii}$ & $|\bar{\lambda}|$ & \textbf{Pre Metric / Scalar} & \textbf{Post Metric / Scalar} \\",
        r"\midrule",
    ]
    role_map = {"ICS": "Primary", "CSAS": "Primary", "SSCS": "Primary", "IOS": "Primary", "IRI": "Exploratory*", "SCI2": "Exploratory*"}
    disp_map = {"ICS": "ICS", "CSAS": "CSAS", "SSCS": "SSCS", "IOS": "IOS (verbal)", "IRI": "IRI*", "SCI2": "SCI-2*"}
    for s in ["ICS", "CSAS", "SSCS", "IOS", "IRI", "SCI2"]:
        sc = psych["scales"][s]
        pre_s = f"{sc['mg_cfa_pre']['metric_invariance_status']} / {sc['mg_cfa_pre']['scalar_invariance_status']}"
        post_s = f"{sc['mg_cfa_post']['metric_invariance_status']} / {sc['mg_cfa_post']['scalar_invariance_status']}"
        t2.append(
            f"{disp_map[s]} & {role_map[s]} & {sc['alpha_pre_overall']:.3f} & {sc['alpha_pool']:.3f} & {sc['omega_t_pool']:.3f} & {sc['r_ii_pool']:.3f} & {sc['mean_abs_loading_pre']:.3f} & {pre_s} & {post_s} \\\\"
        )
    t2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{2pt}\parbox{\textwidth}{\footnotesize *Exploratory low-consistency / non-invariant scales excluded from the primary composite endpoint $R^2_4$. Full nested $\chi^2$, $\text{df}$, $\text{CFI}$, $\Delta\text{CFI}$, and freed items (\texttt{ios\_4}, \texttt{ics\_5}) are reported in Table~S3.}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab2_psychometrics.tex").write_text("\n".join(t2), encoding="utf-8")

    # --- Table 3: Main Benchmark ---
    m_labels = {
        "B1_PreOnly": "B1 Pre-only (Linear)",
        "B1b_PartOnly": "B1b Part-only (AdaIN)",
        "B2_Ridge": "B2 Ridge",
        "B3_Lasso": "B3 Lasso",
        "B4_ElasticNet": "B4 ElasticNet",
        "B5_RF": "B5 Random Forest",
        "B6_XGBoost": "B6 XGBoost",
        "B7_SVR": "B7 SVR-RBF",
        "B8_kNN": "B8 k-NN",
        "B9_MulT": "B9 MulT",
        "B10_TFN": "B10 TFN",
        "B11_LMF": "B11 LMF",
        "B12_MLP_MMD": "B12 MLP+MMD",
        "B13_MLP_CORAL": "B13 MLP+CORAL",
        "B14_TabNet": "B14 TabNet",
        "B15_XGB_PolyFE": "B15 XGB+PolyFE",
        "B16_AutoML_Selector": "B16 AutoML-Selector",
        "M4_Plain": "M4 SSP-MFN Plain",
        "M3_NoAdaIN": "M3 SSP-MFN No-AdaIN",
        "M2_NoGate": "M2 SSP-MFN No-Gate",
        "M1_Full": r"\textbf{M1 SSP-MFN Full}",
    }
    t3 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Main benchmark performance on \textit{SyncEthMu-220-Bench} (5-fold participant-grouped CV, raw 6-item sum-score residual units). Primary outcome $R^2_4$ averages ICS, CSAS, SSCS, and IOS; $p_{\text{Bonf}}$ reflects Bonferroni correction ($\alpha_{\text{Bonf}}=0.05/16=0.003125$) from $B=10,000$ participant-cluster stratified paired bootstrap against M1 Full.}",
        r"\label{tab:main_benchmark}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Params} & $R^2_4$ \textbf{Pooled [95\% CI]} & $R^2_4$ \textbf{Fold Mean$\pm$SD} & $\text{RMSE}_4$ & $\text{MAE}_4$ & $p_{\text{Bonf}}$ ($R^2_4$) & $R^2_6$ \textbf{Pooled} \\",
        r"\midrule",
    ]
    mods = all_res["exp1_main_benchmark"]["models"]
    for k, lbl in m_labels.items():
        if k in ("M4_Plain",):
            t3.append(r"\midrule")
        r = mods[k]
        p_str = "--" if r["n_params"] is None else f"{r['n_params']:,}"
        ci_str = f"[{r['r2_4_ci95'][0]:.4f}, {r['r2_4_ci95'][1]:.4f}]"
        pb_str = "--" if k == "M1_Full" else _fmt_p(r["p_bonf_r2_4"])
        r2_4_str = f"\\textbf{{{r['r2_4']:.4f}}}" if k == "M1_Full" else f"{r['r2_4']:.4f}"
        t3.append(
            f"{lbl} & {p_str} & {r2_4_str} {ci_str} & {r['fold_r2_4_mean']:.4f}$\\pm${r['fold_r2_4_sd']:.4f} & {r['rmse_4']:.4f} & {r['mae_4']:.4f} & {pb_str} & {r['r2_6']:.4f} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (TAB_DIR / "tab3_main_benchmark.tex").write_text("\n".join(t3), encoding="utf-8")

    # --- Table 4: Routing Concordance & Stability ---
    stab = all_res["exp5_interpretability"]["fold_stability_l1_simplex"]
    conc = all_res["exp5_interpretability"]["concordance_n18"]
    t4 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{L1-simplex fold stability and dependence-aware $n=18$ modality-importance concordance across attribution methods.}",
        r"\label{tab:routing_concordance}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method / Comparator} & \textbf{Fold SD (pp)} & \textbf{Mean CV (\%)} & \textbf{Med. CV (\%)} & $\rho$ \textbf{vs Raw} & $r$ \textbf{vs Raw} & $p_{\text{perm,10k}}$ ($p_{\text{Holm}}$) & $\rho$ \textbf{vs NormAdj} \\",
        r"\midrule",
    ]
    rows_t4 = [
        ("SSP_Routing_Raw", "SSP-MFN Routing (Raw)", True),
        ("SSP_Routing_NormAdj", "SSP-MFN Routing (Norm-Adj.)", True),
        ("WithinModel_Perm_Uncond", "Within-Model Block Perm (Uncond.)", False),
        ("WithinModel_Perm_WithinGrp", "Within-Model Block Perm (Within-Grp)", False),
        ("RF_TreeSHAP", "RF Exact TreeSHAP", False),
        ("XGB_TreeSHAP", "XGBoost Exact TreeSHAP", False),
        ("RF_BlockPerm", "RF Block Permutation", False),
        ("XGB_BlockPerm", "XGBoost Block Permutation", False),
    ]
    for key, lbl, is_self in rows_t4:
        st = stab[key]
        if is_self:
            t4.append(f"{lbl} & {st['mean_fold_sd_pp']:.2f} & {st['mean_cv_pct']:.2f} & {st['median_cv_pct']:.2f} & -- & -- & -- & -- \\\\")
        else:
            cr = conc["SSP_Routing_Raw"][key]
            cn = conc["SSP_Routing_NormAdj"][key]
            p_cell = f"{_fmt_p(cr['p_perm_restricted_10k'])} ({_fmt_p(cr['p_holm_bonferroni'])})"
            t4.append(
                f"{lbl} & {st['mean_fold_sd_pp']:.2f} & {st['mean_cv_pct']:.2f} & {st['median_cv_pct']:.2f} & {cr['spearman_rho']:.3f} & {cr['pearson_r']:.3f} & {p_cell} & {cn['spearman_rho']:.3f} \\\\"
            )
    gt_r = conc["SSP_Routing_Raw"]["Analytical_GT_SignalShare"]
    gt_n = conc["SSP_Routing_NormAdj"]["Analytical_GT_SignalShare"]
    t4.append(r"\midrule")
    t4.append(f"Analytical Benchmark Signal Share & -- & -- & -- & {gt_r['spearman_rho']:.3f} & {gt_r['pearson_r']:.3f} & {_fmt_p(gt_r['p_perm_restricted_10k'])} (--) & {gt_n['spearman_rho']:.3f} \\\\")
    t4 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (TAB_DIR / "tab4_routing_concordance.tex").write_text("\n".join(t4), encoding="utf-8")

    # --- Table 5: Modality Combos & Ethnic Subgroups ---
    e4c = all_res["exp4_modalities_subgroups"]["modality_combos"]
    e4s = all_res["exp4_modalities_subgroups"]["ethnic_subgroups"]
    t5 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Modality subset ablation (left) and ethnic-subgroup performance under Full vs.\ Participant-only routing (right). \texttt{AMP} is identically matched to \texttt{M1 Full} and \texttt{P} to \texttt{B1b Part-only}.}",
        r"\label{tab:modality_subgroups}",
        r"\small",
        r"\begin{tabular}{lccc|lcccc}",
        r"\toprule",
        r"\textbf{Subset} & $R^2_4$ & $\text{RMSE}_4$ & $R^2_6$ & \textbf{Subgroup} & $N_{\text{part}}$ ($N_{\text{obs}}$) & \textbf{Full $R^2_4$} & \textbf{Part $R^2_4$} & $\Delta R^2_4$ \\",
        r"\midrule",
    ]
    sub_list = list(e4s.items())
    comb_list = list(e4c.items())
    for i in range(len(comb_list)):
        cname, cd = comb_list[i]
        left = f"{cname} & {cd['r2_4']:.4f} & {cd['rmse_4']:.4f} & {cd['r2_6']:.4f}"
        if i < len(sub_list):
            gn, gd = sub_list[i]
            right = f"{gn} & {gd['n_part']} ({gd['n_obs']}) & {gd['full_r2_4']:.4f} & {gd['part_only_r2_4']:.4f} & $+{gd['delta_r2_4_full_minus_part']:.4f}$"
        else:
            right = " & & & & "
        t5.append(f"{left} & {right} \\\\")
    t5 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tab5_modality_subgroups.tex").write_text("\n".join(t5), encoding="utf-8")

    # --- Table 6: Gathering-Held-Out, Two-Way Disjoint, LOGO, Few-Shot ---
    g6 = all_res["exp6_generalization"]
    gho = g6["gathering_held_out"]
    tw = g6["two_way_participant_and_gathering_disjoint"]
    fs = g6["few_shot_participant_disjoint"]
    t6 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Cross-gathering, two-way disjoint, Zero-Shot LOGO, and participant-disjoint few-shot AdaIN calibration ($R^2_4$).}",
        r"\label{tab:generalization}",
        r"\small",
        r"\begin{tabular}{lccc|lccc}",
        r"\toprule",
        r"\textbf{Regime / Model} & $R^2_4$ & \textbf{Contrast vs M3} & \textbf{Note} & \textbf{Few-Shot Budget} & \textbf{Mean $k$} & \textbf{Embed+Affine} & \textbf{Embed-Only} \\",
        r"\midrule",
        f"Gathering-Held-Out M1 & {gho['M1_Full_r2_4']:.4f} & $+{gho['M1_Full_r2_4']-gho['M3_NoAdaIN_r2_4']:.4f}$ & $N_{{\\text{{gath}}}}=150$ & Zero-Shot LOGO & 0 & {np.mean([v['M1_ZeroShot_R2_4'] for v in g6['zero_shot_logo'].values()]):.4f} & -- \\\\",
        f"Gathering-Held-Out M3 & {gho['M3_NoAdaIN_r2_4']:.4f} & -- & No AdaIN & $m=2$ part. & {fs['2']['mean_k_sessions']:.1f} & {fs['2']['full_adain_r2_4_mean']:.4f} & {fs['2']['embed_only_r2_4_mean']:.4f} \\\\",
        f"Two-Way Disjoint M1 & {tw['M1_Full_mean_r2_4']:.4f} & $+{tw['M1_Full_mean_r2_4']-tw['M3_NoAdaIN_mean_r2_4']:.4f}$ & Part$\\cap$Gath$=\\emptyset$ & $m=4$ part. & {fs['4']['mean_k_sessions']:.1f} & {fs['4']['full_adain_r2_4_mean']:.4f} & {fs['4']['embed_only_r2_4_mean']:.4f} \\\\",
        f"Two-Way Disjoint M3 & {tw['M3_NoAdaIN_mean_r2_4']:.4f} & -- & Part$\\cap$Gath$=\\emptyset$ & $m=6$ part. & {fs['6']['mean_k_sessions']:.1f} & {fs['6']['full_adain_r2_4_mean']:.4f} & {fs['6']['embed_only_r2_4_mean']:.4f} \\\\",
        f"Two-Way Disjoint XGB & {tw['XGBoost_mean_r2_4']:.4f} & -- & Part$\\cap$Gath$=\\emptyset$ & $m=8$ part. & {fs['8']['mean_k_sessions']:.1f} & {fs['8']['full_adain_r2_4_mean']:.4f} & {fs['8']['embed_only_r2_4_mean']:.4f} \\\\",
        f"LOGO XGBoost (mean) & {np.mean([v['XGBoost_R2_4'] for v in g6['zero_shot_logo'].values()]):.4f} & -- & Cross-group & $m=12$ part. & {fs['12']['mean_k_sessions']:.1f} & {fs['12']['full_adain_r2_4_mean']:.4f} & {fs['12']['embed_only_r2_4_mean']:.4f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab6_gathering_logo_fewshot.tex").write_text("\n".join(t6), encoding="utf-8")

    # --- Table 7: 10-seed Ablation + Group-Conditioning ---
    v10 = all_res["exp2_ablations"]["variants_10seed"]
    t22 = all_res["exp2_ablations"]["two_by_two_interaction"]
    t7 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ten-seed architectural ablations and group-conditioning regimes on \textit{SyncEthMu-220-Bench} ($R^2_4$). Interaction contrast $\Delta R^2_{\text{int}} = " + f"{t22['delta_r2_int']:+.4f}" + r"$ (95\% CI $[" + f"{t22['ci95'][0]:.4f}, {t22['ci95'][1]:.4f}" + r"]$, $p=" + f"{t22['p_boot']:.4f}" + r"$).}",
        r"\label{tab:ablations_groupcond}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Params} & \textbf{Seed Mean$\pm$SD ($R^2_4$)} & \textbf{10-Seed Ens. $R^2_4$} & \textbf{10-Seed Ens. $R^2_6$} \\",
        r"\midrule",
    ]
    for vk, vlbl in [
        ("M1_Full", "SSP-MFN Full (Softmax + Sigmoid + AdaIN)"),
        ("V_NoSoftmaxAttn", "No-Softmax-Attn (Sigmoid Gate / 3 + AdaIN)"),
        ("M2_NoGate", "No-Gate (Uniform Mean + AdaIN)"),
        ("V_FiLM", "FiLM (Unnormalized Group Affine)"),
        ("M3_NoAdaIN", "No-AdaIN (Standard LayerNorm)"),
        ("M4_Plain", "Plain (Mean Pool + LayerNorm)"),
        ("V_ConcatMLP", "Concat-MLP (Flat Concatenation)"),
    ]:
        r = v10[vk]
        t7.append(f"{vlbl} & {r['n_params']:,} & {r['mean_seed_r2_4']:.4f}$\\pm${r['sd_seed_r2_4']:.4f} & {r['ens_oof_r2_4']:.4f} & {r['ens_oof_r2_6']:.4f} \\\\")
    t7 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tab7_ablations_groupcond.tex").write_text("\n".join(t7), encoding="utf-8")

    # --- Table 7B: 4 Group-Conditioning Regimes on Classic Baselines & d_emb Sweep ---
    gc = all_res["exp2_ablations"]["group_conditioning_regimes"]
    demb = all_res["exp2_ablations"]["d_emb_sweep"]
    t7b = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Group-conditioning regimes across classic tabular baselines (left) and AdaIN embedding-dimension sweep for SSP-MFN (right, 5-seed ensemble $R^2_4$).}",
        r"\label{tab:groupcond_demb}",
        r"\small",
        r"\begin{tabular}{lccccc|lccc}",
        r"\toprule",
        r"\textbf{Regime} & $D$ & \textbf{Ridge} & \textbf{RF} & \textbf{XGB} & \textbf{SVR} & $d_{\text{emb}}$ & \textbf{Params} & \textbf{Seed Mean$\pm$SD} & \textbf{Ens. $R^2_4$} \\",
        r"\midrule",
    ]
    gc_rows = [
        ("wo_Group", "w/o Group"),
        ("Plus_OneHot", "+One-Hot"),
        ("Group_Norm", "Group-Norm"),
        ("Group_x_Feat", "Group$\\times$Feat"),
    ]
    d_rows = list(demb.items())
    for idx_r in range(max(len(gc_rows), len(d_rows))):
        if idx_r < len(gc_rows):
            gk, glbl = gc_rows[idx_r]
            dval = gc[gk]["Ridge"]["D"]
            left = f"{glbl} & {dval} & {gc[gk]['Ridge']['r2_4']:.4f} & {gc[gk]['RF']['r2_4']:.4f} & {gc[gk]['XGBoost']['r2_4']:.4f} & {gc[gk]['SVR']['r2_4']:.4f}"
        else:
            left = " & & & & & "
        if idx_r < len(d_rows):
            dk, dv = d_rows[idx_r]
            right = f"{dk} & {dv['n_params']:,} & {dv['mean_seed_r2_4']:.4f}$\\pm${dv['sd_seed_r2_4']:.4f} & {dv['ens_r2_4']:.4f}"
        else:
            right = " & & & "
        t7b.append(f"{left} & {right} \\\\")
    t7b += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tab7b_groupcond_demb.tex").write_text("\n".join(t7b), encoding="utf-8")

    # --- Table 8: Active Falsification Controls ---
    f55 = all_res["exp3_falsification"]["d55_standard"]
    f49 = all_res["exp3_falsification"]["d49_group_free"]
    t8 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Capacity-matched active falsification controls across standard ($D=55$) and strictly group-free ($D=49$) inputs (5-seed ensembles).}",
        r"\label{tab:falsification}",
        r"\small",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Control} & \textbf{Conditioning Mechanism} & $D=55$ $R^2_4$ & $p_{\text{boot}}$ vs C0 & $D=49$ $R^2_4$ & $p_{\text{boot}}$ vs C0 \\",
        r"\midrule",
    ]
    for ck, clbl, is_c0 in [
        ("C0_True_Group_AdaIN", "C0 True Group AdaIN (Reference)", True),
        ("C1_Permuted_Group", "C1 Participant-Shuffled Group IDs", False),
        ("C2_const_ZeroEmbed", "C2\\_const Frozen Zero Embed ($b_{\\text{aff}}$)", False),
        ("C2_rand_id_OrthoPseudoID", "C2\\_rand\\_id Active Random Orthogonal IDs", False),
        ("C2_self_cond_ActiveAdaIN", "C2\\_self\\_cond Active Self-AdaIN (No Label)", False),
    ]:
        r55, r49 = f55[ck], f49[ck]
        p55 = "--" if is_c0 else _fmt_p(r55["p_boot_vs_c0"])
        p49 = "--" if is_c0 else _fmt_p(r49["p_boot_vs_c0"])
        t8.append(f"{ck.split('_')[0]} & {clbl} & {r55['r2_4']:.4f} & {p55} & {r49['r2_4']:.4f} & {p49} \\\\")
    t8 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tab8_falsification.tex").write_text("\n".join(t8), encoding="utf-8")

    # --- Supplementary Tables S2..S8 (S1 questionnaire prose+table is inside Supplementary_Information.tex) ---
    # Table S2: Parameter Breakdown
    ts2 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exact layer-by-layer trainable parameter breakdown of SSP-MFN ($D=55, d_{\text{model}}=64$).}",
        r"\label{tab:param_breakdown}",
        r"\small",
        r"\begin{tabular}{lllr}",
        r"\toprule",
        r"\textbf{Module} & \textbf{Sub-layers / Dimensions} & \textbf{Role} & \textbf{Params} \\",
        r"\midrule",
    ]
    role_desc = {
        "proj_audio": r"Linear(30,64)+LN+GELU+Linear(64,64)+LN & Audio encoder & ",
        "proj_meta": r"Linear(11,64)+LN+GELU+Linear(64,64)+LN & Context encoder & ",
        "proj_part": r"Linear(14,64)+LN+GELU+Linear(64,64)+LN & Participant encoder & ",
        "fusion": r"$W_{\text{attn}}(6,64,64), b(6,64), w(6,64), u(6,64), c(6)$ & Per-scale attention + gate & ",
        "adain": r"Embed(3,8) $\to$ Linear(8,128) ($64\gamma+64\beta$) & Group affine normalization & ",
        "heads": r"6 $\times$ [Linear(64,32)+GELU+Linear(32,1)] & Multi-scale predictors & ",
    }
    for mname, md in pb["modules"].items():
        safe_m = mname.replace("_", r"\_")
        ts2.append(f"\\texttt{{{safe_m}}} & {role_desc[mname]} {md['trainable_params']:,} \\\\")
    ts2 += [
        r"\midrule",
        f"\\textbf{{Total}} & Exact verified count (\\texttt{{ssp\\_mfn.py}}) & Full SSP-MFN & \\textbf{{{pb['total_trainable_params']:,}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tabS2_param_breakdown.tex").write_text("\n".join(ts2), encoding="utf-8")

    # Table S3: Full MG-CFA Nested Table
    ts3 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Full Multi-Group MACS ML CFA nested invariance tests across the 3 cultural groups (Pre and Post).}",
        r"\label{tab:mgcfa_full}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcccccc}",
        r"\toprule",
        r"\textbf{Scale} & \textbf{Time} & \textbf{Model Step} & $\chi^2$ (\textbf{df}) & \textbf{CFI} & $\Delta\text{CFI}$ & \textbf{RMSEA} & \textbf{SRMR} & \textbf{Freed Parameters / Status} \\",
        r"\midrule",
    ]
    for s in ["ICS", "CSAS", "SSCS", "IOS", "IRI", "SCI2"]:
        for tlbl, key in [("Pre", "mg_cfa_pre"), ("Post", "mg_cfa_post")]:
            mg = psych["scales"][s][key]
            for step_key, step_name in [
                ("configural", "Configural"),
                ("metric_full", "Metric (Full)"),
                ("metric_partial", "Metric (Partial)"),
                ("scalar_full", "Scalar (Full)"),
                ("scalar_partial", "Scalar (Partial)"),
            ]:
                st = mg.get(step_key)
                if st is None:
                    continue
                dcfi = st.get("delta_cfi_vs_cfg", st.get("delta_cfi_vs_met", None))
                dcfi_s = "--" if dcfi is None else f"{dcfi:+.4f}"
                freed = [str(x).replace("_", r"\_") for x in st.get("freed_items", st.get("freed_intercepts", []))]
                note = ", ".join(freed) if freed else (mg["scalar_invariance_status"] if "scalar" in step_key else mg["metric_invariance_status"])
                ts3.append(
                    f"{s} & {tlbl} & {step_name} & {st['chi2']:.2f} ({st['df']}) & {st['cfi']:.4f} & {dcfi_s} & {st['rmsea']:.4f} & {st['srmr']:.4f} & {note} \\\\"
                )
    ts3 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (TAB_DIR / "tabS3_mgcfa_full.tex").write_text("\n".join(ts3), encoding="utf-8")

    # Table S4: Nadeau-Bengio & Pooled vs Fold-Averaged
    ts4 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Fold-averaged performance, Nadeau--Bengio (2003) corrected CV $t$-tests ($df=4$), and 6-scale secondary comparisons against M1 SSP-MFN Full.}",
        r"\label{tab:supp_nb_ttest}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Fold $R^2_4$} & \textbf{NB $t$ ($R^2_4$)} & \textbf{NB $p$ ($R^2_4$)} & \textbf{Fold $R^2_6$} & $\text{RMSE}_6$ & $\text{MAE}_6$ & $p_{\text{boot}}$ ($R^2_6$) \\",
        r"\midrule",
    ]
    for k, lbl in m_labels.items():
        r = mods[k]
        nb_t = "--" if k == "M1_Full" else f"{r['nb_t_r2_4']:.3f}"
        nb_p = "--" if k == "M1_Full" else _fmt_p(r["nb_p_r2_4"])
        p6 = "--" if k == "M1_Full" else _fmt_p(r["p_boot_r2_6"])
        ts4.append(
            f"{lbl} & {r['fold_r2_4_mean']:.4f}$\\pm${r['fold_r2_4_sd']:.4f} & {nb_t} & {nb_p} & {r['fold_r2_6_mean']:.4f}$\\pm${r['fold_r2_6_sd']:.4f} & {r['rmse_6']:.4f} & {r['mae_6']:.4f} & {p6} \\\\"
        )
    ts4 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (TAB_DIR / "tabS4_nb_ttest.tex").write_text("\n".join(ts4), encoding="utf-8")

    # Table S5: Scale-Level Full vs Part-only
    s5 = all_res["exp4_modalities_subgroups"]["scale_full_vs_part_only"]
    ts5 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Scale-level out-of-fold $R^2$ comparison between Full SSP-MFN and Participant-only (matched to Table~3 \texttt{M1 Full} and \texttt{B1b Part-only}).}",
        r"\label{tab:supp_scale_full_part}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Scale} & \textbf{Role} & \textbf{Full $R^2$} & \textbf{Part-only $R^2$} & $\Delta R^2$ \textbf{[95\% CI]} & $p_{\text{boot}}$ \\",
        r"\midrule",
    ]
    for s in ["ICS", "CSAS", "SSCS", "IOS", "IRI", "SCI2"]:
        r = s5[s]
        ts5.append(
            f"{disp_map[s]} & {role_map[s]} & {r['full_r2']:.4f} & {r['part_only_r2']:.4f} & {r['delta_r2']:+.4f} [{r['delta_ci95'][0]:.4f}, {r['delta_ci95'][1]:.4f}] & {_fmt_p(r['p_boot'])} \\\\"
        )
    ts5 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tabS5_scale_full_part.tex").write_text("\n".join(ts5), encoding="utf-8")

    # --- Table S6: Per-Group Zero-Shot LOGO + Few-Shot Details ---
    logo_d = all_res["exp6_generalization"]["zero_shot_logo"]
    ts6 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Per-target-group Zero-Shot Leave-One-Group-Out (LOGO) transfer ($R^2_4$).}",
        r"\label{tab:supp_logo_detail}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Held-Out Group} & \textbf{M1 Zero-Shot} & \textbf{M3 No-AdaIN} & \textbf{M4 Plain} & \textbf{Ridge} & \textbf{XGBoost} \\",
        r"\midrule",
    ]
    for gname in ["Dong", "Tibetan", "Mongolian"]:
        v = logo_d[gname]
        ts6.append(f"{gname} & {v['M1_ZeroShot_R2_4']:.4f} & {v['M3_NoAdaIN_R2_4']:.4f} & {v['M4_Plain_R2_4']:.4f} & {v['Ridge_R2_4']:.4f} & {v['XGBoost_R2_4']:.4f} \\\\")
    ts6 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tabS6_logo_detail.tex").write_text("\n".join(ts6), encoding="utf-8")

    # --- Table S7: Exploratory Item-Total & DAP Summary ---
    ite = psych["item_total_exploratory"]
    ts7 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Corrected item-total correlation ($r_{\text{it}}$) diagnostics for exploratory low-consistency scales IRI* and SCI-2* (Pre and Post, $N_{\text{obs}}=850$).}",
        r"\label{tab:supp_item_total}",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Scale} & \textbf{Time} & \textbf{Item 1} & \textbf{Item 2} & \textbf{Item 3} & \textbf{Item 4 (Rev)} & \textbf{Item 5} & \textbf{Item 6} & \textbf{Mean $r_{\text{it}}$} \\",
        r"\midrule",
    ]
    for sk in ["IRI", "SCI2"]:
        for tp in ["pre", "post"]:
            vals = [row["r_it"] for row in ite[sk][tp]]
            mval = float(np.mean(vals))
            ts7.append(f"{sk}* & {tp.capitalize()} & " + " & ".join(f"{x:.3f}" for x in vals) + f" & {mval:.3f} \\\\")
    ts7 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "tabS7_exploratory_item_total.tex").write_text("\n".join(ts7), encoding="utf-8")

    # Table S8: External Real Zenodo 17725677 Validation
    ts8 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{External pure-real human validation on Zenodo \texttt{10.5281/zenodo.17725677} Study 1 ($n=114$, 4 training groups, 8 psychological outcomes, 5-fold stratified CV).}",
        r"\label{tab:supp_zenodo_real}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Mean $R^2$ (All 8)} & \textbf{Mean $r$ (All 8)} & \textbf{Mean $R^2$ (MSCEIT)} & \textbf{Mean $R^2$ (IRI)} & \textbf{RMSE} & \textbf{MAE} \\",
        r"\midrule",
    ]
    for mkey, mlbl in [
        ("Ridge", "Ridge"),
        ("RF", "Random Forest"),
        ("XGBoost", "XGBoost"),
        ("SVR", "SVR-RBF"),
        ("SSP_2Mod_NoAdaIN", "SSP-2Mod No-AdaIN"),
        ("SSP_2Mod_FiLM", "SSP-2Mod FiLM"),
        ("SSP_2Mod_AdaIN", r"\textbf{SSP-2Mod AdaIN (4-Group)}"),
    ]:
        mv = pub_val["models"][mkey]
        ts8.append(
            f"{mlbl} & {mv['mean_r2_all8']:.4f} & {mv['mean_r_all8']:.4f} & {mv['mean_r2_msceit']:.4f} & {mv['mean_r2_iri']:.4f} & {mv['mean_rmse_all8']:.4f} & {mv['mean_mae_all8']:.4f} \\\\"
        )
    ts8 += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (TAB_DIR / "tabS8_public_real_validation.tex").write_text("\n".join(ts8), encoding="utf-8")
    print(f"Generated LaTeX tables in {TAB_DIR}")


def make_fig1_architecture(pb: dict) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def _box(x, y, w, h, text, fc="#eef4fb", ec=PALETTE["blue"], lw=1.2, fs=8.3, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#1a1a1a")

    def _arr(x1, y1, x2, y2, color="#444444"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.1, color=color))

    # Inputs
    _box(0.15, 3.25, 2.15, 0.95, "Audio Stream ($D_a = 30$)\n20 MERT-v1 PCs (fold PCA)\n+ 10 Acoustic Descriptors", fc="#e8f4f8", ec=PALETTE["teal"], fs=8.0)
    _box(0.15, 1.85, 2.15, 0.95, "Session Context ($D_m = 11$)\nActivity (5) + Site (3)\n+ Sess./Dur./Size (3)", fc="#fff3e0", ec=PALETTE["orange"], fs=8.0)
    _box(0.15, 0.45, 2.15, 0.95, "Participant ($D_p = 14$)\nDemo (5) + Ethnic OH (3)\n+ 6 Pre-Scale Totals (6)", fc="#f3e8ff", ec=PALETTE["purple"], fs=8.0)

    # Projectors
    _box(2.7, 3.32, 1.75, 0.80, f"ModalProjector (A)\n30→64→64 (LN, GELU)\n{pb['modules']['proj_audio']['trainable_params']:,} params", fc="#e8f4f8", ec=PALETTE["teal"], fs=8.0)
    _box(2.7, 1.92, 1.75, 0.80, f"ModalProjector (M)\n11→64→64 (LN, GELU)\n{pb['modules']['proj_meta']['trainable_params']:,} params", fc="#fff3e0", ec=PALETTE["orange"], fs=8.0)
    _box(2.7, 0.52, 1.75, 0.80, f"ModalProjector (P)\n14→64→64 (LN, GELU)\n{pb['modules']['proj_part']['trainable_params']:,} params", fc="#f3e8ff", ec=PALETTE["purple"], fs=8.0)

    for yy in (3.72, 2.32, 0.92):
        _arr(2.36, yy, 2.64, yy)

    # Gated Fusion
    _box(4.95, 1.15, 1.95, 2.35,
         "Per-Scale Dimension-Level\nGated Fusion ($k=1..6$)\n\n"
         "Softmax Attn $\\alpha_{k,j}$\n"
         "Sigmoid Gate $g_{k,j}$\n"
         "$f_k = \\sum_j \\alpha_{k,j} g_{k,j} z_j \\in \\mathbb{R}^{64}$\n\n"
         f"{pb['modules']['fusion']['trainable_params']:,} params",
         fc="#eef7f2", ec=PALETTE["green"], lw=1.4, fs=8.2)
    _arr(4.51, 3.72, 4.90, 2.95)
    _arr(4.51, 2.32, 4.90, 2.32)
    _arr(4.51, 0.92, 4.90, 1.70)

    # Group Embedding + AdaIN
    _box(7.35, 3.30, 1.55, 0.85,
         "Group Embed(3,8)\n→ Linear(8, 128)\n64 $\\gamma_g$, 64 $\\beta_g$\n"
         f"{pb['modules']['adain']['trainable_params']:,} params",
         fc="#fdecea", ec=PALETTE["red"], fs=7.8)
    _box(7.35, 1.45, 1.55, 1.35,
         "1D CulturalAdaIN\nPer-Scale Affine\n$(1+\\gamma_g)\\hat{f}_k + \\beta_g$\n\nInstanceNorm($f_k$)",
         fc="#fdf2e9", ec=PALETTE["orange"], lw=1.3, fs=8.1)
    _arr(6.96, 2.32, 7.29, 2.12)
    _arr(8.12, 3.24, 8.12, 2.86, color=PALETTE["red"])

    # Heads
    _box(9.25, 1.15, 1.10, 2.35,
         "6 Heads\n64→32→1\n\nPrimary (4):\nICS, CSAS,\nSSCS, IOS\nExpl. (2):\nIRI*, SCI-2*\n\n"
         f"{pb['modules']['heads']['trainable_params']:,} p",
         fc="#eef4fb", ec=PALETTE["blue"], lw=1.3, fs=7.6)
    _arr(8.96, 2.12, 9.19, 2.12)

    ax.text(5.25, 4.38, f"SSP-MFN Exact Reference Architecture (D = 55 = 30+11+14, d_model = 64, Total = {pb['total_trainable_params']:,} Trainable Parameters)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=PALETTE["slate"])
    save_fig(fig, "fig1_architecture")


def make_fig2_main_benchmark(all_res: dict) -> None:
    mods = all_res["exp1_main_benchmark"]["models"]
    order = [k for k in mods.keys()]
    labels = [
        "B1b Part-only (AdaIN)" if k == "B1b_PartOnly"
        else ("B16 AutoML-Sel." if k == "B16_AutoML_Selector" else k.replace("_", " "))
        for k in order
    ]
    r2_4 = [mods[k]["r2_4"] for k in order]
    lo = [mods[k]["r2_4"] - mods[k]["r2_4_ci95"][0] for k in order]
    hi = [mods[k]["r2_4_ci95"][1] - mods[k]["r2_4"] for k in order]
    r2_6 = [mods[k]["r2_6"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(order))
    colors = [PALETTE["red"] if k == "M1_Full" else (PALETTE["teal"] if k.startswith("M") else PALETTE["blue"]) for k in order]

    ax1.barh(y, r2_4, xerr=[lo, hi], height=0.68, color=colors, alpha=0.88, error_kw={"elinewidth": 0.9, "capsize": 2, "ecolor": "#222222"})
    ax1.axvline(mods["M1_Full"]["r2_4"], color=PALETTE["red"], ls="--", lw=0.9, alpha=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("Primary Outcome $R^2_4$ (Pooled OOF, 95% Participant-Cluster Bootstrap CI)")
    ax1.set_title("A. Primary Outcome ($R^2_4$: ICS, CSAS, SSCS, IOS)", fontweight="bold")
    ax1.grid(axis="x", ls=":", alpha=0.45)

    ax2.barh(y, r2_6, height=0.68, color=colors, alpha=0.72)
    ax2.axvline(mods["M1_Full"]["r2_6"], color=PALETTE["red"], ls="--", lw=0.9, alpha=0.7)
    ax2.set_xlabel("Secondary 6-Scale Average $R^2_6$ (Incl. Exploratory IRI* & SCI-2*)")
    ax2.set_title("B. Full 6-Scale Average ($R^2_6$)", fontweight="bold")
    ax2.grid(axis="x", ls=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "fig2_main_benchmark")


def make_fig3_modality_and_routing(all_res: dict, npz) -> None:
    ds_sess = pd.read_csv(DATA_DIR / "benchmark_sessions.csv")
    e4c = all_res["exp4_modalities_subgroups"]["modality_combos"]
    alpha, g, znorm = npz["alpha_oof"], npz["g_oof"], npz["znorm_oof"]
    eff = np.maximum(alpha * g * znorm[:, None, :], 0.0)
    eff = eff / np.maximum(eff.sum(axis=-1, keepdims=True), 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    # Panel A: 7 modality combos
    cnames = list(e4c.keys())
    r24 = [e4c[c]["r2_4"] for c in cnames]
    r26 = [e4c[c]["r2_6"] for c in cnames]
    x = np.arange(len(cnames))
    axes[0].bar(x - 0.18, r24, 0.35, label="Primary $R^2_4$", color=PALETTE["blue"])
    axes[0].bar(x + 0.18, r26, 0.35, label="6-Scale $R^2_6$", color=PALETTE["teal"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cnames)
    axes[0].set_ylabel("Pooled OOF $R^2$")
    axes[0].set_title("A. Modality Subset Ablation (AMP = M1)", fontweight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", ls=":", alpha=0.4)

    # Panel B: 6x3 heatmap
    mat = eff.mean(axis=0)  # [6, 3]
    im = axes[1].imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.65, mat.max()))
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["Audio", "Meta", "Part"])
    axes[1].set_yticks(np.arange(6))
    axes[1].set_yticklabels(["ICS", "IRI*", "CSAS", "SSCS", "IOS", "SCI-2*"])
    for r_i in range(6):
        for c_i in range(3):
            axes[1].text(c_i, r_i, f"{mat[r_i, c_i]:.2f}", ha="center", va="center",
                         color="white" if mat[r_i, c_i] > 0.38 else "#111111", fontsize=8.5)
    axes[1].set_title("B. Mean L1-Simplex Routing Weights", fontweight="bold")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel C: Session trajectory s=1..5 on primary scales
    s_nums = ds_sess.sort_values("session_id")["session_number"].values
    yt = npz["y_true_oof"]
    yp = npz["M1_Full"]
    s_idx_u = [1, 2, 3, 4, 5]
    r2_s, audio_share_s, part_share_s = [], [], []
    for sn in s_idx_u:
        m = s_nums == sn
        r2_s.append(np.mean([r2_score(yt[m, k], yp[m, k]) for k in PRIMARY_IDX]))
        audio_share_s.append(eff[m][:, PRIMARY_IDX, 0].mean())
        part_share_s.append(eff[m][:, PRIMARY_IDX, 2].mean())
    axes[2].plot(s_idx_u, audio_share_s, "o-", color=PALETTE["teal"], label="Audio Share (Prim.)")
    axes[2].plot(s_idx_u, part_share_s, "s-", color=PALETTE["purple"], label="Part Share (Prim.)")
    axes[2].plot(s_idx_u, r2_s, "^--", color=PALETTE["red"], label="Primary $R^2_4$")
    axes[2].set_xticks(s_idx_u)
    axes[2].set_xlabel("Chronological Session Index")
    axes[2].set_ylabel("Share / Out-of-Fold $R^2_4$")
    axes[2].set_title("C. Longitudinal Session Dynamics", fontweight="bold")
    axes[2].legend(fontsize=7.8)
    axes[2].grid(ls=":", alpha=0.4)

    fig.tight_layout()
    save_fig(fig, "fig3_modality_ablation_routing")


def make_fig4_group_profiles(all_res: dict) -> None:
    anova = all_res["exp5_interpretability"]["participant_level_anova_df_2_217"]
    scales_show = ["ICS", "CSAS", "SSCS", "IOS", "IRI", "SCI2"]
    disp = ["ICS", "CSAS", "SSCS", "IOS", "IRI*", "SCI-2*"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.3), sharey=True)
    x = np.arange(len(scales_show))
    w = 0.25
    grp_colors = {"侗族": PALETTE["teal"], "藏族": PALETTE["orange"], "蒙古族": PALETTE["purple"]}
    grp_en = {"侗族": "Dong (n=71)", "藏族": "Tibetan (n=69)", "蒙古族": "Mongolian (n=80)"}

    for m_i, mname in enumerate(["Audio", "Meta", "Part"]):
        ax = axes[m_i]
        for g_i, g_cn in enumerate(["侗族", "藏族", "蒙古族"]):
            vals = [anova[s][mname]["group_means"][g_cn] for s in scales_show]
            ax.bar(x + (g_i - 1) * w, vals, w, label=grp_en[g_cn], color=grp_colors[g_cn], alpha=0.88)
        for s_i, s in enumerate(scales_show):
            p = anova[s][mname]["p_anova"]
            star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            top_v = max(anova[s][mname]["group_means"].values())
            if star:
                ax.text(s_i, top_v + 0.015, star, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(disp, rotation=20)
        ax.set_title(f"{mname} Modality ($N_{{\\text{{part}}}}=220$, df=2,217)", fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.4)
        if m_i == 0:
            ax.set_ylabel("Participant-Averaged L1 Routing Share")
            ax.legend(fontsize=8, loc="upper right")

    axes[0].set_ylim(0, 0.72)
    fig.tight_layout()
    save_fig(fig, "fig4_group_routing_profiles")


def make_fig5_interpretability(all_res: dict) -> None:
    stab = all_res["exp5_interpretability"]["fold_stability_l1_simplex"]
    conc = all_res["exp5_interpretability"]["concordance_n18"]["SSP_Routing_NormAdj"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    # Panel A: 18-cell scatter vs Within-Model Perm and XGB TreeSHAP
    w_route = np.array(stab["SSP_Routing_NormAdj"]["mean_weights_6x3"]).reshape(-1)
    w_wm = np.array(stab["WithinModel_Perm_WithinGrp"]["mean_weights_6x3"]).reshape(-1)
    w_xgb = np.array(stab["XGB_TreeSHAP"]["mean_weights_6x3"]).reshape(-1)
    w_gt = np.array(all_res["exp5_interpretability"]["gt_modality_shares_18"]).reshape(-1)

    ax1.scatter(w_route, w_wm, s=55, color=PALETTE["teal"], label=f"Within-Model Perm ($\\rho$={conc['WithinModel_Perm_WithinGrp']['spearman_rho']:.3f})")
    ax1.scatter(w_route, w_xgb, s=55, marker="^", color=PALETTE["orange"], label=f"XGBoost TreeSHAP ($\\rho$={conc['XGB_TreeSHAP']['spearman_rho']:.3f})")
    ax1.scatter(w_route, w_gt, s=55, marker="s", color=PALETTE["red"], alpha=0.85, label=f"Analytical Signal Share ($\\rho$={conc['Analytical_GT_SignalShare']['spearman_rho']:.3f})")
    xs_line = np.linspace(w_route.min() - 0.004, w_route.max() + 0.004, 50)
    for y_vec, col_l in [(w_wm, PALETTE["teal"]), (w_xgb, PALETTE["orange"]), (w_gt, PALETTE["red"])]:
        m_sl, b_ic = np.polyfit(w_route, y_vec, 1)
        ax1.plot(xs_line, m_sl * xs_line + b_ic, ls="--", lw=1.0, color=col_l, alpha=0.65)
    ax1.set_xlim(w_route.min() - 0.008, w_route.max() + 0.008)
    ax1.set_xlabel("SSP-MFN Norm-Adjusted L1 Weight ($n=18$)")
    ax1.set_ylabel("Comparator Normalized Importance ($n=18$)")
    ax1.set_title("A. $n=18$ Monotonic Concordance (Linear Trends)", fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(ls=":", alpha=0.4)

    # Panel B: L1-Simplex Fold Stability (Mean CV %)
    m_keys = ["SSP_Routing_Raw", "SSP_Routing_NormAdj", "WithinModel_Perm_Uncond", "WithinModel_Perm_WithinGrp", "RF_TreeSHAP", "XGB_TreeSHAP"]
    m_lbls = ["Routing\n(Raw)", "Routing\n(NormAdj)", "WM Perm\n(Uncond)", "WM Perm\n(WithinGrp)", "RF\nTreeSHAP", "XGB\nTreeSHAP"]
    cvs = [stab[k]["mean_cv_pct"] for k in m_keys]
    sds = [stab[k]["mean_fold_sd_pp"] for k in m_keys]
    x = np.arange(len(m_keys))
    bars = ax2.bar(x, cvs, color=[PALETTE["teal"], PALETTE["blue"], PALETTE["green"], PALETTE["green"], PALETTE["orange"], PALETTE["orange"]], alpha=0.86)
    for b, sd in zip(bars, sds):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{sd:.2f} pp", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_lbls, fontsize=8.3)
    ax2.set_ylabel("L1-Simplex Fold Coefficient of Variation (%)")
    ax2.set_title("B. Cross-Fold Stability (CV% & Mean SD in pp)", fontweight="bold")
    ax2.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout()
    save_fig(fig, "fig5_interpretability_concordance")


def make_fig6_efficiency_and_fewshot(all_res: dict) -> None:
    mods = all_res["exp1_main_benchmark"]["models"]
    fs = all_res["exp6_generalization"]["few_shot_participant_disjoint"]
    logo_mean = float(np.mean([v["M1_ZeroShot_R2_4"] for v in all_res["exp6_generalization"]["zero_shot_logo"].values()]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    # Panel A: Parameter Efficiency on Primary R2_4
    pts = [k for k in ["B9_MulT", "B10_TFN", "B11_LMF", "B12_MLP_MMD", "B13_MLP_CORAL", "M4_Plain", "M3_NoAdaIN", "M2_NoGate", "M1_Full"] if mods[k]["n_params"]]
    offsets = {"B13_MLP_CORAL": (5, -9), "B12_MLP_MMD": (5, 4), "B9_MulT": (-26, 6)}
    for k in pts:
        xp = np.log10(mods[k]["n_params"])
        yp = mods[k]["r2_4"]
        c = PALETTE["red"] if k == "M1_Full" else (PALETTE["teal"] if k.startswith("M") else PALETTE["blue"])
        ax1.scatter(xp, yp, s=85 if k == "M1_Full" else 55, color=c, zorder=3)
        lbl = k.split("_", 1)[1]
        ax1.annotate(lbl, (xp, yp), textcoords="offset points", xytext=offsets.get(k, (5, 4)), fontsize=7.8)
    ax1.set_xlim(3.72, 5.52)
    ax1.axhline(mods["B6_XGBoost"]["r2_4"], color=PALETTE["orange"], ls="--", lw=1.0, label=f"XGBoost ({mods['B6_XGBoost']['r2_4']:.4f})")
    ax1.axhline(mods["B2_Ridge"]["r2_4"], color=PALETTE["gray"], ls=":", lw=1.0, label=f"Ridge ({mods['B2_Ridge']['r2_4']:.4f})")
    ax1.set_xlabel("$\\log_{10}(\\text{Trainable Parameters})$")
    ax1.set_ylabel("Primary Outcome $R^2_4$")
    ax1.set_title("A. Neural Parameter Efficiency on $R^2_4$", fontweight="bold")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(ls=":", alpha=0.4)

    # Panel B: Participant-Disjoint Few-Shot Calibration
    ms = [0, 2, 4, 6, 8, 12]
    y_full = [logo_mean] + [fs[str(m)]["full_adain_r2_4_mean"] for m in ms[1:]]
    y_emb = [logo_mean] + [fs[str(m)]["embed_only_r2_4_mean"] for m in ms[1:]]
    sd_full = [0.0] + [fs[str(m)]["full_adain_r2_4_sd"] for m in ms[1:]]
    ax2.errorbar(ms, y_full, yerr=sd_full, fmt="o-", color=PALETTE["red"], capsize=3, label="AdaIN Embed+Affine (Calib.)")
    ax2.plot(ms, y_emb, "s--", color=PALETTE["teal"], label="AdaIN Embed-Only (Calib.)")
    ax2.set_xticks(ms)
    ax2.set_xlabel("Calibration Budget $m$ (Held-Out Target Participants; Eval $\\cap$ Cal $= \\emptyset$)")
    ax2.set_ylabel("Target-Group $R^2_4$")
    ax2.set_title("B. Participant-Disjoint Few-Shot AdaIN Calibration", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(ls=":", alpha=0.4)

    fig.tight_layout()
    save_fig(fig, "fig6_param_efficiency_and_fewshot")


def main() -> None:
    all_res = json.loads((RES_DIR / "all_results.json").read_text(encoding="utf-8"))
    psych = json.loads((RES_DIR / "psychometrics_mgcfa.json").read_text(encoding="utf-8"))
    pb = json.loads((RES_DIR / "parameter_breakdown.json").read_text(encoding="utf-8"))
    pub_val = json.loads((RES_DIR / "public_real_validation.json").read_text(encoding="utf-8"))
    dap = json.loads((RES_DIR / "dap_audit_report.json").read_text(encoding="utf-8"))
    npz = np.load(RES_DIR / "oof_predictions.npz")

    run_oof_consistency_audit(all_res, npz)
    generate_tables(all_res, psych, pb, pub_val, dap, npz)
    make_fig1_architecture(pb)
    make_fig2_main_benchmark(all_res)
    make_fig3_modality_and_routing(all_res, npz)
    make_fig4_group_profiles(all_res)
    make_fig5_interpretability(all_res)
    make_fig6_efficiency_and_fewshot(all_res)
    print(f"Generated all 6 Type-42 PDF/PNG figures in {FIG_REL_DIR} and {FIG_MS_DIR}.")


if __name__ == "__main__":
    main()
