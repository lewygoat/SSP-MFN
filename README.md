# SSP-MFN: An Interpretable Group-Conditioned Predictor for Social-Skill Variation across Ethnic Music Sessions (v2 Major Revision Release)

**Repository & Artifact Package for *Scientific Reports* Submission (`b02f9f6f-f553-4072-adce-d208755c5034`)**  
**Persistent Zenodo Archive:** [`10.5281/zenodo.24735801`](https://doi.org/10.5281/zenodo.24735801) (Concept DOI: [`10.5281/zenodo.24735800`](https://doi.org/10.5281/zenodo.24735800)) *(previous erroneous citation `10.5281/zenodo.14998246` has been removed)*

---

## Overview & Transparent Data Provenance (Protocol B)

This release accompanies the revised manuscript presenting **SSP-MFN** (Social-Skill Prediction via Modality-gated Fusion Network) and the **SyncEthMu-220-Bench** multimodal benchmark, paired with an external pure-real validation on public human behavioral data.

To guarantee complete scientific transparency:
1. **`SyncEthMu-220-Bench` (`data/benchmark_*.csv`, `data/real_dtm_audio_clips.npz`)**: A **real-corpus-anchored semi-synthetic multimodal benchmark** comprising $N_{\text{part}}=220$ anchored participant profiles (`Dong: 71`, `Tibetan: 69`, `Mongolian: 80`), $N_{\text{obs}}=850$ chronological participant-session records (3--5 sessions per participant; 2,550 pre/post/delayed scale timepoints), and $N_{\text{gath}}=150$ multi-participant gatherings across 3 regional settings (`贵州黎平`, `四川甘孜`, `内蒙古锡林郭勒`) and 5 structured activities.
   - **Real acoustic inputs**: All 514 30-second audio segments originate from real ethnic-music `.wav` recordings (`dong: 300`, `tibetan: 124`, `mongolian: 90`; `n_unique_clips = 150` from `20` source recordings), encoded via real 768-D **MERT-v1-95M** Layer-12 embeddings (PCA-20 fitted strictly inside each training fold) plus 10 real **librosa** acoustic descriptors.
   - **Real psychometric anchors**: Baseline scale distributions and empirical demographic moments are anchored to open human datasets on Zenodo (`10.5281/zenodo.14748430`, Empathy $n=1,973$; `10.5281/zenodo.17725677`, Training music, training emotions $n=263$), while post-session outcomes are generated from documented contextual, acoustic, and participant drivers (`benchmark_metadata.json`).
   - **No offline human fieldwork claims**: No new human-subject fieldwork, field audio collection, or offline IRB recruitment was conducted for this benchmark; all empirical inputs originate from open public corpora.
2. **External Pure-Real Public Validation (`data/public_zenodo_17725677_study1.csv`)**: Independent evaluation of $n=114$ complete human cases from **Zenodo `10.5281/zenodo.17725677` Study 1** across 4 real training groups (`Psy=33, Mus=31, Mt=30, nomus=20`) predicting 8 real psychological outcomes (`IRI-FS/EC/PT/PD`, `MSCEIT-BRANCH1..4`) with zero synthetic components.

---

## Exact Model Architecture (`56,548` Trainable Parameters)

Verified via `python3 src/ssp_mfn.py` and `results/parameter_breakdown.json`:
- **Inputs ($D = 55$)**: Audio $D_a = 30$ (20 fold-PCA MERT + 10 acoustic), Context $D_m = 11$ (5 activity + 3 site + 3 continuous), Participant $D_p = 14$ (5 demographic + 3 ethnic one-hot + 6 pre-scale totals). Group-free ablation uses $D = 49$ ($30+8+11$).
- **Projectors (`d_model = 64`)**: `proj_audio` (`6,400`), `proj_meta` (`5,184`), `proj_part` (`5,376`).
- **Per-Scale Gated Fusion**: Softmax attention $\alpha_{k,j}$ + sigmoid throughput gate $g_{k,j}$ (`25,734`).
- **Group-Conditioned 1D AdaIN**: `Embed(3, 8) -> Linear(8, 128)` producing $64\,\gamma_g + 64\,\beta_g$ (`1,176`).
- **Six Scale Heads (`64 -> 32 -> 1`)**: `12,678` parameters (`4` invariant primary outcomes `ICS, CSAS, SSCS, IOS` forming $R^2_4$; `2` exploratory low-consistency scales `IRI*, SCI-2*` included in $R^2_6$).
- **Total**: **`56,548` trainable parameters**.

---

## Directory Layout

```
SSP-MFN_Release/
├── data/
│   ├── real_dtm_audio_clips.npz            # 514 real ethnic-music WAV MERT-768 + 10 librosa features
│   ├── benchmark_participants.csv          # N_part = 220 anchored profiles
│   ├── benchmark_sessions.csv              # N_obs = 850 chronological records across 150 gatherings
│   ├── benchmark_scales.csv                # 1,700 pre/post item-level rows (36 items)
│   ├── benchmark_metadata.json             # Analytical signal-share ground truth & provenance stats
│   └── public_zenodo_17725677_study1.csv   # n = 114 external pure-real public cohort
├── src/
│   ├── build_benchmark_assets.py           # Constructs all benchmark CSV/NPZ assets deterministically
│   ├── ssp_mfn.py                          # Exact 56,548-param SSP-MFN, ablations, Self-AdaIN control
│   ├── baselines_multimodal.py             # MulT, TFN, LMF
│   ├── baselines_domain_adapt.py           # MLP+MMD, MLP+CORAL
│   ├── defensive_protocol.py               # DAP v2 leakage, drift, stability & permutation auditor
│   ├── data_utils.py                       # Fold-exclusive PCA/scaling/Eq.1 OLS & bootstrap/NB tests
│   ├── train_utils.py                      # Deterministic CPU PyTorch & inner-CV tabular fitters
│   ├── psychometrics_mgcfa.py              # Item-level alpha/omega & Multi-Group MACS ML CFA
│   ├── repro_pipeline.py                   # Master 8-experiment reproducible pipeline + --verify-only
│   └── generate_tables_and_figures.py      # Programmatic LaTeX tables & 600 DPI Type-42 figures
├── results/
│   ├── all_results.json                    # Complete verified metrics across Exp 1-8
│   ├── psychometrics_mgcfa.json            # Full nested CFA & item-total diagnostics
│   ├── parameter_breakdown.json            # Exact 56,548 module breakdown
│   ├── public_real_validation.json         # Zenodo 17725677 external real validation results
│   ├── dap_audit_report.json               # 51/51 DAP v2 integrity checks (0 critical, 0 warnings)
│   └── oof_predictions.npz                 # Matched OOF predictions & routing weights
├── figures/                                # 600 DPI Type-42 PDF & PNG figures (Fig. 1-6)
├── legacy/
│   └── README_LEGACY.md                    # Audit reconciling Round-1 commit b3fad9302674 -> v2
├── requirements.txt
├── LICENSE
├── CHANGELOG.md
└── README.md
```

---

## One-Command Reproduction & Verification

```bash
pip install -r requirements.txt

# Fast offline integrity, DAP v2, and OOF-to-table parity audit (< 2 sec):
python3 src/repro_pipeline.py --verify-only

# Regenerate all LaTeX tables and 600 DPI PDF/PNG figures from saved results:
python3 src/generate_tables_and_figures.py

# Full deterministic re-execution of psychometrics + all 8 experiments (~37 min on CPU):
python3 src/psychometrics_mgcfa.py
python3 src/repro_pipeline.py
```

### Key Verified Results Summary (v2 Revision)
- **DAP v2 Integrity Audit**: `51/51` checks passed, `0` critical halts, `0` warnings; zero participant/gathering overlap across all folds; `max|r| <= 0.3244`; `test_MSE/train_MSE = 1.162`; `|R^2_inner_val - R^2_outer_test| = 0.0045`.
- **Main Benchmark (`Exp 1`)**: `SSP-MFN Full` achieves pooled OOF $R^2_4 = 0.1138$ (95% CI `[0.0877, 0.1355]`, `RMSE_4 = 1.0029`, `MAE_4 = 0.7985`, $R^2_6 = 0.0883$), significantly outperforming linear (`Ridge=0.0876`, $p_{\text{Bonf}}=0.0032$; `Lasso=0.0912`), `SVR` (`0.0813`), `TabNet` (`0.0812`), `MulT` (`0.0960`), `MLP+CORAL` (`0.1007`), and unconditioned ablations (`No-AdaIN=0.1024`, $p=0.0002$; `Plain=0.1034`, $p=0.0008$). Random Forest achieves $R^2_4 = 0.1164$ ($p_{\text{Bonf}}=1.0000$, non-significant difference) and $R^2_6 = 0.0774$.
- **Active Falsification Controls (`Exp 3`)**: On strictly group-free inputs ($D=49$), `C0 True Group AdaIN` ($0.1132$) outperforms `C1 Permuted` ($0.0919$, $p=0.0002$), `C2_const` ($0.0968$, $p=0.0002$), `C2_rand_id` ($0.0922$, $p=0.0004$), and active `C2_self_cond` ($0.0939$, $p=0.0002$).
- **Permutation Sanity (`Exp 7`)**: `M_eval = 1,000` ($p_{\text{emp}} = 0.0010$, $z_{\text{null}} = 13.97$); `M_refit = 200` full 5-fold refits ($p_{\text{emp}} = 0.00498$, $b=0/200$, $z_{\text{null}} = 10.62$).
