# Changelog

## v2.0.0 (2026-12-01) — Major Revision & Full Reproducibility Rebuild

### Architecture, Math, & Parameter Alignment
- Unified feature specification to exact $D=55$ ($D_a=30$ Audio + $D_m=11$ Context + $D_p=14$ Participant) and latent $d_{\text{model}}=64$, matching `56,548` trainable parameters across code (`src/ssp_mfn.py`), Fig. 1, Table S2, and `results/parameter_breakdown.json`.
- Corrected Section 3.2 Eq. 8 $2\times 2$ interaction contrast sign ($\Delta R^2_{\text{int}} = R^2_{\text{Full}} - R^2_{\text{No-Gate}} - R^2_{\text{No-AdaIN}} + R^2_{\text{Plain}}$) and reported the observed nearly-additive, non-significant contrast ($+0.0016$, 95% CI $[-0.0049, +0.0083]$, $p=0.6279$) rather than claiming synergy.

### Data Provenance & Psychometrics
- Removed incorrect placeholder Zenodo DOI `10.5281/zenodo.14998246` and deposited the verified `v2.0.0` release on Zenodo (`https://doi.org/10.5281/zenodo.24735801`; concept DOI `10.5281/zenodo.24735800`).
- Clarified sample hierarchy ($N_{\text{part}}=220$, $N_{\text{obs}}=850$ chronological participant-sessions across $N_{\text{gath}}=150$ gatherings and 3 regional sites, 2,550 timepoints).
- Reframed `SyncEthMu-220-Bench` transparently under Protocol B as a real-corpus-anchored semi-synthetic benchmark (514 real ethnic-music `.wav` recordings with MERT-v1-95M & librosa descriptors + Zenodo `14748430` & `17725677` baseline anchors), eliminating all false offline fieldwork/IRB recruitment claims.
- Added external pure-real validation on Zenodo `10.5281/zenodo.17725677` Study 1 ($n=114$, 4 training groups, 8 psychological outcomes).
- Added formal Multi-Group MACS ML CFA (`src/psychometrics_mgcfa.py`), verified partial scalar invariance on `IOS` after freeing reverse-coded `ios_4` ($\Delta\text{CFI}=-0.0040$), documented exploratory low-consistency `IRI*` and `SCI-2*`, and locked the primary endpoint to $R^2_4$ (labeled *"primary analyses selected during revision"* rather than *"confirmatory"*).
- Added verbatim 36-item bilingual questionnaire and 6-item verbal IOS adaptation rationale to `Supplementary_Information.pdf` (Table S1).

### Experimental Rigor, Anti-Leakage, & Audit Tooling
- Enforced active DAP v2 monitoring (`src/defensive_protocol.py`) across all 8 experiments (`51/51` checks passed, `0` critical halts, `0` warnings).
- Standardised all $R^2$, RMSE, and MAE values to identical raw 6-item sum-score residual units computed from a single unified `results/oof_predictions.npz`, with automated `max_diff < 1e-4` parity assertions (`generate_tables_and_figures.py`).
- Replaced baseline stand-ins with native `xgboost.XGBRegressor`, `pytorch_tabnet.TabNetRegressor` (`num_workers=0`), `shap.TreeExplainer`, and `AutoML-Selector (Inner-CV)`.
- Added active capacity-matched falsification controls (`C2_rand_id` orthogonal pseudo-IDs and `C2_self_cond` active bottleneck Self-AdaIN) across both $D=55$ and strictly group-free $D=49$ settings.
- Separated cross-seed `Mean ± SD_seed` from participant-cluster stratified paired bootstrap CIs ($B=10,000$) and exact Nadeau–Bengio corrected resampled CV $t$-tests ($\text{df}=4$, zero hard-coded variance floor).
- Upgraded permutation sanity testing to bounded exact $p_{\text{emp}} = (b+1)/(M+1)$ reported separately from $z_{\text{null}}$ ($M_{\text{eval}}=1,000$; $M_{\text{refit}}=200$).
- Replaced target-leaking LOGO few-shot sampling with strictly participant-disjoint calibration splits ($\text{Cal} \cap \text{Eval} = \emptyset$).

## v1.0.0 (2026-11-02; `commit b3fad9302674`)
- Initial Round-1 submission codebase (superseded; see `legacy/README_LEGACY.md`).
