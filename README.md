# SSP-MFN: Social-Skill Prediction via Modality-gated Fusion Network

Reference implementation, selected analysis scripts, pre-extracted features, precomputed
results, and figure-generation code for the paper
**"Social-Skill Prediction via Modality-gated Fusion Network (SSP-MFN): An Interpretable
Multimodal Framework for Naturalistic Ethnic Music Interaction."**

SSP-MFN is a compact group-conditioned predictor that combines dimension-level modality
routing (a per-scale extension of the Gated Multimodal Unit) with a 1D-specialised
group-conditioned AdaIN normalisation block. It predicts covariate-adjusted change across
six social-skill scales (ICS, IRI, CSAS, SSCS, IOS, SCI-2) from three input streams: audio,
cultural metadata, and participant features.

## Repository structure

```
src/        Model, baselines, and selected analysis scripts
features/   Pre-extracted embeddings (MERT audio, XLM-R text) and intermediate features
results/    Per-experiment outputs (JSON) used to build the paper tables and figures
scripts/    Shell helpers for the audio-corpus retrieval pipeline
figures_v2/ Final paper figures (PDF) produced by the plotting scripts
configs/    Placeholder for local run configurations
```

Key source files in `src/`:

| File | Role |
|------|------|
| `ssp_mfn.py` | SSP-MFN model: modal projectors, dimension-level gated fusion, cultural AdaIN, six-dimensional regression head |
| `cmaf_net.py` | Cross-modal attention fusion variant used in robustness checks |
| `EXP1_full.py`, `EXP1_sspmfn_main.py` | Main 5-fold GroupKFold evaluation scripts for SSP-MFN and classical baselines |
| `EXP2_ablation_matrix.py`, `EXP1_ablation_10seeds.py`, `EXP15_ablation_bootstrap.py` | Ablations on gating and AdaIN conditioning |
| `EXP12_leave_one_group_out.py`, `EXP18_logo_ablation.py` | Leave-one-group-out (out-of-distribution) evaluation |
| `EXP11_bootstrap_scale_comparison.py`, `EXP7_bootstrap_ci.py` | Bootstrap confidence intervals and scale comparisons |
| `EXP19_item_total_iri_sci2.py` | Item-total reliability analysis for the two low-reliability instruments |
| `baseline_b1_tabular.py`, `baseline_b2_text.py`, `baseline_b3_audio_transfer.py`, `baselines_multimodal.py`, `baselines_domain_adapt.py` | Linear, text-only, audio-transfer, multimodal (TFN/MulT/LMF), and domain-adaptation baselines |
| `extract_audio_embeddings.py`, `extract_text_embeddings.py` | Feature extraction (MERT audio, XLM-R text) |
| `real_v2_data_preparer.py` | Preparer and validator for the real-collected v2 dataset used in the released experiments |
| `plot_final_figures_v2.py`, `plot_all_figures.py` | Figure generation |
| `RE1`–`RE10` | Supporting real-data analyses (UMAP, choral synchrony, IRI CFA, cross-domain distance, culture statistics) |

## Requirements

Python 3.10+ with:

```
pip install torch torchaudio numpy pandas scipy scikit-learn matplotlib librosa
```

The code runs on CPU and on Apple Silicon (`mps`); device selection is automatic. A GPU is
not required for the released real-data experiments.

## Data

This public release includes pre-extracted feature files in `features/` and precomputed
analysis outputs in `results/`. These artifacts support inspection of the reported tables,
figures, and released implementation without exposing restricted participant-level records
or raw audio.

The underlying v2 study tables consist of `participant_table_v2.csv`,
`session_table_v2.csv`, `audio_metadata_table_v2.csv`, and `scale_table_v2.csv`.
These restricted tables and the raw participant recordings are not included in this public
repository because they contain protected participant information. Access to de-identified
participant data is handled by the corresponding author upon reasonable request and subject
to institutional ethics approval. Public/crawled corpora retain source metadata such as
license, DOI, source URL, and sample-origin fields.

The label is the covariate-adjusted residual change per scale,
`Δy_adj = y_post − (β₀ + β₁·y_pre)`, and cross-validation uses `GroupKFold` over `participant_id`.

## Inspecting Outputs and Rerunning Locally

The repository is designed primarily as a release package. Tables and figures can be
inspected from the shipped `results/`, `features/`, and `figures_v2/` artifacts without
rerunning the full pipeline.

Full local reruns require approved access to the restricted v2 tables and local audio
feature sources. The scripts use absolute paths anchored at a project root; before running,
set the `ROOT` path near the top of each script to the directory that contains the data and
`实验/` (experiment) folders on your machine.

Typical order:

```
python src/real_v2_data_preparer.py --data_dir "../数据/数据v2"  # validate real-collected tables
python src/EXP1_full.py                 # main CV: SSP-MFN vs. baselines
python src/EXP2_ablation_matrix.py      # gating / AdaIN ablations
python src/EXP12_leave_one_group_out.py # out-of-distribution boundary
python src/plot_final_figures_v2.py     # regenerate paper figures
```

Each experiment writes its metrics to `results/` as JSON; the plotting scripts read those
files to rebuild the figures in `figures_v2/`.

## Notes

- `results/` and `features/` ship with pre-computed outputs so the tables and figures can be
  inspected without rerunning the full pipeline.
- The hard-coded `ROOT` paths reflect the original development machine. Editing them to your
  local layout is required before any approved local rerun.

## Citation

If you use this code, please cite the SSP-MFN paper. A BibTeX entry will be added once the
article is published.
