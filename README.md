# leukemia-subtype-benchmark

End-to-end, zero-leakage multi-cohort machine learning, deep learning, and tabular foundation-model benchmark for **Acute Lymphoblastic Leukemia (ALL) vs. Acute Myeloid Leukemia (AML)** subtype classification across three harmonized Affymetrix microarray platforms ($5{,}428$ shared HUGO genes).

---

## Quickstart & Single-Command Reproducibility (F9)

All tables, publication figures (`fig1`–`fig15`), and curated pretrained flagship models can be verified and regenerated with a single command:

```bash
# 1. Instant verification & reproduction (< 1 minute):
#    Rebuilds unified & runtime tables, regenerates F6 publication figures (fig1-fig15),
#    and verifies SHA-256 checksums + held-out inference of all 9 curated pretrained models.
python -m src.experiments.run_all

# 2. Customize visual preset or selective stages:
python -m src.experiments.run_all --style grayscale
python -m src.experiments.run_all --stages tables,figures,verify

# 3. Full checkpoint-resumable end-to-end training from raw data (GPU recommended):
python -m src.experiments.run_all --mode full --skip-download
```

---

## Environment Setup

Activate and verify the environment via Conda (recommended) or Python `venv`:

### Using Conda
```bash
conda env create -f environment.yml
conda activate leukemia-subtype-benchmark
```

### Using Python `venv` & `pip`
```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Optional API Credentials (`.env`)
- **Golub Kaggle Download:** Set `KAGGLE_API_TOKEN` in a local untracked `.env` file (or run `python scripts/setup_kaggle_auth.py`). NCBI GEO datasets (*GSE51082*, *MILE / GSE13159*) require no authentication.
- **TabPFN v2 & TabPFN-3.5 Runtime Weights (PriorLabs License):** Because PriorLabs' non-commercial license prohibits redistributing TabPFN model weights, users must accept the model license at [PriorLabs](https://ux.priorlabs.ai/) and place `TABPFN_TOKEN=...` in `.env` when running live TabPFN inference (`--stages phase4`). All 9 non-TabPFN flagship models in `models/pretrained/` run locally with zero network/token requirements.

---

## Pretrained Flagship Models (`models/pretrained/`)

To allow immediate evaluation and transfer inference without re-running multi-day $5 \times 5$ nested CV sweeps, **`models/pretrained/`** ships **9 curated checkpoints** (**14.43 MB total**) with exact hyperparameters, SHA-256 hashes, and verified held-out metrics recorded in `models/pretrained/manifest.json`:

```bash
# Verify SHA-256 integrity and run live held-out inference checks across all 9 models:
python -m src.experiments.export_pretrained_models --verify-only
```

| Checkpoint | Regime & Normalization | Training Set | Held-Out Verification Target |
|:---|:---|:---|:---|
| `golub38_logreg_mi_k50.joblib` | LogReg (ElasticNet), MI ($k=50$) | Golub Train ($n=38$) | Golub Test ($n=34$): **0.9750** BalAcc, **1.0000** AUC |
| `golub38_svm_mi_k50.joblib` | Linear SVM, MI ($k=50$) | Golub Train ($n=38$) | Golub Test ($n=34$): **0.9643** BalAcc, **0.9964** AUC |
| `golub38_rf_anova_k50.joblib` | Random Forest, ANOVA ($k=50$) | Golub Train ($n=38$) | Golub Test ($n=34$): **0.9393** BalAcc, **0.9893** AUC |
| `golub38_mlp_mi_k50.pt` | Regularized MLP (B1), MI ($k=50$) | Golub Train ($n=38$) | Golub Test ($n=34$): **0.9750** BalAcc, **0.9893** AUC |
| `golub38_ft_transformer_anova_k50.pt` | FT-Transformer (B2), ANOVA ($k=50$) | Golub Train ($n=38$) | Golub Test ($n=34$): **0.9643** BalAcc, **0.9857** AUC |
| `mile_to_external_svm_mi_kauto_rank.joblib` | Zero-Shot SVM, `per_sample_rank`, MI | MILE ($n=1{,}292$) | Golub **0.9800** / GSE51082 **1.0000** BalAcc |
| `mile_to_external_mlp_anova_k5428_rank.pt` | Zero-Shot MLP (B1), `per_sample_rank`, ANOVA | MILE ($n=1{,}292$) | Golub **1.0000** / GSE51082 **1.0000** BalAcc |
| `mile_to_golub_finetuned_mlp_anova_k50_rank.pt` | MILE-Pretrained $\to$ Fine-Tuned MLP (`rank`) | MILE $\to$ Golub ($n=38$) | Golub Test ($n=34$): **0.9750** BalAcc, **0.9964** AUC |
| `golub_to_external_logreg_mi_k500_rank.joblib` | Zero-Shot LogReg, `per_sample_rank`, MI ($k=500$) | Golub ($n=72$) | GSE51082 **1.0000** / MILE **0.9495** BalAcc |

> [!NOTE]
> See `models/pretrained/manifest.json` for exact verified metrics, SHA-256 checksums, and the full PriorLabs licensing notice for TabPFN v2 & TabPFN-3.5.

---

## Harmonized Three-Cohort Benchmark & Key Results

Every cohort is sanitized, mapped deterministically onto **5,428 shared HUGO gene symbols** preserving **7/7 canonical ALL/AML biomarkers** (*CST3, CD33, CD19, MPO, FAH, MME, LYZ*), and evaluated on identical $5 \times 5$ repeated stratified nested CV outer splits (`CV_SEEDS = [42, 123, 456, 789, 101112]`):

| Cohort | GEO / Platform | Scale / Unit | Acute $n$ (ALL / AML) | Full Cohort | Shared Gene Coverage |
|:---|:---|:---|---:|:---|---:|
| **Golub et al. (1999)** | GPL80 (Hu6800) | Linear intensity ($\log_2$ in fold) | $72$ ($47 / 25$) | $38$ train / $34$ test | $5{,}428 / 5{,}545$ ($97.9\%$) |
| **Agarwal et al. / GSE51082** | GPL96 (HG-U133A) | Pre-normalized RMA ($\log_2$) | $66$ ($29 / 37$) | $139$ (6 hematologic classes) | $5{,}428 / 13{,}214$ ($41.1\%$) |
| **Haferlach et al. / MILE (GSE13159)** | GPL570 (HG-U133 Plus 2.0) | DQN3 bounded $(0, 1)$ | $1{,}292$ ($750 / 542$) | $2{,}096$ (18 diagnostic classes) | $5{,}428 / 22{,}811$ ($23.8\%$) |

### Headline Auto-$k$ Nested CV Results (Best Supervised Selector per Model)

| Model Family | Golub ($n=72$) BalAcc / AUC | GSE51082 ($n=66$) BalAcc / AUC | MILE ($n=1{,}292$) BalAcc / AUC |
|:---|:---|:---|:---|
| **LogReg (ElasticNet)** | $0.948 \pm 0.068$ / $0.993$ | $1.000 \pm 0.000$ / $1.000$ | $0.981 \pm 0.007$ / $0.997$ |
| **SVM (Linear/RBF)** | $0.958 \pm 0.051$ / $0.989$ | $1.000 \pm 0.000$ / $1.000$ | **$0.984 \pm 0.006$** / **$0.998$** |
| **Random Forest** | $0.953 \pm 0.065$ / **$0.996$** | $1.000 \pm 0.000$ / $1.000$ | $0.978 \pm 0.009$ / $0.997$ |
| **Regularized MLP (B1)** | $0.953 \pm 0.064$ / $0.989$ | $1.000 \pm 0.000$ / $1.000$ | $0.982 \pm 0.009$ / $0.997$ |
| **FT-Transformer (B2)** | $0.955 \pm 0.051$ / $0.989$ | $1.000 \pm 0.000$ / $1.000$ | $0.983 \pm 0.008$ / $0.997$ |
| **TabPFN v2 (B2)** | $0.954 \pm 0.061$ / $0.995$ | $1.000 \pm 0.000$ / $1.000$ | $0.983 \pm 0.007$ / **$0.998$** |
| **TabPFN-3.5 (B2)** | **$0.963 \pm 0.059$** / $0.993$ | $1.000 \pm 0.000$ / $1.000$ | **$0.984 \pm 0.008$** / **$0.998$** |
| **MLP (MILE $\to$ Golub FT, Rank)** | **$0.987 \pm 0.028$** / **$1.000$** | --- | --- |

Full tabular summaries (including Precision, Recall, Specificity, $F_1$, 95% CIs, runtime/hardware costs, and Holm-corrected Wilcoxon/Nadeau–Bengio tests) are persisted in `outputs/tables/`.

---

## Repository Structure

```text
leukemia-subtype-benchmark/
├── docs/
│   ├── appendix_b_technical_notes.md       # Mathematical formulations & CV invariants
│   ├── genai_log.md                        # Appendix A: GenAI disclosure & audit log
│   └── references_verified.md              # Verified literature review DOIs
├── models/pretrained/                      # 9 curated flagship checkpoints + manifest.json
├── outputs/
│   ├── figures/                            # Publication Figs 1-15 (300 DPI PNG + vector PDF)
│   └── tables/                             # Benchmark CSVs, plot_data_cache.json, summary MDs
├── scripts/
│   └── setup_kaggle_auth.py                # Optional Kaggle API credential setup
├── src/
│   ├── config.py                           # Global seeds, paths, .env loader, k-grid
│   ├── data/                               # Acquisition, preprocessing, GPL80/96/570 harmonization
│   ├── features/                           # Leak-free ProbeCollapser transformer
│   ├── models/                             # Classical pipelines, nested CV, transfer, B1 MLP, B2 FT/TabPFN
│   ├── experiments/                        # Phase 2-4 scripts, export_pretrained_models.py, run_all.py
│   └── visualization/                      # style.py, eda.py, mile_eda.py, plot_cache.py, benchmark_plots.py
├── tests/                                  # Automated pytest verification suite
├── environment.yml                         # Conda specification
└── requirements.txt                        # Pinned pip dependencies
```

---

## Publication Figure Catalog (`outputs/figures/`, 300 DPI PNG + Vector PDF)

Style presets (`academic` default colorblind-safe Okabe–Ito, `grayscale` monochrome print, `vibrant` slides) are selectable via `--style`.

### EDA & Cross-Cohort Alignment (Figures 1–6)
- `fig1_expression_distributions`: Raw vs. $\log_2(x+1)$ intensity skewness stabilization across Golub & GSE51082.
- `fig2_dimensionality_reduction`: PCA scree/projection, t-SNE, and UMAP unsupervised cluster separation on Golub.
- `fig3_top_genes_heatmap`: Top-40 BH-FDR differentially expressed genes clustermap (recovering *LYZ, CST3, MPO, FAH, CD33, CD19, MME*).
- `fig4_batch_effect_diagnostics`: Golub train/test covariate shift, 2-cohort harmonization PCA, tissue confounding ($p=0.743$), and 6-class landscape.
- `fig5_tissue_confounding_and_landscape`: GSE51082 bone marrow vs. peripheral blood contingency & 6-class PCA.
- `fig6_mile_eda_and_3cohort_alignment`: MILE DQN3 distribution, 2D PCA ($n=1{,}292$), tissue diagnostic ($p=0.105$), and 3-cohort PCA alignment.

### Benchmark, Ablation, Transfer & Interpretability (Figures 7–15)
- `fig7_zero_leakage_pipeline`: Complete zero-leakage nested CV, cross-platform transfer, and Ambroise–McLachlan null-control schematic.
- `fig8_cv_score_boxplots`: Multi-cohort 25-fold Balanced Accuracy distributions across all 7 model families (+ MILE $\to$ Golub fine-tuned MLP) with Wilcoxon–Holm significance callouts.
- `fig9_roc_pr_curves`: Interpolated 25-fold Mean ROC (with zoomed corner inset) & Precision–Recall curves with $\pm 1$ SD bands on Golub and MILE.
- `fig10_confusion_matrices`: Golub 38/34 independent fixed-split matrices + aggregated 25-fold outer CV confusion matrices.
- `fig11_k_ablation_and_random_paradox`: Feature-budget $k$-sweep ($k \in \{3..5428\}$) and accuracy vs. fold-Jaccard stability decoupling resolving the Random Subset Paradox.
- `fig12_hyperparameter_sensitivity`: Optuna trial landscapes (`LogReg` $C$/penalty, `SVM` $C$/kernel, `RF` depth/trees) & fit-time vs. accuracy Pareto frontier.
- `fig13_neural_loss_curves_and_transfer`: B1 MLP & B2 FT-Transformer train/validation BCE convergence curves (highlighting early-stopping checkpoint restoration) + MILE $\to$ Golub fine-tuning ablation.
- `fig14_cross_platform_transfer_heatmap`: 6-direction zero-shot transfer heatmaps contrasting `source_zscore` DQN3 collapse vs. `per_sample_zscore` and `per_sample_rank` recovery.
- `fig15_feature_importance_and_biomarkers`: Top-15 Golub & MILE consensus SHAP/permutation hallmarks + canonical biomarker recovery (`/7`) vs. fold stability.

---

## Automated Verification

Run the complete test suite verifying data invariants, zero leakage (including Gaussian null controls), gene harmonization, EDA, modeling pipelines, cross-platform transfer, Phase 4 deep/foundation wrappers, F6 figure generation, pretrained checkpoint verification, and `run_all.py`:

```bash
pytest tests/ -v
```
