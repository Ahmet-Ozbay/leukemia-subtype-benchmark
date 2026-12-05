# Experiment Progress & Living Project Handoff Summary

**Last Updated:** 2026-12-05 (Phase 2 Complete & Verified)  
**Repository:** `https://github.com/Ahmet-Ozbay/leukemia-subtype-benchmark`  
**Primary Guidance Files:** `PROJECT_REQUIREMENTS.md`, `ROADMAP.md`, `CONTEXT.md`, `paper/final/en/main.tex`  
**Python Environment:** `C:\Users\Ozbay\anaconda3\envs\leukemia-subtype-benchmark\python.exe` (Python `3.11.18`, PyTorch `2.14.1+cu126`, CUDA active on `NVIDIA GeForce RTX 3050 Ti Laptop GPU`, `tabpfn 10.3.0` with `TABPFN_TOKEN` in `.env`, `pytest` **69 passed, 0 failed, 0 skipped**)

---

## 1. Locked Experimental Scope
- **Core Requirements (F1–F11):** Leak-free repeated stratified $5 \times 5$ nested CV (`CV_SEEDS = [42, 123, 456, 789, 101112]`), 3 classical families ($L_1$/ElasticNet Logistic Regression, Linear/RBF SVM, Random Forest), 3 selection paradigms (ANOVA $F$-test, Mutual Information, Monte Carlo Random Subsets $M=30$ tuned via compact grid), $k$-ablation grid $\{3, 6, 15, 50, 100, 500, 5428\}$ + `Auto-k` Optuna headline, GSE51082 & MILE benchmarks, 6-direction zero-shot cross-platform transfer, SHAP + Permutation + Jaccard interpretability, $\ge 300$ DPI publication figures, single-command reproducibility, IEEE 6-page paper + Supplementary Report + Appendices A/B + Presentation Video.
- **Bonus Targets:**
  - **B1 (+10 pts):** Regularized MLP (same $5 \times 5$ CV folds) + MILE-pretrained $\to$ Golub fine-tuned transfer ablation.
  - **B2 (+10 pts):** TabPFN v2 + TabPFN-3.5 (with local CUDA GPU) + PyTorch FT-Transformer.
  - **B4 (Cohort Expansion):** MILE Study (GSE13159 / GPL570; $n=2{,}096$ full 18-class metadata, $n=1{,}292$ acute ALL vs. AML DQN3 cohort).
  - **Optional B3 (+20 pts):** Open IEEE conference template adaptation & submission after instructor sign-off.

---

## 2. Completed Phases (Verified Metrics & Artifacts)

### Phase 0 & Phase 1 — Three-Cohort Ingestion, Harmonization & Exploratory Analytics
- **Golub et al. (1999):** `n = 72` (47 ALL, 25 AML; 65.3% / 34.7%), `GPL80` (Affymetrix HuGeneFL / Hu6800), `p = 7,129` probes (`6,409` mapped [89.9%], `5,545` unique HUGO genes), linear scale (`[20, 16000]` raw / fold-internal `log2`). Fixed historical split: 38 train / 34 test.
- **Agarwal et al. (2014) / GSE51082:** `n = 66` acute subset (29 ALL [17 Pre-B, 12 T-ALL], 37 AML) within `n = 139` 6-class exploratory cohort, `GPL96` (Affymetrix HG-U133A), `p = 22,283` probes (`21,215` mapped [95.2%], `13,214` unique HUGO genes), RMA $\log_2$ scale. Balanced tissue origin (Fisher's Exact Test $p = 0.743$, OR $= 1.46$, 95% CI `[0.38, 5.56]`).
- **MILE Study / GSE13159 (Haferlach et al. 2010):** Single-pass streaming ingestion of `n = 2,096` across 18 official classes; `n = 1,292` Stage 1 acute subset (**750 ALL, 542 AML**), `GPL570` (Affymetrix HG-U133 Plus 2.0), `p = 54,675` probes (`45,772` mapped [83.7%], `22,811` unique HUGO genes), DQN3 scale (`[0.0, 1.0]`, median `0.2476`, mean `0.2816 ± 0.1898`, skewness `0.6918`, 0 NaNs). Tissue distribution across ALL (`710 BM / 40 PB`) vs. AML (`501 BM / 41 PB`) shows no statistically significant confounding (Fisher's Exact $p = 0.1050$, OR $= 1.45$, Woolf 95% CI `[0.93, 2.28]`).
- **3-Way Cross-Platform Vocabulary (`shared_genes_3way.json`):** **5,428 shared HUGO symbols** (97.9% of Golub genes, 41.1% of GSE51082, 23.8% of MILE), preserving **7/7 canonical biomarkers** (*CST3, CD33, CD19, MPO, FAH, MME, LYZ*) across all three chips.
- **MILE EDA & Concordance (`outputs/tables/mile_eda_summary.json`, Figure 6):** 2D PCA silhouette `0.303`, UMAP silhouette `0.416`. Genome-wide signed Spearman rank correlation: Golub vs. MILE $\rho = 0.501$ ($p \approx 0$, 18/50 top-DE overlap, hypergeometric $p = 1.07 \times 10^{-25}$); GSE51082 vs. MILE $\rho = 0.531$ ($p \approx 0$, 11/50 overlap, $p = 3.60 \times 10^{-13}$); Golub vs. GSE51082 $\rho = 0.406$ ($p = 4.61 \times 10^{-215}$, 9/50 overlap, $p = 4.23 \times 10^{-10}$).

### Phase 2 — Leak-Free Classical Modeling Engine & Primary Golub Benchmark (`n = 72`)
- **Engine (`src/models/` + `src/experiments/run_golub_benchmark.py`):**
  - Strictly `sklearn.base.clone()`-compliant `Pipeline`/`ImbPipeline` fitting fold-internal `ProbeCollapser(strategy="max_variance", target_genes=shared_5428)`, `Log2Transform`, `OptionalStandardScaler`, feature selector (`SafeANOVAFeatureSelector`, `DeterministicMISelector`, `RandomGeneSelector`), optional fold-internal `SMOTE`, and classifier.
  - Optuna TPE (`30` trials) over 5 inner folds optimizing `mean_roc_auc - 1e-4 * min(mean_log_loss, 10.0)`.
  - Zero-leakage invariant (`tests/test_models.py::test_null_data_zero_leakage_proof`) verified on pure Gaussian noise ($n=72, p=1000$).
- **Headline $5 \times 5$ Nested CV vs. Fixed 38/34 Split (`golub_nested_cv_summary.csv` [66 rows], `golub_fixed_split_38_34.csv` [18 rows]):**
  - **Auto-$k$ Nested CV:** `svm | mi` BalAcc `0.958 ± 0.051` (95% CI `[0.937, 0.980]`, AUC `0.989 ± 0.017`, mean selected $k = 717.48$, median `15`); `rf | mi` BalAcc `0.953 ± 0.065` (95% CI `[0.926, 0.980]`, AUC `0.996 ± 0.010`, mean $k = 18.76$, median `15`); `logreg | mi` BalAcc `0.948 ± 0.068` (95% CI `[0.920, 0.976]`, AUC `0.993 ± 0.015`, mean $k = 45.88$, median `15`); `svm | anova` BalAcc `0.947 ± 0.053` (AUC `0.992`); `logreg | anova` BalAcc `0.944 ± 0.063` (AUC `0.990`); `rf | anova` BalAcc `0.927 ± 0.074` (AUC `0.985`).
  - **Best Fixed-$k$ & Full Shared Space ($k=5428$):** `svm | anova | k=50` BalAcc `0.971 ± 0.047` (AUC `0.993`), `svm | mi | k=50` BalAcc `0.971 ± 0.046` (AUC `0.997`), `logreg | anova | k=6` BalAcc `0.971 ± 0.058` (AUC `0.995`); `all_features (k=5428)` gives `svm 0.967 ± 0.049`, `rf 0.947 ± 0.083`, `logreg 0.946 ± 0.064`.
  - **Historical Fixed 38/34 Split:** `logreg | mi | k=50` & `k=auto` reach BalAcc `0.975`, AUC `1.000` (`tn=19, fp=1, fn=0, tp=14`); `svm | anova/mi | k=50` reaches BalAcc `0.964`, AUC `0.996` (`tn=20, fp=0, fn=1, tp=13`); `rf | anova/mi | k=50` reaches BalAcc `0.939`, AUC `0.989`/`0.982`.
- **RQ1 Random Subset Paradox & Paired Statistics (`golub_statistical_tests.csv` [225 tests], `golub_interpretability_summary.csv` [18 rows]):**
  - Random $M=30$ inner-tuned BalAcc across $k \in \{3, 6, 15, 50, 100, 500\}$:
    - `logreg`: `0.610 -> 0.659 -> 0.739 -> 0.839 -> 0.896 -> 0.946` (AUC `0.648 -> 0.987`; `Auto-k` `0.939 ± 0.045`, mean $k=417.05$).
    - `svm`: `0.560 -> 0.601 -> 0.690 -> 0.821 -> 0.879 -> 0.936` (AUC `0.594 -> 0.985`; `Auto-k` `0.926 ± 0.042`, mean $k=421.42$).
    - `rf`: `0.590 -> 0.642 -> 0.713 -> 0.796 -> 0.842 -> 0.901` (AUC `0.633 -> 0.989`; `Auto-k` `0.896 ± 0.067`, mean $k=428.22$).
  - Supervised ANOVA & MI dominate Random for $k \le 50$ ($p_{\text{NB-Holm}} \le 0.0257$, $< 10^{-6}$ at $k=3$), converge statistically by $k=500$ and `Auto-k` ($p_{\text{NB-Holm}} = 1.000$), yet **interpretability collapses under Random**: at $k=50$, Jaccard drops from `0.597` (ANOVA) and `0.502` (MI) to `0.004` (Random), and canonical biomarker recovery drops from `4.88/7` (ANOVA) and `3.88/7` (MI) to `0.08/7` (Random). All model-vs-model comparisons at $k=50$ and `Auto-k` yield $p_{\text{NB-Holm}} = 1.000$ (Golub $n=72$ ceiling saturation).
- **Preprocessing & Imbalance Ablation (`k=50`, ANOVA, `golub_preprocessing_ablation.csv` [18 rows]):**
  - Removing `class_weight="balanced"` degrades `logreg` (`0.950 ± 0.057 -> 0.913 ± 0.137`, F1 `0.931 -> 0.857`).
  - Fold-internal `SMOTE` recovers `logreg` (`0.946 ± 0.057`) and boosts `rf` (`0.945 -> 0.963`).
  - Harmonized `max_variance` (`0.945–0.971`) vs. `collapse_mean` (`0.935–0.965`) vs. `raw_7129_probes` (`0.952–0.965`) vs. `no_standard_scaling` (`0.951–0.965`) confirm zero discriminative loss from unifying on the 5,428 shared genes.

---

## 3. Next Steps & Engineering Notes for Future Sessions
- **Next:** `/plan` **Phase 3** — Within-cohort $5 \times 5$ nested CV benchmarks on **GSE51082 ($n=66$)** and **MILE ($n=1{,}292$)** + **Zero-Shot Bidirectional Cross-Platform Transfer** across all 6 directed pairs using the 3 leak-free transfer scalers (Source-projected z-score, Per-sample z-score, Per-sample rank/quantile).
- **Important Phase 3 Compute-Budget Note:** On Golub ($n=72$), `rf | random | Auto-k` (`30 draws x 6 k x 8 RF configs x 5 inner x 25 outer`) took ~110–130 min. Before running MILE ($n=1{,}292$), benchmark runtime per fold and profile whether MI computation / RF `random` draw grids need targeted optimization (e.g., subsample-safe estimator scaling or wall-time profiling) without sacrificing methodological rigor.
- **After Phase 3:**
  - **Phase 4 (B1 & B2):** Regularized MLP + MILE $\to$ Golub fine-tuning + TabPFN v2 & TabPFN-3.5 + FT-Transformer on exact same outer CV & transfer splits.
  - **Phase 5 (F6 & F9):** Final publication-grade ($\ge 300$ DPI vector PDF + PNG) figures + unified `python -m src.experiments.run_all` single-command entrypoint.
  - **Phase 6 (F4, F5, F7, F8, F10, F11, Optional B3):** Complete `paper/final/en/main.tex` ($\le 6$ pages strictly), compile Supplementary Report PDF + Appendices A/B PDF, and record Final Presentation Video.
