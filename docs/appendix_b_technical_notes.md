# Appendix B: Technical Explanations ("In My Own Words")

This document fulfills Section 8.1 of the Semester Project Guide, providing concise technical explanations of model principles and bias–variance trade-offs, exact code-level leakage prevention proofs, and unexpected empirical findings verified across Golub ($n=72$), GSE51082 ($n=66$), and MILE ($n=1{,}292$).

---

## 1. Selected Machine Learning Methods & Critical Hyperparameters

### A. $L_1$/ElasticNet Penalized Logistic Regression
- **Principle:** Models class log-odds $\log\frac{P(y=1\mid \mathbf{x})}{P(y=0\mid \mathbf{x})} = \mathbf{w}^\top \mathbf{x} + b$ by minimizing balanced binary cross-entropy augmented with mixed penalty $\lambda[\alpha \|\mathbf{w}\|_1 + \frac{1-\alpha}{2}\|\mathbf{w}\|_2^2]$ (`class_weight="balanced"` handles the $47:25$ ALL/AML imbalance). $L_1$ vertices drive uninformative gene weights strictly to zero, while $L_2$ groups correlated co-expressed markers.
- **Critical Hyperparameter 1 ($C = 1/\lambda \in [10^{-3}, 10^2]$):**
  - *Bias–Variance Impact:* Small $C$ applies heavy shrinkage, suppressing variance on $p \gg n$ noise at higher bias (AUC collapses to $0.50$ below $\log_{10}(C) < -1.5$), whereas moderate $C \in [0.1, 10]$ stabilizes near $1.00$ inner AUC.
- **Critical Hyperparameter 2 (`l1_ratio` $\alpha \in [0, 1]$):**
  - *Bias–Variance Impact:* Governs sparsity vs. grouped shrinkage. Pure Lasso ($\alpha \to 1$) increases feature-selection variance across collinear transcripts, whereas ElasticNet ($\alpha \approx 0.37$ on Golub 38/34) retains correlated hallmarks (`0.975` BalAcc, `1.000` AUC).

### B. Support Vector Machines (Linear and RBF Kernels)
- **Principle:** Identifies the separating hyperplane $\mathbf{w}^\top \phi(\mathbf{x}) + b = 0$ maximizing geometric margin subject to slack penalty $C\sum_i \xi_i$. Depending strictly on boundary support vectors avoids singular $p \times p$ covariance inversion in $p \gg n$ spaces.
- **Critical Hyperparameter 1 ($C \in [10^{-3}, 10^3]$):**
  - *Bias–Variance Impact:* Low $C$ widens soft margins (higher bias, lower outlier variance); large $C$ enforces tight training fit (low bias, higher small-$n$ variance).
- **Critical Hyperparameter 2 (`kernel` & $\gamma \in [10^{-5}, 10^{-1}]$):**
  - *Bias–Variance Impact:* Linear kernels remain stable across six orders of magnitude in $C$, whereas narrow RBF kernels (high $\gamma$) over-localize around training samples and drop below $0.70$ inner AUC unless $C$ is high.

### C. Random Forest
- **Principle:** Averages $T$ de-correlated classification trees built on bootstrap resamples with random gene subsampling $m_{\text{feat}} \in \{\sqrt{p}, \log_2 p, 0.3p, 0.5p\}$ at each split.
- **Critical Hyperparameter 1 (`max_depth` $\in \{3, 5, 10, 20, \infty\}$):**
  - *Bias–Variance Impact:* Shallow trees (`depth=3--5`) raise bias slightly while preventing leaf memorization on noisy small-$n$ cohorts (`0.996` inner Golub AUC).
- **Critical Hyperparameter 2 (`n_estimators` $\in \{100, 200, 300, 500\}$):**
  - *Bias–Variance Impact:* Monotonically decreases ensemble prediction variance without inflating bias (`200--300` trees saturate at `0.996` inner AUC), though axis-aligned splits slightly trail smooth SVM/TabPFN boundaries on large-$n$ MILE (`0.978` vs. `0.984`).

---

## 2. Preventing Data Leakage: Line-Referenced Code Proof

1. **Fold-Internal Probe Collapsing:**
   - [`src/features/collapser.py`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/features/collapser.py#L53) (`ProbeCollapser.fit()`, L53) computes probe variances strictly on training fold `X` and freezes `self.selected_probes_`. [`transform()`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/features/collapser.py#L119) (L119) indexes those frozen probes blindly on unseen validation/test samples.
2. **Stateless Nested CV Pipelines:**
   - [`src/models/nested_cv.py`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/nested_cv.py#L73) (`build_full_pipeline()`, L73) seals `ProbeCollapser`, `Log2Transform`, `OptionalStandardScaler`, selectors ([`SafeANOVAFeatureSelector`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/transformers.py#L226), L226; [`DeterministicMISelector`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/transformers.py#L251), L251), optional fold-internal SMOTE, and classifiers inside scikit-learn pipelines tuned strictly via [`_precompute_inner_folds()`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/nested_cv.py#L167) (L167) and [`_tune_with_optuna()`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/nested_cv.py#L341) (L341).
3. **Target-Free $n=1$ Cross-Platform Scaling:**
   - [`PerSampleRankTransformer`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/transformers.py#L140) (`src/models/transformers.py:L140`) transforms each patient vector independently ($n=1$) inside [`_build_transfer_gene_pipeline()`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/transfer.py#L275) (`src/models/transfer.py:L275`) for zero-shot evaluation in [`evaluate_zero_shot_target()`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/src/models/transfer.py#L476) (L476).
4. **Automated Falsification & $n=1$ Tests:**
   - [`test_null_data_zero_leakage_proof`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/tests/test_models.py#L138) (`tests/test_models.py:L138`) confirms Gaussian null noise ($n=72, p=1{,}000$) yields chance ROC-AUC ($\approx 0.50$), while [`test_transfer_single_patient_n1_invariance`](file:///c:/Users/Ozbay/Desktop/leukemia-subtype-benchmark/tests/test_transfer.py#L83) (`tests/test_transfer.py:L83`) verifies bit-for-bit target $n=1$ invariance.

---

## 3. Unexpected Empirical Findings

1. **DQN3 Threshold Collapse ($0.500$ BalAcc) Despite $0.990$ ROC-AUC:**
   - Under `source_zscore`, models trained on Golub or GSE51082 retained strong ranking ($0.990$ AUC) on MILE but collapsed to exact $0.500$ Balanced Accuracy under Auto-$k$ because bounded $(0, 1)$ DQN3 intensities shifted all target samples onto one side of the fixed source decision intercept. Switching to patient-isolated $n=1$ `per_sample_rank` normalization restored zero-shot transfer up to $0.962$ ($\text{Golub}\to\text{MILE}$) and $1.000$ ($\text{MILE}\to\text{Golub}$).
2. **Persistence of the Random Subset Paradox on $n=1{,}292$ MILE:**
   - Even with $n=1{,}292$ samples, $500$ random genes achieved $0.981$ Balanced Accuracy (statistically tied with $0.984$ supervised SVM), yet fold-to-fold Jaccard stability collapsed from $0.903$ (ANOVA) to $0.004$ (Random) and $k=50$ random transfer dropped to $0.575\text{--}0.739$, demonstrating that biological co-expression embeds genome-wide predictive signal while only supervised selection recovers reproducible biomarkers.
