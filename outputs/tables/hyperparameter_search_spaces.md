# Hyperparameter Search Spaces (Optuna TPE Inner 5-Fold CV)

| Model | Key | Parameter | Range / Values | Scale | Fixed / Notes |
| --- | --- | --- | --- | --- | --- |
| L1/ElasticNet Logistic Regression | logreg | C (inverse regularization) | [1e-3, 1e2] | Log-uniform | penalty='elasticnet', solver='saga', class_weight='balanced' |
| L1/ElasticNet Logistic Regression | logreg | l1_ratio (L1 vs L2 mix) | [0.0, 1.0] | Linear uniform | 0.0 = pure Ridge (L2); 1.0 = pure Lasso (L1) |
| Support Vector Machine (SVM) | svm | kernel | {linear, rbf} | Categorical | probability=True, class_weight='balanced' |
| Support Vector Machine (SVM) | svm | C (margin penalty) | [1e-3, 1e3] | Log-uniform | Shared across linear and RBF kernels |
| Support Vector Machine (SVM) | svm | gamma (RBF bandwidth) | {scale, auto} or [1e-5, 1e-1] | Categorical / Log-uniform | Active only when kernel='rbf' |
| Random Forest (RF) | rf | n_estimators | {100, 200, 300, 500} | Categorical | class_weight='balanced' |
| Random Forest (RF) | rf | max_depth | {None, 3, 5, 10, 20} | Categorical | Controls tree complexity under small n |
| Random Forest (RF) | rf | min_samples_leaf | {1, 2, 4} | Categorical | Prevents single-sample terminal leaves |
| Random Forest (RF) | rf | max_features | {sqrt, log2, 0.3, 0.5} | Categorical | Subspace fraction per split |
