| Cohort | Model | Sel. | Bal. Acc. | Fit Time/Fold (s) | Predict Time/Fold (s) | Total Wall (s) | Hardware |
|:---|:---|:---|---:|---:|---:|---:|:---|
| golub | LogReg (ElasticNet) | mi | 0.9484 | 12.129 ± 3.310 | 0.0147 ± 0.0067 | 127.9 | CPU (Intel/AMD, saga) |
| golub | SVM (Linear/RBF) | mi | 0.9584 | 11.591 ± 5.086 | 0.0205 ± 0.0226 | 31.0 | CPU (libsvm / liblinear) |
| golub | Random Forest | mi | 0.9531 | 12.306 ± 3.530 | 0.0273 ± 0.0083 | 253.6 | CPU (multi-core) |
| golub | Regularized MLP (B1) | mi | 0.9527 | 0.201 ± 0.065 | 0.0009 ± 0.0004 | 1319.8 | NVIDIA RTX 3050 Ti (4 GB CUDA) |
| golub | FT-Transformer (B2) | anova | 0.9553 | 0.694 ± 0.483 | 0.0035 ± 0.0016 | 2296.3 | NVIDIA RTX 3050 Ti (4 GB CUDA, bf16) |
| golub | TabPFN v2 (B2) | mi | 0.9544 | 0.237 ± 0.167 | 1.8025 ± 0.2931 | 1004.1 | NVIDIA RTX 3050 Ti (4 GB CUDA) |
| golub | TabPFN-3.5 (B2) | mi | 0.9627 | 0.527 ± 0.044 | 1.0911 ± 0.4408 | 1015.7 | RTX 3050 Ti CUDA (CPU fallback MILE k>=400) |
| gse51082 | LogReg (ElasticNet) | anova | 1.0000 | 0.126 ± 0.030 | 0.0117 ± 0.0027 | 55.3 | CPU (Intel/AMD, saga) |
| gse51082 | SVM (Linear/RBF) | anova | 1.0000 | 0.187 ± 0.071 | 0.0460 ± 0.0260 | 9.0 | CPU (libsvm / liblinear) |
| gse51082 | Random Forest | anova | 1.0000 | 0.469 ± 0.217 | 0.0250 ± 0.0103 | 184.5 | CPU (multi-core) |
| gse51082 | Regularized MLP (B1) | anova | 1.0000 | 0.234 ± 0.035 | 0.0009 ± 0.0004 | 1384.9 | NVIDIA RTX 3050 Ti (4 GB CUDA) |
| gse51082 | FT-Transformer (B2) | anova | 1.0000 | 1.278 ± 0.342 | 0.0040 ± 0.0014 | 3617.9 | NVIDIA RTX 3050 Ti (4 GB CUDA, bf16) |
| gse51082 | TabPFN v2 (B2) | mi | 1.0000 | 0.098 ± 0.007 | 1.3347 ± 0.0450 | 800.2 | NVIDIA RTX 3050 Ti (4 GB CUDA) |
| gse51082 | TabPFN-3.5 (B2) | anova | 1.0000 | 0.559 ± 0.060 | 0.8117 ± 0.0999 | 1054.5 | RTX 3050 Ti CUDA (CPU fallback MILE k>=400) |
| mile | LogReg (ElasticNet) | anova | 0.9811 | 12.289 ± 7.614 | 0.1047 ± 0.0686 | 1984.6 | CPU (Intel/AMD, saga) |
| mile | SVM (Linear/RBF) | mi | 0.9839 | 27.227 ± 19.858 | 0.6496 ± 0.3952 | 2111.0 | CPU (libsvm / liblinear) |
| mile | Random Forest | anova | 0.9777 | 48.123 ± 78.582 | 0.1433 ± 0.0978 | 18508.8 | CPU (multi-core) |
| mile | Regularized MLP (B1) | mi | 0.9816 | 0.399 ± 0.221 | 0.0008 ± 0.0003 | 1450.3 | NVIDIA RTX 3050 Ti (4 GB CUDA) |
| mile | FT-Transformer (B2) | mi | 0.9827 | 7.903 ± 2.971 | 0.0348 ± 0.0122 | 2974.4 | NVIDIA RTX 3050 Ti (4 GB CUDA, bf16) |
| mile | TabPFN v2 (B2) | mi | 0.9830 | 2.648 ± 0.529 | 16.5675 ± 4.9521 | 2538.3 | NVIDIA RTX 3050 Ti (4 GB CUDA) |
| mile | TabPFN-3.5 (B2) | mi | 0.9835 | 0.641 ± 0.308 | 28.1099 ± 23.5077 | 3326.3 | RTX 3050 Ti CUDA (CPU fallback MILE k>=400) |
