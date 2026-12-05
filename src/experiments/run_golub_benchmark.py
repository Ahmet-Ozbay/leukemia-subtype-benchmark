"""
Primary Golub et al. (1999) Leak-Free Classical ML Benchmark Orchestrator (F1 & F2).

Executes:
1. Fixed-k nested 5x5 CV grid: 3 models x (ANOVA, MI, Random M=30) x k in {3,6,15,50,100,500} + All 5,428.
2. Fully nested Auto-k headline benchmark: 3 models x (ANOVA, MI, Random M=30).
3. Historical 38/34 fixed-split evaluation at k=50 and Auto-k.
4. Preprocessing ablation at k=50 (class_weight balanced vs None vs SMOTE; max_variance vs mean vs raw probes; scaling on vs off).
5. Paired Nadeau-Bengio & Wilcoxon statistical significance tests with Holm-Bonferroni correction.
6. SHAP, Permutation Importance, Jaccard stability, and canonical biomarker recovery at k=50 and Auto-k.

Usage:
    python -m src.experiments.run_golub_benchmark --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import K_GRID_SUBSET, TABLES_DIR
from src.data.annotations import load_annotation_mapping, load_shared_gene_vocabulary
from src.data.io import load_dataset
from src.models.classifiers import export_search_space_table
from src.models.interpretability import compute_outer_fold_interpretability
from src.models.metrics import (
    PRIMARY_METRICS,
    apply_holm_bonferroni,
    nadeau_bengio_ttest,
)
from src.models.nested_cv import run_fixed_split_evaluation, run_nested_cv_experiment
from src.models.splits import save_or_load_outer_splits

MODELS = ("logreg", "svm", "rf")
SELECTORS = ("anova", "mi", "random")


def _flatten_summary_row(exp_res: Dict[str, Any], extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Flattens nested CV summary dict into a single CSV/DataFrame row."""
    cfg = exp_res["config"]
    summ = exp_res["summary"]
    row: Dict[str, Any] = {
        "exp_id": exp_res["exp_id"],
        "cohort": cfg["cohort"],
        "model": cfg["model"],
        "selector": cfg["selector"],
        "k_spec": cfg["k_spec"],
        "n_outer_folds": summ["n_folds"],
        "total_wall_sec": round(float(exp_res["total_wall_sec"]), 3),
    }
    if extra:
        row.update(extra)

    if cfg["k_spec"] == "auto":
        if cfg["selector"] == "random":
            ks = [f["selected_k_mean"] for f in exp_res["folds"]]
        else:
            ks = [f["selected_k"] for f in exp_res["folds"]]
        row["selected_k_mean"] = float(np.mean(ks))
        row["selected_k_median"] = float(np.median(ks))

    for m in list(PRIMARY_METRICS) + ["log_loss", "fit_time_sec", "predict_time_sec"]:
        if m in summ:
            row[f"{m}_mean"] = summ[m]["mean"]
            row[f"{m}_std"] = summ[m]["std"]
            row[f"{m}_ci95_low"] = summ[m]["ci95_low"]
            row[f"{m}_ci95_high"] = summ[m]["ci95_high"]

    cm = summ["confusion_matrix_sum"]
    row.update({"cm_tn": cm["tn"], "cm_fp": cm["fp"], "cm_fn": cm["fn"], "cm_tp": cm["tp"]})
    return row


def run_golub_benchmark(
    stage: str = "all",
    n_jobs: int = -1,
    n_trials: int = 30,
    n_random_draws: int = 30,
    force: bool = False,
) -> None:
    print("\n" + "=" * 70)
    print("  LEUKEMIA SUBTYPE BENCHMARK - GOLUB ET AL. (1999) CLASSICAL BENCHMARK")
    print("=" * 70)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    export_search_space_table(out_dir=TABLES_DIR)

    df_full = load_dataset("golub", level="probes", split="full")
    df_train_38 = load_dataset("golub", level="probes", split="train")
    df_test_34 = load_dataset("golub", level="probes", split="test")
    golub_mapping = load_annotation_mapping("golub")
    shared_genes = load_shared_gene_vocabulary()

    outer_splits = save_or_load_outer_splits(
        cohort="golub",
        y=df_full["label"].to_numpy(dtype=int),
        sample_ids=df_full.index.astype(str).tolist(),
    )

    grid_results: Dict[str, Dict[str, Any]] = {}
    autok_results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Fixed-k Nested CV Grid (RQ1 & RQ2)
    # ------------------------------------------------------------------
    if stage in ("all", "grid", "stats", "interpret"):
        print("\n[*] Stage 1: Running / loading fixed-k 5x5 nested CV grid on Golub (n=72)...")
        for model_name in MODELS:
            for selector_name in SELECTORS:
                for k_val in K_GRID_SUBSET:
                    res = run_nested_cv_experiment(
                        cohort="golub",
                        df_probes=df_full,
                        outer_splits=outer_splits,
                        model_name=model_name,
                        selector_name=selector_name,
                        k_spec=k_val,
                        mapping_df=golub_mapping,
                        target_genes=shared_genes,
                        is_linear=True,
                        n_trials=n_trials,
                        n_random_draws=n_random_draws,
                        n_jobs=n_jobs,
                        force=force,
                    )
                    grid_results[res["exp_id"]] = res
                    s = res["summary"]
                    print(
                        f"    {model_name:6s} | {selector_name:6s} | k={k_val:4d} | "
                        f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                        f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
                    )

            # Full shared vocabulary (p = 5,428) once per model
            res_all = run_nested_cv_experiment(
                cohort="golub",
                df_probes=df_full,
                outer_splits=outer_splits,
                model_name=model_name,
                selector_name="all_features",
                k_spec=len(shared_genes),
                mapping_df=golub_mapping,
                target_genes=shared_genes,
                is_linear=True,
                n_trials=n_trials,
                n_jobs=n_jobs,
                force=force,
            )
            grid_results[res_all["exp_id"]] = res_all
            s = res_all["summary"]
            print(
                f"    {model_name:6s} | all    | k={len(shared_genes):4d} | "
                f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
            )

    # ------------------------------------------------------------------
    # 2. Fully Nested Auto-k Headline Benchmark
    # ------------------------------------------------------------------
    if stage in ("all", "autok", "stats", "interpret"):
        print("\n[*] Stage 2: Running / loading fully nested Auto-k headline benchmark...")
        for model_name in MODELS:
            for selector_name in SELECTORS:
                res = run_nested_cv_experiment(
                    cohort="golub",
                    df_probes=df_full,
                    outer_splits=outer_splits,
                    model_name=model_name,
                    selector_name=selector_name,
                    k_spec="auto",
                    mapping_df=golub_mapping,
                    target_genes=shared_genes,
                    is_linear=True,
                    n_trials=n_trials,
                    n_random_draws=n_random_draws,
                    n_jobs=n_jobs,
                    force=force,
                )
                autok_results[res["exp_id"]] = res
                s = res["summary"]
                print(
                    f"    {model_name:6s} | {selector_name:6s} | Auto-k | "
                    f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                    f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
                )

    if grid_results or autok_results:
        summary_rows = [_flatten_summary_row(r) for r in list(grid_results.values()) + list(autok_results.values())]
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(TABLES_DIR / "golub_nested_cv_summary.csv", index=False)
        with open(TABLES_DIR / "golub_nested_cv_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2)
        print(f"    [+] Exported golub_nested_cv_summary.{{csv,json}} ({len(summary_rows)} configs)")

    # ------------------------------------------------------------------
    # 3. Fixed Historical 38/34 Split Benchmark
    # ------------------------------------------------------------------
    if stage in ("all", "fixed"):
        print("\n[*] Stage 3: Running Golub historical fixed 38/34 split (k=50 and Auto-k)...")
        fixed_rows: List[Dict[str, Any]] = []
        for k_spec in (50, "auto"):
            for model_name in MODELS:
                for selector_name in SELECTORS:
                    res = run_fixed_split_evaluation(
                        train_df=df_train_38,
                        test_df=df_test_34,
                        model_name=model_name,
                        selector_name=selector_name,
                        k_spec=k_spec,
                        mapping_df=golub_mapping,
                        target_genes=shared_genes,
                        is_linear=True,
                        n_trials=n_trials,
                        n_random_draws=n_random_draws,
                        force=force,
                    )
                    m = res["metrics"]
                    row = {
                        "exp_id": res["exp_id"],
                        "model": model_name,
                        "selector": selector_name,
                        "k_spec": str(k_spec),
                        "selected_k": res.get("selected_k", k_spec),
                        **m,
                    }
                    fixed_rows.append(row)
                    print(
                        f"    38/34 | {model_name:6s} | {selector_name:6s} | k={str(k_spec):4s} | "
                        f"BalAcc={m['balanced_accuracy']:.3f} | AUC={m['roc_auc']:.3f}"
                    )

        pd.DataFrame(fixed_rows).to_csv(TABLES_DIR / "golub_fixed_split_38_34.csv", index=False)
        with open(TABLES_DIR / "golub_fixed_split_38_34.json", "w", encoding="utf-8") as f:
            json.dump(fixed_rows, f, indent=2)
        print(f"    [+] Exported golub_fixed_split_38_34.{{csv,json}} ({len(fixed_rows)} configs)")

    # ------------------------------------------------------------------
    # 4. Preprocessing & Imbalance Ablation (Golub k=50, ANOVA)
    # ------------------------------------------------------------------
    if stage in ("all", "ablation"):
        print("\n[*] Stage 4: Running Golub preprocessing ablation (k=50, ANOVA, 5x5 nested CV)...")
        ablation_configs = [
            ("baseline_balanced_maxvar_scaled", dict(mapping_df=golub_mapping, target_genes=shared_genes, collapse_strategy="max_variance", use_scaling=True, class_weight="balanced", use_smote=False)),
            ("unweighted_class_weight", dict(mapping_df=golub_mapping, target_genes=shared_genes, collapse_strategy="max_variance", use_scaling=True, class_weight=None, use_smote=False)),
            ("fold_internal_smote", dict(mapping_df=golub_mapping, target_genes=shared_genes, collapse_strategy="max_variance", use_scaling=True, class_weight=None, use_smote=True)),
            ("collapse_mean", dict(mapping_df=golub_mapping, target_genes=shared_genes, collapse_strategy="mean", use_scaling=True, class_weight="balanced", use_smote=False)),
            ("raw_7129_probes", dict(mapping_df=None, target_genes=None, collapse_strategy="max_variance", use_scaling=True, class_weight="balanced", use_smote=False)),
            ("no_standard_scaling", dict(mapping_df=golub_mapping, target_genes=shared_genes, collapse_strategy="max_variance", use_scaling=False, class_weight="balanced", use_smote=False)),
        ]
        ablation_rows: List[Dict[str, Any]] = []
        for variant_name, kw in ablation_configs:
            for model_name in MODELS:
                tag = f"golub_ablation__{variant_name}__{model_name}__anova__k_50"
                res = run_nested_cv_experiment(
                    cohort="golub",
                    df_probes=df_full,
                    outer_splits=outer_splits,
                    model_name=model_name,
                    selector_name="anova",
                    k_spec=50,
                    is_linear=True,
                    n_trials=n_trials,
                    n_jobs=n_jobs,
                    experiment_tag=tag,
                    force=force,
                    **kw,
                )
                ablation_rows.append(_flatten_summary_row(res, extra={"ablation_variant": variant_name}))
                s = res["summary"]
                print(
                    f"    {variant_name:32s} | {model_name:6s} | "
                    f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                    f"AUC={s['roc_auc']['mean']:.3f}"
                )

        pd.DataFrame(ablation_rows).to_csv(TABLES_DIR / "golub_preprocessing_ablation.csv", index=False)
        with open(TABLES_DIR / "golub_preprocessing_ablation.json", "w", encoding="utf-8") as f:
            json.dump(ablation_rows, f, indent=2)
        print(f"    [+] Exported golub_preprocessing_ablation.{{csv,json}}")

    # ------------------------------------------------------------------
    # 5. Statistical Significance Tests (Nadeau-Bengio & Wilcoxon + Holm)
    # ------------------------------------------------------------------
    if stage in ("all", "stats"):
        print("\n[*] Stage 5: Running paired statistical significance tests (Nadeau-Bengio & Wilcoxon)...")
        n_tr_mean = float(np.mean([len(sp["train_idx"]) for sp in outer_splits]))
        n_te_mean = float(np.mean([len(sp["test_idx"]) for sp in outer_splits]))

        all_res = {**grid_results, **autok_results}
        stat_rows: List[Dict[str, Any]] = []

        def _add_comparison(comp_group: str, label_a: str, label_b: str, exp_a: Dict[str, Any], exp_b: Dict[str, Any]) -> None:
            for metric in ("balanced_accuracy", "roc_auc", "f1"):
                sa = [f["metrics"][metric] for f in exp_a["folds"]]
                sb = [f["metrics"][metric] for f in exp_b["folds"]]
                st = nadeau_bengio_ttest(sa, sb, n_train=n_tr_mean, n_test=n_te_mean)
                stat_rows.append(
                    {
                        "comparison_group": comp_group,
                        "metric": metric,
                        "label_a": label_a,
                        "label_b": label_b,
                        "exp_a": exp_a["exp_id"],
                        "exp_b": exp_b["exp_id"],
                        **st,
                    }
                )

        # A) Selector vs. Selector (RQ1: ANOVA vs Random, MI vs Random, ANOVA vs MI)
        for model_name in MODELS:
            for k_val in list(K_GRID_SUBSET) + ["auto"]:
                e_anova = all_res[f"golub__{model_name}__anova__k_{k_val}"]
                e_mi = all_res[f"golub__{model_name}__mi__k_{k_val}"]
                e_rand = all_res[f"golub__{model_name}__random__k_{k_val}"]
                _add_comparison(f"selector_vs_selector_{model_name}_k{k_val}", f"{model_name}_anova_k{k_val}", f"{model_name}_random_k{k_val}", e_anova, e_rand)
                _add_comparison(f"selector_vs_selector_{model_name}_k{k_val}", f"{model_name}_mi_k{k_val}", f"{model_name}_random_k{k_val}", e_mi, e_rand)
                _add_comparison(f"selector_vs_selector_{model_name}_k{k_val}", f"{model_name}_anova_k{k_val}", f"{model_name}_mi_k{k_val}", e_anova, e_mi)

        # B) Model vs. Model at k=50 and Auto-k (ANOVA & MI)
        model_pairs = [("logreg", "svm"), ("logreg", "rf"), ("svm", "rf")]
        for sel in ("anova", "mi"):
            for k_val in (50, "auto"):
                for m_a, m_b in model_pairs:
                    e_a = all_res[f"golub__{m_a}__{sel}__k_{k_val}"]
                    e_b = all_res[f"golub__{m_b}__{sel}__k_{k_val}"]
                    _add_comparison(f"model_vs_model_{sel}_k{k_val}", f"{m_a}_{sel}_k{k_val}", f"{m_b}_{sel}_k{k_val}", e_a, e_b)

        stat_df = pd.DataFrame(stat_rows)
        # Apply Holm-Bonferroni per metric across family groups
        stat_df["p_value_nb_holm"] = 1.0
        stat_df["p_value_wilcoxon_holm"] = 1.0
        for (metric, family_prefix), grp_idx in stat_df.groupby(
            [stat_df["metric"], stat_df["comparison_group"].str.split("_").str[0]]
        ).groups.items():
            idx_list = list(grp_idx)
            stat_df.loc[idx_list, "p_value_nb_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value_nb"].tolist())
            stat_df.loc[idx_list, "p_value_wilcoxon_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value_wilcoxon"].tolist())

        stat_df.to_csv(TABLES_DIR / "golub_statistical_tests.csv", index=False)
        with open(TABLES_DIR / "golub_statistical_tests.json", "w", encoding="utf-8") as f:
            json.dump(stat_df.to_dict(orient="records"), f, indent=2)
        print(f"    [+] Exported golub_statistical_tests.{{csv,json}} ({len(stat_df)} paired tests)")

    # ------------------------------------------------------------------
    # 6. Interpretability: SHAP, Permutation Importance, Biomarkers & Jaccard
    # ------------------------------------------------------------------
    if stage in ("all", "interpret"):
        print("\n[*] Stage 6: Computing SHAP, Permutation Importance, Jaccard stability & biomarker recovery...")
        all_res = {**grid_results, **autok_results}
        interp_records: List[Dict[str, Any]] = []
        interp_summary_rows: List[Dict[str, Any]] = []

        for k_val in (50, "auto"):
            for model_name in MODELS:
                for sel in SELECTORS:
                    exp_res = all_res[f"golub__{model_name}__{sel}__k_{k_val}"]
                    ires = compute_outer_fold_interpretability(
                        df_probes=df_full,
                        outer_splits=outer_splits,
                        exp_result=exp_res,
                        mapping_df=golub_mapping,
                        target_genes=shared_genes,
                        is_linear=True,
                    )
                    interp_records.append(ires)
                    bm = ires["biomarker_recovery"]
                    row = {
                        "exp_id": ires["exp_id"],
                        "model": model_name,
                        "selector": sel,
                        "k_spec": str(k_val),
                        "jaccard_mean": ires["jaccard_stability"]["mean_jaccard"],
                        "jaccard_std": ires["jaccard_stability"]["std_jaccard"],
                        "mean_biomarkers_per_fold": bm["mean_biomarkers_per_fold"],
                        "top_5_genes": ", ".join(g["gene"] for g in ires["top_genes"][:5]),
                    }
                    for marker, mstats in bm["per_biomarker"].items():
                        row[f"bm_{marker}_rate"] = mstats["recovery_rate"]
                    interp_summary_rows.append(row)
                    print(
                        f"    {model_name:6s} | {sel:6s} | k={str(k_val):4s} | "
                        f"Jaccard={row['jaccard_mean']:.3f} | "
                        f"Biomarkers/fold={row['mean_biomarkers_per_fold']:.2f}/7"
                    )

        pd.DataFrame(interp_summary_rows).to_csv(TABLES_DIR / "golub_interpretability_summary.csv", index=False)
        with open(TABLES_DIR / "golub_interpretability_summary.json", "w", encoding="utf-8") as f:
            json.dump(interp_records, f, indent=2)
        print("    [+] Exported golub_interpretability_summary.{csv,json}")

    print("\n[OK] Golub classical benchmark finished successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free Golub benchmark (F1 & F2).")
    parser.add_argument(
        "--stage",
        choices=["all", "grid", "autok", "fixed", "ablation", "stats", "interpret"],
        default="all",
        help="Execution stage (default: 'all').",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel joblib workers (default: -1).")
    parser.add_argument("--n-trials", type=int, default=30, help="Optuna trials per outer fold (default: 30).")
    parser.add_argument("--n-random-draws", type=int, default=30, help="Monte Carlo random draws per fold (default: 30).")
    parser.add_argument("--force", action="store_true", help="Ignore cached checkpoints and recompute.")
    args = parser.parse_args()

    run_golub_benchmark(
        stage=args.stage,
        n_jobs=args.n_jobs,
        n_trials=args.n_trials,
        n_random_draws=args.n_random_draws,
        force=args.force,
    )


if __name__ == "__main__":
    main()
