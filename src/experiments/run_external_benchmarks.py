"""
External Cohort Classical ML Benchmark Orchestrator (F3 & B4).

Runs symmetrical leak-free 5x5 repeated stratified nested CV benchmarks on:
  - GSE51082 (Agarwal et al., n=66 acute: 29 ALL, 37 AML, RMA log2)
  - MILE / GSE13159 (Haferlach et al., n=1,292 acute: 750 ALL, 542 AML, DQN3)

Across all 3 classifier families (logreg, svm, rf), fixed-k grid (anova, mi, random M=30),
all_features (p=5,428), supervised Auto-k headline, paired Nadeau-Bengio & Wilcoxon tests
with Holm-Bonferroni control, and SHAP/Permutation/Jaccard interpretability analysis.

Usage:
    python -m src.experiments.run_external_benchmarks --cohort all --stage all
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
from src.experiments.run_golub_benchmark import MODELS, SELECTORS, _flatten_summary_row
from src.models.interpretability import compute_outer_fold_interpretability
from src.models.metrics import apply_holm_bonferroni, nadeau_bengio_ttest
from src.models.nested_cv import run_nested_cv_experiment
from src.models.splits import save_or_load_outer_splits

SUPERVISED_SELECTORS = ("anova", "mi")


def run_cohort_benchmark(
    cohort: str,
    stage: str = "all",
    n_jobs: int = -1,
    n_trials: int = 30,
    n_random_draws: int = 30,
    force: bool = False,
) -> None:
    cohort = cohort.lower().strip()
    if cohort not in ("gse51082", "mile"):
        raise ValueError(f"Unsupported external cohort '{cohort}'. Expected 'gse51082' or 'mile'.")

    print("\n" + "=" * 70)
    print(f"  LEUKEMIA SUBTYPE BENCHMARK - {cohort.upper()} CLASSICAL BENCHMARK")
    print("=" * 70)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df_full = load_dataset(cohort, level="probes", split="full")
    mapping_df = load_annotation_mapping(cohort)
    shared_genes = load_shared_gene_vocabulary()

    # Both GSE51082 (RMA log2) and MILE (DQN3) are non-linear intensity inputs
    is_linear = False
    is_mile = cohort == "mile"

    outer_splits = save_or_load_outer_splits(
        cohort=cohort,
        y=df_full["label"].to_numpy(dtype=int),
        sample_ids=df_full.index.astype(str).tolist(),
    )

    grid_results: Dict[str, Dict[str, Any]] = {}
    autok_results: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Fixed-k Nested CV Grid (RQ1 & RQ2 across all 3 selectors)
    # ------------------------------------------------------------------
    if stage in ("all", "grid", "stats", "interpret"):
        print(f"\n[*] Stage 1: Running / loading fixed-k 5x5 nested CV grid on {cohort.upper()} (n={len(df_full)})...")
        for model_name in MODELS:
            for selector_name in SELECTORS:
                c_mode = "streamlined" if selector_name == "random" else "full"
                rf_outer = 200 if (selector_name == "random" and model_name == "rf") else None
                for k_val in K_GRID_SUBSET:
                    res = run_nested_cv_experiment(
                        cohort=cohort,
                        df_probes=df_full,
                        outer_splits=outer_splits,
                        model_name=model_name,
                        selector_name=selector_name,
                        k_spec=k_val,
                        mapping_df=mapping_df,
                        target_genes=shared_genes,
                        is_linear=is_linear,
                        n_trials=n_trials,
                        n_random_draws=n_random_draws,
                        n_jobs=n_jobs,
                        force=force,
                        compact_mode=c_mode,
                        rf_outer_n_estimators=rf_outer,
                        fast_solver=is_mile,
                    )
                    grid_results[res["exp_id"]] = res
                    s = res["summary"]
                    print(
                        f"    {cohort:8s} | {model_name:6s} | {selector_name:6s} | k={k_val:4d} | "
                        f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                        f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
                    )

            res_all = run_nested_cv_experiment(
                cohort=cohort,
                df_probes=df_full,
                outer_splits=outer_splits,
                model_name=model_name,
                selector_name="all_features",
                k_spec=len(shared_genes),
                mapping_df=mapping_df,
                target_genes=shared_genes,
                is_linear=is_linear,
                n_trials=n_trials,
                n_jobs=n_jobs,
                force=force,
                fast_solver=is_mile,
            )
            grid_results[res_all["exp_id"]] = res_all
            s = res_all["summary"]
            print(
                f"    {cohort:8s} | {model_name:6s} | all    | k={len(shared_genes):4d} | "
                f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
            )

    # ------------------------------------------------------------------
    # 2. Supervised Auto-k Headline Benchmark
    # ------------------------------------------------------------------
    if stage in ("all", "autok", "stats", "interpret"):
        print(f"\n[*] Stage 2: Running / loading supervised Auto-k headline benchmark on {cohort.upper()}...")
        for model_name in MODELS:
            for selector_name in SUPERVISED_SELECTORS:
                res = run_nested_cv_experiment(
                    cohort=cohort,
                    df_probes=df_full,
                    outer_splits=outer_splits,
                    model_name=model_name,
                    selector_name=selector_name,
                    k_spec="auto",
                    mapping_df=mapping_df,
                    target_genes=shared_genes,
                    is_linear=is_linear,
                    n_trials=n_trials,
                    n_jobs=n_jobs,
                    force=force,
                    fast_solver=is_mile,
                )
                autok_results[res["exp_id"]] = res
                s = res["summary"]
                print(
                    f"    {cohort:8s} | {model_name:6s} | {selector_name:6s} | Auto-k | "
                    f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                    f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
                )

    if grid_results or autok_results:
        summary_rows = [_flatten_summary_row(r) for r in list(grid_results.values()) + list(autok_results.values())]
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(TABLES_DIR / f"{cohort}_nested_cv_summary.csv", index=False)
        with open(TABLES_DIR / f"{cohort}_nested_cv_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2)
        print(f"    [+] Exported {cohort}_nested_cv_summary.{{csv,json}} ({len(summary_rows)} configs)")

    # ------------------------------------------------------------------
    # 3. Statistical Significance Tests (Nadeau-Bengio & Wilcoxon + Holm)
    # ------------------------------------------------------------------
    if stage in ("all", "stats"):
        print(f"\n[*] Stage 3: Running paired statistical tests on {cohort.upper()}...")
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

        # A) Selector vs. Selector across fixed-k grid + ANOVA vs MI at Auto-k
        for model_name in MODELS:
            for k_val in K_GRID_SUBSET:
                e_anova = all_res[f"{cohort}__{model_name}__anova__k_{k_val}"]
                e_mi = all_res[f"{cohort}__{model_name}__mi__k_{k_val}"]
                e_rand = all_res[f"{cohort}__{model_name}__random__k_{k_val}"]
                _add_comparison(f"selector_vs_selector_{model_name}_k{k_val}", f"{model_name}_anova_k{k_val}", f"{model_name}_random_k{k_val}", e_anova, e_rand)
                _add_comparison(f"selector_vs_selector_{model_name}_k{k_val}", f"{model_name}_mi_k{k_val}", f"{model_name}_random_k{k_val}", e_mi, e_rand)
                _add_comparison(f"selector_vs_selector_{model_name}_k{k_val}", f"{model_name}_anova_k{k_val}", f"{model_name}_mi_k{k_val}", e_anova, e_mi)

            e_anova_auto = all_res[f"{cohort}__{model_name}__anova__k_auto"]
            e_mi_auto = all_res[f"{cohort}__{model_name}__mi__k_auto"]
            _add_comparison(f"selector_vs_selector_{model_name}_kauto", f"{model_name}_anova_kauto", f"{model_name}_mi_kauto", e_anova_auto, e_mi_auto)

        # B) Model vs. Model at k=50 and Auto-k (ANOVA & MI)
        model_pairs = [("logreg", "svm"), ("logreg", "rf"), ("svm", "rf")]
        for sel in SUPERVISED_SELECTORS:
            for k_val in (50, "auto"):
                for m_a, m_b in model_pairs:
                    e_a = all_res[f"{cohort}__{m_a}__{sel}__k_{k_val}"]
                    e_b = all_res[f"{cohort}__{m_b}__{sel}__k_{k_val}"]
                    _add_comparison(f"model_vs_model_{sel}_k{k_val}", f"{m_a}_{sel}_k{k_val}", f"{m_b}_{sel}_k{k_val}", e_a, e_b)

        stat_df = pd.DataFrame(stat_rows)
        stat_df["p_value_nb_holm"] = 1.0
        stat_df["p_value_wilcoxon_holm"] = 1.0
        for (_, _), grp_idx in stat_df.groupby(
            [stat_df["metric"], stat_df["comparison_group"].str.split("_").str[0]]
        ).groups.items():
            idx_list = list(grp_idx)
            stat_df.loc[idx_list, "p_value_nb_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value_nb"].tolist())
            stat_df.loc[idx_list, "p_value_wilcoxon_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value_wilcoxon"].tolist())

        stat_df.to_csv(TABLES_DIR / f"{cohort}_statistical_tests.csv", index=False)
        with open(TABLES_DIR / f"{cohort}_statistical_tests.json", "w", encoding="utf-8") as f:
            json.dump(stat_df.to_dict(orient="records"), f, indent=2)
        print(f"    [+] Exported {cohort}_statistical_tests.{{csv,json}} ({len(stat_df)} paired tests)")

    # ------------------------------------------------------------------
    # 4. Interpretability: SHAP, Permutation, Jaccard & Biomarkers
    # ------------------------------------------------------------------
    if stage in ("all", "interpret"):
        print(f"\n[*] Stage 4: Computing SHAP, Permutation Importance, Jaccard & biomarkers on {cohort.upper()}...")
        all_res = {**grid_results, **autok_results}
        interp_records: List[Dict[str, Any]] = []
        interp_summary_rows: List[Dict[str, Any]] = []

        configs_to_eval = [(50, sel) for sel in SELECTORS] + [("auto", sel) for sel in SUPERVISED_SELECTORS]
        for k_val, sel in configs_to_eval:
            for model_name in MODELS:
                exp_res = all_res[f"{cohort}__{model_name}__{sel}__k_{k_val}"]
                ires = compute_outer_fold_interpretability(
                    df_probes=df_full,
                    outer_splits=outer_splits,
                    exp_result=exp_res,
                    mapping_df=mapping_df,
                    target_genes=shared_genes,
                    is_linear=is_linear,
                    max_shap_samples=60,
                )
                interp_records.append(ires)
                bm = ires["biomarker_recovery"]
                row = {
                    "exp_id": ires["exp_id"],
                    "cohort": cohort,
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
                    f"    {cohort:8s} | {model_name:6s} | {sel:6s} | k={str(k_val):4s} | "
                    f"Jaccard={row['jaccard_mean']:.3f} | "
                    f"Biomarkers/fold={row['mean_biomarkers_per_fold']:.2f}/7"
                )

        pd.DataFrame(interp_summary_rows).to_csv(TABLES_DIR / f"{cohort}_interpretability_summary.csv", index=False)
        with open(TABLES_DIR / f"{cohort}_interpretability_summary.json", "w", encoding="utf-8") as f:
            json.dump(interp_records, f, indent=2)
        print(f"    [+] Exported {cohort}_interpretability_summary.{{csv,json}}")

    print(f"\n[OK] {cohort.upper()} classical benchmark finished successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free GSE51082 & MILE classical benchmarks (F3 & B4).")
    parser.add_argument(
        "--cohort",
        choices=["gse51082", "mile", "all"],
        default="all",
        help="Target external cohort (default: 'all').",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "grid", "autok", "stats", "interpret"],
        default="all",
        help="Execution stage (default: 'all').",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel joblib workers (default: -1).")
    parser.add_argument("--n-trials", type=int, default=30, help="Optuna trials per outer fold (default: 30).")
    parser.add_argument("--n-random-draws", type=int, default=30, help="Monte Carlo random draws per fold (default: 30).")
    parser.add_argument("--force", action="store_true", help="Ignore cached checkpoints and recompute.")
    args = parser.parse_args()

    cohorts = ["gse51082", "mile"] if args.cohort == "all" else [args.cohort]
    for coh in cohorts:
        run_cohort_benchmark(
            cohort=coh,
            stage=args.stage,
            n_jobs=args.n_jobs,
            n_trials=args.n_trials,
            n_random_draws=args.n_random_draws,
            force=args.force,
        )


if __name__ == "__main__":
    main()
