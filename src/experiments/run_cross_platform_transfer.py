"""
Zero-Shot Cross-Platform Transfer & Cross-Cohort Biomarker Stability Orchestrator (F3 & RQ3).

Executes all 6 directed cohort transfer pairs (Golub <-> GSE51082 <-> MILE) on the
5,428 shared HUGO genes across:
  - 3 leak-free transfer scalers: source_zscore, per_sample_zscore, per_sample_rank
  - 3 classical models: logreg, svm, rf
  - Supervised selectors (anova, mi) across k in {15, 50, 500, 5428, Auto-k}
  - Out-of-domain random baseline (k=50, M=30 inner-tuned draws)

Evaluates unseen targets with 1,000-resample stratified bootstrap 95% CIs,
paired Holm-corrected scaler significance tests, and 3-cohort biomarker stability.

Usage:
    python -m src.experiments.run_cross_platform_transfer --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from src.config import EXPERIMENTS_DIR, TABLES_DIR
from src.data.annotations import load_annotation_mapping, load_shared_gene_vocabulary
from src.data.io import load_dataset
from src.experiments.run_golub_benchmark import MODELS
from src.models.interpretability import compute_cross_cohort_biomarker_stability
from src.models.metrics import apply_holm_bonferroni
from src.models.nested_cv import _precompute_inner_folds
from src.models.transfer import (
    COHORT_SPECS,
    DIRECTED_PAIRS,
    TRANSFER_BOOTSTRAP_METRICS,
    TRANSFER_K_GRID,
    TRANSFER_SCALERS,
    apply_sample_scaler,
    evaluate_zero_shot_target,
    fit_source_transfer_model,
    paired_scaler_bootstrap_test,
    prepare_cohort_genes,
)

SUPERVISED_SELECTORS = ("anova", "mi")


def _flatten_transfer_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Flattens zero-shot transfer record with point estimates and 95% bootstrap CIs."""
    m = rec["metrics"]
    row: Dict[str, Any] = {
        "exp_id": rec["exp_id"],
        "source_cohort": rec["source_cohort"],
        "target_cohort": rec["target_cohort"],
        "scaler_mode": rec["scaler_mode"],
        "model": rec["model"],
        "selector": rec["selector"],
        "k_spec": rec["k_spec"],
        "selected_k": rec["selected_k"],
        "n_source_fit_sec": round(float(rec["n_source_fit_sec"]), 3),
        "predict_time_sec": round(float(rec["predict_time_sec"]), 4),
        "draw_bal_acc_std": float(rec.get("draw_bal_acc_std", 0.0)),
        "draw_roc_auc_std": float(rec.get("draw_roc_auc_std", 0.0)),
    }
    for metric_name in TRANSFER_BOOTSTRAP_METRICS:
        md = m[metric_name]
        row[metric_name] = float(md["point"])
        row[f"{metric_name}_ci95_low"] = float(md["ci95_low"])
        row[f"{metric_name}_ci95_high"] = float(md["ci95_high"])
    row.update({k: m[k] for k in ("tn", "fp", "fn", "tp")})
    return row


def _try_load_checkpoint(
    src: str,
    target: str,
    scaler_mode: str,
    model_name: str,
    selector_name: str,
    k_spec: Any,
    ckpt_dir: Path,
) -> Dict[str, Any] | None:
    exp_id = f"xfer__{src}_to_{target}__{scaler_mode}__{model_name}__{selector_name}__k_{k_spec}"
    p = ckpt_dir / f"{exp_id}.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _run_transfer_source_job(
    src: str,
    target_list: List[str],
    scaler_mode: str,
    model_name: str,
    sel: str,
    k_spec: Any,
    cohort_genes: Dict[str, pd.DataFrame],
    cohort_labels: Dict[str, np.ndarray],
    seed: int,
    n_trials: int,
    n_random_draws: int,
    n_bootstrap: int,
    inner_cache_dir: Path,
    ckpt_dir: Path,
    force: bool,
) -> List[Dict[str, Any]]:
    """Worker evaluating one (source, scaler, model, selector, k) bundle across target cohorts."""
    with threadpool_limits(limits=1):
        bundle = fit_source_transfer_model(
            source_cohort=src,
            X_source_genes=cohort_genes[src],
            y_source=cohort_labels[src],
            scaler_mode=scaler_mode,
            model_name=model_name,
            selector_name=sel,
            k_spec=k_spec,
            seed=seed,
            n_trials=n_trials,
            n_random_draws=n_random_draws,
            cache_dir=inner_cache_dir,
            force_cache=force,
            fast_solver=(src == "mile"),
        )
        out: List[Dict[str, Any]] = []
        for tar in target_list:
            rec = evaluate_zero_shot_target(
                fitted_bundle=bundle,
                target_cohort=tar,
                X_target_genes=cohort_genes[tar],
                y_target=cohort_labels[tar],
                n_bootstrap=n_bootstrap,
                seed=seed,
                checkpoint_dir=ckpt_dir,
            )
            ba = rec["metrics"]["balanced_accuracy"]["point"]
            auc = rec["metrics"]["roc_auc"]["point"]
            print(
                f"    {src:8s} -> {tar:8s} | {scaler_mode:17s} | {model_name:6s} | "
                f"{sel:6s} | k={str(k_spec):4s} | BalAcc={ba:.3f} | AUC={auc:.3f}",
                flush=True,
            )
            out.append(rec)
        return out


def run_cross_platform_transfer(
    stage: str = "all",
    n_trials: int = 30,
    n_random_draws: int = 30,
    n_bootstrap: int = 1000,
    seed: int = 42,
    n_jobs: int = 8,
    force: bool = False,
) -> None:
    print("\n" + "=" * 70)
    print("  LEUKEMIA SUBTYPE BENCHMARK - CROSS-PLATFORM TRANSFER (F3 & RQ3)")
    print("=" * 70)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = EXPERIMENTS_DIR / "transfer"
    inner_cache_dir = ckpt_dir / "_inner_cache"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    transfer_records: Dict[str, Dict[str, Any]] = {}

    if stage in ("all", "transfer", "stats"):
        shared_genes = load_shared_gene_vocabulary()
        cohort_genes: Dict[str, pd.DataFrame] = {}
        cohort_labels: Dict[str, np.ndarray] = {}

        print("\n[*] Preparing 3-cohort shared gene matrices (patient-local mean collapse, zero leakage)...")
        for coh, spec in COHORT_SPECS.items():
            df_raw = load_dataset(coh, level="probes", split="full")
            mapping_df = load_annotation_mapping(coh)
            Xg, yg = prepare_cohort_genes(
                df_probes=df_raw,
                mapping_df=mapping_df,
                target_genes=shared_genes,
                is_linear=spec["is_linear"],
            )
            cohort_genes[coh] = Xg
            cohort_labels[coh] = yg
            print(f"    Loaded {coh:8s}: X={Xg.shape}, AML={int(yg.sum())}/{len(yg)}")

        targets_by_source: Dict[str, List[str]] = {}
        for src, tar in DIRECTED_PAIRS:
            targets_by_source.setdefault(src, []).append(tar)

        spec_configs: List[Tuple[str, Any]] = [
            (sel, k_val) for sel in SUPERVISED_SELECTORS for k_val in TRANSFER_K_GRID
        ] + [("random", 50)]

        print("\n[*] Stage 1: Evaluating all 6 directed pairs x 3 scalers x 3 models...")
        pending_tasks: List[Tuple[str, List[str], str, str, str, Any]] = []
        for src, target_list in targets_by_source.items():
            for scaler_mode in TRANSFER_SCALERS:
                for model_name in MODELS:
                    for sel, k_spec in spec_configs:
                        cached_by_target: Dict[str, Dict[str, Any]] = {}
                        if not force:
                            for tar in target_list:
                                rec = _try_load_checkpoint(src, tar, scaler_mode, model_name, sel, k_spec, ckpt_dir)
                                if rec is not None:
                                    cached_by_target[tar] = rec

                        if len(cached_by_target) == len(target_list):
                            for rec in cached_by_target.values():
                                transfer_records[rec["exp_id"]] = rec
                        else:
                            pending_tasks.append((src, target_list, scaler_mode, model_name, sel, k_spec))

        print(f"    Cached tasks skipped: {len(targets_by_source) * len(TRANSFER_SCALERS) * len(MODELS) * len(spec_configs) - len(pending_tasks)} | Pending source fits: {len(pending_tasks)}")

        if pending_tasks:
            # Pre-warm inner-fold preprocessed arrays & rankings once per unique (src, scaler, selector)
            warm_keys = sorted({(src, sc, sel) for src, _, sc, _, sel, _ in pending_tasks})
            for src, sc, sel in warm_keys:
                X_scaled_src = apply_sample_scaler(cohort_genes[src], scaler_mode=sc)
                _precompute_inner_folds(
                    X_outer_train=X_scaled_src,
                    y_outer_train=cohort_labels[src],
                    inner_cv_seed=seed,
                    selector_name=sel,
                    mapping_df=None,
                    target_genes=None,
                    is_linear=False,
                    collapse_strategy="none",
                    use_scaling=True,
                    n_inner_splits=5,
                    compute_rankings=(sel != "random"),
                    cache_dir=inner_cache_dir,
                    cache_prefix=f"xfer_{src}_{sc}",
                    fold_id=0,
                    force_cache=force,
                )

            if int(n_jobs) == 1 or len(pending_tasks) <= 1:
                job_outputs = [
                    _run_transfer_source_job(
                        src=src,
                        target_list=tlist,
                        scaler_mode=sc,
                        model_name=mname,
                        sel=sel,
                        k_spec=ks,
                        cohort_genes=cohort_genes,
                        cohort_labels=cohort_labels,
                        seed=seed,
                        n_trials=n_trials,
                        n_random_draws=n_random_draws,
                        n_bootstrap=n_bootstrap,
                        inner_cache_dir=inner_cache_dir,
                        ckpt_dir=ckpt_dir,
                        force=force,
                    )
                    for (src, tlist, sc, mname, sel, ks) in pending_tasks
                ]
            else:
                job_outputs = Parallel(n_jobs=int(n_jobs))(
                    delayed(_run_transfer_source_job)(
                        src=src,
                        target_list=tlist,
                        scaler_mode=sc,
                        model_name=mname,
                        sel=sel,
                        k_spec=ks,
                        cohort_genes=cohort_genes,
                        cohort_labels=cohort_labels,
                        seed=seed,
                        n_trials=n_trials,
                        n_random_draws=n_random_draws,
                        n_bootstrap=n_bootstrap,
                        inner_cache_dir=inner_cache_dir,
                        ckpt_dir=ckpt_dir,
                        force=force,
                    )
                    for (src, tlist, sc, mname, sel, ks) in pending_tasks
                )

            for rec_list in job_outputs:
                for rec in rec_list:
                    transfer_records[rec["exp_id"]] = rec

        rows = [_flatten_transfer_row(r) for r in transfer_records.values()]
        rows.sort(key=lambda r: (r["source_cohort"], r["target_cohort"], r["scaler_mode"], r["model"], r["selector"], r["k_spec"]))
        pd.DataFrame(rows).to_csv(TABLES_DIR / "cross_platform_transfer_summary.csv", index=False)
        with open(TABLES_DIR / "cross_platform_transfer_summary.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"    [+] Exported cross_platform_transfer_summary.{{csv,json}} ({len(rows)} configs)")

    # ------------------------------------------------------------------
    # Stage 2: Paired Bootstrap Scaler Significance Tests (k=50 & Auto-k)
    # ------------------------------------------------------------------
    if stage in ("all", "stats"):
        print("\n[*] Stage 2: Running paired bootstrap scaler significance tests...")
        scaler_pairs = [
            ("per_sample_rank", "source_zscore"),
            ("per_sample_zscore", "source_zscore"),
            ("per_sample_rank", "per_sample_zscore"),
        ]
        stat_rows: List[Dict[str, Any]] = []
        for src, tar in DIRECTED_PAIRS:
            for model_name in MODELS:
                for sel in SUPERVISED_SELECTORS:
                    for k_val in (50, "auto"):
                        recs = {}
                        for sc in TRANSFER_SCALERS:
                            exp_id = f"xfer__{src}_to_{tar}__{sc}__{model_name}__{sel}__k_{k_val}"
                            recs[sc] = transfer_records[exp_id]

                        y_true = np.asarray(recs["source_zscore"]["y_true"], dtype=int)
                        for sc_a, sc_b in scaler_pairs:
                            res_dict = paired_scaler_bootstrap_test(
                                y_true=y_true,
                                pred_a=recs[sc_a]["y_pred"],
                                prob_a=recs[sc_a]["y_prob"],
                                pred_b=recs[sc_b]["y_pred"],
                                prob_b=recs[sc_b]["y_prob"],
                                n_resamples=n_bootstrap,
                                seed=seed,
                            )
                            for metric_name, stats_vals in res_dict.items():
                                stat_rows.append(
                                    {
                                        "source_cohort": src,
                                        "target_cohort": tar,
                                        "model": model_name,
                                        "selector": sel,
                                        "k_spec": str(k_val),
                                        "scaler_a": sc_a,
                                        "scaler_b": sc_b,
                                        "metric": metric_name,
                                        **stats_vals,
                                    }
                                )

        stat_df = pd.DataFrame(stat_rows)
        stat_df["p_value_holm"] = 1.0
        for (_, _), grp_idx in stat_df.groupby(["metric", "k_spec"]).groups.items():
            idx_list = list(grp_idx)
            stat_df.loc[idx_list, "p_value_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value"].tolist())

        stat_df.to_csv(TABLES_DIR / "cross_platform_scaler_tests.csv", index=False)
        with open(TABLES_DIR / "cross_platform_scaler_tests.json", "w", encoding="utf-8") as f:
            json.dump(stat_df.to_dict(orient="records"), f, indent=2)
        print(f"    [+] Exported cross_platform_scaler_tests.{{csv,json}} ({len(stat_df)} paired tests)")

    # ------------------------------------------------------------------
    # Stage 3: Cross-Cohort Biomarker Stability (Golub x GSE51082 x MILE)
    # ------------------------------------------------------------------
    if stage in ("all", "stability"):
        print("\n[*] Stage 3: Computing 3-cohort biomarker selection stability...")
        interp_by_cohort: Dict[str, Dict[Tuple[str, str, str], Dict[str, Any]]] = {}
        for coh in ("golub", "gse51082", "mile"):
            ipath = TABLES_DIR / f"{coh}_interpretability_summary.json"
            if not ipath.exists():
                raise FileNotFoundError(
                    f"Missing interpretability summary '{ipath}'. Run Golub & external benchmarks first."
                )
            with open(ipath, "r", encoding="utf-8") as f:
                recs = json.load(f)
            interp_by_cohort[coh] = {
                (r["model"], r["selector"], str(r["k_spec"])): r for r in recs
            }

        stability_rows: List[Dict[str, Any]] = []
        stability_full: List[Dict[str, Any]] = []
        for k_val in ("50", "auto"):
            for model_name in MODELS:
                for sel in SUPERVISED_SELECTORS:
                    key = (model_name, sel, k_val)
                    cmap = {coh: interp_by_cohort[coh][key] for coh in ("golub", "gse51082", "mile")}
                    stab = compute_cross_cohort_biomarker_stability(cmap, top_n=50)
                    stab_entry = {"model": model_name, "selector": sel, "k_spec": k_val, **stab}
                    stability_full.append(stab_entry)

                    for pair_name, pvals in stab["pairwise"].items():
                        stability_rows.append(
                            {
                                "model": model_name,
                                "selector": sel,
                                "k_spec": k_val,
                                "cohort_pair": pair_name,
                                "cohort_a": pvals["cohort_a"],
                                "cohort_b": pvals["cohort_b"],
                                "top_n": pvals["top_n"],
                                "overlap_count": pvals["overlap_count"],
                                "jaccard_index": pvals["jaccard_index"],
                                "spearman_freq_rho": pvals["spearman_freq_rho"],
                                "spearman_freq_p": pvals["spearman_freq_p"],
                                "canonical_overlap_count": pvals["canonical_overlap_count"],
                                "canonical_overlap_genes": ", ".join(pvals["canonical_overlap_genes"]),
                                "consensus_3way_count": stab["consensus_count"],
                                "consensus_3way_canonical": ", ".join(stab["consensus_canonical_biomarkers"]),
                            }
                        )

        pd.DataFrame(stability_rows).to_csv(TABLES_DIR / "cross_cohort_biomarker_stability.csv", index=False)
        with open(TABLES_DIR / "cross_cohort_biomarker_stability.json", "w", encoding="utf-8") as f:
            json.dump(stability_full, f, indent=2)
        print(f"    [+] Exported cross_cohort_biomarker_stability.{{csv,json}} ({len(stability_rows)} pair rows)")

    print("\n[OK] Cross-platform transfer & stability analysis finished successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-direction zero-shot cross-platform transfer (F3 & RQ3).")
    parser.add_argument(
        "--stage",
        choices=["all", "transfer", "stats", "stability"],
        default="all",
        help="Execution stage (default: 'all').",
    )
    parser.add_argument("--n-trials", type=int, default=30, help="Source inner-CV Optuna trials (default: 30).")
    parser.add_argument("--n-random-draws", type=int, default=30, help="Random baseline draws at k=50 (default: 30).")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Stratified bootstrap resamples (default: 1000).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument("--n-jobs", type=int, default=8, help="Parallel worker count for source fits (default: 8).")
    parser.add_argument("--force", action="store_true", help="Ignore cached checkpoints and recompute.")
    args = parser.parse_args()

    run_cross_platform_transfer(
        stage=args.stage,
        n_trials=args.n_trials,
        n_random_draws=args.n_random_draws,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        n_jobs=args.n_jobs,
        force=args.force,
    )


if __name__ == "__main__":
    main()
