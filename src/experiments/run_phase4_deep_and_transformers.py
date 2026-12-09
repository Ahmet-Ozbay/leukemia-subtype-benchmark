"""
Phase 4 Deep Learning (B1) & Transformer / Tabular Foundation Model (B2) Orchestrator.

Evaluates cleanly on the exact same persisted 5x5 outer CV splits & zero-leakage protocol:
  1. Regularized MLP (B1) across Golub (n=72), GSE51082 (n=66), and MILE (n=1,292)
  2. MILE -> Golub Neural Transfer Ablation (scratch vs. zero-shot vs. fine-tuned)
  3. FT-Transformer (B2) with native Ampere bfloat16 autocast across all 3 cohorts
  4. TabPFN v2 & TabPFN-3.5 (B2) across all 3 cohorts (k in {3..500} + Auto-k)
  5. Historical Golub 38/34 Fixed Split across all 4 Phase 4 architectures
  6. 6-Direction Zero-Shot Cross-Platform Transfer across 3 leak-free scalers
  7. Out-of-sample Permutation Interpretability + Jaccard & Canonical Biomarkers (MLP, FT)
  8. Paired Nadeau-Bengio & Wilcoxon statistical tests vs. Phase 2-3 classical baselines

Usage:
    python -m src.experiments.run_phase4_deep_and_transformers --stage all
"""

from __future__ import annotations

import torch  # noqa: F401  # Load PyTorch runtime before NumPy/MKL on Windows
import argparse
import contextlib
import ctypes
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import EXPERIMENTS_DIR, K_GRID_SUBSET, TABLES_DIR
from src.data.annotations import load_annotation_mapping, load_shared_gene_vocabulary
from src.data.io import load_dataset
from src.experiments.run_cross_platform_transfer import _flatten_transfer_row
from src.experiments.run_golub_benchmark import _flatten_summary_row
from src.models.deep_cv import (
    DEEP_MODELS,
    _mean_curve_across_folds,
    compute_deep_permutation_interpretability,
    run_deep_cross_platform_transfer,
    run_deep_fixed_split,
    run_deep_nested_cv,
    run_mlp_transfer_ablation,
)
from src.models.metrics import PRIMARY_METRICS, apply_holm_bonferroni, nadeau_bengio_ttest
from src.models.splits import save_or_load_outer_splits
from src.models.transfer import COHORT_SPECS, prepare_cohort_genes

COHORTS = ("golub", "gse51082", "mile")
SUPERVISED_SELECTORS = ("anova", "mi")
CLASSICAL_MODELS = ("logreg", "svm", "rf")

# (scaler_mode, selector, k_spec) matrix for MILE -> Golub Neural Transfer Ablation
MLP_TRANSFER_SPECS: Tuple[Tuple[str, str, Any], ...] = (
    ("per_sample_rank", "anova", 50),
    ("per_sample_rank", "mi", 50),
    ("per_sample_rank", "anova", 500),
    ("per_sample_rank", "anova", 5428),
    ("per_sample_rank", "anova", "auto"),
    ("per_sample_rank", "mi", "auto"),
    ("per_sample_zscore", "anova", 50),
    ("per_sample_zscore", "anova", 5428),
    ("per_sample_zscore", "anova", "auto"),
)


@contextlib.contextmanager
def windows_keep_awake() -> Iterator[None]:
    """Prevents Windows auto-sleep during long GPU runs; restores normal state on exit."""
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    activated = False
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
            activated = True
        except Exception:
            activated = False
    try:
        yield
    finally:
        if activated:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)
            except Exception:
                pass


def _export_cohort_summary_and_curves(cohort: str, results: List[Dict[str, Any]]) -> None:
    if not results:
        return
    rows = [_flatten_summary_row(r) for r in results]
    df = pd.DataFrame(rows).sort_values(["model", "selector", "k_spec"])
    df.to_csv(TABLES_DIR / f"phase4_{cohort}_summary.csv", index=False)
    with open(TABLES_DIR / f"phase4_{cohort}_summary.json", "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)
    print(f"    [+] Exported phase4_{cohort}_summary.{{csv,json}} ({len(df)} configs)")


def _collect_loss_curves() -> None:
    deep_dir = EXPERIMENTS_DIR / "deep"
    if not deep_dir.exists():
        return
    curves: Dict[str, Any] = {}
    for p in sorted(deep_dir.glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        m = rec.get("config", {}).get("model")
        if m not in ("mlp", "ft_transformer"):
            continue
        fold_curves = [fd.get("loss_history", []) for fd in rec.get("folds", []) if fd.get("loss_history")]
        mean_c = _mean_curve_across_folds(fold_curves)
        if mean_c:
            curves[rec["exp_id"]] = {"config": rec["config"], "mean_curve": mean_c}
    with open(TABLES_DIR / "phase4_loss_curves.json", "w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)
    print(f"    [+] Exported phase4_loss_curves.json ({len(curves)} neural/transformer curves)")


def _run_within_cohort_model(
    model_name: str,
    cohorts_data: Dict[str, Dict[str, Any]],
    shared_genes: List[str],
    device: str,
    force: bool,
) -> Dict[str, List[Dict[str, Any]]]:
    k_specs_by_model = {
        "mlp": list(K_GRID_SUBSET) + [len(shared_genes), "auto"],
        "ft_transformer": list(K_GRID_SUBSET) + ["auto"],
        "tabpfn_v2": list(K_GRID_SUBSET) + ["auto"],
        "tabpfn_v35": list(K_GRID_SUBSET) + ["auto"],
    }
    by_cohort: Dict[str, List[Dict[str, Any]]] = {c: [] for c in COHORTS}

    for coh in COHORTS:
        cd = cohorts_data[coh]
        for sel in SUPERVISED_SELECTORS:
            for k_val in k_specs_by_model[model_name]:
                sel_eff = "all_features" if (k_val == len(shared_genes) and sel == "anova") else sel
                if k_val == len(shared_genes) and sel == "mi":
                    continue
                res = run_deep_nested_cv(
                    cohort=coh,
                    df_probes=cd["df_full"],
                    outer_splits=cd["splits"],
                    model_name=model_name,
                    selector_name=sel_eff,
                    k_spec=k_val,
                    mapping_df=cd["mapping"],
                    target_genes=shared_genes,
                    is_linear=cd["is_linear"],
                    device=device,
                    force=force,
                )
                by_cohort[coh].append(res)
                s = res["summary"]
                print(
                    f"    {coh:8s} | {model_name:14s} | {sel_eff:12s} | k={str(k_val):4s} | "
                    f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                    f"AUC={s['roc_auc']['mean']:.3f}±{s['roc_auc']['std']:.3f}"
                )
    return by_cohort


def _load_existing_deep_results(cohort: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    deep_dir = EXPERIMENTS_DIR / "deep"
    if not deep_dir.exists():
        return out
    for p in sorted(deep_dir.glob(f"{cohort}__*.json")):
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        out[rec["exp_id"]] = rec
    return out


def run_phase4_benchmark(
    stage: str = "all",
    device: str = "auto",
    n_bootstrap: int = 1000,
    seed: int = 42,
    force: bool = False,
) -> None:
    print("\n" + "=" * 72)
    print("  LEUKEMIA SUBTYPE BENCHMARK - PHASE 4: DEEP LEARNING & TRANSFORMERS (B1/B2)")
    print("=" * 72)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    shared_genes = load_shared_gene_vocabulary()

    cohorts_data: Dict[str, Dict[str, Any]] = {}
    for coh in COHORTS:
        df_full = load_dataset(coh, level="probes", split="full")
        splits = save_or_load_outer_splits(
            cohort=coh,
            y=df_full["label"].to_numpy(dtype=int),
            sample_ids=df_full.index.astype(str).tolist(),
        )
        cohorts_data[coh] = {
            "df_full": df_full,
            "mapping": load_annotation_mapping(coh),
            "splits": splits,
            "is_linear": bool(COHORT_SPECS[coh]["is_linear"]),
        }

    with windows_keep_awake():
        # 1. B1: Regularized MLP across Golub, GSE51082, MILE
        if stage in ("all", "mlp"):
            print("\n[*] Stage 1: Running B1 Regularized MLP 5x5 nested CV across all 3 cohorts...")
            _run_within_cohort_model("mlp", cohorts_data, shared_genes, device=device, force=force)

        # 2. B1: MILE -> Golub Neural Transfer Ablation
        if stage in ("all", "mlp_transfer"):
            print("\n[*] Stage 2: Running B1 MILE -> Golub neural transfer ablation...")
            transfer_rows: List[Dict[str, Any]] = []
            for sc, sel, k_val in MLP_TRANSFER_SPECS:
                bundles = run_mlp_transfer_ablation(
                    df_mile=cohorts_data["mile"]["df_full"],
                    map_mile=cohorts_data["mile"]["mapping"],
                    df_golub=cohorts_data["golub"]["df_full"],
                    map_golub=cohorts_data["golub"]["mapping"],
                    golub_splits=cohorts_data["golub"]["splits"],
                    shared_genes=shared_genes,
                    scaler_mode=sc,
                    selector_name=sel,
                    k_spec=k_val,
                    seed=seed,
                    device=device,
                    force=force,
                )
                for mode, res in bundles.items():
                    s = res["summary"]
                    ks = [f["selected_k"] for f in res["folds"]]
                    row: Dict[str, Any] = {
                        "exp_id": res["exp_id"],
                        "scaler_mode": sc,
                        "selector": sel,
                        "k_spec": str(k_val),
                        "transfer_mode": mode,
                        "n_outer_folds": s["n_folds"],
                        "selected_k_mean": float(np.mean(ks)),
                        "selected_k_median": float(np.median(ks)),
                    }
                    for m in list(PRIMARY_METRICS) + ["log_loss", "fit_time_sec", "predict_time_sec"]:
                        if m in s:
                            row[f"{m}_mean"] = s[m]["mean"]
                            row[f"{m}_std"] = s[m]["std"]
                            row[f"{m}_ci95_low"] = s[m]["ci95_low"]
                            row[f"{m}_ci95_high"] = s[m]["ci95_high"]
                    cm = s["confusion_matrix_sum"]
                    row.update({"cm_tn": cm["tn"], "cm_fp": cm["fp"], "cm_fn": cm["fn"], "cm_tp": cm["tp"]})
                    transfer_rows.append(row)
                    print(
                        f"    MILE->Golub | {sc:17s} | {sel:5s} | k={str(k_val):4s} | {mode:9s} | "
                        f"BalAcc={s['balanced_accuracy']['mean']:.3f}±{s['balanced_accuracy']['std']:.3f} | "
                        f"AUC={s['roc_auc']['mean']:.3f}"
                    )
            df_tr = pd.DataFrame(transfer_rows)
            df_tr.to_csv(TABLES_DIR / "phase4_mlp_transfer_ablation.csv", index=False)
            with open(TABLES_DIR / "phase4_mlp_transfer_ablation.json", "w", encoding="utf-8") as f:
                json.dump(transfer_rows, f, indent=2)
            print(f"    [+] Exported phase4_mlp_transfer_ablation.{{csv,json}} ({len(df_tr)} rows)")

        # 3. B2: FT-Transformer across all 3 cohorts
        if stage in ("all", "ft_transformer"):
            print("\n[*] Stage 3: Running B2 FT-Transformer 5x5 nested CV across all 3 cohorts...")
            _run_within_cohort_model("ft_transformer", cohorts_data, shared_genes, device=device, force=force)

        # 4. B2: TabPFN v2 & TabPFN-3.5 across all 3 cohorts
        if stage in ("all", "tabpfn"):
            print("\n[*] Stage 4: Running B2 TabPFN v2 & TabPFN-3.5 5x5 nested CV across all 3 cohorts...")
            _run_within_cohort_model("tabpfn_v2", cohorts_data, shared_genes, device=device, force=force)
            _run_within_cohort_model("tabpfn_v35", cohorts_data, shared_genes, device=device, force=force)

        # Export per-cohort nested CV summaries & loss curves whenever deep stages ran or summarizing
        if stage in ("all", "mlp", "ft_transformer", "tabpfn", "stats"):
            for coh in COHORTS:
                existing = _load_existing_deep_results(coh)
                if existing:
                    _export_cohort_summary_and_curves(coh, list(existing.values()))
            _collect_loss_curves()

        # 5. Historical Golub 38/34 Fixed Split
        if stage in ("all", "fixed_split"):
            print("\n[*] Stage 5: Evaluating Phase 4 architectures on historical Golub 38/34 split...")
            df_tr38 = load_dataset("golub", level="probes", split="train")
            df_te34 = load_dataset("golub", level="probes", split="test")
            fixed_rows: List[Dict[str, Any]] = []
            for mname in DEEP_MODELS:
                for sel in SUPERVISED_SELECTORS:
                    for k_val in (50, "auto"):
                        rec = run_deep_fixed_split(
                            train_df=df_tr38,
                            test_df=df_te34,
                            model_name=mname,
                            selector_name=sel,
                            k_spec=k_val,
                            mapping_df=cohorts_data["golub"]["mapping"],
                            target_genes=shared_genes,
                            is_linear=True,
                            seed=seed,
                            device=device,
                            force=force,
                        )
                        fixed_rows.append(
                            {
                                "exp_id": rec["exp_id"],
                                "model": mname,
                                "selector": sel,
                                "k_spec": str(k_val),
                                "selected_k": rec["selected_k"],
                                **rec["metrics"],
                            }
                        )
                        print(
                            f"    Fixed38/34 | {mname:14s} | {sel:5s} | k={str(k_val):4s} | "
                            f"BalAcc={rec['metrics']['balanced_accuracy']:.3f} | AUC={rec['metrics']['roc_auc']:.3f}"
                        )
            df_fx = pd.DataFrame(fixed_rows)
            df_fx.to_csv(TABLES_DIR / "phase4_golub_fixed_split_38_34.csv", index=False)
            with open(TABLES_DIR / "phase4_golub_fixed_split_38_34.json", "w", encoding="utf-8") as f:
                json.dump(fixed_rows, f, indent=2)
            print(f"    [+] Exported phase4_golub_fixed_split_38_34.{{csv,json}} ({len(df_fx)} rows)")

        # 6. Zero-Shot 6-Direction Cross-Platform Transfer
        if stage in ("all", "xfer"):
            print("\n[*] Stage 6: Running 6-direction zero-shot cross-platform transfer across deep/transformer models...")
            cohort_genes: Dict[str, pd.DataFrame] = {}
            cohort_labels: Dict[str, np.ndarray] = {}
            for coh in COHORTS:
                xg, yg = prepare_cohort_genes(
                    df_probes=cohorts_data[coh]["df_full"],
                    mapping_df=cohorts_data[coh]["mapping"],
                    target_genes=shared_genes,
                    is_linear=cohorts_data[coh]["is_linear"],
                )
                cohort_genes[coh] = xg
                cohort_labels[coh] = yg

            xfer_recs, sc_rows = run_deep_cross_platform_transfer(
                cohort_genes=cohort_genes,
                cohort_labels=cohort_labels,
                device=device,
                seed=seed,
                n_bootstrap=n_bootstrap,
                force=force,
            )
            flat_xfer = [_flatten_transfer_row(r) for r in xfer_recs]
            flat_xfer.sort(key=lambda r: (r["source_cohort"], r["target_cohort"], r["scaler_mode"], r["model"], r["selector"], r["k_spec"]))
            pd.DataFrame(flat_xfer).to_csv(TABLES_DIR / "phase4_cross_platform_transfer.csv", index=False)
            with open(TABLES_DIR / "phase4_cross_platform_transfer.json", "w", encoding="utf-8") as f:
                json.dump(flat_xfer, f, indent=2)
            print(f"    [+] Exported phase4_cross_platform_transfer.{{csv,json}} ({len(flat_xfer)} configs)")

            sc_df = pd.DataFrame(sc_rows)
            sc_df["p_value_holm"] = 1.0
            for (_, _), grp_idx in sc_df.groupby(["metric", "k_spec"]).groups.items():
                idx_list = list(grp_idx)
                sc_df.loc[idx_list, "p_value_holm"] = apply_holm_bonferroni(sc_df.loc[idx_list, "p_value"].tolist())
            sc_df.to_csv(TABLES_DIR / "phase4_cross_platform_scaler_tests.csv", index=False)
            with open(TABLES_DIR / "phase4_cross_platform_scaler_tests.json", "w", encoding="utf-8") as f:
                json.dump(sc_df.to_dict(orient="records"), f, indent=2)
            print(f"    [+] Exported phase4_cross_platform_scaler_tests.{{csv,json}} ({len(sc_df)} tests)")

        # 7. Permutation Interpretability for Neural Models (MLP & FT-Transformer)
        if stage in ("all", "interp"):
            print("\n[*] Stage 7: Computing out-of-sample permutation importance & canonical biomarker recovery (MLP & FT)...")
            interp_rows: List[Dict[str, Any]] = []
            interp_full: List[Dict[str, Any]] = []
            for coh in ("golub", "mile"):
                cd = cohorts_data[coh]
                for mname in ("mlp", "ft_transformer"):
                    for sel in SUPERVISED_SELECTORS:
                        rec = compute_deep_permutation_interpretability(
                            cohort=coh,
                            df_probes=cd["df_full"],
                            outer_splits=cd["splits"],
                            model_name=mname,
                            selector_name=sel,
                            mapping_df=cd["mapping"],
                            target_genes=shared_genes,
                            is_linear=cd["is_linear"],
                            k_val=50,
                            n_repeats=20,
                            device=device,
                            force=force,
                        )
                        interp_full.append(rec)
                        row = {
                            "exp_id": rec["exp_id"],
                            "cohort": coh,
                            "model": mname,
                            "selector": sel,
                            "k_spec": rec["k_spec"],
                            "jaccard_mean": rec["jaccard_mean"],
                            "jaccard_std": rec["jaccard_std"],
                            "mean_biomarkers_per_fold": rec["mean_biomarkers_per_fold"],
                            "top_5_genes": ", ".join(g["gene"] for g in rec["top_genes"][:5]),
                        }
                        for bm, rate in rec["biomarker_fold_rates"].items():
                            row[f"bm_{bm}_rate"] = rate
                        interp_rows.append(row)
                        print(f"    Interp | {coh:6s} | {mname:14s} | {sel:5s} | top5={row['top_5_genes']}")
            pd.DataFrame(interp_rows).to_csv(TABLES_DIR / "phase4_interpretability_summary.csv", index=False)
            with open(TABLES_DIR / "phase4_interpretability_summary.json", "w", encoding="utf-8") as f:
                json.dump(interp_full, f, indent=2)
            print(f"    [+] Exported phase4_interpretability_summary.{{csv,json}} ({len(interp_rows)} rows)")

        # 8. Head-to-Head Paired Statistical Tests (Deep/Foundation vs. Classical + Ablation)
        if stage in ("all", "stats"):
            print("\n[*] Stage 8: Running head-to-head paired Nadeau-Bengio & Wilcoxon statistical tests...")
            stat_rows: List[Dict[str, Any]] = []

            def _append_pair(
                comp_group: str,
                cohort_tag: str,
                label_a: str,
                label_b: str,
                exp_a: Dict[str, Any],
                exp_b: Dict[str, Any],
                n_tr: float,
                n_te: float,
            ) -> None:
                for metric in ("balanced_accuracy", "roc_auc", "f1"):
                    sa = [f["metrics"][metric] for f in exp_a["folds"]]
                    sb = [f["metrics"][metric] for f in exp_b["folds"]]
                    st = nadeau_bengio_ttest(sa, sb, n_train=n_tr, n_test=n_te)
                    stat_rows.append(
                        {
                            "cohort": cohort_tag,
                            "comparison_group": comp_group,
                            "metric": metric,
                            "label_a": label_a,
                            "label_b": label_b,
                            "exp_a": exp_a["exp_id"],
                            "exp_b": exp_b["exp_id"],
                            **st,
                        }
                    )

            for coh in COHORTS:
                splits = cohorts_data[coh]["splits"]
                n_tr_m = float(np.mean([len(sp["train_idx"]) for sp in splits]))
                n_te_m = float(np.mean([len(sp["test_idx"]) for sp in splits]))
                deep_res = _load_existing_deep_results(coh)

                classical_res: Dict[str, Dict[str, Any]] = {}
                cdir = EXPERIMENTS_DIR / coh
                if cdir.exists():
                    for cm in CLASSICAL_MODELS:
                        for sel in SUPERVISED_SELECTORS:
                            for kv in (50, 100, 500, "auto"):
                                cp = cdir / f"{coh}__{cm}__{sel}__k_{kv}.json"
                                if cp.exists():
                                    with open(cp, "r", encoding="utf-8") as f:
                                        classical_res[f"{coh}__{cm}__{sel}__k_{kv}"] = json.load(f)

                for sel in SUPERVISED_SELECTORS:
                    for kv in (50, 100, 500, "auto"):
                        # Deep vs Classical
                        for dm in DEEP_MODELS:
                            dk = f"{coh}__{dm}__{sel}__k_{kv}"
                            if dk not in deep_res:
                                continue
                            for cm in CLASSICAL_MODELS:
                                ck = f"{coh}__{cm}__{sel}__k_{kv}"
                                if ck not in classical_res:
                                    continue
                                _append_pair(
                                    f"deep_vs_classical_k{kv}", coh,
                                    f"{dm}_{sel}_k{kv}", f"{cm}_{sel}_k{kv}",
                                    deep_res[dk], classical_res[ck], n_tr_m, n_te_m,
                                )

                        # Deep vs Deep (representative pairs)
                        deep_pairs = [
                            ("tabpfn_v35", "tabpfn_v2"),
                            ("mlp", "ft_transformer"),
                            ("tabpfn_v35", "mlp"),
                            ("tabpfn_v35", "ft_transformer"),
                            ("tabpfn_v2", "mlp"),
                            ("tabpfn_v2", "ft_transformer"),
                        ]
                        for da, db in deep_pairs:
                            ka = f"{coh}__{da}__{sel}__k_{kv}"
                            kb = f"{coh}__{db}__{sel}__k_{kv}"
                            if ka in deep_res and kb in deep_res:
                                _append_pair(
                                    f"deep_vs_deep_k{kv}", coh,
                                    f"{da}_{sel}_k{kv}", f"{db}_{sel}_k{kv}",
                                    deep_res[ka], deep_res[kb], n_tr_m, n_te_m,
                                )

            # MILE -> Golub MLP Transfer Ablation paired tests
            tdir = EXPERIMENTS_DIR / "deep_mlp_transfer"
            if tdir.exists():
                splits_g = cohorts_data["golub"]["splits"]
                n_tr_g = float(np.mean([len(sp["train_idx"]) for sp in splits_g]))
                n_te_g = float(np.mean([len(sp["test_idx"]) for sp in splits_g]))
                for sc, sel, kv in MLP_TRANSFER_SPECS:
                    p_sc = tdir / f"mlp_transfer__{sc}__{sel}__k_{kv}__scratch.json"
                    p_zs = tdir / f"mlp_transfer__{sc}__{sel}__k_{kv}__zero_shot.json"
                    p_ft = tdir / f"mlp_transfer__{sc}__{sel}__k_{kv}__finetuned.json"
                    if p_sc.exists() and p_zs.exists() and p_ft.exists():
                        with open(p_sc, "r", encoding="utf-8") as f:
                            r_sc = json.load(f)
                        with open(p_zs, "r", encoding="utf-8") as f:
                            r_zs = json.load(f)
                        with open(p_ft, "r", encoding="utf-8") as f:
                            r_ft = json.load(f)
                        _append_pair("mlp_transfer_ablation", "golub", f"finetuned_{sc}_{sel}_k{kv}", f"scratch_{sc}_{sel}_k{kv}", r_ft, r_sc, n_tr_g, n_te_g)
                        _append_pair("mlp_transfer_ablation", "golub", f"zero_shot_{sc}_{sel}_k{kv}", f"scratch_{sc}_{sel}_k{kv}", r_zs, r_sc, n_tr_g, n_te_g)
                        _append_pair("mlp_transfer_ablation", "golub", f"finetuned_{sc}_{sel}_k{kv}", f"zero_shot_{sc}_{sel}_k{kv}", r_ft, r_zs, n_tr_g, n_te_g)

            stat_df = pd.DataFrame(stat_rows)
            stat_df["p_value_nb_holm"] = 1.0
            stat_df["p_value_wilcoxon_holm"] = 1.0
            for (_, _, _), grp_idx in stat_df.groupby(
                [stat_df["cohort"], stat_df["metric"], stat_df["comparison_group"].str.split("_").str[:3].str.join("_")]
            ).groups.items():
                idx_list = list(grp_idx)
                stat_df.loc[idx_list, "p_value_nb_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value_nb"].tolist())
                stat_df.loc[idx_list, "p_value_wilcoxon_holm"] = apply_holm_bonferroni(stat_df.loc[idx_list, "p_value_wilcoxon"].tolist())

            stat_df.to_csv(TABLES_DIR / "phase4_statistical_tests.csv", index=False)
            with open(TABLES_DIR / "phase4_statistical_tests.json", "w", encoding="utf-8") as f:
                json.dump(stat_df.to_dict(orient="records"), f, indent=2)
            print(f"    [+] Exported phase4_statistical_tests.{{csv,json}} ({len(stat_df)} paired tests)")

    print("\n[OK] Phase 4 Deep Learning & Transformer Benchmark finished cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 Deep Learning (B1) and Transformer / TabPFN (B2) benchmarks.")
    parser.add_argument(
        "--stage",
        choices=["all", "mlp", "mlp_transfer", "ft_transformer", "tabpfn", "fixed_split", "xfer", "interp", "stats"],
        default="all",
        help="Execution stage (default: 'all').",
    )
    parser.add_argument("--device", default="auto", help="Torch/TabPFN device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples for transfer CIs (default: 1000).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints and recompute.")
    args = parser.parse_args()

    run_phase4_benchmark(
        stage=args.stage,
        device=args.device,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
