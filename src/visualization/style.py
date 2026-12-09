"""
Publication styling engine for Leukemia Subtype Benchmark.
Provides configurable style presets:
- 'grayscale' (Default): IEEE monochrome-friendly with high-contrast hatching, markers, and line styles.
- 'academic': Colorblind-safe publication palette (Deep Blue for ALL, Crimson for AML).
- 'vibrant': High-contrast modern presentation palette.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "logreg": "LogReg (ElasticNet)",
    "svm": "SVM (Linear/RBF)",
    "rf": "Random Forest",
    "mlp": "Regularized MLP (B1)",
    "ft_transformer": "FT-Transformer (B2)",
    "tabpfn_v2": "TabPFN v2 (B2)",
    "tabpfn_v35": "TabPFN-3.5 (B2)",
    "mlp_finetuned": "MLP (MILE->Golub FT)",
    "random": "Random Subset (M=30)",
}

MODEL_PALETTE_ACADEMIC: Dict[str, str] = {
    "logreg": "#0072B2",         # Okabe-Ito Deep Blue
    "svm": "#D55E00",            # Okabe-Ito Vermilion
    "rf": "#009E73",             # Okabe-Ito Bluish Green
    "mlp": "#CC79A7",            # Okabe-Ito Reddish Purple
    "ft_transformer": "#E69F00", # Okabe-Ito Orange
    "tabpfn_v2": "#56B4E9",      # Okabe-Ito Sky Blue
    "tabpfn_v35": "#2B2D42",     # Deep Slate Indigo
    "mlp_finetuned": "#B2182B",  # Rich Crimson
    "random": "#7F7F7F",         # Neutral Gray
}

MODEL_PALETTE_GRAYSCALE: Dict[str, str] = {
    "logreg": "#1A1A1A",
    "svm": "#404040",
    "rf": "#666666",
    "mlp": "#858585",
    "ft_transformer": "#525252",
    "tabpfn_v2": "#A3A3A3",
    "tabpfn_v35": "#000000",
    "mlp_finetuned": "#2E2E2E",
    "random": "#BDBDBD",
}

MODEL_MARKERS: Dict[str, str] = {
    "logreg": "o",
    "svm": "s",
    "rf": "^",
    "mlp": "D",
    "ft_transformer": "v",
    "tabpfn_v2": "P",
    "tabpfn_v35": "*",
    "mlp_finetuned": "X",
    "random": "x",
}

MODEL_LINESTYLES: Dict[str, str] = {
    "logreg": "-",
    "svm": "--",
    "rf": "-.",
    "mlp": ":",
    "ft_transformer": "-",
    "tabpfn_v2": "--",
    "tabpfn_v35": "-",
    "mlp_finetuned": "-",
    "random": ":",
}


def get_model_style(model_key: str, preset: str = "academic") -> Dict[str, str]:
    """Returns color, marker, linestyle, and display label for a benchmark model."""
    pal = MODEL_PALETTE_GRAYSCALE if preset == "grayscale" else MODEL_PALETTE_ACADEMIC
    return {
        "color": pal.get(model_key, "#333333"),
        "marker": MODEL_MARKERS.get(model_key, "o"),
        "linestyle": MODEL_LINESTYLES.get(model_key, "-"),
        "label": MODEL_DISPLAY_NAMES.get(model_key, model_key),
    }

STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "grayscale": {
        "style": "ticks",
        "context": "paper",
        "font_family": "sans-serif",
        "font_size": 9,
        "palette": {
            0: "#333333",       # ALL: Dark gray / Charcoal
            1: "#999999",       # AML: Light/Mid gray
            "ALL": "#333333",
            "AML": "#999999",
            "train": "#222222",
            "test": "#888888",
            "Golub": "#222222",
            "GSE51082": "#888888",
            "Agarwal": "#888888",
        },
        "markers": {
            0: "o",             # Circle for ALL
            1: "s",             # Square for AML
            "ALL": "o",
            "AML": "s",
            "train": "o",
            "test": "^",
            "Golub": "o",
            "GSE51082": "D",
            "Agarwal": "D",
        },
        "linestyles": {
            0: "-",
            1: "--",
            "ALL": "-",
            "AML": "--",
            "train": "-",
            "test": "--",
            "Golub": "-",
            "GSE51082": "--",
            "Agarwal": "--",
        },
        "cmap": "Greys",
        "heatmap_cmap": "mako",  # High perceptual uniformity even when printed in B&W
    },
    "academic": {
        "style": "ticks",
        "context": "paper",
        "font_family": "sans-serif",
        "font_size": 9.5,
        "palette": {
            0: "#1f77b4",       # ALL: Deep Blue
            1: "#d62728",       # AML: Crimson Red
            "ALL": "#1f77b4",
            "AML": "#d62728",
            "train": "#1f77b4",
            "test": "#ff7f0e",
            "Golub": "#1f77b4",
            "GSE51082": "#2ca02c",
            "Agarwal": "#2ca02c",
        },
        "markers": {
            0: "o",
            1: "s",
            "ALL": "o",
            "AML": "s",
            "train": "o",
            "test": "^",
            "Golub": "o",
            "GSE51082": "s",
            "Agarwal": "s",
        },
        "linestyles": {
            0: "-",
            1: "--",
            "ALL": "-",
            "AML": "--",
            "train": "-",
            "test": "--",
            "Golub": "-",
            "GSE51082": "--",
            "Agarwal": "--",
        },
        "cmap": "Blues",
        "heatmap_cmap": "vlag",
    },
    "vibrant": {
        "style": "whitegrid",
        "context": "paper",
        "font_family": "sans-serif",
        "font_size": 9,
        "palette": {
            0: "#0077b6",       # ALL: Vibrant Blue
            1: "#e63946",       # AML: Vibrant Coral/Crimson
            "ALL": "#0077b6",
            "AML": "#e63946",
            "train": "#0096c7",
            "test": "#f77f00",
            "Golub": "#0077b6",
            "GSE51082": "#52b788",
            "Agarwal": "#52b788",
        },
        "markers": {
            0: "o",
            1: "s",
            "ALL": "o",
            "AML": "s",
            "train": "o",
            "test": "^",
            "Golub": "o",
            "GSE51082": "^",
            "Agarwal": "^",
        },
        "linestyles": {
            0: "-",
            1: "--",
            "ALL": "-",
            "AML": "--",
            "train": "-",
            "test": "--",
            "Golub": "-",
            "GSE51082": "--",
            "Agarwal": "--",
        },
        "cmap": "viridis",
        "heatmap_cmap": "coolwarm",
    },
}


def apply_style(preset: str = "grayscale") -> Dict[str, Any]:
    """
    Applies matplotlib and seaborn styling rules for publication-grade rendering.
    
    Parameters:
        preset: 'grayscale' (default), 'academic', or 'vibrant'.
        
    Returns:
        The active configuration dictionary containing palette, markers, and cmaps.
    """
    if preset not in STYLE_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(STYLE_PRESETS.keys())}.")
        
    cfg = STYLE_PRESETS[preset]
    
    sns.set_theme(
        style=cfg["style"],
        context=cfg["context"],
        font=cfg["font_family"],
        rc={
            "font.size": cfg["font_size"],
            "axes.titlesize": cfg["font_size"] + 1,
            "axes.labelsize": cfg["font_size"],
            "xtick.labelsize": cfg["font_size"] - 1,
            "ytick.labelsize": cfg["font_size"] - 1,
            "legend.fontsize": cfg["font_size"] - 1,
            "figure.titlesize": cfg["font_size"] + 2,
            "lines.linewidth": 1.2,
            "patch.linewidth": 0.8,
            "grid.alpha": 0.4,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        },
    )
    
    return cfg


def save_figure(
    fig: plt.Figure,
    name: str,
    out_dir: Union[Path, str] = FIGURES_DIR,
    dpi: int = 300,
    save_pdf: bool = True,
    close: bool = True,
) -> Tuple[Path, Optional[Path]]:
    """
    Exports a matplotlib figure to 300+ DPI PNG and vector PDF.

    Parameters:
        fig: matplotlib Figure object or figure-like object with savefig method.
        name: Base file name without extension.
        out_dir: Directory where figures should be saved.
        dpi: Resolution for raster export (default: 300).
        save_pdf: Whether to export a scalable vector PDF alongside PNG.
        close: Whether to close the figure after saving.

    Returns:
        Tuple of (png_path, pdf_path).
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    png_path = target_dir / f"{name}.png"
    pdf_path = target_dir / f"{name}.pdf" if save_pdf else None

    # Handle both plt.Figure and seaborn ClusterGrid
    fig_obj = getattr(fig, "fig", fig)

    fig_obj.savefig(png_path, dpi=dpi, bbox_inches="tight")
    if pdf_path:
        fig_obj.savefig(pdf_path, bbox_inches="tight")
    if close:
        plt.close(fig_obj)

    return png_path, pdf_path


