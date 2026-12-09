"""
Bonus B2: Pure PyTorch Feature Tokenizer + Transformer (FT-Transformer, Gorishniy et al.)
with per-feature affine tokenization, learnable [CLS] representation, Pre-Norm self-attention,
native Ampere bfloat16 autocast, adaptive micro-batching for 4 GB VRAM, and early stopping.
"""

from __future__ import annotations

import copy
import gc
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models.deep_mlp import _compute_pos_weight, _safe_auc, resolve_torch_device, set_torch_determinism

FT_PARAM_GRID: List[Dict[str, Any]] = [
    {"d_token": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.2, "weight_decay": 1e-3, "lr": 1e-3},
    {"d_token": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.25, "weight_decay": 1e-2, "lr": 8e-4},
    {"d_token": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.35, "weight_decay": 1e-2, "lr": 5e-4},
    {"d_token": 64, "n_layers": 3, "n_heads": 4, "dropout": 0.3, "weight_decay": 1e-2, "lr": 5e-4},
]


class FTTransformer(nn.Module):
    """Feature Tokenizer + Transformer encoder for continuous gene expression matrices."""

    def __init__(
        self,
        in_features: int,
        d_token: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.d_token = int(d_token)

        self.feature_weight = nn.Parameter(torch.empty(self.in_features, self.d_token))
        self.feature_bias = nn.Parameter(torch.zeros(self.in_features, self.d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_token))
        nn.init.normal_(self.feature_weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_token,
            nhead=int(n_heads),
            dim_feedforward=2 * self.d_token,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(n_layers), enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(self.d_token),
            nn.Linear(self.d_token, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.feature_weight + self.feature_bias
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        seq = torch.cat([cls, tokens], dim=1)
        encoded = self.encoder(seq)
        return self.head(encoded[:, 0]).squeeze(-1)


def _ft_batch_size(n_samples: int, n_features: int) -> int:
    if n_features >= 400:
        return min(32, max(8, n_samples))
    if n_features >= 150:
        return min(64, max(16, n_samples))
    if n_features >= 60:
        return min(128, max(16, n_samples))
    return min(256, max(16, n_samples))


def _use_bf16_amp(dev: torch.device) -> bool:
    return dev.type == "cuda" and torch.cuda.is_bf16_supported()


def train_ft_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Dict[str, Any],
    seed: int = 42,
    max_epochs: int = 90,
    patience: int = 15,
    device: str = "auto",
) -> Dict[str, Any]:
    """Trains FTTransformer strictly on (X_tr, y_tr) with early stopping on (X_val, y_val)."""
    dev = resolve_torch_device(device)
    set_torch_determinism(seed)
    amp_enabled = _use_bf16_amp(dev)

    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    y_val_i = np.asarray(y_val, dtype=np.int64)
    X_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=dev)
    y_tr_t = torch.tensor(y_tr_i, dtype=torch.float32, device=dev)
    X_val_t = torch.tensor(np.asarray(X_val, dtype=np.float32), device=dev)
    y_val_t = torch.tensor(y_val_i, dtype=torch.float32, device=dev)

    n_features = X_tr_t.shape[1]
    model = FTTransformer(
        in_features=n_features,
        d_token=int(params["d_token"]),
        n_layers=int(params["n_layers"]),
        n_heads=int(params.get("n_heads", 4)),
        dropout=float(params["dropout"]),
    ).to(dev)

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_tr_i, dev))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    eff_max_epochs = min(int(max_epochs), 45) if n_features >= 400 else min(int(max_epochs), 65)
    eff_patience = min(int(patience), 10) if n_features >= 400 else min(int(patience), 12)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, eff_max_epochs), eta_min=float(params["lr"]) * 0.05
    )

    n_samples = X_tr_t.shape[0]
    batch_size = _ft_batch_size(n_samples, n_features)
    eval_batch = max(32, batch_size)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, eff_max_epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        tr_loss_sum = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(xb)
                loss = loss_fn(logits.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(idx)
        scheduler.step()
        train_loss = tr_loss_sum / max(1, n_samples)

        model.eval()
        val_logits_list: List[torch.Tensor] = []
        with torch.no_grad():
            for vs in range(0, X_val_t.shape[0], eval_batch):
                vx = X_val_t[vs : vs + eval_batch]
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    val_logits_list.append(model(vx).float())
        val_logits = torch.cat(val_logits_list, dim=0)
        val_loss = float(loss_fn(val_logits, y_val_t).item())

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
            }
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= eff_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    val_logits_list = []
    with torch.no_grad():
        for vs in range(0, X_val_t.shape[0], eval_batch):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                val_logits_list.append(model(X_val_t[vs : vs + eval_batch]).float())
    best_val_probs = torch.sigmoid(torch.cat(val_logits_list, dim=0)).detach().cpu().numpy()
    best_val_auc = _safe_auc(y_val_i, best_val_probs)

    return {
        "model": model,
        "val_probs": np.asarray(best_val_probs, dtype=float),
        "best_val_loss": float(best_val_loss),
        "best_val_auc": float(best_val_auc),
        "best_epoch": int(best_epoch),
        "history": history,
    }


def refit_ft_full(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    params: Dict[str, Any],
    n_epochs: int,
    seed: int = 42,
    device: str = "auto",
) -> Tuple[FTTransformer, List[Dict[str, float]]]:
    """Refits FTTransformer on 100% of an outer training fold for `n_epochs` epochs."""
    dev = resolve_torch_device(device)
    set_torch_determinism(seed)
    amp_enabled = _use_bf16_amp(dev)

    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    X_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=dev)
    y_tr_t = torch.tensor(y_tr_i, dtype=torch.float32, device=dev)
    n_features = X_tr_t.shape[1]

    model = FTTransformer(
        in_features=n_features,
        d_token=int(params["d_token"]),
        n_layers=int(params["n_layers"]),
        n_heads=int(params.get("n_heads", 4)),
        dropout=float(params["dropout"]),
    ).to(dev)

    epochs_eff = max(10, min(int(n_epochs), 55 if n_features >= 400 else 100))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_tr_i, dev))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs_eff, eta_min=float(params["lr"]) * 0.05
    )

    n_samples = X_tr_t.shape[0]
    batch_size = _ft_batch_size(n_samples, n_features)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    curve: List[Dict[str, float]] = []

    for epoch in range(1, epochs_eff + 1):
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        tr_loss_sum = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                loss = loss_fn(model(X_tr_t[idx]).float(), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(idx)
        scheduler.step()
        curve.append({"epoch": float(epoch), "train_loss": float(tr_loss_sum / max(1, n_samples))})

    model.eval()
    return model, curve


def predict_ft_proba(
    model: FTTransformer,
    X: np.ndarray,
    device: str = "auto",
) -> np.ndarray:
    """Micro-batched inference for FTTransformer returning AML positive probabilities."""
    dev = next(model.parameters()).device if any(True for _ in model.parameters()) else resolve_torch_device(device)
    amp_enabled = _use_bf16_amp(dev)
    model.eval()
    X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=dev)
    batch_size = _ft_batch_size(max(16, X_t.shape[0]), X_t.shape[1])
    logits_all: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, X_t.shape[0], batch_size):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                logits_all.append(model(X_t[start : start + batch_size]).float())
    probs = torch.sigmoid(torch.cat(logits_all, dim=0)).detach().cpu().numpy()
    return np.asarray(probs, dtype=float)


def release_cuda_memory() -> None:
    """Frees transient CUDA allocations safely between transformer folds."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
