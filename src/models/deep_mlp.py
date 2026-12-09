"""
Bonus B1: Regularized Multi-Layer Perceptron (MLP) with LayerNorm, GELU, Dropout,
class-imbalance weighted BCEWithLogitsLoss, inner-validation early stopping, and
MILE-to-Golub backbone pretraining / fine-tuning transfer support.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

# Safe Ampere TensorFloat-32 acceleration (non-intrusive PyTorch native API)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


MLP_PARAM_GRID: List[Dict[str, Any]] = [
    {"hidden_dims": (128, 64), "dropout": 0.2, "weight_decay": 1e-3, "lr": 1e-3},
    {"hidden_dims": (128, 64), "dropout": 0.35, "weight_decay": 1e-2, "lr": 1e-3},
    {"hidden_dims": (128, 64), "dropout": 0.3, "weight_decay": 1e-2, "lr": 3e-4},
    {"hidden_dims": (256, 128), "dropout": 0.3, "weight_decay": 1e-2, "lr": 5e-4},
    {"hidden_dims": (256, 128), "dropout": 0.4, "weight_decay": 5e-2, "lr": 1e-3},
    {"hidden_dims": (64,), "dropout": 0.25, "weight_decay": 1e-2, "lr": 1e-3},
]


def resolve_torch_device(device: str = "auto") -> torch.device:
    """Resolves CUDA when available unless explicitly overridden to CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def set_torch_determinism(seed: int) -> None:
    """Fixes Python, NumPy, and PyTorch/CUDA RNG state for reproducibility."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


class RegularizedMLP(nn.Module):
    """
    Tabular Regularized MLP with explicit backbone + linear classification head
    to enable clean freeze/warmup fine-tuning across microarray cohorts.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        blocks: List[nn.Module] = []
        prev = int(in_features)
        for h in hidden_dims:
            h_int = int(h)
            blocks.extend(
                [
                    nn.Linear(prev, h_int),
                    nn.LayerNorm(h_int),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            prev = h_int
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


def _compute_pos_weight(y_arr: np.ndarray, dev: torch.device) -> torch.Tensor:
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    pw = float(np.clip(n_neg / max(n_pos, 1), 0.1, 10.0))
    return torch.tensor([pw], dtype=torch.float32, device=dev)


def _safe_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, probs))


def train_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Dict[str, Any],
    seed: int = 42,
    max_epochs: int = 120,
    patience: int = 18,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Trains RegularizedMLP strictly on (X_tr, y_tr) and evaluates early stopping on
    (X_val, y_val). Returns best restored model, validation probabilities, and loss curve.
    """
    dev = resolve_torch_device(device)
    set_torch_determinism(seed)

    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    y_val_i = np.asarray(y_val, dtype=np.int64)

    X_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=dev)
    y_tr_t = torch.tensor(y_tr_i, dtype=torch.float32, device=dev)
    X_val_t = torch.tensor(np.asarray(X_val, dtype=np.float32), device=dev)
    y_val_t = torch.tensor(y_val_i, dtype=torch.float32, device=dev)

    model = RegularizedMLP(
        in_features=X_tr_t.shape[1],
        hidden_dims=params["hidden_dims"],
        dropout=float(params["dropout"]),
    ).to(dev)

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_tr_i, dev))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(max_epochs)), eta_min=float(params["lr"]) * 0.05
    )

    n_samples = X_tr_t.shape[0]
    batch_size = min(256, max(16, n_samples))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        tr_loss_sum = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(idx)
        scheduler.step()
        train_loss = tr_loss_sum / max(1, n_samples)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_val_t), y_val_t).item())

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
            if no_improve >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        best_val_probs = torch.sigmoid(model(X_val_t)).detach().cpu().numpy()
    best_val_auc = _safe_auc(y_val_i, best_val_probs)

    return {
        "model": model,
        "val_probs": np.asarray(best_val_probs, dtype=float),
        "best_val_loss": float(best_val_loss),
        "best_val_auc": float(best_val_auc),
        "best_epoch": int(best_epoch),
        "history": history,
    }


def refit_mlp_full(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    params: Dict[str, Any],
    n_epochs: int,
    seed: int = 42,
    device: str = "auto",
) -> Tuple[RegularizedMLP, List[Dict[str, float]]]:
    """
    Refits RegularizedMLP on 100% of an outer training fold for the inner-CV
    selected epoch budget n_epochs (zero outer-test leakage).
    """
    dev = resolve_torch_device(device)
    set_torch_determinism(seed)

    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    X_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=dev)
    y_tr_t = torch.tensor(y_tr_i, dtype=torch.float32, device=dev)

    model = RegularizedMLP(
        in_features=X_tr_t.shape[1],
        hidden_dims=params["hidden_dims"],
        dropout=float(params["dropout"]),
    ).to(dev)

    epochs_eff = max(10, int(n_epochs))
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
    batch_size = min(256, max(16, n_samples))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    curve: List[Dict[str, float]] = []

    for epoch in range(1, epochs_eff + 1):
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        tr_loss_sum = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(idx)
        scheduler.step()
        curve.append({"epoch": float(epoch), "train_loss": float(tr_loss_sum / max(1, n_samples))})

    model.eval()
    return model, curve


def predict_mlp_proba(
    model: RegularizedMLP,
    X: np.ndarray,
    device: str = "auto",
) -> np.ndarray:
    """Predicts positive-class (AML) probabilities on evaluation samples."""
    dev = next(model.parameters()).device if any(True for _ in model.parameters()) else resolve_torch_device(device)
    model.eval()
    X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=dev)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_t)).detach().cpu().numpy()
    return np.asarray(probs, dtype=float)


def pretrain_mlp_backbone(
    X_src: np.ndarray,
    y_src: np.ndarray,
    params: Dict[str, Any],
    seed: int = 42,
    max_epochs: int = 120,
    patience: int = 18,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Pretrains RegularizedMLP cleanly on the source cohort (MILE) using an internal
    90/10 stratified split for early stopping, returning pretrained weights + model.
    """
    y_arr = np.asarray(y_src, dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=int(seed))
    tr_idx, val_idx = next(splitter.split(X_src, y_arr))
    res = train_mlp_fold(
        X_tr=X_src[tr_idx],
        y_tr=y_arr[tr_idx],
        X_val=X_src[val_idx],
        y_val=y_arr[val_idx],
        params=params,
        seed=seed,
        max_epochs=max_epochs,
        patience=patience,
        device=device,
    )
    return {
        "model": res["model"],
        "state_dict": copy.deepcopy(res["model"].state_dict()),
        "best_epoch": res["best_epoch"],
        "history": res["history"],
    }


def fine_tune_mlp_fold(
    pretrained_state: Dict[str, Any],
    params: Dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    ft_lr: float = 2e-4,
    warmup_epochs: int = 8,
    max_epochs: int = 80,
    patience: int = 15,
    seed: int = 42,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Fine-tunes a MILE-pretrained RegularizedMLP strictly inside an inner CV fold:
    warms up the linear head for `warmup_epochs`, then unfreezes full backbone at `ft_lr`.
    """
    dev = resolve_torch_device(device)
    set_torch_determinism(seed)

    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    y_val_i = np.asarray(y_val, dtype=np.int64)
    X_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=dev)
    y_tr_t = torch.tensor(y_tr_i, dtype=torch.float32, device=dev)
    X_val_t = torch.tensor(np.asarray(X_val, dtype=np.float32), device=dev)
    y_val_t = torch.tensor(y_val_i, dtype=torch.float32, device=dev)

    model = RegularizedMLP(
        in_features=X_tr_t.shape[1],
        hidden_dims=params["hidden_dims"],
        dropout=float(params["dropout"]),
    ).to(dev)
    model.load_state_dict(copy.deepcopy(pretrained_state))

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_tr_i, dev))
    n_samples = X_tr_t.shape[0]
    batch_size = min(32, max(12, n_samples))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Warmup: freeze backbone, adapt classification head briefly
    for p in model.backbone.parameters():
        p.requires_grad = False
    head_opt = torch.optim.AdamW(model.head.parameters(), lr=float(ft_lr) * 2.0, weight_decay=float(params["weight_decay"]))

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, int(max_epochs) + 1):
        if epoch == int(warmup_epochs) + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True
            full_opt = torch.optim.AdamW(model.parameters(), lr=float(ft_lr), weight_decay=float(params["weight_decay"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                full_opt, T_max=max(1, int(max_epochs) - int(warmup_epochs)), eta_min=float(ft_lr) * 0.1
            )

        active_opt = head_opt if epoch <= int(warmup_epochs) else full_opt
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        tr_loss_sum = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            active_opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            active_opt.step()
            tr_loss_sum += float(loss.item()) * len(idx)
        if epoch > int(warmup_epochs):
            sched.step()
        train_loss = tr_loss_sum / max(1, n_samples)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_val_t), y_val_t).item())
        history.append({"epoch": float(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss)})

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        elif epoch > int(warmup_epochs):
            no_improve += 1
            if no_improve >= int(patience):
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        best_val_probs = torch.sigmoid(model(X_val_t)).detach().cpu().numpy()
    best_val_auc = _safe_auc(y_val_i, best_val_probs)

    return {
        "model": model,
        "val_probs": np.asarray(best_val_probs, dtype=float),
        "best_val_loss": float(best_val_loss),
        "best_val_auc": float(best_val_auc),
        "best_epoch": int(best_epoch),
        "history": history,
    }


def refit_finetuned_mlp_full(
    pretrained_state: Dict[str, Any],
    params: Dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    ft_lr: float,
    warmup_epochs: int,
    n_epochs: int,
    seed: int = 42,
    device: str = "auto",
) -> RegularizedMLP:
    """Refits MILE-pretrained MLP on 100% of a Golub outer-train fold for `n_epochs`."""
    dev = resolve_torch_device(device)
    set_torch_determinism(seed)

    y_tr_i = np.asarray(y_tr, dtype=np.int64)
    X_tr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32), device=dev)
    y_tr_t = torch.tensor(y_tr_i, dtype=torch.float32, device=dev)

    model = RegularizedMLP(
        in_features=X_tr_t.shape[1],
        hidden_dims=params["hidden_dims"],
        dropout=float(params["dropout"]),
    ).to(dev)
    model.load_state_dict(copy.deepcopy(pretrained_state))

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_tr_i, dev))
    n_samples = X_tr_t.shape[0]
    batch_size = min(32, max(12, n_samples))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    total_epochs = max(warmup_epochs + 2, int(n_epochs))

    for p in model.backbone.parameters():
        p.requires_grad = False
    head_opt = torch.optim.AdamW(model.head.parameters(), lr=float(ft_lr) * 2.0, weight_decay=float(params["weight_decay"]))

    for epoch in range(1, total_epochs + 1):
        if epoch == int(warmup_epochs) + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True
            full_opt = torch.optim.AdamW(model.parameters(), lr=float(ft_lr), weight_decay=float(params["weight_decay"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                full_opt, T_max=max(1, total_epochs - int(warmup_epochs)), eta_min=float(ft_lr) * 0.1
            )
        active_opt = head_opt if epoch <= int(warmup_epochs) else full_opt
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            active_opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            active_opt.step()
        if epoch > int(warmup_epochs):
            sched.step()

    model.eval()
    return model
