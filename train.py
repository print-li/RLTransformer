import math
import numpy as np
import torch
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
from model import TimeSeriesTransformer

def _compute_metrics(preds, trues):
    rmse = math.sqrt(mean_squared_error(trues, preds))
    mae = mean_absolute_error(trues, preds)
    preds_arr = np.asarray(preds, dtype=np.float32)
    trues_arr = np.asarray(trues, dtype=np.float32)
    if preds_arr.size < 2 or np.std(trues_arr) < 1e-8 or np.std(preds_arr) < 1e-8:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(trues_arr, preds_arr)[0, 1])
    return rmse, mae, corr

@dataclass
class TrainConfig:
    lookback: int = 1080
    horizon: int = 240
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 5e-4
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_ff: int = 128
    dropout: float = 0.1
    max_epochs: int = 25
    early_stop_patience: int = 5
    num_workers: int = 1
    pin_memory: bool = True
    min_lr: float = 5e-5
    teacher_forcing_prob: float = 0.5

def train_one_config(
    train_ds,
    val_ds,
    d_in: int,
    cfg: TrainConfig,
    device: torch.device,
    init_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[float, Dict]:
    model = TimeSeriesTransformer(
        d_in=d_in,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_ff,
        dropout=cfg.dropout,
        out_horizon=cfg.horizon,
    ).to(device)

    if init_state:
        try:
            model.load_state_dict(init_state, strict=False)
        except Exception:
            pass

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=cfg.min_lr, verbose=False
    )

    use_cuda = (device.type == "cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and use_cuda),
        persistent_workers=(cfg.num_workers > 0)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.pin_memory and use_cuda),
        persistent_workers=(cfg.num_workers > 0)
    )

    if use_cuda and hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass

    best_val = float("inf")
    patience = 0
    history = []
    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    best_metrics = {"rmse": float("inf"), "mae": float("inf"), "corr": float("nan")}

    for epoch in range(cfg.max_epochs):
        model.train()
        tr_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            pred = model(
                xb,
                future_targets=yb,
                teacher_forcing_prob=cfg.teacher_forcing_prob,
                train_mode=True,
            )              
            loss = criterion(pred, yb)     

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_preds, val_trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(
                    xb,
                    future_targets=None,
                    teacher_forcing_prob=0.0,
                    train_mode=False,
                )           # [B, H]
                val_preds.extend(pred.detach().cpu().numpy().reshape(-1))
                val_trues.extend(yb.detach().cpu().numpy().reshape(-1))

        rmse, mae, corr = _compute_metrics(val_preds, val_trues)
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean(tr_losses)) if tr_losses else None,
            "val_rmse": float(rmse),
            "val_mae": float(mae),
            "val_corr": float(corr),
        })
        scheduler.step(rmse)

        if rmse + 1e-7 < best_val:
            best_val = rmse
            patience = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_metrics = {"rmse": float(rmse), "mae": float(mae), "corr": float(corr)}
        else:
            patience += 1
            if patience >= cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    artifact = {
        "model": model,
        "history": history,
        "state_dict": best_state,
        "metrics": best_metrics,
    }
    return float(best_val), artifact
