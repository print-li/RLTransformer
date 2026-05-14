import os
import argparse
from collections import deque
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from utils import get_device, set_seed
from data import load_site_timeseries, SlidingWindowDataset
from train import TrainConfig, train_one_config
from policy import GaussianPolicy, reinforce_step

FoldSplit = Tuple[np.ndarray, np.ndarray]
PreparedData = Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], List[str]]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """为数据添加季节性编码和滚动统计特征。"""
    df_feat = df.copy()
    if isinstance(df_feat.index, pd.DatetimeIndex):
        dt = df_feat.index
        month = dt.month.values - 1
        day_year = dt.dayofyear.values - 1
        hour = dt.hour.values if hasattr(dt, "hour") else np.zeros(len(dt))
        df_feat["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        df_feat["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        df_feat["doy_sin"] = np.sin(2 * np.pi * day_year / 365.0)
        df_feat["doy_cos"] = np.cos(2 * np.pi * day_year / 365.0)
        df_feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df_feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    numeric_cols = [c for c in df_feat.columns if c != "fubiao_num"]
    for window in (24, 168):
        rolling_mean = df_feat[numeric_cols].rolling(window=window, min_periods=1).mean()
        rolling_std = df_feat[numeric_cols].rolling(window=window, min_periods=1).std().fillna(0.0)
        df_feat = df_feat.join(rolling_mean.add_suffix(f"_mean_{window}"))
        df_feat = df_feat.join(rolling_std.add_suffix(f"_std_{window}"))
    return df_feat


def resolve_out_dir(base_path: str) -> str:
    """若目录已存在，则追加递增后缀生成唯一输出目录。"""
    candidate = base_path
    counter = 1
    while os.path.exists(candidate):
        candidate = f"{base_path}{counter}"
        counter += 1
    return candidate


def build_time_fold_indices(series_length: int, requested_folds: int) -> List[FoldSplit]:
    """
    构造时间序列交叉验证折，用于在多个时间窗口上评估配置。
    返回与 np.take 切片兼容的 (train_idx, val_idx) 元组列表。
    """
    if requested_folds < 2 or series_length <= requested_folds:
        return []
    effective_folds = min(requested_folds, max(2, min(5, series_length - 1)))
    try:
        splitter = TimeSeriesSplit(n_splits=effective_folds)
        folds = list(splitter.split(np.arange(series_length)))
    except ValueError:
        return []
    return folds


def make_fold_datasets(
    X_full: np.ndarray,
    y_full: np.ndarray,
    folds: List[FoldSplit],
    lookback: int,
    horizon: int,
    fallback: Optional[FoldSplit] = None,
) -> List[Tuple[SlidingWindowDataset, SlidingWindowDataset]]:
    """
    为每个折构造 SlidingWindowDataset，对齐 lookback/horizon。
    若某些配置导致折无效，则退化为单一划分。
    """
    datasets: List[Tuple[SlidingWindowDataset, SlidingWindowDataset]] = []
    for train_idx, val_idx in folds:
        train_block = X_full[train_idx]
        val_block = X_full[val_idx]
        train_targets = y_full[train_idx]
        val_targets = y_full[val_idx]
        train_ds = SlidingWindowDataset(train_block, train_targets, lookback=lookback, horizon=horizon)
        val_ds = SlidingWindowDataset(val_block, val_targets, lookback=lookback, horizon=horizon)
        if len(train_ds) == 0 or len(val_ds) == 0:
            continue
        datasets.append((train_ds, val_ds))

    if not datasets and fallback is not None:
        tr_idx, va_idx = fallback
        train_block = X_full[tr_idx]
        val_block = X_full[va_idx]
        train_targets = y_full[tr_idx]
        val_targets = y_full[va_idx]
        train_ds = SlidingWindowDataset(train_block, train_targets, lookback=lookback, horizon=horizon)
        val_ds = SlidingWindowDataset(val_block, val_targets, lookback=lookback, horizon=horizon)
        if len(train_ds) > 0 and len(val_ds) > 0:
            datasets.append((train_ds, val_ds))
    return datasets


def prepare_dataset(site_csv_path: str,
                    target_col: str = "yelvsu",
                    resample_rule: str = None,
                    train_ratio: float = 0.7,
                    val_ratio: float = 0.15):
    df = load_site_timeseries(site_csv_path)
    if resample_rule:
        df = df.resample(resample_rule).mean().dropna()
    df = add_time_features(df)

    assert target_col in df.columns, f"未找到目标列 {target_col}. 可用列: {list(df.columns)}"

    feat_cols = [c for c in df.columns if c != "fubiao_num"]

    y_all = df[target_col].values.astype(np.float32)
    X_all = df[feat_cols].values.astype(np.float32)

    N = len(df)
    if N < 3:
        raise ValueError(f"{site_csv_path} 样本量过少（{N} 条），无法划分训练/验证/测试集")

    n_train = max(1, min(N - 2, int(N * train_ratio)))
    remaining = N - n_train
    desired_val = max(1, int(N * val_ratio))
    n_val = min(desired_val, remaining - 1)
    n_test = N - n_train - n_val
    if n_test < 1:
        raise ValueError(f"{site_csv_path} 样本量无法保证测试集，当前划分：train={n_train}, val={n_val}, total={N}")

    X_tr_raw, y_tr = X_all[:n_train], y_all[:n_train]
    X_v_raw,  y_v  = X_all[n_train:n_train + n_val], y_all[n_train:n_train + n_val]
    X_te_raw, y_te = X_all[n_train + n_val:],       y_all[n_train + n_val:]

    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    X_v  = scaler.transform(X_v_raw)
    X_te = scaler.transform(X_te_raw)

    return (X_tr, y_tr), (X_v, y_v), (X_te, y_te), feat_cols


def try_prepare_dataset(site_csv_path: str,
                        target_col: str = "yelvsu",
                        resample_rule: str = None) -> Dict[str, Any]:
    """
    预加载并划分数据集，便于批量模式判断是否可训练。
    """
    record = {
        "path": site_csv_path,
        "ok": False,
        "error": None,
        "num_samples": 0,
        "data": None,
    }
    try:
        prepared = prepare_dataset(site_csv_path, target_col=target_col, resample_rule=resample_rule)
        (X_tr, _), (X_v, _), (X_te, _), _ = prepared
        total = len(X_tr) + len(X_v) + len(X_te)
        record["ok"] = True
        record["num_samples"] = total
        record["data"] = prepared
    except Exception as exc:
        record["error"] = str(exc)
    return record


def run_supervised_then_rl(site_csv_path: str,
                           out_dir: str = "./outputs",
                           max_rl_iters: int = 5,
                           samples_per_iter: int = 3,
                           horizon: int = 3,
                           val_folds: int = 3,
                           prepared_data: Optional[PreparedData] = None):
    """horizon 为预测步数（多步预测），val_folds 为时间序列交叉验证折数。"""
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    # print(device)

    if prepared_data is None:
        prepared_data = prepare_dataset(site_csv_path, target_col="yelvsu", resample_rule=None)
    (Xtr, ytr), (Xv, yv), (Xte, yte), feat_cols = prepared_data
    d_in = Xtr.shape[1]
    trainval_X = np.concatenate([Xtr, Xv], axis=0)
    trainval_y = np.concatenate([ytr, yv], axis=0)
    fallback_split = (
        np.arange(len(Xtr)),
        np.arange(len(Xtr), len(trainval_X)),
    )
    fold_splits = build_time_fold_indices(len(trainval_X), requested_folds=val_folds)
    if val_folds > 1 and not fold_splits:
        print(f"[Warning] {site_csv_path} 样本量不足以构造 {val_folds} 折交叉验证，退化为单一验证集。")

    policy = GaussianPolicy().to(device)
    pol_opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    baseline = 0.0

    best_overall = {"rmse": float("inf"), "cfg": None, "artifact": None}
    state_repo = {}
    rmse_window = deque(maxlen=max(20, max_rl_iters * samples_per_iter))

    def clamp_lookback(requested: int) -> int:
        """确保每个划分在当前窗口长度下都有足够样本。"""
        def _max_for_split(arr_len: int) -> int:
            return max(32, arr_len - horizon - 1)
        max_allowed = min(
            _max_for_split(len(Xtr)),
            _max_for_split(len(Xv)),
            _max_for_split(len(Xte)),
            _max_for_split(len(trainval_X)),
        )
        return int(max(32, min(requested, max_allowed)))

    def evaluate_with_folds(cfg: TrainConfig, signature):
        fold_pairs = make_fold_datasets(
            trainval_X,
            trainval_y,
            fold_splits,
            lookback=cfg.lookback,
            horizon=cfg.horizon,
            fallback=fallback_split,
        )
        if not fold_pairs:
            raise ValueError(f"{site_csv_path} 无法为窗口={cfg.lookback} horizon={cfg.horizon} 构造有效验证折。")

        fold_rmses = []
        fold_artifacts = []
        for fold_id, (train_ds, val_ds) in enumerate(fold_pairs, start=1):
            val_rmse, artifact = train_one_config(
                train_ds,
                val_ds,
                d_in=d_in,
                cfg=cfg,
                device=device,
            )
            fold_rmses.append(val_rmse)
            fold_artifacts.append(artifact)

        avg_rmse = float(np.mean(fold_rmses))
        best_idx = int(np.argmin(fold_rmses))
        best_artifact = fold_artifacts[best_idx]
        state_repo[signature] = best_artifact["state_dict"]
        return avg_rmse, fold_rmses, best_artifact

    baseline_cfg = TrainConfig(
        lookback=clamp_lookback(256),
        horizon=horizon,
        batch_size=64,
        lr=2e-3,
        weight_decay=5e-4,
        d_model=128,
        nhead=8,
        num_layers=2,
        dim_ff=256,
        dropout=0.15,
        max_epochs=20,
        early_stop_patience=4,
        num_workers=2,
        pin_memory=True,
    )
    baseline_rmse, base_fold_rmses, base_artifact = evaluate_with_folds(
        baseline_cfg,
        signature=(
            baseline_cfg.d_model,
            baseline_cfg.nhead,
            baseline_cfg.num_layers,
            baseline_cfg.dim_ff,
            round(baseline_cfg.dropout, 4),
            baseline_cfg.horizon,
            round(baseline_cfg.weight_decay, 8),
        ),
    )
    rmse_window.append(baseline_rmse)
    baseline_metrics = base_artifact.get("metrics", {"rmse": baseline_rmse, "mae": float("nan"), "corr": float("nan")})
    print(
        "[Baseline] Supervised "
        f"RMSE(avg)={baseline_rmse:.4f} "
        f"MAE={baseline_metrics.get('mae', float('nan')):.4f} "
        f"CORR={baseline_metrics.get('corr', float('nan')):.4f} "
        f"folds={[f'{r:.4f}' for r in base_fold_rmses]} "
        f"using cfg={baseline_cfg}"
    )
    best_overall = {"rmse": baseline_rmse, "cfg": baseline_cfg, "artifact": base_artifact}

    for it in range(1, max_rl_iters + 1):
        print(f"[RL] Iteration {it}/{max_rl_iters}")
        log_probs = []
        rewards = []

        for s in range(1, samples_per_iter + 1):
            params, log_prob = policy.sample()
            log_probs.append(log_prob)
            sampled_lookback = clamp_lookback(params["lookback"])

            cfg = TrainConfig(
                lookback=sampled_lookback,
                horizon=horizon,
                batch_size=128,
                lr=max(1e-5, min(5e-3, params["lr"])),
                weight_decay=max(1e-7, min(5e-4, params.get("weight_decay", 5e-4))),
                d_model=params["d_model"],
                nhead=4 if params["d_model"] % 4 == 0 else 8,
                num_layers=2,
                dim_ff=max(64, params["d_model"] * 2),
                dropout=params["dropout"],
                max_epochs=6,
                early_stop_patience=2,
                num_workers=2,
                pin_memory=True,
            )
            signature = (
                cfg.d_model,
                cfg.nhead,
                cfg.num_layers,
                cfg.dim_ff,
                round(cfg.dropout, 4),
                cfg.horizon,
                round(cfg.weight_decay, 8),
            )
            val_rmse, fold_scores, artifact = evaluate_with_folds(cfg, signature)
            rmse_window.append(val_rmse)
            if len(rmse_window) >= max(5, samples_per_iter):
                recent_vals = np.array(rmse_window, dtype=np.float32)
                mean_recent = float(recent_vals.mean())
                std_recent = float(recent_vals.std()) + 1e-6
                shaped_reward = (mean_recent - val_rmse) / std_recent
            else:
                shaped_reward = (baseline_rmse - val_rmse) / max(baseline_rmse, 1e-6)
            rewards.append(shaped_reward)
            metrics = artifact.get(
                "metrics",
                {"rmse": val_rmse, "mae": float("nan"), "corr": float("nan")},
            )
            print(
                f"  sample {s}: cfg={cfg}  val_RMSE(avg)={val_rmse:.4f} "
                f"val_MAE={metrics.get('mae', float('nan')):.4f} "
                f"val_CORR={metrics.get('corr', float('nan')):.4f} "
                f"folds={[f'{r:.4f}' for r in fold_scores]} "
                f"reward={shaped_reward:.4f} (normalized)"
            )

            if val_rmse < best_overall["rmse"]:
                best_overall = {"rmse": val_rmse, "cfg": cfg, "artifact": artifact}

        rewards_np = np.array(rewards, dtype=np.float32)
        if len(rewards_np) > 1:
            rewards_proc = (rewards_np - rewards_np.mean()) / (rewards_np.std() + 1e-6)
        else:
            rewards_proc = rewards_np
        avg_reward = float(rewards_proc.mean())
        avg_reward_raw = float(rewards_np.mean())
        baseline = 0.9 * baseline + 0.1 * avg_reward if it > 1 else avg_reward
        loss_val = reinforce_step(pol_opt, log_probs, rewards_proc.tolist(), baseline=baseline)
        print(
            f"[RL] iter={it} avg_reward_norm={avg_reward:.4f} avg_reward_raw={avg_reward_raw:.4f} "
            f"baseline={baseline:.4f} policy_loss={loss_val:.4f}"
        )

    best_cfg: TrainConfig = best_overall["cfg"]
    best_val_artifact = best_overall["artifact"]
    best_val_metrics = {}
    if best_val_artifact is not None:
        best_val_metrics = best_val_artifact.get(
            "metrics",
            {"rmse": best_overall["rmse"], "mae": float("nan"), "corr": float("nan")},
        )
    print(
        "Best config:",
        best_cfg,
        "with val metrics:",
        best_val_metrics,
    )

    Xtr_full = np.concatenate([Xtr, Xv], axis=0)
    ytr_full = np.concatenate([ytr, yv], axis=0)
    train_full_ds = SlidingWindowDataset(Xtr_full, ytr_full, lookback=best_cfg.lookback, horizon=best_cfg.horizon)
    test_ds       = SlidingWindowDataset(Xte, yte, lookback=best_cfg.lookback, horizon=best_cfg.horizon)

    best_signature = (
        best_cfg.d_model,
        best_cfg.nhead,
        best_cfg.num_layers,
        best_cfg.dim_ff,
        round(best_cfg.dropout, 4),
        best_cfg.horizon,
        round(best_cfg.weight_decay, 8),
    )
    warm_state = state_repo.get(best_signature)
    test_rmse, artifact = train_one_config(
        train_full_ds, test_ds, d_in=d_in, cfg=best_cfg, device=device, init_state=warm_state
    )
    state_repo[best_signature] = artifact["state_dict"]
    test_metrics = artifact.get(
        "metrics",
        {"rmse": test_rmse, "mae": float("nan"), "corr": float("nan")},
    )
    print(
        f"Test metrics -> RMSE={test_metrics.get('rmse', test_rmse):.4f} "
        f"MAE={test_metrics.get('mae', float('nan')):.4f} "
        f"CORR={test_metrics.get('corr', float('nan')):.4f}"
    )

    torch.save(artifact["model"].state_dict(), os.path.join(out_dir, "best_model.pt"))
    pd.DataFrame(artifact["history"]).to_csv(os.path.join(out_dir, "train_history.csv"), index=False)
    with open(os.path.join(out_dir, "best_config.txt"), "w", encoding="utf-8") as f:
        f.write(str(best_cfg))
    metrics_records = [
        {
            "stage": "validation",
            "rmse": best_val_metrics.get("rmse"),
            "mae": best_val_metrics.get("mae"),
            "corr": best_val_metrics.get("corr"),
        },
        {
            "stage": "test",
            "rmse": test_metrics.get("rmse"),
            "mae": test_metrics.get("mae"),
            "corr": test_metrics.get("corr"),
        },
    ]
    pd.DataFrame(metrics_records).to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    print(f"Artifacts saved to {out_dir}")

    return {
        "site_path": site_csv_path,
        "output_dir": out_dir,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "best_config": best_cfg,
    }


def run_batch_over_directory(data_dir: str,
                             out_root: str,
                             max_rl_iters: int,
                             samples_per_iter: int,
                             horizon: int,
                             val_folds: int,
                             scan_only: bool = False):
    os.makedirs(out_root, exist_ok=True)
    csv_files = sorted(Path(data_dir).glob("*.csv"))
    if not csv_files:
        print(f"[Batch] 未在 {data_dir} 找到CSV文件")
        return []

    scan_log = []
    prepared_cache: Dict[str, PreparedData] = {}
    print("\n[Batch] 预检查各数据集是否可训练...")
    for csv_path in csv_files:
        site_name = csv_path.stem
        record = try_prepare_dataset(str(csv_path))
        status = "ok" if record["ok"] else "fail"
        info = f"N={record['num_samples']}" if record["ok"] else record.get("error")
        print(f"  - {site_name}: {status} ({info})")
        scan_log.append({
            "site": site_name,
            "csv_path": str(csv_path),
            "status": status,
            "info": info,
        })
        if record["ok"]:
            prepared_cache[site_name] = record["data"]
    scan_df = pd.DataFrame(scan_log)
    scan_path = os.path.join(out_root, "scan_summary.csv")
    scan_df.to_csv(scan_path, index=False)
    print(f"[Batch] 数据集扫描结果已保存：{scan_path}")

    if scan_only:
        print("[Batch] scan_only=True，仅执行预检查，不启动训练。")
        return scan_log

    summaries = []
    for csv_path in csv_files:
        site_name = csv_path.stem
        prepared = prepared_cache.get(site_name)
        if prepared is None:
            print(f"[Batch] 跳过 {site_name}: 预检查未通过。")
            continue
        site_out_dir = resolve_out_dir(os.path.join(out_root, site_name))
        print(f"\n===== Processing site: {site_name} ({csv_path}) =====")
        try:
            summary = run_supervised_then_rl(
                str(csv_path),
                out_dir=site_out_dir,
                max_rl_iters=max_rl_iters,
                samples_per_iter=samples_per_iter,
                horizon=horizon,
                val_folds=val_folds,
                prepared_data=prepared,
            )
        except Exception as exc:
            print(f"[Batch] 跳过 {site_name}: {exc}")
            continue
        summary["site_name"] = site_name
        summaries.append(summary)

    rows = []
    for s in summaries:
        val = s.get("val_metrics", {})
        test = s.get("test_metrics", {})
        rows.append({
            "site": s.get("site_name"),
            "csv_path": s.get("site_path"),
            "output_dir": s.get("output_dir"),
            "val_rmse": val.get("rmse"),
            "val_mae": val.get("mae"),
            "val_corr": val.get("corr"),
            "test_rmse": test.get("rmse"),
            "test_mae": test.get("mae"),
            "test_corr": test.get("corr"),
        })

    summary_path = os.path.join(out_root, "batch_summary.csv")
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\n[Batch] Summary saved to {summary_path}")
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='./data_by_code/WZ02.csv', help='单个CSV路径')
    parser.add_argument('--data_dir', type=str, default=None, help='批量模式：遍历目录中所有CSV')
    parser.add_argument('--out', type=str, default='./outputsum/outputs', help='输出目录或根目录')
    parser.add_argument('--iters', type=int, default=4, help='RL 迭代次数')
    parser.add_argument('--samples', type=int, default=6, help='每次迭代采样多少个配置')
    parser.add_argument('--horizon', type=int, default=3, help='预测未来的步数H')
    parser.add_argument('--val_folds', type=int, default=3, help='评估用的时间序列交叉验证折数')
    parser.add_argument('--scan_only', action='store_true', help='仅检查数据集是否可运行，不执行训练')
    args = parser.parse_args()

    set_seed(42)
    if args.data_dir:
        root_out = resolve_out_dir(args.out)
        print(f"[Setup] 批量运行，根目录：{root_out}")
        run_batch_over_directory(
            data_dir=args.data_dir,
            out_root=root_out,
            max_rl_iters=args.iters,
            samples_per_iter=args.samples,
            horizon=args.horizon,
            val_folds=args.val_folds,
            scan_only=args.scan_only,
        )
    else:
        out_dir = resolve_out_dir(args.out)
        print(f"[Setup] Using output directory: {out_dir}")
        run_supervised_then_rl(
            args.csv,
            out_dir=out_dir,
            max_rl_iters=args.iters,
            samples_per_iter=args.samples,
            horizon=args.horizon,
            val_folds=args.val_folds,
            prepared_data=None,
        )
