import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_site_timeseries(csv_path: str) -> pd.DataFrame:
    """读取时序CSV，时间列 dt_show -> DatetimeIndex，数值列转float，去除缺失。"""
    df = pd.read_csv(csv_path)
    df["dt_show"] = pd.to_datetime(df["dt_show"], errors="coerce")
    df = df.sort_values("dt_show").dropna(subset=["dt_show"]).set_index("dt_show")
    for c in df.columns:
        if c != "fubiao_num":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df

class SlidingWindowDataset(Dataset):
    """把 [N,D] 的序列切成窗口：[t-L, t) -> 预测 [t, t+H) 共 H 步。"""
    def __init__(self, X: np.ndarray, y: np.ndarray, lookback: int, horizon: int):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.lookback = lookback
        self.horizon = horizon
        self.N, self.D = self.X.shape
        self.indices = [t for t in range(lookback, self.N - horizon + 1)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t = self.indices[idx]
        x_win = self.X[t - self.lookback : t]     
        y_target = self.y[t : t + self.horizon]   
        return torch.tensor(x_win), torch.tensor(y_target)