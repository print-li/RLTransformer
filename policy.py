import math
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """正弦时间嵌入模块，用于扩散步的平滑时间编码。"""

    def __init__(self, dim: int = 64):
        super().__init__()
        assert dim % 2 == 0, "time embedding dimension must be even"
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype)
            * (-math.log(10000.0) / max(1, half - 1))
        )
        args = t.unsqueeze(-1) * freq
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class NoisePredictor(nn.Module):
    """简单的 MLP 噪声预测器，参考 DRUM 的 epsilon 网络。"""

    def __init__(self, action_dim: int, hidden_dim: int = 128, time_dim: int = 64):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        in_dim = action_dim + time_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        h = torch.cat([x, t_emb], dim=-1)
        return self.net(h)


class GaussianPolicy(nn.Module):
    """
    基于扩散的策略：通过 DDPM 反向过程采样超参数。
    类名保持不变，保证已有导入不受影响。
    """

    def __init__(self, action_dim: int = 5, n_steps: int = 16, hidden_dim: int = 128):
        super().__init__()
        self.action_dim = action_dim
        self.n_steps = n_steps
        self.eps_model = NoisePredictor(action_dim=action_dim, hidden_dim=hidden_dim)

        beta = torch.linspace(1e-4, 2e-2, steps=n_steps)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        beta_tilde = torch.zeros_like(beta)
        beta_tilde[0] = beta[0]
        for i in range(1, n_steps):
            beta_tilde[i] = beta[i] * (1.0 - alpha_bar[i - 1]) / (1.0 - alpha_bar[i])

        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("beta_tilde", beta_tilde)
        self.register_buffer("sqrt_alpha", torch.sqrt(alpha))
        self.register_buffer("one_over_sqrt_alpha", torch.rsqrt(alpha))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))

    def _device(self):
        return next(self.parameters()).device

    def _predict_mean(self, x_t: torch.Tensor, eps: torch.Tensor, step: int) -> torch.Tensor:
        beta_t = self.beta[step]
        sqrt_alpha_t = self.sqrt_alpha[step]
        sqrt_one_minus = self.sqrt_one_minus_alpha_bar[step]
        mean = self.one_over_sqrt_alpha[step] * (x_t - beta_t / sqrt_one_minus * eps)
        return mean

    def _vector_to_params(self, z: torch.Tensor):
        lr_log = torch.tanh(z[0]) * 2.5 - 4.0
        dropout = torch.sigmoid(z[1]) * 0.5
        d_model_cont = torch.sigmoid(z[2]) * (256 - 32) + 32
        lookback_cont = torch.sigmoid(z[3]) * (512 - 32) + 32
        wd_log = torch.tanh(z[4]) * 1.5 - 5.5
        d_model = int(max(32, min(256, round(d_model_cont.item() / 16) * 16)))
        lookback = int(max(32, min(512, round(lookback_cont.item() / 2) * 2)))
        params = dict(
            lr=float(10 ** lr_log.item()),
            dropout=float(dropout.item()),
            d_model=d_model,
            lookback=lookback,
            weight_decay=float(10 ** wd_log.item()),
        )
        return params

    def sample(self):
        device = self._device()
        x_t = torch.randn(1, self.action_dim, device=device)
        base_dist = torch.distributions.Normal(torch.zeros_like(x_t), torch.ones_like(x_t))
        log_prob = base_dist.log_prob(x_t).sum()

        for step in reversed(range(self.n_steps)):
            t = torch.full((1,), float(step) / self.n_steps, device=device)
            eps = self.eps_model(x_t, t)
            mean = self._predict_mean(x_t, eps, step)

            if step > 0:
                sigma = torch.sqrt(self.beta_tilde[step])
                noise = torch.randn_like(x_t)
                x_prev = mean + sigma * noise
                trans_dist = torch.distributions.Normal(mean, sigma)
                log_prob = log_prob + trans_dist.log_prob(x_prev).sum()
            else:
                x_prev = mean

            x_t = x_prev

        z = x_t.squeeze(0)
        params = self._vector_to_params(z)
        return params, log_prob


def reinforce_step(
    optimizer: torch.optim.Optimizer,
    log_probs,
    rewards,
    baseline: float,
) -> float:
    """
    标准 REINFORCE 更新：将每个采样配置与其奖励一一对应。
    """
    if not log_probs:
        return 0.0
    losses = []
    for lp, r in zip(log_probs, rewards):
        advantage = r - baseline
        losses.append(-(lp * advantage))
    loss = torch.stack(losses).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())
