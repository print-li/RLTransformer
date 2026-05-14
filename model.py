import math
import torch 
from torch import nn 

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1080):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(1080) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe)

    def forward(self, x): 
        L = x.size(1)
        return x + self.pe[:, :L, :]

class TimeSeriesTransformer(nn.Module):
    def __init__(self, d_in: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1, out_horizon: int = 1):
        """
        out_horizon: 预测未来步数 H
        """
        super().__init__()
        assert d_model % nhead == 0
        self.out_horizon = out_horizon

        self.input_proj = nn.Linear(d_in, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead,
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.encoder_pos = PositionalEncoding(d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.decoder_pos = PositionalEncoding(d_model, max_len=out_horizon)

        self.decoder_queries = nn.Parameter(torch.randn(1, out_horizon, d_model))
        self.value_embed = nn.Linear(1, d_model)
        tgt_mask = torch.triu(torch.ones(out_horizon, out_horizon), diagonal=1)
        tgt_mask = tgt_mask.masked_fill(tgt_mask == 1, float('-inf'))
        self.register_buffer("tgt_mask", tgt_mask)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1), 
        )

    def forward(self, x, future_targets=None, teacher_forcing_prob: float = 0.0, train_mode: bool = False): 
        # 编码历史窗口
        memory = self.input_proj(x)
        memory = self.encoder_pos(memory)
        memory = self.encoder(memory)

        # 解码未来H步：自回归循环=
        bsz = memory.size(0)
        hist_steps = memory.size(1)
        if hist_steps >= self.out_horizon:
            tgt_seed = memory[:, -self.out_horizon:, :]
        else:
            repeat_factor = math.ceil(self.out_horizon / max(1, hist_steps))
            tgt_seed = memory.repeat(1, repeat_factor, 1)[:, -self.out_horizon:, :]
        outputs = []
        tgt_tokens = []
        last_pred = None
        device = x.device
        for step in range(self.out_horizon):
            query_base = self.decoder_queries[:, step:step+1, :].expand(bsz, -1, -1)
            token = tgt_seed[:, step:step+1, :] + query_base
            if step == 0:
                pass
            else:
                if train_mode and future_targets is not None and teacher_forcing_prob > 0:
                    tf_mask = (torch.rand(bsz, 1, device=device) < teacher_forcing_prob).float()
                    forced_vals = future_targets[:, step-1:step]
                    prev_vals = last_pred if last_pred is not None else forced_vals
                    value = tf_mask * forced_vals + (1 - tf_mask) * prev_vals
                else:
                    if last_pred is not None:
                        value = last_pred
                    elif future_targets is not None:
                        value = future_targets[:, step-1:step]
                    else:
                        value = torch.zeros(bsz, 1, device=device)
                token = token + self.value_embed(value.unsqueeze(-1))
            token = self.decoder_pos(token)
            tgt_tokens.append(token)
            tgt = torch.cat(tgt_tokens, dim=1)
            mask = self.tgt_mask[:tgt.size(1), :tgt.size(1)]
            dec_out = self.decoder(tgt=tgt, memory=memory, tgt_mask=mask)
            step_out = self.head(dec_out[:, -1, :])  # [B, 1]
            outputs.append(step_out)
            last_pred = step_out

        out = torch.cat(outputs, dim=1)
        return out
