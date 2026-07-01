import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SoftHGNN2_with_SwinAttention(nn.Module):
    def __init__(self, c, d_k=32, hyper_edge_num=16, dropout=0.1, num_node=65, stage_dims=[96, 192, 384, 768]):
        super().__init__()

        self.edge_proj = nn.Sequential(nn.Linear(c, c), nn.GELU())
        self.node_proj = nn.Sequential(nn.Linear(c, c), nn.GELU())

        self.dropout = nn.Dropout(dropout)
        self.hyper_edge_num = hyper_edge_num
        self.d_k = d_k
        self.group_dim = c // hyper_edge_num

        self.prototype = nn.Parameter(torch.Tensor(hyper_edge_num, d_k))
        nn.init.xavier_uniform_(self.prototype)

        self.token_q_proj = nn.Linear(c, d_k)
        self.token_k_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.group_dim * 12, d_k),
            nn.Unflatten(1, (d_k, 1))
        )

        self.gate = nn.Parameter(torch.Tensor(num_node))
        nn.init.constant_(self.gate, 1.0)

        # 每阶段三个投影器（avg, max, attn）
        self.proj_avg = nn.ModuleList([nn.Linear(dim, c) for dim in stage_dims])
        self.proj_max = nn.ModuleList([nn.Linear(dim, c) for dim in stage_dims])
        self.proj_attn = nn.ModuleList([nn.Linear(dim, c) for dim in stage_dims])

    def process_window_attention(self, attn, token_len):
        B, H, num_win, Ws, _ = attn.shape
        attn = attn.mean(dim=2)  # [B, H, Ws, Ws]
        attn_mean = attn.mean(dim=1)  # [B, Ws, Ws]
        importance = attn_mean.mean(dim=-1, keepdim=True)  # [B, Ws, 1]
        importance = F.interpolate(importance.transpose(1, 2), size=token_len, mode="nearest").transpose(1, 2)
        return importance  # [B, N, 1]

    def forward(self, x_stages, attn_weights_stages):
        x = x_stages[-1]
        Q = self.token_q_proj(x)  # [B, N, d_k]

        contexts = []  # collect 12 context vectors 多阶段构建循环
        for i, (xi, attni) in enumerate(zip(x_stages, attn_weights_stages)):
            B, Ni, Ci = xi.shape

            # avg / max pooling
            avg_i = self.proj_avg[i](xi.mean(dim=1))        # [B, c]
            max_i = self.proj_max[i](xi.max(dim=1)[0])       # [B, c]

            if attni.dim() == 5:
                attn_token_importance = self.process_window_attention(attni, Ni)  # [B, Ni, 1]
            else:
                attn_mean = attni.mean(dim=1)  # [B, Ni, Ni]
                attn_token_importance = attn_mean.mean(dim=2, keepdim=True)  # [B, Ni, 1]

            attn_weighted_i = self.proj_attn[i]((xi * attn_token_importance).sum(dim=1))  # [B, c]

            contexts.extend([avg_i, max_i, attn_weighted_i])  # [B, c] * 3

        context_cat = torch.stack(contexts, dim=1)  # [B, 12, C]

        # === 2. Split and construct ΔP ===
        x_split = torch.chunk(context_cat, self.hyper_edge_num, dim=2)  # [B, 12, C/M] × M
        x_split = torch.cat(x_split, dim=0)  # [B*M, 12, C/M]

        outputs = self.token_k_proj(x_split)  # [B*M, d_k, 1]
        outputs = torch.chunk(outputs.squeeze(2), self.hyper_edge_num, dim=0)  # M个 [B, d_k]
        K = torch.stack(outputs, dim=1) + self.prototype.unsqueeze(0)  # [B, M, d_k]

        # === 3.participation matrix A ===
        A = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(self.d_k)  # [B, N, M]
        A = self.dropout(A)
        A = F.softmax(A, dim=1)

        # === 4. Message Passing V → E → V ===
        He = torch.bmm(A.transpose(1, 2), x)  # V → E
        He = self.edge_proj(He)
        X_new = torch.bmm(A, He)  # E → V
        X_new = self.node_proj(X_new)

        return x + X_new * self.gate.unsqueeze(1).unsqueeze(0) , He ,A

