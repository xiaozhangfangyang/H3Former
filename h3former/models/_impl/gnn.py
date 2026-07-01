# dense_gcn.py
# -*- coding: utf-8 -*-
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

""" Dense GCN layer"""
# 直接按照如下代码调用
# import torch
# from dense_gcn import DenseGCN
#
# # 假设你在 SwinViT 的 forward_features 得到 tokens: [B, N, C]
# tokens = torch.randn(8, 49, 768).cuda()  # 例如 7x7 的最后一层 token     [4*196*1024]
# gcn = DenseGCN(dim=768, depth=1, agg="uniform", residual=True, activation="gelu", dropout=0.1)
#
# tokens = gcn(tokens)  # 仍为 [B, N, C]
# # 后面接 pooling / cls head 即可




def _sym_norm(A: torch.Tensor, eps: float = 1e-6):
    # A: [B, N, N]
    deg = A.sum(-1)  # [B, N]
    D_inv_sqrt = (deg + eps).rsqrt()            # [B, N]
    D_inv_sqrt = torch.diag_embed(D_inv_sqrt)   # [B, N, N]
    return D_inv_sqrt @ A @ D_inv_sqrt          # [B, N, N]


def _row_norm(A: torch.Tensor, eps: float = 1e-6):
    return A / (A.sum(-1, keepdim=True) + eps)

class DenseGCNLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        agg: str = "uniform",
        tau: float = 0.2,
        include_self: bool = True,
        proj: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert agg in ("uniform", "cosine")
        self.dim = dim
        self.agg = agg
        self.tau = tau
        self.include_self = include_self

        self.lin = nn.Linear(dim, dim, bias=True) if proj else nn.Identity()
        self.dropout = nn.Dropout(dropout)

        # 对于 uniform 聚合，如果 N 不变，可缓存归一化邻接
        self._cached_A = None
        self._cached_N = None

    def _build_uniform_A(self, B: int, N: int, device, dtype):
        # 完全图 +（可选）自环
        A = torch.ones(B, N, N, device=device, dtype=dtype)
        if not self.include_self:
            eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
            A = A.masked_fill(eye, 0.0)
        else:

            pass
        # 对称归一化
        A_hat = _sym_norm(A)
        return A_hat

    def _build_cosine_A(self, x: torch.Tensor, mask: Optional[torch.Tensor]):
        # x: [B, N, C]; mask: [B, N]，True 表示要屏蔽
        x_n = F.normalize(x, dim=-1)                  # 归一化特征
        A = torch.einsum('bnc,bmc->bnm', x_n, x_n)    # 余弦相似 [B, N, N]
        if not self.include_self:
            eye = torch.eye(A.shape[-1], device=A.device, dtype=torch.bool).unsqueeze(0)
            A = A.masked_fill(eye, float('-inf'))
        A = A / max(self.tau, 1e-6)
        # mask：不允许从被 mask 的 j 接收
        if mask is not None:
            A = A.masked_fill(mask.unsqueeze(1), float('-inf'))  # 广播到 j 维
        # 行归一化 softmax
        A = torch.softmax(A, dim=-1)
        return A

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        x: [B, N, C]
        mask: Optional[bool Tensor] [B, N]，True 表示该 token 无效（将不被作为邻居聚合）
        """
        B, N, C = x.shape

        if self.agg == "uniform":
            # 允许缓存（当 N 固定且没有 mask 时）
            use_cache = (mask is None) and (self._cached_A is not None) and (self._cached_N == N) \
                        and (self._cached_A.device == x.device) and (self._cached_A.dtype == x.dtype)
            if not use_cache:
                A_hat = self._build_uniform_A(B, N, x.device, x.dtype)
                if mask is None:
                    # 缓存 batch 无关的版本（用 B=1 存一下，前向时再 expand）
                    self._cached_A = A_hat[:1].detach()
                    self._cached_N = N
                else:
                    self._cached_A = None
            else:
                A_hat = self._cached_A.expand(B, -1, -1).contiguous()

            # 如有 mask，重新做一次（不缓存），用行归一化保证数值稳定（简单起见）
            if mask is not None:
                A = torch.ones(B, N, N, device=x.device, dtype=x.dtype)
                if not self.include_self:
                    eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
                    A = A.masked_fill(eye, 0.0)
                # 屏蔽被 mask 的列（邻居 j）
                A = A.masked_fill(mask.unsqueeze(1), 0.0)
                A_hat = _row_norm(A)

        else:  # cosine
            A_hat = self._build_cosine_A(x, mask)

        out = torch.bmm(A_hat, x)    # [B, N, C]
        out = self.lin(out)
        out = self.dropout(out)

        # 可选：将被 mask 的位置清零
        if mask is not None:
            out = out.masked_fill(mask.unsqueeze(-1), 0.0)
        return out


class DenseGCN(nn.Module):
    """
    多层堆叠的简易 Dense-GCN（每层后接激活+Dropout，可选残差）
    """
    def __init__(
        self,
        dim: int,
        depth: int = 1,
        agg: str = "uniform",
        tau: float = 0.2,
        include_self: bool = True,
        residual: bool = True,
        activation: str = "gelu",   # 'relu' | 'gelu' | 'none'
        dropout: float = 0.0,
    ):
        super().__init__()
        act = nn.Identity()
        if activation == "relu":
            act = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()
        self.layers = nn.ModuleList([
            nn.Sequential(
                DenseGCNLayer(dim, agg=agg, tau=tau, include_self=include_self, proj=True, dropout=dropout),
                act
            )
            for _ in range(depth)
        ])
        self.residual = residual

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        for blk in self.layers:
            y = blk[0](x, mask=mask)
            y = blk[1](y)
            x = x + y if self.residual else y
        return x
