# dense_gcn_with_edges.py
# -*- coding: utf-8 -*-
from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sym_norm(A: torch.Tensor, eps: float = 1e-6):
    deg = A.sum(-1)  # [B, N]
    D_inv_sqrt = (deg + eps).rsqrt()  # [B, N]
    D_inv_sqrt = torch.diag_embed(D_inv_sqrt)  # [B, N, N]
    return D_inv_sqrt @ A @ D_inv_sqrt  # [B, N, N]


def _row_norm(A: torch.Tensor, eps: float = 1e-6):
    return A / (A.sum(-1, keepdim=True) + eps)


class DenseGCNLayerWithEdges(nn.Module):
    def __init__(
            self,
            dim: int,
            agg: str = "uniform",
            tau: float = 0.2,
            include_self: bool = True,
            proj: bool = True,
            dropout: float = 0.0,
            return_edges: bool = False,  # 新增：是否返回边信息
    ):
        super().__init__()
        assert agg in ("uniform", "cosine")
        self.dim = dim
        self.agg = agg
        self.tau = tau
        self.include_self = include_self
        self.return_edges = return_edges

        self.lin = nn.Linear(dim, dim, bias=True) if proj else nn.Identity()
        self.dropout = nn.Dropout(dropout)

        self._cached_A = None
        self._cached_N = None

    def _build_uniform_A(self, B: int, N: int, device, dtype):
        A = torch.ones(B, N, N, device=device, dtype=dtype)
        if not self.include_self:
            eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
            A = A.masked_fill(eye, 0.0)
        A_hat = _sym_norm(A)
        return A, A_hat  # 返回原始A和归一化后的A_hat

    def _build_cosine_A(self, x: torch.Tensor, mask: Optional[torch.Tensor]):
        x_n = F.normalize(x, dim=-1)
        A = torch.einsum('bnc,bmc->bnm', x_n, x_n)  # 原始相似度矩阵
        A_raw = A.clone()  # 保存原始相似度

        if not self.include_self:
            eye = torch.eye(A.shape[-1], device=A.device, dtype=torch.bool).unsqueeze(0)
            A = A.masked_fill(eye, float('-inf'))

        A = A / max(self.tau, 1e-6)

        if mask is not None:
            A = A.masked_fill(mask.unsqueeze(1), float('-inf'))

        A_hat = torch.softmax(A, dim=-1)
        return A_raw, A_hat  # 返回原始相似度和归一化后的邻接矩阵

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[
        torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        返回: (输出特征, 边信息字典)
        边信息包含:
          - adjacency: 归一化邻接矩阵 [B, N, N]
          - similarity: 原始相似度矩阵（cosine模式）[B, N, N]
          - edge_weights: 边权重统计信息
        """
        B, N, C = x.shape
        edge_info = None

        if self.agg == "uniform":
            use_cache = (mask is None) and (self._cached_A is not None) and (self._cached_N == N) \
                        and (self._cached_A.device == x.device) and (self._cached_A.dtype == x.dtype)

            if not use_cache:
                A, A_hat = self._build_uniform_A(B, N, x.device, x.dtype)
                if mask is None:
                    self._cached_A = A_hat[:1].detach()
                    self._cached_N = N
            else:
                A_hat = self._cached_A.expand(B, -1, -1).contiguous()
                A = torch.ones_like(A_hat)  # 对于uniform，原始A是全1矩阵

            if mask is not None:
                A = torch.ones(B, N, N, device=x.device, dtype=x.dtype)
                if not self.include_self:
                    eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
                    A = A.masked_fill(eye, 0.0)
                A = A.masked_fill(mask.unsqueeze(1), 0.0)
                A_hat = _row_norm(A)

        else:  # cosine
            A, A_hat = self._build_cosine_A(x, mask)

        # 保存边信息
        if self.return_edges:
            edge_info = {
                'adjacency': A_hat.detach(),  # 归一化邻接矩阵
                'similarity': A.detach() if self.agg == "cosine" else None,  # 原始相似度
                'edge_stats': {
                    'mean_weight': A_hat.mean().item(),
                    'max_weight': A_hat.max().item(),
                    'min_weight': A_hat.min().item(),
                    'sparsity': (A_hat < 1e-6).float().mean().item()  # 稀疏度
                }
            }

        out = torch.bmm(A_hat, x)
        out = self.lin(out)
        out = self.dropout(out)

        if mask is not None:
            out = out.masked_fill(mask.unsqueeze(-1), 0.0)

        return out, edge_info


class DenseGCNWithEdges(nn.Module):
    """
    支持边信息保留的Dense-GCN
    """

    def __init__(
            self,
            dim: int,
            depth: int = 1,
            agg: str = "uniform",
            tau: float = 0.2,
            include_self: bool = True,
            residual: bool = True,
            activation: str = "gelu",
            dropout: float = 0.0,
            return_edges: bool = False,  # 是否返回边信息
            return_all_layers_edges: bool = False,  # 是否返回所有层的边信息
    ):
        super().__init__()
        act = nn.Identity()
        if activation == "relu":
            act = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'gcn': DenseGCNLayerWithEdges(
                    dim, agg=agg, tau=tau, include_self=include_self,
                    proj=True, dropout=dropout, return_edges=return_edges
                ),
                'act': act
            })
            for _ in range(depth)
        ])
        self.residual = residual
        self.return_edges = return_edges
        self.return_all_layers_edges = return_all_layers_edges

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[list]]:
        """
        返回: (输出特征, 各层的边信息列表)
        """
        all_edges_info = [] if self.return_all_layers_edges else None

        for i, blk in enumerate(self.layers):
            residual = x
            y, edge_info = blk['gcn'](x, mask=mask)
            y = blk['act'](y)
            x = residual + y if self.residual else y

            # 收集边信息
            if self.return_all_layers_edges and edge_info is not None:
                layer_edges = {
                    'layer': i,
                    'adjacency': edge_info['adjacency'],
                    'similarity': edge_info['similarity'],
                    'stats': edge_info['edge_stats']
                }
                all_edges_info.append(layer_edges)

        if self.return_edges and not self.return_all_layers_edges:
            # 只返回最后一层的边信息
            _, last_edge_info = self.layers[-1]['gcn'](x, mask=mask)
            return x, last_edge_info
        else:
            return x, all_edges_info