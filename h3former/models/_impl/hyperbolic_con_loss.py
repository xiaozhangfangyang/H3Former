import torch
import torch.nn as nn
import torch.nn.functional as F

def mobius_add(x, y, c=0.1, eps=1e-5):
    x2 = (x ** 2).sum(dim=-1, keepdim=True)
    y2 = (y ** 2).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c ** 2 * x2 * y2
    return num / denom.clamp(min=eps)

def hyp_distance(x, y, c=0.1, eps=1e-5):
    sqrt_c = torch.sqrt(torch.tensor(c, device=x.device))
    mobius_a = mobius_add(-x, y, c)
    norm = torch.norm(mobius_a, dim=-1, keepdim=False).clamp(min=eps, max=1 - eps)
    dist = (2.0 / sqrt_c) * torch.atanh(sqrt_c * norm)
    return dist

def exp_map_zero(v, c=0.1, eps=1e-5):
    v_norm = v.norm(dim=-1, keepdim=True).clamp(min=eps)
    return torch.tanh((c ** 0.5) * v_norm) * v / ((c ** 0.5) * v_norm)

def compute_mixed_distance(z, c=0.1, lam=1.0):
    z_cos = F.normalize(z, dim=-1)
    z_hyp = exp_map_zero(z, c)
    D_cos = torch.cdist(z_cos, z_cos, p=2)
    D_hyp = hyp_distance(z_hyp.unsqueeze(1), z_hyp.unsqueeze(0), c)
    D_mix = D_cos + lam * D_hyp
    return D_mix

def mixed_contrastive_loss(z, c=0.1, tau=0.1, lam=1.0):
    B = z.size(0)
    if B < 2:
        return torch.tensor(0.0, device=z.device)
    D = compute_mixed_distance(z, c=c, lam=lam)
    pos_indices = [(i, i + 1) for i in range(0, B - 1, 2)]
    loss = 0
    for i, j in pos_indices:
        d_pos = D[i, j]
        d_neg = torch.cat([D[i, :i], D[i, i + 1:]])
        logits = torch.cat([d_pos[None], d_neg])
        logits = -logits / tau
        loss += F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long, device=z.device))
    return loss / len(pos_indices)

def fuse_tree_features(H_list, mode='mean'):
    fused = []
    for H in H_list:  # 每一层 [D]
        fused.append(H)
    return torch.stack(fused, dim=0).mean(dim=0)  # [D]

def get_tree_representations(H_lists_per_sample, mode='mean'):
    return torch.stack([
        fuse_tree_features(H_list, mode=mode) for H_list in H_lists_per_sample
    ], dim=0)

def tree_structure_contrastive_loss(H_list_all_layers, c=0.1, tau=0.1, lam=1.0):
    B = H_list_all_layers[0].size(0)
    H_lists_per_sample = []
    for i in range(B):
        H_sample_i = [H_l[i] for H_l in H_list_all_layers]  # 每层第 i 个样本特征
        H_lists_per_sample.append(H_sample_i)
    tree_reprs = get_tree_representations(H_lists_per_sample)  # [B, D]
    return mixed_contrastive_loss(tree_reprs, c=c, tau=tau, lam=lam)


def hierarchical_aggregate(H, group_size=2, mode='max'):
    """
    H: [batch_size, num_hyperedges, D]，超边特征
    group_size: 每几个合并为一组
    mode: 'mean' or 'max' or 'attention'
    返回：新的 [batch_size, num_hyperedges//group_size, D] 聚合后的特征
    """
    batch_size, num_hyperedges, D = H.shape
    assert num_hyperedges % group_size == 0, "超边数量需能被 group_size 整除"
    H = H.view(batch_size, num_hyperedges // group_size, group_size, D)

    if mode == 'mean':
        return H.mean(dim=2)
    elif mode == 'max':
        return H.max(dim=2).values
    elif mode == 'add':
        return H.sum(dim=2)
    else:
        raise NotImplementedError("暂不支持其它聚合策略")


if __name__ == "__main__":
    B, D, L = 4, 128, 3
    H_list_all_layers = [torch.randn(B, D) for _ in range(L)]

    print(H_list_all_layers.shape)
    # 调用损失函数
    loss = tree_structure_contrastive_loss(
        H_list_all_layers,
        c=0.1, tau=0.05, lam=1.0
    )

    print("✅ 测试通过，Tree Structure Contrastive Loss =", loss.item())
    assert loss.item() > 0 and not torch.isnan(loss), "损失无效或为NaN"