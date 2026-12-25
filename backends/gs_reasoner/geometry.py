# Adapted for inference from GS-Reasoner (Apache-2.0).
import math

import torch
from torch import nn


class PositionEmbeddingSine3D(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, embedding_size, temperature=10000, n_points=1):
        super(PositionEmbeddingSine3D, self).__init__()
        self.embedding_size = embedding_size
        self.temperature = temperature
        self.n_points = n_points

    def forward(self, x):
        num_feats = self.embedding_size // (3 * self.n_points)

        if self.n_points > 1:
            x = x.flatten(1, 2)
        B, N, _ = x.shape

        dim_t = torch.arange(num_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / num_feats)

        pos_x = x[:, :, 0][..., None] / dim_t
        pos_y = x[:, :, 1][..., None] / dim_t
        pos_z = x[:, :, 2][..., None] / dim_t
        if num_feats % 2 != 0:
            pos_x = torch.cat([pos_x, torch.zeros(B, N, 1).to(pos_x.device)], dim=-1)
            pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(
                2
            )[..., :-1]
            pos_y = torch.cat([pos_y, torch.zeros(B, N, 1).to(pos_y.device)], dim=-1)
            pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(
                2
            )[..., :-1]
            pos_z = torch.cat([pos_z, torch.zeros(B, N, 1).to(pos_z.device)], dim=-1)
            pos_z = torch.stack((pos_z[:, :, 0::2].sin(), pos_z[:, :, 1::2].cos()), dim=3).flatten(
                2
            )[..., :-1]
        else:
            pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(
                2
            )
            pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(
                2
            )
            pos_z = torch.stack((pos_z[:, :, 0::2].sin(), pos_z[:, :, 1::2].cos()), dim=3).flatten(
                2
            )

        pos = torch.cat([pos_x, pos_y, pos_z], dim=2)
        if self.n_points > 1:
            pos = pos.view(B, N // self.n_points, self.n_points * 3 * num_feats)

        out = torch.zeros(
            (B, N // self.n_points, self.embedding_size), dtype=x.dtype, device=x.device
        )
        out[:, :, : pos.shape[2]] = pos

        return out


class PointNet(nn.Module):
    def __init__(self, input_dim, output_dim, use_xyz=False):
        super().__init__()
        self.use_xyz = use_xyz
        self.input_dim = input_dim + 3 if use_xyz else input_dim
        self.output_dim = output_dim
        self.mlp = nn.Linear(self.input_dim, self.output_dim)

        temperature = 0.1
        self.logit_scale = nn.Parameter(torch.tensor(1 / temperature).log())

    def forward(self, feature, xyz=None, pooling_strategy="max"):
        """
        Args:
            feature: (B, ..., K, feat_dim)
            xyz: (B, ..., K, 3)
        return:
            torch.tensor: (B, N, out_dim)
        """

        if self.use_xyz and xyz is not None:
            norm_xyz = xyz - torch.mean(xyz, dim=-2, keepdim=True)
            feature = torch.cat([feature, norm_xyz], dim=-1)

        out_feat = self.mlp(feature)

        if pooling_strategy == "max":
            out_feat = torch.max(out_feat, dim=-2)[0]
        elif pooling_strategy == "average":
            out_feat = torch.mean(out_feat, dim=-2)[0]

        return out_feat


class CrossAttnFusion(nn.Module):
    def __init__(self, semantic_feat_dim, spatial_feat_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.semantic_feat_dim = semantic_feat_dim
        self.spatial_feat_dim = spatial_feat_dim
        self.num_heads = num_heads
        self.head_dim = spatial_feat_dim // num_heads

        assert spatial_feat_dim % num_heads == 0, "spatial_feat_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(semantic_feat_dim, spatial_feat_dim, bias=False)
        self.k_proj = nn.Linear(spatial_feat_dim, spatial_feat_dim, bias=False)
        self.v_proj = nn.Linear(spatial_feat_dim, spatial_feat_dim, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, semantic_feat, spatial_feat):
        """
        Args:
            semantic_feat: [..., 1, semantic_feat_dim] - query features
            spatial_feat: [..., n, spatial_feat_dim] - key and value features

        Returns:
            fused_feat: [..., spatial_feat_dim] - weighted spatial features
        """
        *batch_dims, seq_len_semantic, semantic_dim = semantic_feat.shape
        *batch_dims, seq_len_spatial, spatial_dim = spatial_feat.shape

        q = self.q_proj(semantic_feat)  # [..., 1, spatial_feat_dim]
        k = self.k_proj(spatial_feat)  # [..., n, spatial_feat_dim]
        v = self.v_proj(spatial_feat)  # [..., n, spatial_feat_dim]

        q = q.view(*batch_dims, seq_len_semantic, self.num_heads, self.head_dim)
        k = k.view(*batch_dims, seq_len_spatial, self.num_heads, self.head_dim)
        v = v.view(*batch_dims, seq_len_spatial, self.num_heads, self.head_dim)

        q = q.transpose(-3, -2)  # [..., num_heads, 1, head_dim]
        k = k.transpose(-3, -2)  # [..., num_heads, n, head_dim]
        v = v.transpose(-3, -2)  # [..., num_heads, n, head_dim]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        attn_weights = torch.softmax(scores, dim=-1)  # [..., num_heads, 1, n]
        attn_weights = self.dropout(attn_weights)

        attended = torch.matmul(attn_weights, v)

        attended = attended.transpose(-3, -2)  # [..., 1, num_heads, head_dim]
        attended = attended.contiguous().view(*batch_dims, spatial_dim)

        output = attended

        return output
