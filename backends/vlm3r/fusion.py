# Adapted from VLM-3R (Apache-2.0).
from torch import nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_clip, d_spatial_encoder, d_attn, num_heads):
        super(CrossAttentionFusion, self).__init__()

        # pre-norm
        self.clip_norm = nn.LayerNorm(d_clip)
        self.spatial_encoder_norm = nn.LayerNorm(d_spatial_encoder)

        # projection
        self.clip_query_proj = nn.Linear(d_clip, d_attn)
        self.spatial_encoder_key_proj = nn.Linear(d_spatial_encoder, d_attn)
        self.spatial_encoder_value_proj = nn.Linear(d_spatial_encoder, d_attn)

        # cross attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_attn, num_heads=num_heads, batch_first=True
        )

        # post-norm
        self.out_norm = nn.LayerNorm(d_attn)

        # projection
        self.out_proj = nn.Linear(d_attn, d_clip)

        # dropout
        self.dropout = nn.Dropout(0.1)

    def forward(self, clip_features, spatial_encoder_features):
        """
        Args:
            clip_features: [B, N, D_clip]
            spatial_encoder_features: [B, N, D_spatial_encoder]
        Returns:
            fused_features: [B, N, D_clip]
        """
        # pre-norm
        clip_features_norm = self.clip_norm(clip_features)  # [B, N, D_clip]
        spatial_encoder_features_norm = self.spatial_encoder_norm(
            spatial_encoder_features
        )  # [B, N, D_spatial_encoder]

        # projection to D_attn dimension
        clip_query_proj = self.clip_query_proj(clip_features_norm)  # [B, N, D_attn]
        spatial_encoder_key_proj = self.spatial_encoder_key_proj(
            spatial_encoder_features_norm
        )  # [B, N, D_attn]
        spatial_encoder_value_proj = self.spatial_encoder_value_proj(
            spatial_encoder_features_norm
        )  # [B, N, D_attn]

        # cross attention
        fused_features, attn_weights = self.cross_attention(
            query=clip_query_proj, key=spatial_encoder_key_proj, value=spatial_encoder_value_proj
        )

        # projection to D_clip dimension
        fused_features = self.out_proj(fused_features)  # [B, N_clip, D_clip]

        # residual connection and dropout
        fused_features = self.out_norm(fused_features)
        fused_features = fused_features + clip_features  # [B, N_clip, D_clip]
        fused_features = self.dropout(fused_features)

        return fused_features, attn_weights
