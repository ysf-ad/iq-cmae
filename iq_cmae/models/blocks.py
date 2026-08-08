"""Transformer utilities adapted from the IQ-CMAE experiments.
MAE position embedding utilities adapted from facebookresearch/mae.
Copyright (c) Meta Platforms, Inc. and affiliates. See MAE-LICENSE.
"""

import torch
from torch import nn


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    import numpy as np

    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    import numpy as np

    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    import numpy as np

    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def random_masking(x: torch.Tensor, mask_ratio: float):
    """MAE-style random masking. Returns kept tokens, binary mask over original order, ids_restore, and ids_shuffle."""
    batch_size, num_patches, _ = x.shape

    if mask_ratio <= 0.0:
        mask = torch.zeros(batch_size, num_patches, device=x.device)
        ids_restore = (
            torch.arange(num_patches, device=x.device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        ids_shuffle = ids_restore.clone()
        return x, mask, ids_restore, ids_shuffle

    keep = int(num_patches * (1 - mask_ratio))
    noise = torch.rand(batch_size, num_patches, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :keep]

    x_keep = torch.gather(
        x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, x.shape[2])
    )

    mask = torch.ones(batch_size, num_patches, device=x.device)
    mask[:, :keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_keep, mask, ids_restore, ids_shuffle


def patchify(imgs: torch.Tensor, patch_size: int):
    """Convert images to (B, num_patches, patch_dim)."""
    batch_size, channels, height, width = imgs.shape
    assert height == width and height % patch_size == 0

    grid = height // patch_size
    x = imgs.reshape(batch_size, channels, grid, patch_size, grid, patch_size)
    x = x.permute(0, 2, 4, 3, 5, 1)
    x = x.reshape(batch_size, grid * grid, patch_size * patch_size * channels)
    return x


class PatchEmbed(nn.Module):
    """Simple convolutional patch embedding."""

    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class TransformerBlock(nn.Module):
    """Lightweight Transformer encoder block (batch-first)."""

    def __init__(
        self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(
            self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class MAEDecoderAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MAEDecoderMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MAEDecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MAEDecoderAttention(
            dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=dropout
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = MAEDecoderMLP(dim, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ModalDecoder(nn.Module):
    """Decoder head for a single modality (MAE-style)."""

    def __init__(
        self,
        num_patches: int,
        embed_dim: int,
        decoder_dim: int,
        depth: int,
        heads: int,
        patch_size: int,
        out_chans: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.out_chans = out_chans

        self.proj = nn.Linear(embed_dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        pos_embed = get_2d_sincos_pos_embed(
            decoder_dim, int(num_patches**0.5), cls_token=False
        )
        self.register_buffer(
            "pos_embed", torch.from_numpy(pos_embed).float(), persistent=False
        )
        self.blocks = nn.ModuleList(
            [
                MAEDecoderBlock(decoder_dim, heads, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(
            decoder_dim, patch_size * patch_size * out_chans, bias=True
        )

        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, tokens: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.proj(tokens)
        batch_size, kept, dim = x.shape
        total = ids_restore.size(1)

        mask_tokens = self.mask_token.expand(batch_size, total - kept, dim)
        x_ = torch.cat([x, mask_tokens], dim=1)
        gather_idx = ids_restore.unsqueeze(-1).expand(-1, -1, dim)
        x_ = torch.gather(x_, dim=1, index=gather_idx)
        x_ = x_ + self.pos_embed.unsqueeze(0)[:, :total]

        for blk in self.blocks:
            x_ = blk(x_)
        x_ = self.norm(x_)
        x_ = self.head(x_)
        return x_


class FeatureDecoder(nn.Module):
    """Feature decoder that reconstructs masked token embeddings."""

    def __init__(
        self,
        *,
        num_patches: int,
        embed_dim: int,
        decoder_embed_dim: int,
        decoder_depth: int,
        decoder_num_heads: int,
        mlp_ratio: float,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, decoder_embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=decoder_embed_dim,
                    nhead=decoder_num_heads,
                    dim_feedforward=int(decoder_embed_dim * mlp_ratio),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.norm = nn.LayerNorm(decoder_embed_dim)
        self.proj = nn.Linear(decoder_embed_dim, embed_dim)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.mask_token, std=0.02)
        pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1],
            int(self.num_patches**0.5),
            cls_token=False,
        )
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pos_embed).float())
        nn.init.xavier_uniform_(self.decoder_embed.weight)
        if self.decoder_embed.bias is not None:
            nn.init.zeros_(self.decoder_embed.bias)
        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, tokens: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.decoder_embed(tokens)
        batch_size, kept, dim = x.shape
        total = ids_restore.size(1)

        mask_tokens = self.mask_token.expand(batch_size, total - kept, dim)
        x_ = torch.cat([x, mask_tokens], dim=1)
        gather_idx = ids_restore.unsqueeze(-1).expand(-1, -1, dim)
        x_ = torch.gather(x_, dim=1, index=gather_idx)
        x_ = x_ + self.decoder_pos_embed[:, :total]

        for blk in self.blocks:
            x_ = blk(x_)
        x_ = self.norm(x_)
        x_ = self.proj(x_)
        return x_
