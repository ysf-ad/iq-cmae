"""Feature-decoder IQ-CMAE. MAE initialization and restoration adapted from
facebookresearch/mae, Copyright (c) Meta Platforms, Inc. See MAE-LICENSE.
"""

import copy

import torch
from torch import nn
from torch.nn import functional as F
from timm.models.vision_transformer import Block, PatchEmbed

from .blocks import FeatureDecoder, get_2d_sincos_pos_embed, patchify, random_masking

CHANNELS = {"constellation": 3, "gaf": 2, "spectrogram": 1}


def _position(width, cls=False):
    return torch.tensor(get_2d_sincos_pos_embed(width, 14, cls), dtype=torch.float32)[
        None
    ]


def _blocks(count, width, heads):
    return nn.ModuleList(
        Block(width, heads, 4.0, qkv_bias=True, norm_layer=nn.LayerNorm)
        for _ in range(count)
    )


def _head(width, hidden):
    return nn.Sequential(
        nn.Linear(width, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Linear(hidden, 256, bias=False),
        nn.BatchNorm1d(256, affine=False),
    )


class PixelDecoder(nn.Module):
    """One decoder for the six channels, including a separate loss per view."""

    def __init__(self, width, depth, heads, cls_token):
        super().__init__()
        # The original model initialized a single-stream MAE before replacing
        # its stems and blocks. Preserve its seeded init order, but never train
        # or checkpoint the discarded modules.
        stem = PatchEmbed(224, 16, 6, width)
        trunk = _blocks(depth, width, heads)
        self.proj = nn.Linear(width, 192)
        self.mask_token = nn.Parameter(torch.empty(1, 1, 192))
        self.register_buffer("positions", _position(192, True))
        self.blocks = _blocks(4, 192, 3)
        self.norm = nn.LayerNorm(192)
        self.pred = nn.Linear(192, 16 * 16 * 6)
        nn.init.xavier_uniform_(stem.proj.weight.flatten(1))
        nn.init.normal_(cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        for module in (trunk, self):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(self, tokens, restore, images, mask):
        x = self.proj(tokens)
        missing = self.mask_token.expand(len(x), restore.size(1) + 1 - x.size(1), -1)
        patches = torch.cat([x[:, 1:], missing], 1)
        patches = patches.gather(1, restore.unsqueeze(-1).expand_as(patches))
        x = torch.cat([x[:, :1], patches], 1) + self.positions
        for block in self.blocks:
            x = block(x)
        pred = self.pred(self.norm(x))[:, 1:].reshape(*mask.shape, 256, 6)
        target = patchify(images, 16).reshape_as(pred)
        losses = []
        for a, b in zip(
            pred.split(list(CHANNELS.values()), -1),
            target.split(list(CHANNELS.values()), -1),
        ):
            error = (a - b).square().mean((-2, -1))
            losses.append((error * mask).sum() / mask.sum())
        return torch.stack(losses).sum()


class FeatureEncoder(nn.Module):
    """Mean-pooled inference path, without masking, decoders or teacher."""

    def __init__(
        self,
        shared=9,
        *,
        embed_dim=192,
        depth=12,
        num_heads=3,
        fusion_type="concat",
        cls_token=None,
    ):
        super().__init__()
        if depth < 1 or not 0 <= shared <= depth or (depth - shared) % 3:
            raise ValueError("depth - S must be nonnegative and divisible by 3")
        if fusion_type not in ("concat", "mean", "add"):
            raise ValueError("Expected concat, mean or add")
        self.fusion_type = fusion_type
        self.cls_token = (
            cls_token
            if cls_token is not None
            else nn.Parameter(torch.zeros(1, 1, embed_dim))
        )
        self.register_buffer("positions", _position(embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.patch_embeds = nn.ModuleDict(
            {n: PatchEmbed(224, 16, c, embed_dim) for n, c in CHANNELS.items()}
        )
        self.modality_blocks = nn.ModuleDict(
            {n: _blocks((depth - shared) // 3, embed_dim, num_heads) for n in CHANNELS}
        )
        self.fusion_proj = (
            nn.Linear(3 * embed_dim, embed_dim)
            if fusion_type == "concat"
            else nn.Identity()
        )
        self.shared_blocks = _blocks(shared, embed_dim, num_heads)

    def stems(self, images, keep=None):
        parts = []
        for name, image in zip(CHANNELS, images.split(list(CHANNELS.values()), 1)):
            x = self.patch_embeds[name](image) + self.positions
            if keep is not None:
                x = x.gather(1, keep.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            parts.append(x)
        return parts

    def fuse(self, views, detach_before=None):
        parts = []
        for x, branch in zip(views, self.modality_blocks.values()):
            for i, block in enumerate(branch):
                if i == detach_before:
                    x = x.detach()
                x = block(x)
            parts.append(x)
        if self.fusion_type == "concat":
            x = self.fusion_proj(torch.cat(parts, dim=-1))
        else:
            x = torch.stack(parts).sum(0)
            if self.fusion_type == "mean":
                x = x / 3
        return torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1)

    def tokens(self, images):
        x = self.fuse(self.stems(images))
        for block in self.shared_blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, images):
        return self.tokens(images)[:, 1:].mean(1)

    def routes(self, images, keep, k):
        views = self.stems(images, keep)
        x = self.fuse(views)
        if not k:
            for block in self.shared_blocks:
                x = block(x)
            z = self.norm(x)
            return z, z
        split = len(self.shared_blocks) - k
        if split < 0:
            # For K beyond S the suffix includes private blocks on each path.
            private = len(next(iter(self.modality_blocks.values())))
            y = self.fuse(views, max(0, private + split))
        else:
            for block in self.shared_blocks[:split]:
                x = block(x)
            y = x.detach()
        for block in self.shared_blocks[max(0, split) :]:
            x = block(x)
            y = block(y)
        return self.norm(x), self.norm(y)


class TokenEncoder(FeatureEncoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Match the trial initialization stream, then discard the unused projection.
        if self.fusion_type != "concat":
            raise ValueError("Token fusion requires concat")
        self.fusion_proj = nn.Identity()
        self.fusion_type = "token"

    def fuse(self, views, detach_before=None):
        chunks = []
        for x, branch in zip(views, self.modality_blocks.values()):
            for i, block in enumerate(branch):
                if i == detach_before:
                    x = x.detach()
                x = block(x)
            chunks.append(x)
        return torch.cat([self.cls_token.expand(len(x), -1, -1), *chunks], dim=1)

    @staticmethod
    def pool_views(x):
        # Three sets of visible patches in the same random order.
        avg = x[:, 1:].reshape(x.size(0), 3, -1, x.size(-1)).mean(1)
        return torch.cat([x[:, :1], avg], 1)

    def routes(self, images, keep, k):
        a, b = super().routes(images, keep, k)
        return self.pool_views(a), self.pool_views(b)


class FeatureIQCMAE(nn.Module):
    encoder_type = FeatureEncoder

    def __init__(
        self,
        shared=9,
        k=4,
        *,
        mask_ratio=0.75,
        embed_dim=192,
        depth=12,
        num_heads=3,
        fusion_type="concat",
    ):
        super().__init__()
        if not 0 <= k <= depth or not 0 < int(196 * (1 - mask_ratio)) < 196:
            raise ValueError("Invalid K or mask ratio")
        self.k = k
        self.mask_ratio = mask_ratio
        token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.decoder = PixelDecoder(embed_dim, depth, num_heads, token)
        self.encoder = self.encoder_type(
            shared,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            fusion_type=fusion_type,
            cls_token=token,
        )
        self.projector = _head(embed_dim, 512)
        self.predictor = _head(256, 256)
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        self.target_projector = copy.deepcopy(self.projector).requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            self.feature_decoder = FeatureDecoder(
                num_patches=196,
                embed_dim=embed_dim,
                decoder_embed_dim=192,
                decoder_depth=2,
                decoder_num_heads=3,
                mlp_ratio=4.0,
            )

    @torch.no_grad()
    def update_teacher(self, momentum):
        for online, target in [
            (self.encoder, self.teacher),
            (self.projector, self.target_projector),
        ]:
            params = list(target.parameters())
            torch._foreach_mul_(params, momentum)
            torch._foreach_add_(params, list(online.parameters()), alpha=1 - momentum)

    def forward(self, images, noisy, weight=2.5, momentum=0.996):
        if weight and noisy is None:
            raise ValueError("Contrastive learning requires a teacher view")
        kept, mask, restore, order = random_masking(
            images.new_empty(len(images), 196, 1), self.mask_ratio
        )
        x, y = self.encoder.routes(
            images, order[:, : kept.size(1)], self.k if weight else 0
        )
        rec = self.decoder(x, restore, images, mask)
        if not weight:
            return rec, rec, rec.new_zeros(())
        if self.training:
            self.update_teacher(momentum)
        with torch.no_grad():
            keys = F.normalize(self.target_projector(self.teacher(noisy)), dim=1)
        decoded = self.feature_decoder(y[:, 1:], restore)
        visible = (1 - mask).unsqueeze(-1)
        student = (decoded * visible).sum(1) / visible.sum(1)
        q = F.normalize(self.predictor(self.projector(student)), dim=1)
        logits = (q @ keys.T) / 0.07
        con = F.cross_entropy(logits, torch.arange(len(q), device=q.device))
        return rec + weight * con, rec, con


class TokenModel(FeatureIQCMAE):
    encoder_type = TokenEncoder
