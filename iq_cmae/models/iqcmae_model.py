"""IQ-CMAE with a constant-length shared sequence."""

import copy
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import (
    FeatureDecoder,
    ModalDecoder,
    PatchEmbed,
    TransformerBlock,
    patchify,
    random_masking,
)

VIEWS = {"constellation": 3, "gaf": 2, "spectrogram": 1}


class Encoder(nn.Module):
    """Mean-pool visible patch tokens into one vector per example."""

    def __init__(
        self, shared=9, *, embed_dim=192, depth=12, num_heads=3, fusion_type="concat"
    ):
        super().__init__()
        if depth < 1 or not 0 <= shared <= depth or (depth - shared) % 3:
            raise ValueError("depth - S must be nonnegative and divisible by three")
        if fusion_type not in ("concat", "mean", "add"):
            raise ValueError("Unknown fusion type")
        self.fusion_type = fusion_type
        self.patch_embeds = nn.ModuleDict(
            {n: PatchEmbed(224, 16, c, embed_dim) for n, c in VIEWS.items()}
        )
        self.pos_embeds = nn.ParameterDict(
            {n: nn.Parameter(torch.zeros(1, 196, embed_dim)) for n in VIEWS}
        )
        self.modality_blocks = nn.ModuleDict(
            {
                n: nn.ModuleList(
                    TransformerBlock(embed_dim, num_heads)
                    for _ in range((depth - shared) // 3)
                )
                for n in VIEWS
            }
        )
        self.shared_blocks = nn.ModuleList(
            TransformerBlock(embed_dim, num_heads) for _ in range(shared)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Preserve the training initialization stream for the shared comparison.
        with torch.random.fork_rng(devices=[]):
            self.fusion_proj = (
                nn.Linear(3 * embed_dim, embed_dim)
                if fusion_type == "concat"
                else nn.Identity()
            )

    def tokens(self, images, keep=None):
        if images.shape[1:] != (6, 224, 224):
            raise ValueError("Expected a batch of six-channel 224 by 224 images")
        views = []
        for name, image in zip(VIEWS, images.split(list(VIEWS.values()), 1)):
            x = self.patch_embeds[name](image) + self.pos_embeds[name]
            if keep is not None:
                x = x.gather(1, keep.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            for block in self.modality_blocks[name]:
                x = block(x)
            views.append(x)
        if self.fusion_type == "concat":
            x = self.fusion_proj(torch.cat(views, dim=2))
        else:
            x = torch.stack(views).sum(0)
            if self.fusion_type == "mean":
                x = x / len(views)
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1)
        for block in self.shared_blocks:
            x = block(x)
        return x[:, 1:]

    def forward(self, images):
        return self.tokens(images).mean(1)

    @contextmanager
    def contrastive_prefix(self, k):
        # Freeze block weights while leaving the path to embeddings and fusion open.
        if k == 0:
            yield
            return
        # K counts backwards on each path. It can cross the fusion point.
        keep_private = max(0, k - len(self.shared_blocks))
        layers = list(self.shared_blocks[:-k])
        for branch in self.modality_blocks.values():
            layers.extend(branch[:max(0, len(branch) - keep_private)])
        params = [p for m in layers for p in m.parameters() if p.requires_grad]
        try:
            for p in params:
                p.requires_grad_(False)
            yield
        finally:
            for p in params:
                p.requires_grad_(True)


def head(width, hidden):
    return nn.Sequential(
        nn.Linear(width, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(inplace=True),
        nn.Linear(hidden, 256),
    )


def normalize_patches(x):
    return (x - x.mean(-1, keepdim=True)) / (x.var(-1, keepdim=True) + 1e-6) ** 0.5


class IQCMAE(nn.Module):
    """Full training model with student, teacher, decoders and negative queue."""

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
        if k < 0 or k > depth:
            raise ValueError("K must be between zero and depth")
        if not 0 < int(196 * (1 - mask_ratio)) < 196:
            raise ValueError("Mask must leave both visible and hidden patches")
        self.mask_ratio = mask_ratio
        self.k = k
        config = dict(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            fusion_type=fusion_type,
        )
        self.encoder = Encoder(shared, **config)
        self.teacher = Encoder(shared, **config)
        self.decoders = nn.ModuleDict(
            {
                n: ModalDecoder(
                    num_patches=196,
                    embed_dim=embed_dim,
                    decoder_dim=192,
                    depth=4,
                    heads=3,
                    patch_size=16,
                    out_chans=c,
                    mlp_ratio=4.0,
                )
                for n, c in VIEWS.items()
            }
        )
        self.feature_decoder = FeatureDecoder(
            num_patches=196,
            embed_dim=embed_dim,
            decoder_embed_dim=192,
            decoder_depth=2,
            decoder_num_heads=3,
            mlp_ratio=4.0,
        )
        self.projector = head(embed_dim, 384)
        self.target_projector = head(embed_dim, 384)
        self.predictor = head(256, 256)
        self.teacher.load_state_dict(self.encoder.state_dict())
        self.teacher.requires_grad_(False)
        self.target_projector.load_state_dict(self.projector.state_dict())
        self.target_projector.requires_grad_(False)
        self.register_buffer("queue", F.normalize(torch.randn(256, 8192), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        # The archived runs initialized student and teacher positions independently.
        for n in VIEWS:
            for net in (self.encoder, self.teacher):
                nn.init.normal_(net.pos_embeds[n], std=0.02)
        for net in (self.encoder, self.teacher):
            nn.init.normal_(net.cls_token, std=0.02)
        with torch.random.fork_rng(devices=[]):
            self.encoder.fusion_proj = (
                nn.Linear(3 * embed_dim, embed_dim)
                if fusion_type == "concat"
                else nn.Identity()
            )
        self.teacher.fusion_proj = copy.deepcopy(
            self.encoder.fusion_proj
        ).requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, momentum):
        for src, dst in [
            (self.encoder, self.teacher),
            (self.projector, self.target_projector),
        ]:
            for (name, p), q in zip(src.named_parameters(), dst.parameters()):
                if name.startswith("fusion_proj."):
                    q.mul_(momentum).add_(p, alpha=1 - momentum)
                else:
                    q.copy_(q * momentum + p * (1 - momentum))

    @torch.no_grad()
    def enqueue(self, keys):
        keys = F.normalize(keys, dim=1)
        ptr = int(self.queue_ptr)
        size = self.queue.size(1)
        first = min(len(keys), size - ptr)
        self.queue[:, ptr : ptr + first] = keys[:first].T
        if first < len(keys):
            self.queue[:, : len(keys) - first] = keys[first:].T
        self.queue_ptr[0] = (ptr + len(keys)) % size

    def forward(self, images, noisy, weight=2.5, momentum=0.996):
        # A single permutation keeps the three patch grids aligned.
        kept, mask, restore, order = random_masking(
            images.new_empty(len(images), 196, 1), self.mask_ratio
        )
        keep = order[:, : kept.size(1)]
        x = self.encoder.tokens(images, keep)
        y = x
        if weight and self.k:
            with self.encoder.contrastive_prefix(self.k):
                y = self.encoder.tokens(images, keep)
        rec = 0.0
        for name, img in zip(VIEWS, images.split(list(VIEWS.values()), 1)):
            prediction = self.decoders[name](x, restore)
            err = normalize_patches(prediction) - normalize_patches(patchify(img, 16))
            rec = rec + (err.square().mean(-1) * mask).sum()
        rec = rec / (mask.sum() * len(VIEWS))
        if not weight:
            return rec, rec, rec.new_zeros(())
        visible = 1 - mask
        # Keep the three feature-decoder calls used in the measured training path.
        vectors = []
        for _ in VIEWS:
            z = self.feature_decoder(y, restore)
            vectors.append(
                (z * visible.unsqueeze(-1)).sum(1) / visible.sum(1, keepdim=True)
            )
        q = self.predictor(self.projector(torch.stack(vectors, 1).mean(1)))
        with torch.no_grad():
            if self.training:
                self.update_teacher(momentum)
            v = self.teacher(noisy)
            key = self.target_projector(torch.stack([v] * 3, 1).mean(1))
        q = F.normalize(q, dim=1)
        pos = torch.einsum("nc,nc->n", q, F.normalize(key, dim=1)).unsqueeze(1)
        neg = torch.einsum("nc,ck->nk", q, self.queue.detach().clone())
        logits = torch.cat([pos, neg], 1) / 0.07
        con = F.cross_entropy(
            logits, torch.zeros(len(images), device=images.device, dtype=torch.long)
        )
        if self.training:
            self.enqueue(key)
        return rec + weight * con, rec, con
