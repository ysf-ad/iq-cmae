"""Shared training loop and full-state checkpoints for both objectives."""

import json
import math
import os
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from ..data.raw import raw_dataset
from ..models import IQCMAE


def save_checkpoint(root, model, opt, scaler, args, epoch, stats):
    payload = dict(
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        scaler=scaler.state_dict(),
        epoch=epoch,
        args=vars(args),
        train_stats=stats,
        val_stats={},
    )
    temp = root / "checkpoint-last.pth.tmp"
    torch.save(payload, temp)
    temp.replace(root / "checkpoint-last.pth")
    if epoch + 1 == args.epochs or (
        args.save_every and (epoch + 1) % args.save_every == 0
    ):
        numbered = root / f"checkpoint-{epoch}.pth"
        # Replacing the last file on the next epoch keeps prior snapshots intact.
        try:
            numbered.hardlink_to(root / "checkpoint-last.pth")
        except OSError:
            shutil.copyfile(root / "checkpoint-last.pth", numbered)


def _optimizer(model, args):
    if args.recipe != "token-fixed":
        return torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if "bias" in name or "norm" in name else decay).append(param)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))


class _EpochOrder:
    """One seeded permutation per epoch, independent of worker and model RNG."""

    def __init__(self, size, seed):
        self.size = size
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(torch.randperm(self.size, generator=self.generator).tolist())


def train(args):
    device = torch.device(args.device)
    if device.type == "cpu":
        os.environ["CAPC_FORCE_CPU"] = "1"
    root = Path(args.output_dir) if args.output_dir else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.glob("checkpoint-*.pth")):
            raise FileExistsError(
                "Choose a fresh --output_dir to preserve existing checkpoints"
            )
    dataset, _ = raw_dataset(args, "train")
    in_batch = args.recipe != "queue"
    fixed = args.recipe == "token-fixed"
    if in_batch and args.cw and len(dataset) < 2:
        raise ValueError("Contrastive training requires at least two examples")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=not in_batch,
        sampler=_EpochOrder(len(dataset), args.seed) if in_batch else None,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem and device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    steps = len(loader)

    if root:
        (root / "config.json").write_text(json.dumps(vars(args), indent=2))
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model_type = IQCMAE
    if in_batch:
        from ..models.feature import FeatureIQCMAE, TokenModel

        model_type = FeatureIQCMAE if args.recipe == "feature" else TokenModel
    model = model_type(
        args.s,
        args.k,
        mask_ratio=args.mask_ratio,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        fusion_type=args.fusion_type,
    ).to(device)
    opt = _optimizer(model, args)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # The fixed-weight recipe adjusts LR and teacher momentum per epoch.
    units = 1 if fixed else steps
    total = args.epochs * units
    warmup = args.warmup_epochs * units
    for epoch in range(args.epochs):
        losses = []
        for i, batch in enumerate(loader):
            images, targets = batch["image"], batch["teacher_image"]
            step = epoch if fixed else epoch * steps + i
            scale = (
                (step + 1) / warmup
                if step < warmup
                else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
            )
            for group in opt.param_groups:
                group["lr"] = args.lr * scale
            if fixed:
                weight = args.cw
                progress = epoch / args.epochs
            else:
                progress = step / (total - 1) if total > 1 else 1.0
                weight = args.cw * 0.5 * (1 - math.cos(math.pi * progress))
            if in_batch and len(images) == 1:
                # A singleton tail has no in-batch negatives.
                weight = 0.0
            momentum = 1 - (1 - 0.996) * (0.5 * (1 + math.cos(math.pi * progress)))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss, rec, con = model(
                    images.to(device, non_blocking=True),
                    targets.to(device, non_blocking=True),
                    weight,
                    momentum,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Training diverged")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append([loss.item(), rec.item(), con.item()])
        stats = dict(
            zip(
                ("loss", "reconstruction", "contrastive"),
                np.mean(losses, axis=0).tolist(),
            )
        )
        print(epoch + 1, stats, flush=True)
        if root:
            save_checkpoint(root, model, opt, scaler, args, epoch, stats)
