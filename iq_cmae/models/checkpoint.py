"""Load a frozen encoder with the architecture stored at training time."""

from pathlib import Path
import torch
from .iqcmae_model import Encoder


def load_encoder(path, device="cpu", **overrides):
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint-last.pth"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if "model" not in payload or "args" not in payload:
        raise ValueError("Expected a full IQ-CMAE checkpoint with model and args")
    config = dict(payload["args"])
    weights = {
        key.removeprefix("encoder."): value
        for key, value in payload["model"].items()
        if key.startswith("encoder.")
    }
    if not weights:
        raise ValueError("This checkpoint requires the matching earlier architecture")
    for key, value in overrides.items():
        if value is not None and config.get(key, value) != value:
            raise ValueError(f"--{key} conflicts with the saved architecture")
    encoder = Encoder(
        config["s"],
        **{
            key: config[key]
            for key in ("depth", "embed_dim", "num_heads", "fusion_type")
            if key in config
        },
    )
    encoder.load_state_dict(weights, strict=True)
    return encoder.eval().requires_grad_(False).to(device), config
