"""Offline regression checks for the public commands and checkpoint schema."""

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch
from train import parse_args
from iq_cmae.models import IQCMAE
from iq_cmae.data.raw import raw_dataset
from iq_cmae.models.checkpoint import load_encoder
from iq_cmae.training.trainer import save_checkpoint
from iq_cmae.probe import score


class Workflows(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual(
            (args.dataset_type, args.s, args.k, args.cw, args.subset_ratio),
            ("ne_data_raw", 9, 4, 2.5, 1.0),
        )

    def test_base_learning_rate(self):
        args = parse_args(["--blr", "0.001", "--batch_size", "64"])
        self.assertAlmostEqual(args.lr, 0.00025)
        self.assertAlmostEqual(parse_args([]).lr, 0.00015)

    def test_disjoint_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source in ("italysig", "ne_data_raw"):
                root = Path(tmp) / source
                args = SimpleNamespace(
                    dataset_type=source,
                    data_path=str(root),
                    seed=42,
                    cache_dir=None,
                    bandwidths=["5 GHz Bandwidth"],
                    subset_ratio=1,
                    modality_mask="all",
                    noise_std=0.6,
                    teacher_noise_snr_db=None,
                    student_noise_std=0.0,
                    student_noise_snr_db=None,
                )
                for label in ("4PSK", "16QAM"):
                    for i in range(20):
                        folder = (
                            root / label / f"sample{i}" / "capture"
                            if source == "italysig"
                            else root / "5GHzBandwidth" / f"{label}_2.5GSyms_75mV"
                        )
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / f"frame_{i}.sigmf-data").touch()
                files = set()
                for split in ("train", "eval_train", "eval_test"):
                    ds, classes = raw_dataset(args, split)
                    self.assertEqual(len(classes), 2)
                    current = {s["file_path"] for s in ds.datasets[0].samples}
                    self.assertFalse(files & current)
                    files.update(current)
                self.assertEqual(len(files), 40)

    def test_full_checkpoint(self):
        model = IQCMAE(shared=1, k=1, depth=1, embed_dim=48, mask_ratio=0.5)
        opt = torch.optim.AdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        args = SimpleNamespace(s=1, k=1, depth=1, embed_dim=48, epochs=2, save_every=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for epoch in range(2):
                save_checkpoint(root, model, opt, scaler, args, epoch, {"loss": 1.0})
            first = torch.load(root / "checkpoint-0.pth", weights_only=True)
            self.assertEqual(first["epoch"], 0)
            self.assertIn("optimizer", first)
            self.assertIn("queue", first["model"])
            self.assertTrue(any(k.startswith("teacher.") for k in first["model"]))
            self.assertTrue(any(k.startswith("decoders.") for k in first["model"]))
            enc, _ = load_encoder(root / "checkpoint-last.pth")
            self.assertFalse(enc.training)
            for key, tensor in enc.state_dict().items():
                self.assertTrue(torch.equal(tensor, model.encoder.state_dict()[key]))
            with self.assertRaises(ValueError):
                load_encoder(root, s=9)

    def test_insufficient_shots(self):
        with self.assertRaises(ValueError):
            score(
                torch.randn(6, 192),
                [0, 1, 0, 1, 0, 1],
                shots=2,
                support_size=2,
            )
