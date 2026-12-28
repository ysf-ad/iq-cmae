"""Feature-decoder routing and checkpoint regression tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from iq_cmae.models.feature import FeatureIQCMAE, TokenEncoder
from iq_cmae.models.checkpoint import load_encoder
from train import parse_args


class FeatureTests(unittest.TestCase):
    def test_recipe(self):
        args = parse_args([])
        self.assertEqual(
            (args.recipe, args.epochs, args.batch_size, args.warmup_epochs),
            ("feature", 30, 32, 10),
        )
        self.assertEqual(vars(args), vars(parse_args(["--recipe", "feature"])))
        self.assertEqual(
            (args.s, args.k, args.cw, args.lr, args.mask_ratio),
            (9, 4, 2.5, 0.00015, 0.75),
        )
        queue = parse_args(["--recipe", "queue"])
        self.assertEqual(
            (queue.recipe, queue.epochs, queue.batch_size, queue.lr),
            ("queue", 30, 32, 0.00015),
        )
        tok = parse_args(["--recipe", "token"])
        self.assertEqual((tok.epochs, tok.batch_size, tok.warmup_epochs), (50, 64, 10))
        fixed = parse_args(["--recipe", "token-fixed", "--epochs", "7"])
        self.assertEqual((fixed.epochs, fixed.lr, fixed.warmup_epochs), (7, 0.0001, 0))

    def test_token_checkpoint(self):
        from iq_cmae.benchmark_iqcmae import encoder_macs

        encoder = TokenEncoder()
        self.assertEqual(encoder_macs(encoder), 3906122112)
        with TemporaryDirectory() as root:
            path = Path(root) / "checkpoint-last.pth"
            weights = {
                "encoder." + name: value for name, value in encoder.state_dict().items()
            }
            torch.save(dict(model=weights, args=dict(s=9, recipe="token")), path)
            restored, _ = load_encoder(root)
            self.assertIsInstance(restored, TokenEncoder)
            self.assertEqual(
                restored.tokens(torch.zeros(1, 6, 224, 224)).shape, (1, 589, 192)
            )

    def test_routes(self):
        model = FeatureIQCMAE(2, 1, depth=5, embed_dim=48)
        enc = model.encoder
        images = torch.randn(3, 6, 224, 224)
        for p, target in zip(enc.parameters(), model.teacher.parameters()):
            self.assertTrue(torch.equal(p, target))
            self.assertFalse(target.requires_grad)
        for k in (1, 2, 3, 0):
            with self.subTest(k=k):
                model.k = k
                model.zero_grad(set_to_none=True)
                total, rec, con = model(images, images)
                torch.testing.assert_close(total, rec + 2.5 * con)
                con.backward()
                self.assertIsNotNone(enc.shared_blocks[-1].attn.qkv.weight.grad)
                self.assertEqual(
                    enc.shared_blocks[0].attn.qkv.weight.grad is None, k == 1
                )
                self.assertEqual(enc.fusion_proj.weight.grad is None, k in (1, 2))
                self.assertEqual(
                    enc.modality_blocks["gaf"][0].attn.qkv.weight.grad is None,
                    k in (1, 2),
                )
                self.assertEqual(
                    enc.patch_embeds["gaf"].proj.weight.grad is None, k != 0
                )
        model.zero_grad(set_to_none=True)
        model.k = 1
        total, rec, con = model(images[:1], None, 0)
        self.assertEqual(con.item(), 0)
        total.backward()
        self.assertIsNotNone(enc.patch_embeds["gaf"].proj.weight.grad)
        self.assertIsNone(model.projector[0].weight.grad)

    def test_reload(self):
        model = FeatureIQCMAE(1, 1, depth=1, embed_dim=48)
        with TemporaryDirectory() as root:
            path = Path(root) / "checkpoint-last.pth"
            cfg = dict(model="feature", s=1, k=1, depth=1, embed_dim=48)
            torch.save(dict(model=model.state_dict(), args=cfg), path)
            encoder, _ = load_encoder(root)
            x = torch.randn(1, 6, 224, 224)
            torch.testing.assert_close(encoder(x), model.encoder.eval()(x))
            self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
