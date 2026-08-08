"""CPU tests for the public Orange training and inference paths."""

import unittest

import torch

from iq_cmae.models import IQCMAE, Encoder
from iq_cmae.probe import score


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.rand(2, 6, 224, 224)

    def test_inference(self):
        for shared in (9, 12):
            encoder = Encoder(shared).eval()
            lengths = []
            for block in encoder.shared_blocks:
                block.register_forward_pre_hook(
                    lambda m, args: lengths.append(args[0].size(1))
                )
            with torch.no_grad():
                self.assertEqual(encoder(self.x).shape, (2, 192))
            self.assertEqual(lengths, [197] * shared)
            self.assertEqual(
                sum(map(len, encoder.modality_blocks.values())) + shared, 12
            )

    def test_gradient_routing(self):
        for k in (0, 4):
            model = IQCMAE(k=k)
            _, _, loss = model(self.x, self.x)
            loss.backward()

            def active(module):
                return any(
                    p.grad is not None and p.grad.abs().sum().item() > 0
                    for p in module.parameters()
                )

            self.assertEqual(
                [active(m) for m in model.encoder.shared_blocks],
                [False] * 5 + [True] * 4 if k else [True] * 9,
            )
            self.assertEqual(active(model.encoder.modality_blocks), k == 0)
            self.assertTrue(active(model.encoder.patch_embeds))
            self.assertTrue(active(model.encoder.fusion_proj))
            self.assertFalse(active(model.decoders))
            self.assertFalse(active(model.teacher))
            self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))

    def test_reconstruction(self):
        model = IQCMAE()
        total, rec, con = model(self.x, None, 0)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(total.item(), rec.item())
        self.assertEqual(con.item(), 0)
        rec.backward()
        self.assertTrue(all(p.grad is not None for p in model.encoder.parameters()))

    def test_paired_probe(self):
        y = [0, 1] * 12
        x = torch.randn(24, 192)
        self.assertEqual(
            score(x, y, shots=5, support_size=16), score(x, y, shots=5, support_size=16)
        )
