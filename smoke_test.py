"""Check the default model without a dataset or GPU."""
import torch
from iq_cmae.models import FeatureIQCMAE


def test_model():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = FeatureIQCMAE()
    x = torch.randn(2, 6, 224, 224)
    total, rec, con = model(x, x + 0.1 * torch.randn_like(x))
    assert torch.isfinite(torch.stack([total, rec, con])).all()
    total.backward()
    assert model.encoder.fusion_proj.weight.grad is not None
    with torch.no_grad():
        assert model.encoder.eval()(x).shape == (2, 192)


if __name__ == "__main__":
    test_model()
    print("IQ-CMAE forward, backward and inference checks passed.")
