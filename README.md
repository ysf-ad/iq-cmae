# IQ-CMAE: Multi-Modal Contrastive Masked Autoencoder for IQ-Based Signal Classification

[IEEE Xplore](https://ieeexplore.ieee.org/document/11713348) · [DOI 10.1109/TNNLS.2026.3728415](https://doi.org/10.1109/TNNLS.2026.3728415) · [Interactive blog](https://yousifaldakoki.com/blog/iq-cmae) · [Cite](#citation) · [BibTeX](CITATION.bib)

IQ-CMAE learns to classify modulation, bandwidth and transmit power from three views of the same I/Q recording. It combines masked reconstruction and contrastive learning to pretrain a vision transformer on unlabeled signals.

![IQ-CMAE architecture showing the three signal representations, teacher and student pretraining, and classification with a frozen encoder](docs/architecture.png)

[Installation](#installation) · [Training](#training) · [Evaluation](#evaluation) · [Latency benchmarks](#latency-benchmarks)

## Installation

Use Python 3.11–3.13 and PyTorch 2.7.0 for your device. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

## Training

### IQ-CMAE with mid-fusion

Pretrain on the 5 GHz band with nine shared blocks (`S = 9`) and contrastive gradients through the last four shared blocks (`K = 4`).

```bash
python train.py \
  --bandwidths "5 GHz Bandwidth" \
  --s 9 --k 4 --cw 2.5 \
  --epochs 30 --batch_size 32 \
  --output_dir outputs/mid --save_every 0
```

### Reconstruction-only baseline

Keep the same fusion point and training schedule. Set the contrastive loss weight to zero.

```bash
python train.py \
  --bandwidths "5 GHz Bandwidth" \
  --s 9 --cw 0 \
  --epochs 30 --batch_size 32 \
  --output_dir outputs/reconstruction --save_every 0
```

Use a fresh output directory for each run. Both examples save the full training state to `checkpoint-last.pth` and keep a numbered checkpoint for the final epoch.

| Training option | Default | Purpose |
| --- | --- | --- |
| `--recipe` | `feature` | Feature fusion with in-batch negatives. Use `queue` for queued negatives, `token` for token fusion or `token-fixed` for token fusion with a fixed contrastive weight. |
| `--s` | `9` | Number of shared transformer blocks |
| `--k` | `4` | Contrastive gradient depth in shared blocks. Use `0` for unrestricted gradients. |
| `--cw` | `2.5` | Contrastive loss weight. Use `0` for reconstruction only. |
| `--data_path` | `data/ne-data` | Dataset root |
| `--bandwidths` | 5, 10 and 20 GHz | Select one or more bands |
| `--subset_ratio` | `1.0` | Fraction of the dataset to use |
| `--lr` | `0.00015` | Peak learning rate |
| `--mask_ratio` | `0.75` | Fraction of patches to mask |
| `--save_every` | `1` | Epochs between numbered checkpoints |

The token recipes default to 50 epochs and a batch size of 64. `token-fixed` also changes the AdamW settings and uses a learning rate of `0.0001` without warmup. Explicit flags override recipe defaults.

For ItalySig, replace the bandwidth argument with `--dataset_type italysig --data_path PATH_TO_SAMPLES`.

## Evaluation

### Few-shot linear probe

Freeze the pretrained encoder and fit a linear classifier with 10 labeled examples per class.

```bash
python evaluate.py \
  --checkpoint outputs/mid/checkpoint-last.pth \
  --shots 10
```

Evaluation loads the training settings from the checkpoint and reports mean test accuracy across support draws.

- **Reconstruction baseline** — Use `--checkpoint outputs/reconstruction/checkpoint-last.pth`.
- **Full support split** — Use `--shots -1`.
- **Single-band evaluation** — Use `--bandwidth "5 GHz Bandwidth"` with a multiband checkpoint.

<details>
<summary>Inference on one recording</summary>

The frozen encoder returns an embedding for each recording. Class predictions require a trained classifier.

```python
from argparse import Namespace

import torch

from iq_cmae.data.raw import raw_dataset
from iq_cmae.models.checkpoint import load_encoder

device = "cuda" if torch.cuda.is_available() else "cpu"
encoder, config = load_encoder("outputs/mid/checkpoint-last.pth", device)
test, _ = raw_dataset(Namespace(**config), "eval_test")
image = test[0]["image"].unsqueeze(0).to(device)

with torch.inference_mode():
    embedding = encoder(image)

print(embedding.shape)  # torch.Size([1, 192])
```

</details>

## Latency benchmarks

### Encoder latency during evaluation

On a CUDA device, compare eager execution with CUDA Graph replay. This measures the encoder only, excluding signal preprocessing.

```bash
python evaluate.py \
  --checkpoint outputs/mid/checkpoint-last.pth \
  --shots 10 --measure_latency --use_cuda_graph \
  --latency_out outputs/mid/latency.json
```

<details>
<summary>Benchmark the encoder without running a linear probe</summary>

```bash
python -m iq_cmae.benchmark_iqcmae \
  --checkpoint outputs/mid/checkpoint-last.pth \
  --device cuda --cuda_graph \
  --output outputs/mid/encoder.json
```

</details>

## Citation

If you use IQ-CMAE in your research, please cite the following paper.

Y. Al-Dakoki, J. Gill, S. Akbar, L. M. Monteforte, L. Chiaraviglio, and H. Tabassum, “[IQ-CMAE: Multi-Modal Contrastive Masked Autoencoder for IQ-Based Signal Classification](https://ieeexplore.ieee.org/document/11713348),” *IEEE Transactions on Neural Networks and Learning Systems*, early access, pp. 1–8, 2026. DOI [10.1109/TNNLS.2026.3728415](https://doi.org/10.1109/TNNLS.2026.3728415).

[BibTeX file](CITATION.bib) · [Citation File Format](CITATION.cff)

```bibtex
@article{AlDakoki2026IQCMAE,
  author = {Al-Dakoki, Yousif and Gill, Jasraj and Akbar, Sunila and Monteforte, Lorenzo Maria and Chiaraviglio, Luca and Tabassum, Hina},
  title = {{IQ-CMAE}: Multi-Modal Contrastive Masked Autoencoder for {IQ}-Based Signal Classification},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year = {2026},
  pages = {1--8},
  doi = {10.1109/TNNLS.2026.3728415},
  url = {https://ieeexplore.ieee.org/document/11713348}
}
```
