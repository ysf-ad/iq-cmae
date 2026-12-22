# IQ-CMAE: Multi-Modal Contrastive Masked Autoencoder for IQ-Based Signal Classification

[IEEE paper](https://doi.org/10.1109/TNNLS.2026.3728415) · [BibTeX](#citation)

IQ-CMAE learns from unlabeled IQ traces for joint classification of bandwidth, power level, and modulation type. It combines masked reconstruction and contrastive learning across three views of each signal.

## Training and evaluation

Install Python 3.11–3.13 and a PyTorch 2.7.0 build for your device. From the repository root, run

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

Extract the [Northeastern Orange recordings](https://hdl.handle.net/2047/D20662647) under `data/ne-data/`. The loader accepts both `5 GHz Bandwidth` and `5GHzBandwidth` directory names. Keep the class directories and paired SigMF data and metadata files intact.

```bash
python train.py --data_path data/ne-data --bandwidths "5 GHz Bandwidth" --output_dir outputs/mid --save_every 0
python evaluate.py --checkpoint outputs/mid/checkpoint-last.pth --shots 10
```

The example uses the entire 5 GHz training partition. Omit `--bandwidths` to include 5, 10 and 20 GHz. For ItalySig, pass `--dataset_type italysig --data_path PATH_TO_SAMPLES` with one directory per class. For a quick check, use `--subset_ratio 0.1`.

Training defaults to 30 epochs, batch size 32 and a peak learning rate of 0.00015. Nine shared blocks follow feature fusion (`--s 9`). The contrastive weight rises to 2.5. With `--k 4`, the contrastive loss updates the final four shared blocks, patch embeddings and fusion projection. Use `--cw 0` for reconstruction alone. Set `--lr` directly or pass `--blr` to scale the base rate by batch size divided by 256.

Each run saves a full local checkpoint with the student, teacher, decoders, contrastive heads, queue, optimizer, gradient scaler, epoch and settings. Use a fresh output directory. By default each epoch has a numbered checkpoint. With `--save_every 0`, only the latest and final files are kept.

Evaluation reads the saved settings and freezes the student encoder. `linear_probe.py` accepts the same arguments as `evaluate.py`. Use `--bandwidth` to select one band, `--shots -1` for the entire support split or `--measure_latency` to time inference.

For Orange, the loader splits recordings within each modulation, power and symbol rate group into 70% pretraining, 15% support and 15% testing per bandwidth. Labels combine bandwidth, modulation and power. The probe samples support examples over 20 draws and evaluates on the fixed test split. ItalySig uses per-class splits and folder labels. Small datasets may require fewer shots.

See the [model notes](iq_cmae/README.md) for details on fusion, gradient routing and differences from the paper.

## Citation

If you use IQ-CMAE in your research, please cite the [IEEE TNNLS paper](https://doi.org/10.1109/TNNLS.2026.3728415).

```bibtex
@article{AlDakoki2026IQCMAE,
  author = {Al-Dakoki, Yousif and Gill, Jasraj and Akbar, Sunila and Monteforte, Lorenzo Maria and Chiaraviglio, Luca and Tabassum, Hina},
  title = {{IQ-CMAE}: Multi-Modal Contrastive Masked Autoencoder for {IQ}-Based Signal Classification},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year = {2026},
  pages = {1--8},
  doi = {10.1109/TNNLS.2026.3728415},
  url = {https://doi.org/10.1109/TNNLS.2026.3728415}
}
```
